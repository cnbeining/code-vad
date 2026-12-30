"""Fast grouped external CV. From the repo root, with the evaluation venv:

    make dump-cues
    python eval/m2/fast_lab.py --benchmark
    python -m pip install scipy  # for L-BFGS-B only
    python eval/m2/fast_lab.py --optimize

FastLab.sweep(delta, FRAME_WORTH=...) takes offsets in fit.KINDS order and
absolute L5 values. FastLab.exact([(delta, overrides)] * 3) rechecks a point
with float64 likelihoods, recurrence, weighted quantiles and ExtVal metrics.
The --optimize path uses a different train-only setting for each outer fold.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import ctypes as ct
from functools import partial
import hashlib
import inspect
import json
import os
from pathlib import Path
import pickle
import subprocess
import tempfile
from time import perf_counter

# Yield idle OpenMP workers between the short, memory-bound batches.
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

import extval
import fit
import numpy as np

BUILD = fit.m.ROOT / "build"


def _extract(item, nc):
    i, record = item
    wave = fit.wav(record)
    x = fit.dump(wave, nc)[:, :nc].copy()
    speech = fit.mask(record["speech_segments_ms"], len(x))
    sound = fit.mask(record["class_segments_ms"], len(x))
    # Keep the source for dialogue synthesis only where it can be selected.
    source = wave if record["class_label"] == "speech_clean" else None
    return (x, speech, sound), fit.cold_start(i, record, wave, nc), source


def _dialogue(item, nc):
    wave, speech, group = item
    return fit.dump(wave, nc)[:, :nc].copy(), speech, group


def full(nc, step=3, jobs=6, refresh=False):
    """One verified dump supplies full validation clips and subsampled training."""
    records = fit.manifest()
    if not (fit.FLAT / "index.json").exists():
        import flat
        flat.make(fit.FLAT)
    key = hashlib.sha256(f"{fit.PIN}:{fit.cue_key()}:{nc}:{step}".encode())
    for fn in (_extract, _dialogue, full, fit.wav, fit.mask, fit.cold_start,
               fit.training_labels, fit.training_data, fit.dialogues, fit.dump):
        key.update(inspect.getsource(fn).encode())
    for path in sorted(fit.FLAT.glob("*")):
        key.update(path.read_bytes())
    cache = BUILD / f"fast_{key.hexdigest()[:20]}.pkl"
    if not refresh and cache.exists():
        with cache.open("rb") as stream:
            training, validation = pickle.load(stream)
        if training["digest"] != fit.PIN:
            raise ValueError("Mismatched training cache")
        return training, validation

    clips, cold, sources = [], [], {}
    with ProcessPoolExecutor(jobs) as pool:
        results = pool.map(partial(_extract, nc=nc), enumerate(records))
        for record, (clip, start, source) in zip(records, results, strict=True):
            clips.append(clip)
            cold.append(start)
            if source is not None:
                sources[record["clip_id"]] = source
        dialogues = fit.dialogues(records, read=lambda r: sources[r["clip_id"]])
        extra = list(pool.map(partial(_dialogue, nc=nc), dialogues))

    # Validation uses the original speech labels, training splits out reverb.
    labels = [r["class_label"] for r in records]
    groups = [r["group_id"] for r in records]
    sampled = [tuple(a[::step] for a in clip) for clip in clips]
    fit.training_labels(records)
    training = fit.training_data(records, sampled, cold, nc, step, extra)
    for x, y, group in extra:
        clips.append((x, y, y))
        labels.append("dialogue")
        groups.append(group)
    validation = dict(zip(("x", "y", "c"), map(list, zip(*clips))))
    validation.update(label=labels, group=groups)
    with tempfile.NamedTemporaryFile(dir=BUILD, delete=False) as stream:
        pickle.dump((training, validation), stream, protocol=5)
    os.replace(stream.name, cache)
    return training, validation


LANES = 32
BINS = 32768
PARAMS = ("FRAME_WORTH", "FRESH_BONUS", "FRESH_USED", "FRESH_BACK",
          "EVIDENCE_MAX", "START", "STOP", "COLD", "ATTACK", "RELEASE")


def compile_hmm():
    source = Path(__file__).with_name("hmm_fast.c")
    target = BUILD / "hmm_fast.so"
    with tempfile.TemporaryDirectory(dir=BUILD) as tmp:
        output = Path(tmp) / target.name
        subprocess.run(["cc", "-std=c99", "-O3", "-march=native", "-mprefer-vector-width=256",
                        "-ffast-math", "-fopenmp", "-fPIC", "-shared", "-Wall", "-Wextra", "-Werror",
                        str(source), "-o", str(output), "-lm"], check=True,
                       env={**os.environ, "TMPDIR": tmp})
        os.replace(output, target)
    lib = ct.CDLL(str(target))

    def array(dtype):
        return np.ctypeslib.ndpointer(dtype, flags=("C_CONTIGUOUS", "ALIGNED"))

    i, ends = ct.c_int, array(np.int64)
    f, d = array(np.float32), array(np.float64)
    lib.temporal.argtypes = [i, ends, d, d, d, d, d]
    lib.sweep.argtypes = [i, ends, f, f, f, f, f]
    lib.reweight.argtypes = [i, i, i, f, f, f, f]
    lib.histogram.argtypes = [i, i, f, f, array(np.uint8), d]
    for fn in (lib.temporal, lib.sweep, lib.reweight, lib.histogram):
        fn.restype = None
    return lib


def votes(batch, over):
    if "DEAD" not in over:
        return batch.V
    dead = float(over["DEAD"])
    if not dead > 0:
        raise ValueError("DEAD must be positive")
    return np.minimum(1., batch.evidence / dead)


def parameters(over, dtype):
    if over.keys() - set(PARAMS) - {"DEAD"}:
        raise ValueError("Unknown HMM parameter")
    return np.array([over.get(key, fit.L5[key]) for key in PARAMS], dtype=dtype)


class Fold:
    """One frozen model on all clips. g includes the fitted prior and log determinant."""
    def __init__(self, model, x, ends, test, lib):
        self.lib, self.ends, self.test = lib, ends, test
        self.talk = model.talk
        self.g = np.empty((len(model.off), len(x)))
        self.A = np.empty(len(x))
        self.evidence = x[:, 0].astype(float)
        self.V = np.minimum(1., self.evidence / fit.L5["DEAD"])
        for start in range(0, len(x), 65536):
            sl = slice(start, start + 65536)
            frames = x[sl].astype(float)
            self.g[:, sl] = model.logits(frames)
            self.A[sl] = model.active(frames)
        self.norm = [np.logaddexp.reduce(g, axis=0)
                     for g in (self.g[:self.talk], self.g[self.talk:])]
        self.K = self.norm[0] - self.norm[1]

    def kind(self, delta):
        delta = np.asarray(delta, dtype=float)
        if delta.shape != (len(self.g),) or not np.isfinite(delta).all():
            raise ValueError("Expected one finite log offset per class")
        g = self.g + delta[:, None]
        return (np.logaddexp.reduce(g[:self.talk], axis=0) -
                np.logaddexp.reduce(g[self.talk:], axis=0))

    def exact(self, delta=None, **over):
        kind = self.K if delta is None else self.kind(delta)
        out = np.empty_like(kind)
        self.lib.temporal(len(self.test), self.ends, kind, self.A, votes(self, over),
                          parameters(over, np.float64), out)
        return out


class Packed:
    """Pack similar lengths together. The optimizer can omit all outer test clips."""
    def __init__(self, fold, labels, weights, selected, calibration=False):
        self.lib, self.talk = fold.lib, fold.talk
        lengths = np.diff(fold.ends)
        ids = np.flatnonzero(selected)
        ids = ids[np.argsort(-lengths[ids])]
        self.ends = np.r_[0, np.cumsum(lengths[ids[::LANES]] * LANES)]
        take = np.full(self.ends[-1], -1, np.int32)
        self.type = np.full(len(take), 3, np.uint8)
        for j, i in enumerate(ids):
            block, lane = divmod(j, LANES)
            start = self.ends[block] + lane
            dst = slice(start, start + lengths[i] * LANES, LANES)
            a, b = fold.ends[i:i+2]
            take[dst] = np.arange(a, b)
            if calibration or fold.test[i]:
                self.type[dst] = np.where(labels[a:b], 1, 2)
            else:
                self.type[dst] = np.where(labels[a:b], 0, 3)
        self.index = take
        self.weight = weights[take].astype("f")
        self.K = fold.K[take].astype("f")
        self.now = fit.logistic(fold.A[take]).astype("f")
        self.evidence = fold.evidence[take].astype("f")
        self.V = fold.V[take].astype("f")
        self.kind = np.empty_like(self.K)
        self.out = np.empty_like(self.K)
        self.hist = np.empty((8, 3, BINS))
        self.prob = np.empty((len(take)//LANES, len(fold.g), LANES), "f")
        # Subtract the log normalizer separately on the two sides, so even
        # extremely unlikely frames have two well-conditioned dot products.
        groups = (slice(0, self.talk), slice(self.talk, None))
        for group, norm in zip(groups, fold.norm):
            for c in range(*group.indices(len(fold.g))):
                p = np.exp(fold.g[c] - norm)
                self.prob[:, c] = p[take].reshape(-1, LANES)

    def run(self, delta=None, **over):
        kind = self.K
        if delta is not None:
            prior = np.exp(delta).astype("f")
            rows, classes, _ = self.prob.shape
            if prior.shape != (classes,) or not np.all(np.isfinite(prior) & (prior > 0)):
                raise ValueError("Expected one positive finite prior multiplier per class")
            self.lib.reweight(rows, classes, self.talk, self.prob, prior, self.K, self.kind)
            kind = self.kind
        self.lib.sweep(len(self.ends)-1, self.ends, kind, self.now, votes(self, over),
                       parameters(over, np.float32), self.out)
        return self.out

    def counts(self, delta=None, **over):
        self.run(delta, **over)
        self.hist.fill(0)
        self.lib.histogram(len(self.out), BINS, self.out, self.weight, self.type, self.hist)
        return self.hist.sum(axis=0)


def thresholds(pos):
    cumulative = np.cumsum(pos)
    return np.searchsorted(cumulative, np.array([.05, .01]) * cumulative[-1])


def histogram_metrics(counts):
    pos, neg = np.zeros((2, BINS))
    hit = np.zeros((2, 2))
    tau = []
    for train, speech, noise in counts:
        bins = thresholds(train)
        tau.append((bins / (BINS-1))**2)
        for i, hist in enumerate((speech, noise)):
            hit[i] += np.cumsum(hist[::-1])[::-1][bins]
        pos += speech
        neg += noise
    auc = pos @ (np.cumsum(neg) - .5*neg) / pos.sum() / neg.sum()
    fa5, fa1 = hit[1] / neg.sum()
    miss5, miss1 = 1 - hit[0] / pos.sum()
    return dict(auc=auc, fa5=fa5, miss5=miss5, fa1=fa1, miss1=miss1, tau=tau)


class FastLab:
    def __init__(self, share=1., refresh=False):
        nc, nk = fit.sizes()
        t = perf_counter()
        data = full(nc, refresh=refresh)
        self.cv = cv = extval.ExtVal(nc, nk, share, data=data)
        print(f"external data {perf_counter()-t:.6f}s, {len(cv.idx)} clips", flush=True)
        self.lib = compile_hmm()
        t = perf_counter()
        x = np.concatenate([cv.V["x"][i] for i in cv.idx])
        self.y = np.concatenate([cv.V["y"][i] for i in cv.idx])
        self.w = np.concatenate(cv.w)
        self.ends = np.r_[0, np.cumsum(list(map(len, cv.w)))]
        self.folds = []
        self.packed = []
        for k in range(3):
            model = fit.Model(nk, *fit.ext_sets(cv.sub(cv.fd != k), nk))
            fold = Fold(model, x, self.ends, cv.fv[cv.idx] == k, self.lib)
            self.folds.append(fold)
            self.packed.append(Packed(fold, self.y, self.w, np.ones_like(fold.test)))
        print(f"frozen emissions {perf_counter()-t:.6f}s, {len(x)} frames per fold", flush=True)

    def sweep(self, delta=None, **over):
        return histogram_metrics(p.counts(delta, **over) for p in self.packed)

    def exact(self, settings=None):
        predictions = [None] * len(self.cv.idx)
        tau = [None] * len(predictions)
        for k, fold in enumerate(self.folds):
            delta, over = (None, {}) if settings is None else settings[k]
            scores = fold.exact(delta, **over)
            train = np.repeat(~fold.test, np.diff(self.ends)) & self.y
            s, w = scores[train], self.w[train]
            thresholds_k = tuple(extval.wtau(s, w, q) for q in (.05, .01))
            for i in np.flatnonzero(fold.test):
                predictions[i] = scores[self.ends[i]:self.ends[i+1]]
                tau[i] = thresholds_k
        return self.cv.metrics(predictions, tau)


# The common additive offset cancels. An orthonormal contrast basis gives
# 12 free priors with exactly the same L2 norm as their zero-mean expansion.
NCLASS = len(fit.KINDS)
CONTRAST = np.linalg.qr(np.eye(NCLASS)[:, :-1] - np.eye(NCLASS)[:, -1:])[0]
SCALES = ("FRAME_WORTH", "FRESH_BONUS", "START", "STOP")


def decode(theta):
    delta = CONTRAST @ theta[:NCLASS-1]
    over = {key: fit.L5[key] * np.exp(.5 * z)
            for key, z in zip(SCALES, theta[NCLASS-1:], strict=True)}
    return delta, over


def tail_loss(pos, neg):
    """Quadratic rank disparity on speech quantiles 1% through 5%.

    A speech bin's rank error is the mass of negatives outranking it,
    with half credit for ties. Integrate error + error squared over the
    target interval, including fractional bins at both endpoints.
    """
    rank = (np.cumsum(neg[::-1])[::-1] - .5 * neg) / neg.sum()
    tail = np.clip(np.cumsum(pos) / pos.sum(), .01, .05)
    mass = np.diff(tail, prepend=.01)
    return mass @ (rank + rank**2) / .04


def calibrate(lab, k):
    from scipy.optimize import minimize

    fold = lab.folds[k]
    # Recompute the class denominators on the two calibration folds alone.
    train = ~fold.test
    ids = np.array(lab.cv.idx)[train]
    weights = np.zeros_like(lab.w)
    weights[np.repeat(train, np.diff(lab.ends))] = np.concatenate(lab.cv.weights(ids))
    packed = Packed(fold, lab.y, weights, train, calibration=True)

    def objective(theta):
        delta, over = decode(theta)
        _, pos, neg = packed.counts(delta, **over)
        return tail_loss(pos, neg) + .0015 * (theta @ theta)

    def gradient(theta):
        # Central differences wider than histogram quantization.
        steps = .025 * np.eye(len(theta))
        return np.array([(objective(theta + h) - objective(theta - h)) / .05
                         for h in steps])

    zero = np.zeros(NCLASS - 1 + len(SCALES))
    initial = objective(zero)
    result = minimize(objective, zero, method="L-BFGS-B", jac=gradient,
                      bounds=[(-2., 2.)] * len(zero),
                      options=dict(maxiter=12, ftol=1e-5, gtol=.0005, maxls=6))
    print(f"fold {k} calibration {initial:.7f} -> {result.fun:.7f}, "
          f"{result.nit} steps, {result.message}", flush=True)
    if not np.isfinite(result.fun) or result.fun > initial:
        raise RuntimeError("Tail calibration failed")
    return decode(result.x)


class CachedModel:
    """Feed already computed emissions to the Python recurrence for timing."""
    @staticmethod
    def kind(x):
        return x[:, 1]

    @staticmethod
    def active(x):
        return x[:, 2]


def median_ms(call, repeats=9):
    call()
    samples = []
    for _ in range(repeats):
        start = perf_counter()
        call()
        samples.append((perf_counter() - start) * 1000)
    return float(np.median(samples))


def benchmark(lab):
    """Three models x all clips, matching the 150-clip batches of ExtVal.run."""
    seconds = 0.
    exact_error = fast_error = 0.
    for fold, packed in zip(lab.folds, lab.packed):
        rows = np.column_stack((fold.evidence, fold.K, fold.A))
        xs = np.split(rows, lab.ends[1:-1])
        start = perf_counter()
        reference = np.concatenate([p for j in range(0, len(xs), 150)
                                    for p in fit.temporal(xs[j:j+150], CachedModel)])
        seconds += perf_counter() - start
        expected = fold.exact()
        exact_error = np.maximum(exact_error, np.max(np.abs(reference - expected)))
        keep = packed.index >= 0
        fast_error = np.maximum(fast_error, np.max(np.abs(
            packed.run()[keep] - reference[packed.index[keep]])))
    print(f"temporal max_abs_diff float64={exact_error:.12g}, float32={fast_error:.12g}")
    if not exact_error <= 1e-5 or not fast_error <= 1e-5:
        raise RuntimeError("temporal mismatch")
    print(f"one all-clip float32 pass {median_ms(lab.packed[0].run):.6f} ms")
    exact_ms = median_ms(lambda: [f.exact() for f in lab.folds])
    fast_ms = median_ms(lambda: [p.run() for p in lab.packed])
    print(f"temporal Python {seconds*1000:.6f} ms, C float64 {exact_ms:.6f} ms, "
          f"C float32 {fast_ms:.6f} ms ({seconds*1000/fast_ms:.2f}x)")
    delta = np.linspace(-.5, .5, NCLASS)
    print(f"L5 sweep {median_ms(lab.sweep):.6f} ms, "
          f"prior + L5 sweep {median_ms(lambda: lab.sweep(delta)):.6f} ms")
    print("histogram", lab.sweep())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="rebuild the external cue cache")
    parser.add_argument("--benchmark", action="store_true", help="time full sweeps and check parity")
    parser.add_argument("--optimize", action="store_true", help="fit fold-local QDR (requires scipy)")
    args = parser.parse_args()
    lab = FastLab(refresh=args.refresh)
    if args.benchmark:
        benchmark(lab)
    t = perf_counter()
    baseline = lab.exact()
    print(f"exact baseline {perf_counter()-t:.6f}s", json.dumps(baseline))
    if args.optimize:
        t = perf_counter()
        settings = [calibrate(lab, k) for k in range(3)]
        print(f"calibration {perf_counter()-t:.6f}s")
        for k, (delta, over) in enumerate(settings):
            print(f"fold {k}", json.dumps(dict(delta_off=dict(zip(fit.KINDS, delta)), l5=over)))
        print("exact QDR", json.dumps(lab.exact(settings)))


if __name__ == "__main__":
    main()
