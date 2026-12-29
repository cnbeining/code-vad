#!/usr/bin/env python3
"""Synthetic edge probes: baseline against candidate, through the public ABI.

    .venv/bin/python eval/probes.py                                 # baseline alone
    .venv/bin/python eval/probes.py --candidate build/libcode_vad.so
    .venv/bin/python eval/probes.py --cached --candidate build/libcode_vad.so

The vocoder re-synthesis is slow, so it is kept in
/tmp/code_vad_probe_cache_<key>.npz. --no-cache synthesizes again and rewrites it.

--cached compares with the stored results of 9e58bbe and fdff9d0 (LEDGER.md rows
13 and 19) in eval/probe_baselines.json instead of running a baseline.

A system is a shared library or a git ref, as in cv_dev.py. Signals are
synthetic or derived from verified dev audio; holdout is never opened.

  P1 stream starts 0.3 s into an utterance     P5 lone clicks over hiss
  P2 first utterance after 0.5..60 s of quiet  P6 noise level steps up
  P3 whole dev at 0, -20 and -40 dB            P7 stream starts on non-speech
  P4 whisper and monotone re-synthesis of the clean clips (LPC vocoder)

Each number has a direction and a slack, both fixed below before any Phase 2
candidate was measured. A candidate "regresses" a number when it is worse than
the baseline by more than the slack.
"""
import argparse
import concurrent.futures
import hashlib
import inspect
import json
import multiprocessing
import os
import sys
import tempfile
import zipfile
from pathlib import Path

import cv_dev as cv  # imports eval_vad first: thread and telemetry env
import eval_vad as ev

import numpy as np

SR, HOP, WIN, ORDER = 16000, 160, 400, 18
LOWER, HIGHER = -1, 1
CACHE = ev.ROOT / "eval/probe_baselines.json"  # an --out-json of the two refs


# --- LPC vocoder: same formants, timing and energy, chosen excitation --------

def levinson(r):
    a = np.zeros(ORDER + 1)
    a[0] = 1
    e = r[0]
    for i in range(1, ORDER + 1):
        k = -(a[:i] @ r[i:0:-1]) / e
        a[1:i + 1] = a[1:i + 1] + k * a[i - 1::-1][:i]
        e *= 1 - k * k
    return a


def analyse(x):
    x = x.astype(float)
    n = len(x) // HOP
    A, f0, res = np.zeros((n, ORDER + 1)), np.zeros(n), np.zeros(n * HOP)
    pad = np.r_[np.zeros(WIN), x, np.zeros(WIN)]
    for k in range(n):
        c = WIN + k * HOP + HOP // 2
        seg = pad[c - WIN // 2:c + WIN // 2] * np.hanning(WIN)
        r = np.array([seg[:WIN - j] @ seg[j:] for j in range(ORDER + 1)])
        r[0] = r[0] * (1 + 1e-6) + 1e-3
        A[k] = levinson(r)
        for t in range(k * HOP, (k + 1) * HOP):
            res[t] = x[t] + A[k, 1:] @ pad[WIN + t - 1:WIN + t - ORDER - 1:-1]
        w = pad[c - 320:c + 320]
        w = w - w.mean()
        ac = np.fft.irfft(np.abs(np.fft.rfft(w, 2048)) ** 2)[:len(w)]
        lo, hi = SR // 400, SR // 75
        if ac[0] > 0:
            nac = ac[lo:hi] / ac[0] / (1 - np.arange(lo, hi) / len(w))
            j = int(np.argmax(nac))
            if nac[j] > 0.45:
                f0[k] = SR / (lo + j)
    return A, f0, res


def synth(A, f0, res, mode, seed=0):
    """mode: pulse (voiced frames get a pulse train at f0) | noise (whisper)."""
    rng = np.random.default_rng(seed)
    n = len(f0)
    out = np.zeros(n * HOP + ORDER)
    phase = 0.0
    for k in range(n):
        r = res[k * HOP:(k + 1) * HOP]
        rms = np.sqrt(np.mean(r * r))
        if mode == "noise" or f0[k] == 0:
            ex = rng.standard_normal(HOP)
            ex *= rms / (np.sqrt(np.mean(ex * ex)) + 1e-12)
        else:
            ex = np.zeros(HOP)
            for t in range(HOP):
                phase += f0[k] / SR
                if phase >= 1:
                    phase -= 1
                    ex[t] = 1.0
            ex *= rms / (np.sqrt(np.mean(ex * ex)) + 1e-12)
        a = A[k, :0:-1]
        for t in range(HOP):
            m = k * HOP + t + ORDER
            out[m] = ex[t] - a @ out[m - ORDER:m]
    return clip(out[ORDER:])


def clip(x):
    return np.clip(np.round(x), -32768, 32767).astype(np.int16)


def resynthesize(x, k):
    """{kind: signal} for clean clip number k, as long as the clip."""
    A, f0, res = analyse(x)
    out = {"whisper": synth(A, f0, res, mode="noise")}
    for name, jitter in (("monotone0", 0.0), ("monotone1", 0.01)):
        rng = np.random.default_rng(900 + k)
        med = np.median(f0[f0 > 0])
        flat = np.where(f0 > 0, med * (1 + jitter * rng.standard_normal(len(f0))), 0.0)
        out[name] = synth(A, flat, res, "pulse")
    return {name: np.r_[w, np.zeros(len(x) - len(w), np.int16)] for name, w in out.items()}


def vocode(waves, digest, jobs, use_cache):
    """resynthesize() of every clip, from the cache when it has this exact work.
    The key covers the benchmark digest, the input audio, the code and numpy."""
    key = hashlib.sha256(repr((digest, np.__version__, SR, HOP, WIN, ORDER)).encode())
    for f in (levinson, analyse, synth, clip, resynthesize):
        key.update(inspect.getsource(f).encode())
    for x in waves:
        key.update(repr((x.dtype.str, len(x))).encode() + x.tobytes())
    path = Path(f"/tmp/code_vad_probe_cache_{key.hexdigest()[:16]}.npz")
    names = ("whisper", "monotone0", "monotone1")
    if use_cache:
        try:
            if path.stat().st_uid == os.getuid():  # /tmp is shared
                with np.load(path) as z:
                    return [{n: z[f"{n}_{k}"] for n in names} for k in range(len(waves))]
        except FileNotFoundError:
            pass
        except (OSError, KeyError, ValueError, zipfile.BadZipFile) as e:
            print(f"probe cache {path} unreadable ({e}): synthesizing again", file=sys.stderr)
    with concurrent.futures.ProcessPoolExecutor(jobs, multiprocessing.get_context("fork")) as pool:
        out = list(pool.map(resynthesize, waves, range(len(waves))))
    try:  # renamed into place, so a concurrent run never loads half a file
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as f:
            np.savez(f, **{f"{n}_{k}": w for k, clips in enumerate(out) for n, w in clips.items()})
        os.replace(f.name, path)
    except OSError as e:
        print(f"probe cache {path} not written: {e}", file=sys.stderr)
    return out


# --- data ---------------------------------------------------------------------

class Data:
    """Verified dev audio and the signals every system is probed with."""

    def __init__(self, bench, jobs=cv.JOBS, use_cache=True):
        sums, self.digest = ev.verify_bench(bench, "manifest_dev.jsonl", ev.collect_pins(None), False)
        self.recs = ev.load_manifest(bench, sums, "dev")
        self.waves = [ev.load_wav(ev.read_verified(bench, sums, r["wav_path"]), r) for r in self.recs]
        self.labels = [ev.overlap_us(r["speech_us"], len(x) // HOP) >= 5000
                       for r, x in zip(self.recs, self.waves)]
        self.head = [i for i, r in enumerate(self.recs) if ev.in_headline(r)]
        self.groups = {}
        for i, r in enumerate(self.recs):
            g = r["category"]
            if g == "hard_neg_music_singing":
                g = r["subcategory"].split("_")[0]
            self.groups.setdefault(g, []).append(i)
        self.clean = self.groups["clean_speech"]
        clean = [self.waves[i] for i in self.clean]
        made = vocode(clean, self.digest, jobs, use_cache)
        self.vocoded = {"original": clean,
                        **{n: [m[n] for m in made] for n in ("whisper", "monotone0", "monotone1")}}
        pads = []
        for i in self.groups["steady_noise"]:
            lead = self.recs[i]["speech_us"][0][0] // 1000 * 16
            if lead >= 24000:
                pads.append(self.waves[i][800:lead - 800].astype(float))
        self.pads = pads


def loop(seg, n):
    f = 800
    w = np.linspace(0, 1, f)
    out = seg.copy()
    while len(out) < n:
        out = np.r_[out[:-f], out[-f:] * (1 - w) + seg[:f] * w, seg[f:]]
    return out[:n]


def noisy(x, lab, snr, seed):
    r = np.random.default_rng(seed)
    x = x.astype(float)
    p = np.mean(x[:len(lab) * HOP][np.repeat(lab, HOP)] ** 2)
    n = np.convolve(r.standard_normal(len(x)), [1, .9], "same")
    n *= np.sqrt(p / 10 ** (snr / 10) / np.mean(n * n))
    return clip(x + n)


# --- probes -------------------------------------------------------------------

def probe(det, d, score=None):
    """{name: (value, direction, slack)} for one detector. score, as cv_dev.scoring
    yields it, replaces the official frame-by-frame scorer."""
    out = {}

    def run(ws):
        got = score(ws) if score else [ev.score_clip(det, w) for w in ws]
        return [g[0] for g in got], [g[1].astype(bool) for g in got]

    def put(name, value, better, slack):
        out[name] = (float(value), better, slack)

    def cat(idx, seq):
        return np.concatenate([seq[i] for i in idx])

    base_p, base_d = run(d.waves)
    y = cat(d.head, d.labels)
    tau = ev.tau_at_miss(cat(d.head, base_p), y, 5, False)

    # P1
    ws, ls = [], []
    for i in d.groups["clean_speech"] + d.groups["steady_noise"]:
        k = d.recs[i]["speech_us"][0][0] // 10000 + 30
        ws.append(d.waves[i][k * HOP:])
        ls.append(d.labels[i][k:])
    _, dec = run(ws)
    for a, b, slack in ((0, 20, .03), (20, 50, .03), (50, 100, .02), (100, 150, .02), (300, 600, .02)):
        got = np.concatenate([x[a:b][l[a:b]] for x, l in zip(dec, ls)])
        put(f"P1 mid-start miss {a * 10}-{b * 10} ms", 1 - got.mean(), LOWER, slack)
    first = [int(np.argmax(x)) * 10 if x.any() else 10 ** 6 for x in dec]
    put("P1 first decision median ms", np.median(first), LOWER, 10)
    put("P1 first decision p90 ms", np.percentile(first, 90), LOWER, 30)

    # P2
    utts = []
    for i in d.clean:
        s, e = d.recs[i]["speech_us"][0]
        a, b = s // 10000, e // 10000
        utts.append((d.waves[i][a * HOP:b * HOP], d.labels[i][a:b]))
    for floor, amp in (("zeros", 0.0), ("hiss -70", 32768 * 10 ** (-70 / 20))):
        for sec in (0.5, 5, 20, 30):
            ws = []
            for j, (u, _) in enumerate(utts):
                lead = int(sec * SR)
                noise = np.random.default_rng(300 + j).standard_normal(30 * SR + len(u))
                ws.append(clip(np.r_[np.zeros(lead), u.astype(float)] + amp * noise[30 * SR - lead:]))
            _, dec = run(ws)
            n = int(sec * 100)
            share = np.concatenate([x[n:n + len(l)][l[:len(x) - n]] for x, (_, l) in zip(dec, utts)])
            delay = [int(np.argmax(x[n:])) * 10 if x[n:].any() else 10 ** 6 for x in dec]
            put(f"P2 {floor} {sec:g} s: speech decided share", share.mean(), HIGHER, .02)
            put(f"P2 {floor} {sec:g} s: first decision ms", np.median(delay), LOWER, 10)

    # P3: how far the decisions move with the input level
    ref_miss = np.mean(~cat(d.head, base_d)[y])
    ref_fa = np.mean(cat(d.head, base_d)[~y])
    put("P3 0 dB decision miss", ref_miss, LOWER, .01)
    put("P3 0 dB decision FA", ref_fa, LOWER, .02)
    for db in (-20, -40):
        _, dec = run([clip(w * 10 ** (db / 20)) for w in d.waves])
        put(f"P3 {db} dB decision miss shift", abs(np.mean(~cat(d.head, dec)[y]) - ref_miss), LOWER, .01)
        put(f"P3 {db} dB decision FA shift", abs(np.mean(cat(d.head, dec)[~y]) - ref_fa), LOWER, .015)

    # P4
    lab = cat(d.clean, d.labels)
    for kind, ws in d.vocoded.items():
        for snr in (None, 10):
            x = ws if snr is None else [noisy(w, d.labels[i], snr, 50 + k)
                                        for k, (w, i) in enumerate(zip(ws, d.clean))]
            p, dec = run(x)
            p, dec = np.concatenate(p), np.concatenate(dec)
            name = f"P4 {kind} {'clean' if snr is None else '10 dB'}"
            slack = .05 if kind == "monotone0" else .02
            put(f"{name}: recall at tau5", np.mean(p[lab] >= tau), HIGHER, slack)
            put(f"{name}: decision recall", dec[lab].mean(), HIGHER, slack)
            put(f"{name}: decision FA", dec[~lab].mean(), LOWER, .03)

    # P5: lone clicks, summed over 18 cells of floor, level and length
    total, ms_total = 0, 0.0
    for fl in (-70, -50, -35):
        for amp in (-30, -12, 0):
            for ms in (0.06, 5):
                r = np.random.default_rng(3)
                x = r.standard_normal(SR * 82) * 32768 * 10 ** (fl / 20)
                at = [32000 * k + SR + int(r.integers(0, HOP)) for k in range(40)]
                for t in at:
                    n = max(1, int(ms * 16))
                    x[t:t + n] += 32767 * 10 ** (amp / 20) * (r.standard_normal(n) if n > 1 else 1)
                _, dec = run([clip(x)])
                seg = [dec[0][t // HOP:t // HOP + 60] for t in at]
                total += sum(s.any() for s in seg)
                ms_total += float(np.mean([s.sum() * 10 for s in seg]))
    put("P5 clicks that trigger, of 720", total, LOWER, 36)
    put("P5 mean decided ms per click", ms_total / 18, LOWER, 5)

    # P6: ms decided in the 10 s after the step, 10 trials, no speech
    def step_ms(ws):
        return np.mean([x[400:1400].sum() * 10 for x in run(ws)[1]])

    n = SR * 14
    for kind in ("white", "DEMAND"):
        for step in (10, 20, 30):
            r = np.random.default_rng(3)
            ws = []
            for t in range(10):
                b = (r.standard_normal(n) * 32768 * 10 ** (-60 / 20) if kind == "white"
                     else loop(d.pads[t % len(d.pads)], n) * 10 ** (-30 / 20))
                ws.append(clip(b * np.where(np.arange(n) < 64000, 1.0, 10 ** (step / 20))))
            put(f"P6 {kind} +{step} dB: decided ms", step_ms(ws), LOWER, 50)
    for step in (10, 20):
        ws = [clip(loop(d.pads[t % len(d.pads)], n) * np.where(np.arange(n) < 64000, 1.0, 10 ** (step / 20)))
              for t in range(10)]
        put(f"P6 DEMAND as recorded +{step} dB: decided ms", step_ms(ws), LOWER, 50)

    # P7
    for g in ("singing", "instrumental", "hard_neg_non_speech", "steady_noise", "clean_speech", "babble"):
        got = np.concatenate([base_d[i][:150][~d.labels[i][:150]] for i in d.groups[g]])
        put(f"P7 first 1.5 s decided, {g}", got.mean(), LOWER, .03)
    t = np.arange(SR * 3) / SR
    for name, x in (
            ("mains hum", sum(np.sin(2 * np.pi * 100 * k * t) / k for k in range(1, 12))),
            ("engine-like", sum(np.sin(2 * np.pi * 90 * k * t) for k in range(1, 6))
             + np.random.default_rng(1).standard_normal(t.size)),
            ("held chord", sum(np.sin(2 * np.pi * f * k * t) / k for f in (220, 277, 330) for k in range(1, 6))),
            ("white noise", np.random.default_rng(2).standard_normal(t.size))):
        x = clip(x / np.sqrt(np.mean(x * x)) * 32768 * 10 ** (-30 / 20))
        _, dec = run([x])
        put(f"P7 first 1.5 s decided, {name}", dec[0][:150].mean(), LOWER, .02)
    return out


def regressions(base, new):
    return [k for k, (v, better, slack) in new.items() if better * (v - base[k][0]) < -slack - 1e-9]


def cached():
    """[(name, {probe: (value,)})] for the stored baselines."""
    stored = json.loads(CACHE.read_text())
    return [(name, {k: (v,) for k, v in values.items()}) for name, values in stored.items()]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--baseline", default=cv.BASELINE_REF, metavar="LIB|REF")
    ap.add_argument("--candidate", action="append", default=[], metavar="LIB|REF")
    ap.add_argument("--cached", action="store_true",
                    help="compare with eval/probe_baselines.json, not with --baseline")
    ap.add_argument("--bench-dir", type=Path, default=Path(ev.DEFAULT_BENCH))
    ap.add_argument("--out-json", type=Path)
    ap.add_argument("--jobs", type=int, default=cv.JOBS, help="processes (default %(default)s)")
    ap.add_argument("--no-cache", action="store_true",
                    help="synthesize the vocoder signals again and rewrite the cache")
    args = ap.parse_args(argv)
    try:
        with tempfile.TemporaryDirectory(prefix="probes-") as tmp:
            data = Data(args.bench_dir.resolve(), max(args.jobs, 1), not args.no_cache)
            systems = cached() if args.cached else []
            n_base = len(systems) or 1
            for spec in ([] if args.cached else [args.baseline]) + args.candidate:
                path, name = cv.resolve(spec, tmp)
                det = cv.Library(path)
                with cv.scoring(det, args.jobs) as score:
                    systems.append((name, probe(det, data, score)))
    except (ev.BenchError, ev.dets.DetectorError) as e:
        print(f"ABORT: {e}", file=sys.stderr)
        return 2
    print(f"SHA-256 verified (SHA256SUMS {data.digest[:12]}); dev and synthetic signals only")
    for i, (name, _) in enumerate(systems):
        print(f"  [{i}] {name}")
    print(f"{'probe':58s}" + "".join(f"{f'[{i}]':>10s}" for i in range(len(systems))))
    for key in systems[0][1]:
        row = f"{key:58s}" + "".join(f"{s[key][0]:10.3f}" for _, s in systems)
        worse = [f"{i} vs {b}" for i, (_, s) in enumerate(systems[n_base:], n_base)
                 for b in range(n_base) if key in regressions(systems[b][1], s)]
        print(row + (f"   WORSE: {', '.join(worse)}" if worse else ""))
    for i, (name, s) in enumerate(systems[n_base:], n_base):
        for b in range(n_base):
            bad = regressions(systems[b][1], s)
            print(f"[{i}] {name}: {len(bad)} probe regressions vs {systems[b][0]}"
                  + "".join(f"\n      {k}" for k in bad))
    if args.out_json:
        args.out_json.write_text(json.dumps({n: {k: v[0] for k, v in s.items()} for n, s in systems},
                                            indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
