#!/usr/bin/env python3
"""Speaker- and source-grouped 5-fold cross-validation on dev, for Phase 2.

Development evidence only. Phase 1 (LEDGER.md rows 10-13) was built by looking
at all of dev, so these numbers measure a change relative to the Phase 1B
baseline; they do not estimate generalisation. holdout stays locked until
Phase 3, and this script cannot read it.

    .venv/bin/python eval/cv_dev.py                        # the baseline alone
    .venv/bin/python eval/cv_dev.py --candidate build/libcode_vad.so
    .venv/bin/python eval/cv_dev.py --candidate a.so --candidate b.so   # a grid

A system is a shared library, or a git ref that is built in a temporary
directory. Run `make size` before using build/libcode_vad.so.

Firewall: eval_vad's verifier checks SHA256SUMS against eval/vad_bench.sha256
and hashes every file it lists (holdout included, for integrity only). Only
manifest_dev.jsonl is parsed and only dev audio is decoded.

Folds: headline clips (babble excluded) that share a speaker or a listed source
recording, directly or through other clips, form one group, and a group goes to
one fold. eval/cv_folds.json freezes the table; a run that computes a different
one aborts.

Protocol, fixed and nested. For each outer fold, using the other four only:
  - With several candidates, one member (the baseline included) is chosen: the
    lowest FA@5 on those four folds (--select auc: highest AUC); ties go to the
    earlier one, the baseline first.
  - tau1 and tau5 are fitted on that member's own scores on those four folds.
  - The member and its thresholds are then applied to the outer fold. Held-out
    miss rates are therefore not exactly 1 % and 5 %, and are reported.
ROC-AUC, FA and lags are pooled over the outer folds. With a grid, the pooled
ROC-AUC ranks scores of different members against each other.

The 95 % intervals are CONDITIONAL on the outer-fold selection and threshold
fitting: a bootstrap over speaker/source groups (not clips or frames),
stratified by category and paired, of the held-out decisions as they were made.
The same resamples give the FA@1 interval.
No resample selects or fits again, so these are not unconditional
generalisation intervals. They are development-stage evidence, to be read with
agreement in at least 4 of the 5 outer folds, lags <= 80 ms and the synthetic
probes. holdout stays locked for final Phase 3 reporting.
"""
import argparse
import collections
import concurrent.futures
import contextlib
import ctypes
import functools
import json
import multiprocessing
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import eval_vad as ev  # sets thread and telemetry env before numpy

import numpy as np

BASELINE_REF = "9e58bbe"  # Phase 1B, LEDGER.md row 13
FOLDS_FILE = ev.ROOT / "eval/cv_folds.json"
K = 5
RESAMPLES = 2000
SEED = 20261229
LAG_LIMIT_MS = 80
INTERVALS = ("95 % paired group bootstrap, conditional on outer-fold selection and threshold "
             "fitting; not an unconditional generalisation interval")
JOBS = min(8, len(os.sched_getaffinity(0)))  # scoring processes


@functools.cache
def batch_loop():
    """cv_batch_score of tools/batch_score.c, built by make when out of date."""
    target = "build/libbatch_score.so"
    made = subprocess.run(["make", "-s", "-C", str(ev.ROOT), target], capture_output=True, text=True)
    if made.returncode:
        raise ev.BenchError(f"make {target} failed:\n{made.stderr}")
    fn = ctypes.CDLL(str(ev.ROOT / target)).cv_batch_score
    fn.restype = None
    fn.argtypes = [ctypes.c_void_p] * 3 + [
        np.ctypeslib.ndpointer(np.int16, flags="C"), ctypes.c_size_t,
        np.ctypeslib.ndpointer(np.float32, flags="C"), np.ctypeslib.ndpointer(np.intc, flags="C")]
    return fn


class Library(ev.dets.CodeVad):
    """code_vad through the public ABI of one shared library."""

    def __init__(self, path):
        lib = ctypes.CDLL(str(Path(path).resolve()))
        lib.code_vad_create.restype = ctypes.c_void_p
        lib.code_vad_destroy.argtypes = lib.code_vad_reset.argtypes = [ctypes.c_void_p]
        lib.code_vad_push_frame.argtypes = [ctypes.c_void_p] * 3
        lib.code_vad_push_frame.restype = ctypes.c_float
        self.lib, self.handle = lib, lib.code_vad_create()
        self.decision = ctypes.c_int()
        self.loop = batch_loop()

    def score(self, x):
        """(grid scores, grid native decisions) as ev.score_clip returns them,
        with the frame loop in C. The grid is the native hop, so nothing is held."""
        n = len(x) // ev.HOP
        prob, decision = np.empty(n, np.float32), np.empty(n, np.intc)
        self.loop(ctypes.cast(self.lib.code_vad_reset, ctypes.c_void_p),
                  ctypes.cast(self.lib.code_vad_push_frame, ctypes.c_void_p),
                  self.handle, np.ascontiguousarray(x), n, prob, decision)
        score = prob.astype(np.float64)
        if not np.all((score >= 0) & (score <= 1)):  # also catches NaN
            raise ev.BenchError(f"{type(self).__name__} returned a score outside [0, 1]")
        return score, decision.astype(np.uint8) if n else None


_forked = None  # the Library that the scoring processes were forked with


def _score_forked(x):
    return _forked.score(x)


@contextlib.contextmanager
def scoring(det, jobs=JOBS):
    """Yields waves -> [det.score(w)], in order. Clips are spread over forked
    processes, so no two clips ever share the library's memory."""
    global _forked
    if jobs <= 1:
        yield lambda waves: [det.score(x) for x in waves]
        return
    _forked = det
    with concurrent.futures.ProcessPoolExecutor(jobs, multiprocessing.get_context("fork")) as pool:
        try:
            yield lambda waves: list(pool.map(_score_forked, waves))
        except concurrent.futures.process.BrokenProcessPool:
            raise ev.BenchError("a scoring process died: the library crashed?") from None


def resolve(spec, tmp):
    """(library path, label) for a library file or a git ref."""
    if Path(spec).is_file():
        if Path(spec).resolve() == ev.ROOT / "build/libcode_vad.so":
            ev.require_fresh_build()
        return Path(spec), str(spec)
    git = ["git", "-C", str(ev.ROOT)]
    found = subprocess.run([*git, "rev-parse", "--verify", f"{spec}^{{commit}}"],
                           capture_output=True, text=True)
    if found.returncode:
        raise ev.BenchError(f"{spec!r} is neither a file nor a git commit")
    commit = found.stdout.strip()
    out = Path(tempfile.mkdtemp(dir=tmp))
    # From 703f860 on, linking needs tools/code_vad.vers; git archive rejects a
    # path the commit does not have, so tools is named only where it exists.
    tools = subprocess.run([*git, "ls-tree", "-d", "--name-only", commit, "tools"],
                           capture_output=True, text=True, check=True).stdout.split()
    tar = subprocess.run([*git, "archive", commit, "Makefile", "include", "src", *tools],
                         capture_output=True, check=True).stdout
    subprocess.run(["tar", "-x", "-C", str(out)], input=tar, check=True)
    subprocess.run(["make", "-s", "-C", str(out), "lib"], capture_output=True, check=True)
    return out / "build/libcode_vad.so", f"{spec} ({commit[:7]})"


# --- groups and folds --------------------------------------------------------

def keys_of(rec):
    speakers = [s for f in ("speaker_ids", "target_speaker_ids", "babble_speaker_ids")
                for s in rec.get(f) or []]
    return ([("speaker", s) for s in speakers]
            + [("source", s) for s in rec.get("source_recordings") or []])


def group_clips(records):
    """Sorted clip-id lists: the connected components of shared keys."""
    parent = {}

    def find(a):
        while parent.setdefault(a, a) != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for r in records:
        me = ("clip", r["clip_id"])
        for key in keys_of(r):
            parent[find(key)] = find(me)
    groups = collections.defaultdict(list)
    for r in records:
        groups[find(("clip", r["clip_id"]))].append(r["clip_id"])
    return sorted(sorted(g) for g in groups.values())


def stratum(rec):
    if rec["category"].startswith("hard_neg"):
        return f"{rec['category']}/{rec['subcategory']}"
    return rec["category"]


def fold_table(records, digest):
    """Deterministic: largest groups first, each to the fold that has least of
    its categories, then least of its strata, then fewest clips."""
    by_id = {r["clip_id"]: r for r in records}
    have = [collections.Counter() for _ in range(K)]
    out = []
    for group in sorted(group_clips(records), key=lambda g: (-len(g), g[0])):
        cats = collections.Counter(by_id[c]["category"] for c in group)
        subs = collections.Counter(stratum(by_id[c]) for c in group)
        k = min(range(K), key=lambda k: (
            sum(have[k]["cat", c] * n for c, n in cats.items()),
            sum(have[k]["sub", s] * n for s, n in subs.items()),
            have[k]["clips"], k))
        for c, n in cats.items():
            have[k]["cat", c] += n
        for s, n in subs.items():
            have[k]["sub", s] += n
        have[k]["clips"] += len(group)
        out.append({"fold": k, "clips": group})
    return {"split": "dev", "sha256sums_sha256": digest, "folds": K,
            "groups": sorted(out, key=lambda g: g["clips"])}


def frozen(table, path, write):
    if write:
        if path.exists():
            raise ev.BenchError(f"{path} exists: the fold table is frozen, not rewritten")
        rows = ",\n".join("  " + json.dumps(g) for g in table["groups"])
        head = json.dumps({k: v for k, v in table.items() if k != "groups"})[:-1]
        path.write_text(f'{head}, "groups": [\n{rows}\n]}}\n')
    if not path.is_file():
        raise ev.BenchError(f"no frozen fold table at {path}; create it once with --write-folds")
    if json.loads(path.read_text()) != table:
        raise ev.BenchError(f"the fold table computed from the manifest differs from {path}")


# --- protocol ----------------------------------------------------------------

def joined(arrays, labels, idx, which=None):
    """Frames of the clips in idx, ignored ones dropped."""
    return np.concatenate([(arrays[i] if which is None else labels[i][which])[~labels[i][1]]
                           for i in idx])


def fit_thresholds(scores, labels, fold, percent):
    """Per fold, the threshold fitted on every other fold."""
    taus = []
    for k in range(K):
        train = [i for i in range(len(scores)) if fold[i] != k]
        tau = ev.tau_at_miss(joined(scores, labels, train), joined(None, labels, train, 0),
                             percent, False)
        if tau is None:
            raise ev.BenchError(f"the training folds of fold {k} have no speech frame")
        taus.append(tau)
    return taus


def select(systems, labels, fold, how):
    """For each fold the index of the system that does best on the other folds."""
    keys = []
    for s in systems:
        taus = fit_thresholds(s["scores"], labels, fold, 5)
        row = []
        for k in range(K):
            train = [i for i in range(len(fold)) if fold[i] != k]
            score, y = joined(s["scores"], labels, train), joined(None, labels, train, 0)
            fa, auc = float((score[~y] >= taus[k]).mean()), ev.roc_auc(score, y)
            row.append((fa, -auc) if how == "fa5" else (-auc, fa))
        keys.append(row)
    return [min(range(len(systems)), key=lambda j: keys[j][k]) for k in range(K)]


def outer_folds(members, labels, fold, how):
    """The nested protocol. Returns (the member chosen for each outer fold, the
    system those choices make). Fold k's choice and thresholds use only the
    clips outside fold k: each member is thresholded on its own scores, and
    nothing is fitted on the stitched result."""
    picks = select(members, labels, fold, how) if len(members) > 1 else [0] * K
    out = {key: [members[picks[f]][key][i] for i, f in enumerate(fold)]
           for key in ("scores", "native")}
    for pct in (5, 1):
        fitted = [fit_thresholds(m["scores"], labels, fold, pct) for m in members]
        out[f"tau{pct}"] = [fitted[picks[k]][k] for k in range(K)]
        out[f"hit{pct}"] = [s >= out[f"tau{pct}"][fold[i]] for i, s in enumerate(out["scores"])]
    return picks, out


def pooled_metrics(system, labels, idx):
    score, y = joined(system["scores"], labels, idx), joined(None, labels, idx, 0)
    out = {"auc": ev.roc_auc(score, y), "pos": int(y.sum()), "neg": int((~y).sum())}
    for pct in (5, 1):
        hit = joined(system[f"hit{pct}"], labels, idx)
        out[f"fa{pct}"] = float(hit[~y].mean()) if (~y).any() else None
        out[f"miss{pct}"] = float((~hit[y]).mean()) if y.any() else None
    return out


def lags(records, labels, decisions):
    out = {}
    for side, events in (("onset", ev.onset_events), ("offset", ev.offset_events)):
        all_ = [e for i, r in enumerate(records) for e in events(r, decisions[i], labels[i][1])]
        measured = [lag for status, lag in all_ if status == "measured"]
        out[side] = {"median_ms": float(np.median(measured)) if measured else None,
                     "measured": len(measured), "eligible": len(all_)}
    return out


class Weighted:
    """ROC-AUC, FA@5 and FA@1 of one system under per-clip weights."""

    def __init__(self, system, labels):
        idx = range(len(labels))
        score, y = joined(system["scores"], labels, idx), joined(None, labels, idx, 0)
        clip = np.repeat(np.arange(len(labels)), [int((~ig).sum()) for _, ig in labels])
        order = np.argsort(score, kind="stable")[::-1]
        score, self.y, self.clip = score[order], y[order], clip[order]
        self.last = np.r_[np.flatnonzero(score[1:] != score[:-1]), len(score) - 1]
        self.fp5, self.fp1 = (np.array([(system[hit][i] & ~yy & ~ig).sum()
                                        for i, (yy, ig) in enumerate(labels)]) for hit in ("hit5", "hit1"))
        self.neg = np.array([(~yy & ~ig).sum() for yy, ig in labels])

    def __call__(self, w):
        ww = w[self.clip]
        tp = np.r_[0.0, np.cumsum(ww * self.y)[self.last]]
        fp = np.r_[0.0, np.cumsum(ww * ~self.y)[self.last]]
        auc = np.sum((fp[1:] - fp[:-1]) * (tp[1:] + tp[:-1])) / (2 * tp[-1] * fp[-1])
        return auc, (w @ self.fp5) / (w @ self.neg), (w @ self.fp1) / (w @ self.neg)


def resamples(records, table):
    """(RESAMPLES, clips) weights: groups drawn with replacement per category."""
    pos = {r["clip_id"]: i for i, r in enumerate(records)}
    strata = collections.defaultdict(list)
    for g in table["groups"]:
        cats = collections.Counter(records[pos[c]]["category"] for c in g["clips"])
        strata[min(cats, key=lambda c: (-cats[c], c))].append([pos[c] for c in g["clips"]])
    rng = np.random.default_rng(SEED)
    weights = np.zeros((RESAMPLES, len(records)))
    for _, groups in sorted(strata.items()):
        for row, picks in zip(weights, rng.integers(0, len(groups), (RESAMPLES, len(groups)))):
            for j in picks:
                row[groups[j]] += 1
    return weights


def interval(samples):
    return [float(v) for v in np.percentile(samples, [2.5, 97.5])]


def slices(records):
    out = collections.defaultdict(list)
    for i, r in enumerate(records):
        out[r["category"]].append(i)
        if r.get("snr_db") is not None and not r["category"].startswith("hard_neg"):
            out[f"{r['category']}@snr{r['snr_db']:g}"].append(i)
        if r["category"].startswith("hard_neg"):
            out[stratum(r)].append(i)
    return dict(sorted(out.items()))


# --- report ------------------------------------------------------------------

def num(v, spec=".4f"):
    return "-" if v is None else format(v, spec)


def lag_text(lag):
    return "  ".join(f"{side} {num(v['median_ms'], 'g')} ms ({v['measured']}/{v['eligible']})"
                     for side, v in lag.items())


def compare(records, labels, fold, table, systems):
    """Print the report for systems[0] (baseline) and systems[-1] (the one under
    test, when there are two) and return it as a dict."""
    everyone = range(len(records))
    base, new = systems[0], systems[-1] if len(systems) > 1 else None
    both = [s for s in (base, new) if s is not None]
    weights = resamples(records, table)
    for s in both:
        s["pooled"] = pooled_metrics(s, labels, everyone)
        weighted = Weighted(s, labels)  # sorts every frame: once, not per resample
        s["boot"] = np.array([weighted(w) for w in weights]) if weights.size else None
        s["lag_tau5"] = lags(records, labels, s["hit5"])
        s["lag_native"] = lags(records, labels, s["native"])
        s["by_fold"] = [pooled_metrics(s, labels, [i for i in everyone if fold[i] == k])
                        for k in range(K)]
        s["by_slice"] = {n: pooled_metrics(s, labels, idx) for n, idx in slices(records).items()}

    print("\n## Held-out results, pooled over the five folds")
    print(f"Bracketed intervals: {INTERVALS}.")
    out = {"systems": {}}
    for s in both:
        m = s["pooled"]
        ci_auc, ci_fa = interval(s["boot"][:, 0]), interval(s["boot"][:, 1])
        print(f"{s['role']} {s['name']}\n"
              f"  ROC-AUC {m['auc']:.4f} [{ci_auc[0]:.4f}, {ci_auc[1]:.4f}]  "
              f"FA@5 {m['fa5']:.4f} [{ci_fa[0]:.4f}, {ci_fa[1]:.4f}] at held-out miss {m['miss5']:.4f}  "
              f"FA@1 {m['fa1']:.4f} at miss {m['miss1']:.4f}\n"
              f"  lags, tau5:   {lag_text(s['lag_tau5'])}\n  lags, native: {lag_text(s['lag_native'])}\n"
              f"  tau5 by fold: {' '.join(f'{t:.4f}' for t in s['tau5'])}")
        out["systems"][s["role"]] = {
            "name": s["name"], "pooled": m, "auc_ci_conditional": ci_auc,
            "fa5_ci_conditional": ci_fa,
            "lag_tau5": s["lag_tau5"], "lag_native": s["lag_native"],
            "tau5": s["tau5"], "tau1": s["tau1"], "folds": s["by_fold"], "slices": s["by_slice"]}

    print("\n## By fold (held out)")
    for k in range(K):
        row = f"  fold {k}:"
        for s in both:
            m = s["by_fold"][k]
            row += f"   {s['role'][:4]} AUC {num(m['auc'])} FA@5 {num(m['fa5'])} miss {num(m['miss5'])}"
        print(row)

    print("\n## By slice (held-out decisions at each fold's tau5)")
    header = f"  {'slice':46s}" + "".join(f"  {s['role'][:4]}: AUC    FA@5    miss" for s in both)
    print(header)
    for name in slices(records):
        print(f"  {name:46s}" + "".join(
            f"  {num(s['by_slice'][name]['auc']):>9s} {num(s['by_slice'][name]['fa5']):>7s}"
            f" {num(s['by_slice'][name]['miss5']):>7s}" for s in both))
    for s in both:
        m = s["by_slice"]
        worst_fa = max((n for n in m if m[n]["fa5"] is not None), key=lambda n: m[n]["fa5"])
        aucs = [n for n in m if m[n]["auc"] is not None]
        worst = f"highest FA@5 {worst_fa} {m[worst_fa]['fa5']:.4f}"
        if aucs:
            low = min(aucs, key=lambda n: m[n]["auc"])
            worst += f", lowest AUC {low} {m[low]['auc']:.4f}"
        print(f"  worst slice, {s['role']}: {worst}")

    if new is None:
        return out

    delta = new["boot"] - base["boot"]
    d_auc = new["pooled"]["auc"] - base["pooled"]["auc"]
    d_fa = new["pooled"]["fa5"] - base["pooled"]["fa5"]
    ci_auc, ci_fa = interval(delta[:, 0]), interval(delta[:, 1])
    d_fa1 = new["pooled"]["fa1"] - base["pooled"]["fa1"]
    ci_fa1 = interval(delta[:, 2])
    fa1_folds = sum(n["fa1"] < b["fa1"] for n, b in zip(new["by_fold"], base["by_fold"])
                    if n["fa1"] is not None)
    auc_folds = sum(n["auc"] > b["auc"] for n, b in zip(new["by_fold"], base["by_fold"])
                    if n["auc"] is not None)
    fa_folds = sum(n["fa5"] < b["fa5"] for n, b in zip(new["by_fold"], base["by_fold"])
                   if n["fa5"] is not None)

    wrong = []
    pos = {r["clip_id"]: i for i, r in enumerate(records)}
    for g in table["groups"]:
        idx = [pos[c] for c in g["clips"]]
        count = [sum(int((s["hit5"][i] != labels[i][0])[~labels[i][1]].sum()) for i in idx)
                 for s in (base, new)]
        wrong.append((count[1] - count[0], count, g["clips"]))
    print("\n## Groups that got worst (wrong frames at tau5, baseline -> candidate)")
    for diff, count, clips in sorted(wrong, reverse=True)[:5]:
        print(f"  {diff:+6d}  {count[0]:5d} -> {count[1]:5d}  {clips[0]}"
              + (f" and {len(clips) - 1} more" if len(clips) > 1 else ""))

    lag_ok = all(v["median_ms"] is not None and v["median_ms"] <= LAG_LIMIT_MS
                 for key in ("lag_tau5", "lag_native") for v in new[key].values())
    auc_ok = ci_auc[0] > 0 and auc_folds >= 4
    fa_ok = ci_fa[1] < 0 and fa_folds >= 4
    # A strict-recall gain counts only if neither headline figure is worse.
    fa1_ok = ci_fa1[1] < 0 and fa1_folds >= 4 and d_fa <= 0 and d_auc >= 0
    meets = bool((auc_ok or fa_ok or fa1_ok) and lag_ok)
    print(f"\n## Candidate minus baseline\n"
          f"  dROC-AUC {d_auc:+.4f}  conditional 95 % [{ci_auc[0]:+.4f}, {ci_auc[1]:+.4f}]  folds better {auc_folds}/{K}\n"
          f"  dFA@5    {d_fa:+.4f}  conditional 95 % [{ci_fa[0]:+.4f}, {ci_fa[1]:+.4f}]  folds better {fa_folds}/{K}\n"
          f"  dFA@1    {d_fa1:+.4f}  conditional 95 % [{ci_fa1[0]:+.4f}, {ci_fa1[1]:+.4f}]  folds better {fa1_folds}/{K}\n"
          f"  lags <= {LAG_LIMIT_MS} ms (tau5 and native): {'yes' if lag_ok else 'NO'}\n"
          f"  meets the CV and lag criteria (a conditional dFA@5 or dAUC interval excludes 0 with >= 4/5 outer folds, "
          f"or a dFA@1 one does with neither point estimate worse; lags): {'YES' if meets else 'NO'}\n"
          f"  NOT checked here: the synthetic probes (a step also needs zero probe regressions).")
    out["delta"] = {"auc": d_auc, "auc_ci_conditional": ci_auc, "auc_folds": auc_folds,
                    "fa5": d_fa, "fa5_ci_conditional": ci_fa, "fa5_folds": fa_folds,
                    "fa1": d_fa1, "fa1_ci_conditional": ci_fa1, "fa1_folds": fa1_folds,
                    "lags_ok": lag_ok, "meets": meets}
    return out


def run(args, tmp):
    bench = args.bench_dir.resolve()
    if args.out_json and args.out_json.resolve().is_relative_to(bench):
        raise ev.BenchError("--out-json is inside the read-only benchmark directory")
    pins = ev.collect_pins(args.expected_sha256sums_digest)
    sums, digest = ev.verify_bench(bench, "manifest_dev.jsonl", pins, args.allow_unpinned_bench)
    records = [r for r in ev.load_manifest(bench, sums, "dev") if ev.in_headline(r)]
    table = fold_table(records, digest)
    frozen(table, args.folds_file, args.write_folds)
    by_id = {c: g["fold"] for g in table["groups"] for c in g["clips"]}
    fold = [by_id[r["clip_id"]] for r in records]

    print("Development evidence only: Phase 1 already saw all of dev, so this measures change "
          "against the Phase 1B baseline, not generalisation. holdout is locked.")
    print(f"SHA-256 verified: {len(sums)} files (SHA256SUMS {digest[:12]})")
    print(f"dev headline: {len(records)} clips in {len(table['groups'])} speaker/source groups; "
          f"{K} folds of {[fold.count(k) for k in range(K)]} clips, "
          f"{[sum(g['fold'] == k for g in table['groups']) for k in range(K)]} groups")
    cats = sorted({r["category"] for r in records})
    for c in cats:
        print(f"  {c:24s} clips per fold "
              f"{[sum(r['category'] == c and f == k for r, f in zip(records, fold)) for k in range(K)]}")

    waves, labels = [], []
    for r in records:
        x = ev.load_wav(ev.read_verified(bench, sums, r["wav_path"]), r)
        n = len(x) // ev.HOP
        waves.append(x)
        labels.append((ev.overlap_us(r["speech_us"], n) >= ev.HOP_US // 2,
                       ev.overlap_us(r["ignore_us"], n) > 0))

    systems = []
    for role, spec in [("baseline", args.baseline)] + [("candidate", c) for c in args.candidate]:
        path, name = resolve(spec, tmp)
        with scoring(Library(path)) as score:
            scored = score(waves)
        systems.append({"role": role, "name": name, "scores": [s for s, _ in scored],
                        "native": [d for _, d in scored]})

    baseline, *candidates = systems
    _, result = outer_folds([baseline], labels, fold, args.select)
    results = [dict(result, role="baseline", name=baseline["name"])]
    picks = None
    if candidates:
        grid = len(candidates) > 1  # then the baseline is one of the choices
        members = systems if grid else candidates
        chosen, result = outer_folds(members, labels, fold, args.select)
        if grid:
            picks = chosen
            print(f"\nPicked on the training folds ({args.select}), fold by fold: "
                  + ", ".join(f"{k}: {members[j]['name']}" for k, j in enumerate(picks)))
        results.append(dict(result, role="candidate",
                            name="picked per fold" if grid else candidates[0]["name"]))

    out = compare(records, labels, fold, table, results)
    out.update(split="dev", sha256sums_sha256=digest, groups=len(table["groups"]),
               fold_clips=[fold.count(k) for k in range(K)], picks=picks,
               resamples=RESAMPLES, seed=SEED, intervals=INTERVALS)
    if args.out_json:
        args.out_json.write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")
        print(f"\nJSON: {args.out_json}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="dev", help="only 'dev' is accepted")
    ap.add_argument("--baseline", default=BASELINE_REF, metavar="LIB|REF")
    ap.add_argument("--candidate", action="append", default=[], metavar="LIB|REF")
    ap.add_argument("--select", choices=("fa5", "auc"), default="fa5")
    ap.add_argument("--bench-dir", type=Path, default=Path(ev.DEFAULT_BENCH))
    ap.add_argument("--expected-sha256sums-digest", metavar="HEX")
    ap.add_argument("--allow-unpinned-bench", action="store_true",
                    help="synthetic self-tests only")
    ap.add_argument("--folds-file", type=Path, default=FOLDS_FILE)
    ap.add_argument("--write-folds", action="store_true",
                    help="create the fold table; refused if it exists")
    ap.add_argument("--out-json", type=Path)
    args = ap.parse_args(argv)
    if args.split != "dev":  # refused before anything is opened
        print(f"ABORT: split {args.split!r} refused. cv_dev.py reads dev only; holdout is locked.",
              file=sys.stderr)
        return 2
    try:
        with tempfile.TemporaryDirectory(prefix="cv-dev-") as tmp:
            run(args, tmp)
    except (ev.BenchError, ev.dets.DetectorError) as e:
        print(f"ABORT: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
