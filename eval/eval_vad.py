#!/usr/bin/env python3
"""Deterministic causal 16 kHz VAD evaluation.

Run with .venv/bin/python after `eval/setup_venv.sh && make size` (and
`make bench-rtf` for the pure-C code-vad RTF).

Firewall
  SHA256SUMS must hash to the pinned digest (eval/vad_bench.sha256, and
  --expected-sha256sums-digest if given) before it is parsed. With no pin the
  run aborts unless --allow-unpinned-bench (synthetic self-tests only) is given;
  that flag never excuses a mismatch and is refused on the default benchmark. Every listed file is then hashed. Symlinks
  inside the benchmark are refused.

Timeline
  Grid frame k covers [10k, 10(k+1)) ms; its decision is emitted at
  t_k = 10(k+1) ms. The score at k depends only on samples [0, 160(k+1)).
  10 ms detectors map one to one. A detector with a longer native hop H is
  held (zero-order hold): grid frame k takes the output of the last chunk that
  ends at or before sample 160(k+1), and 0.0 before the first chunk ends.
  Samples past the last whole grid frame are dropped.

Labels (segment times are rounded to whole microseconds)
  y[k] = 1 if speech overlaps frame k by >= 5 ms. A frame with any overlap
  with an ignore segment is excluded from all frame metrics.

Headline pool
  The global figures (ROC-AUC, thresholds, FA, miss, lags) leave out category
  babble: the babble talkers are speech but are not labelled, so its 0 labels
  are not all non-speech. babble is still scored: in its own block (ROC-AUC and
  FA at the slice's own 5 % miss threshold, overall and per SNR), in the slice
  tables and in the ledger notes.

Frame metrics, over non-ignored frames; a frame is detected if score >= tau
  ROC-AUC     exact trapezoidal area, ties included. For a binary detector
              this is (TPR + TNR) / 2: one fixed operating point, not a curve.
  tau_1, tau_5  highest threshold with miss rate <= 1 % (5 %) of positives.
  FA@x%miss   FP / N_neg at tau_x. A binary detector has only its own point:
              N/A if it misses more than x %.
  Slice tables give FA and miss at the headline pool's tau, and FA at the
  slice's own.

Lags, on tau_5 decisions (continuous detectors) and on the native decision
(code_vad, webrtc_*; the primary one for webrtc). Median and p90, ms.
  onset   segments [s, e] with >= 200 ms of non-speech before s and no ignore
          segment touching [s-200, s]. The frame ending at or before s must be
          0, else the event counts as pre-triggered. Lag is t_k - s for the
          first 1 with t_k in (s, min(e, s+1000)], else the event is missed.
  offset  segments with >= 200 ms of non-speech after e and no ignore segment
          touching [e, e+200]. The last frame ending at or before e must be 1,
          else the event counts as inactive. Lag is t_k - e for the first 0
          with t_k in (e, min(next onset, e+2000)], else it is unreleased.
  An event whose prerequisite frame (before the onset, or last before e) is
  ignored is dropped. A search window stops at the first ignored frame, and an
  event with no frame left to search is dropped. So eligibility depends only on
  the ground truth. Lag statistics cover measured events only, so they are
  always printed with (measured/eligible): a detector that misses or
  pre-triggers on hard onsets drops them from its median.

RTF
  Wall time of the per-frame calls over audio duration, one thread. py_rtf is
  the primary figure: every detector through its Python wrapper, call overhead
  included. c_rtf (code_vad only, pure C, not comparable with py_rtf) comes from
  build/bench_rtf, which is fed the same verified audio on stdin.

binary_KB
  core + runtime, libraries measured stripped. core is the detector: its shared
  library, or Silero's model file. runtime is every non-system library it needs:
  ONNX Runtime for Silero, libc++, libc++abi and libunwind for TEN. System means
  glibc, the loader, libgcc_s and libstdc++. code_vad also reports the
  .text+.rodata of libcode_vad.a.

--check-causality is a self-test on a synthetic signal; it reads no benchmark.
"""
import os

# Before numpy or onnxruntime load (detectors.py sets the same).
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                  ORT_DISABLE_TELEMETRY="1")

import argparse
import datetime
import functools
import hashlib
import io
import json
import re
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path, PurePosixPath

import numpy as np

import detectors as dets

ROOT, SR = dets.ROOT, dets.SR
HOP = 160
HOP_US = 10_000
DEFAULT_BENCH = "/home/beining/data/vad-bench"
PIN_FILE = ROOT / "eval/vad_bench.sha256"
SYSTEM_LIBS = ("ld-linux", "libc.so", "libm.so", "libdl.so", "libpthread.so", "librt.so",
               "libgcc_s.so", "libstdc++.so")
MISS_PERCENTS = (1, 5)
HEADLINE_EXCLUDES = ("babble",)  # evaluated and reported, never pooled
SINGING = "hard_neg_music_singing/singing_vocal"
ONSET_QUIET_US = OFFSET_QUIET_US = 200_000
ONSET_WINDOW_US = 1_000_000
OFFSET_WINDOW_US = 2_000_000


class BenchError(Exception):
    pass


# --- anti-tamper firewall and manifest ---------------------------------------

def safe_rel(text, what):
    """Normalise a bench-relative path; refuse anything that could leave it."""
    p = PurePosixPath(text)
    if p.is_absolute() or ".." in p.parts or not p.parts:
        raise BenchError(f"{what}: unsafe path {text!r}")
    return str(p)


def read_pin(path):
    """The pinned digest of SHA256SUMS, or None for a missing file or TBD."""
    try:
        text = path.read_text()
    except FileNotFoundError:
        return None
    words = [w for w in (line.split("#", 1)[0].split() for line in text.splitlines()) if w]
    if words == [["TBD"]]:
        return None
    if (len(words) == 1 and re.fullmatch(r"[0-9a-fA-F]{64}", words[0][0])
            and words[0][1:] in ([], ["SHA256SUMS"], ["*SHA256SUMS"])):
        return words[0][0].lower()
    raise BenchError(f"{path}: need TBD or one 64-hex SHA-256 digest")


def collect_pins(expected):
    """{source: digest}. Every pin present must match; none overrides another."""
    pins = {}
    digest = read_pin(PIN_FILE)
    if digest:
        pins[PIN_FILE.name] = digest
    if expected is not None:
        if not re.fullmatch(r"[0-9a-fA-F]{64}", expected):
            raise BenchError("--expected-sha256sums-digest is not a 64-hex SHA-256 digest")
        pins["--expected-sha256sums-digest"] = expected.lower()
    return pins


def bench_file(bench, rel):
    """Path of `rel` inside the resolved bench root, reached without symlinks."""
    path = bench
    for part in PurePosixPath(rel).parts:
        path /= part
        if path.is_symlink():
            raise BenchError(f"symlink in the benchmark: {path.relative_to(bench)}")
    real = path.resolve()
    if real == bench or not real.is_relative_to(bench):
        raise BenchError(f"{rel} resolves outside the benchmark")
    if path.exists() and not path.is_file():  # reading a FIFO would block forever
        raise BenchError(f"{rel} is not a regular file")
    return path


def read_bytes(bench, rel):
    try:
        return bench_file(bench, rel).read_bytes()
    except OSError as e:
        raise BenchError(f"cannot read {rel}: {e.strerror}") from None


def verify_bench(bench, manifest_name, pins, allow_unpinned):
    """Check SHA256SUMS against the pins, then every file it lists, before
    anything else is parsed. Returns ({path: sha256}, digest of SHA256SUMS)."""
    if allow_unpinned and bench.is_relative_to(Path(DEFAULT_BENCH).resolve()):
        raise BenchError("--allow-unpinned-bench is for synthetic test directories; it is "
                         f"refused on {DEFAULT_BENCH}")
    raw = read_bytes(bench, "SHA256SUMS")
    digest = hashlib.sha256(raw).hexdigest()
    for source, want in pins.items():
        if digest != want:
            raise BenchError(f"SHA256SUMS does not match the digest pinned by {source} "
                             f"(pinned {want}, got {digest})")
    if not pins and not allow_unpinned:
        raise BenchError(f"no pinned digest for SHA256SUMS: put it in {PIN_FILE}, pass "
                         "--expected-sha256sums-digest, or, for a synthetic self-test only, "
                         "--allow-unpinned-bench")
    sums = {}
    for n, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        m = re.fullmatch(r"([0-9a-fA-F]{64}) [ *](.+)", line)
        if not m:
            raise BenchError(f"SHA256SUMS line {n}: not '<sha256>  <path>'")
        rel = safe_rel(m[2], f"SHA256SUMS line {n}")
        if sums.setdefault(rel, m[1].lower()) != m[1].lower():
            raise BenchError(f"SHA256SUMS line {n}: conflicting checksums for {rel}")
    for name in {manifest_name, *(p.name for p in bench.glob("manifest_*.jsonl"))}:
        if name not in sums:
            raise BenchError(f"SHA-256 missing: {name} is not listed in SHA256SUMS")
    bad = []
    for rel, want in sums.items():
        path = bench_file(bench, rel)
        try:
            with open(path, "rb") as f:
                got = hashlib.file_digest(f, "sha256").hexdigest()
        except OSError as e:
            bad.append(f"{rel}: {e.strerror}")
            continue
        if got != want:
            bad.append(f"{rel}: SHA-256 mismatch (expected {want}, got {got})")
    if bad:
        more = f"\n  ... and {len(bad) - 10} more" if len(bad) > 10 else ""
        raise BenchError("SHA-256 verification failed:\n  " + "\n  ".join(bad[:10]) + more)
    return sums, digest


def read_verified(bench, sums, rel):
    """Re-hash the very bytes that get parsed, so nothing can change in between."""
    data = read_bytes(bench, rel)
    if hashlib.sha256(data).hexdigest() != sums[rel]:
        raise BenchError(f"SHA-256 mismatch: {rel} changed after verification")
    return data


def segments_us(value, what, limit_us):
    out, prev = [], 0
    if not isinstance(value, list):
        raise BenchError(f"{what}: not a list")
    for pair in value:
        if not (isinstance(pair, list) and len(pair) == 2
                and all(isinstance(v, (int, float)) for v in pair)):
            raise BenchError(f"{what}: {pair!r} is not [start_ms, end_ms]")
        s, e = (round(v * 1000) for v in pair)
        if not (prev <= s < e <= limit_us):
            raise BenchError(f"{what}: {pair!r} is empty, unsorted, overlapping "
                             "or outside the clip")
        out.append((s, e))
        prev = e
    return out


def load_manifest(bench, sums, split):
    name = f"manifest_{split}.jsonl"
    records, seen = [], set()
    for n, line in enumerate(read_verified(bench, sums, name).decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        where = f"{name} line {n}"
        try:
            r = json.loads(line)
            r["wav_path"] = safe_rel(r["wav_path"], where)
            for key in ("clip_id", "category", "subcategory", "duration_ms"):
                r[key]
            if r["split"] != split:
                raise BenchError(f"{where}: split is {r['split']!r}, expected {split!r}")
            if not r["wav_path"].startswith(f"audio/{split}/"):
                raise BenchError(f"{where}: {r['wav_path']} is outside audio/{split}/")
            if r["wav_path"] not in sums:
                raise BenchError(f"SHA-256 missing: {r['wav_path']} is not listed in SHA256SUMS")
            if r["sha256"].lower() != sums[r["wav_path"]]:
                raise BenchError(f"{where}: sha256 field disagrees with SHA256SUMS")
            if r["sample_rate"] != SR:
                raise BenchError(f"{where}: sample_rate is {r['sample_rate']}, not {SR}")
            if not isinstance(r.get("snr_db"), (int, float, type(None))):
                raise BenchError(f"{where}: snr_db is neither a number nor null")
            r["end_us"] = r["num_samples"] * 1_000_000 // SR
            if abs(r["duration_ms"] * 1000 - r["end_us"]) > 1000:
                raise BenchError(f"{where}: duration_ms disagrees with num_samples")
            limit = r["end_us"] + 1000  # 1 ms of rounding slack
            r["speech_us"] = segments_us(r["speech_segments_ms"],
                                         f"{where} speech_segments_ms", limit)
            r["ignore_us"] = segments_us(r.get("ignore_segments_ms", []),
                                         f"{where} ignore_segments_ms", limit)
        except (KeyError, TypeError, AttributeError, json.JSONDecodeError) as e:
            raise BenchError(f"{where}: bad record ({type(e).__name__}: {e})") from None
        if r["clip_id"] in seen:
            raise BenchError(f"{where}: duplicate clip_id {r['clip_id']!r}")
        seen.add(r["clip_id"])
        records.append(r)
    if not records:
        raise BenchError(f"{name}: no records")
    return records


def load_wav(data, rec):
    try:
        with wave.open(io.BytesIO(data)) as w:
            fmt = (w.getframerate(), w.getnchannels(), w.getsampwidth())
            pcm = w.readframes(w.getnframes())
    except (wave.Error, EOFError) as e:
        raise BenchError(f"{rec['wav_path']}: not a PCM WAV ({e})") from None
    if fmt != (SR, 1, 2):
        raise BenchError(f"{rec['wav_path']}: need 16 kHz mono PCM16, got {fmt}")
    x = np.frombuffer(pcm, "<i2").astype(np.int16)
    if len(x) != rec["num_samples"]:
        raise BenchError(f"{rec['wav_path']}: {len(x)} samples, manifest says {rec['num_samples']}")
    return x


# --- timeline ----------------------------------------------------------------

def overlap_us(segs, n_frames):
    ov = np.zeros(n_frames, np.int64)
    for s, e in segs:
        k = np.arange(s // HOP_US, min(n_frames, (e + HOP_US - 1) // HOP_US))
        ov[k] += np.minimum(e, (k + 1) * HOP_US) - np.maximum(s, k * HOP_US)
    return ov


def zoh(values, hop, n_frames):
    """Hold native outputs (chunk m ends at sample hop*(m+1)) on the grid."""
    idx = HOP * np.arange(1, n_frames + 1) // hop - 1
    out = np.zeros(n_frames, values.dtype)
    out[idx >= 0] = values[idx[idx >= 0]]
    return out


def score_clip(det, x):
    """Fresh state, then (grid scores, grid native decisions or None, seconds)."""
    n_frames = len(x) // HOP
    det.reset()
    chunks = [x[i * det.hop:(i + 1) * det.hop].copy()
              for i in range(HOP * n_frames // det.hop)]
    start = time.perf_counter()
    out = [det.step(c) for c in chunks]
    seconds = time.perf_counter() - start
    score = zoh(np.array([o[0] for o in out], np.float64), det.hop, n_frames)
    if not np.all((score >= 0) & (score <= 1)):  # also catches NaN
        raise BenchError(f"{type(det).__name__} returned a score outside [0, 1]")
    if not out or out[0][1] is None:
        return score, None, seconds
    decision = zoh(np.array([o[1] for o in out], np.uint8), det.hop, n_frames)
    return score, decision, seconds


# --- metrics -----------------------------------------------------------------

def roc_auc(score, y):
    """Exact trapezoidal ROC area over every distinct threshold."""
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if not n_pos or not n_neg:
        return None
    order = np.argsort(score, kind="stable")[::-1]
    s = score[order]
    last = np.r_[np.flatnonzero(s[1:] != s[:-1]), len(s) - 1]
    tp = np.cumsum(y[order], dtype=np.int64)[last]
    fp = last + 1 - tp
    tp, fp = np.r_[0, tp], np.r_[0, fp]
    return int(np.sum((fp[1:] - fp[:-1]) * (tp[1:] + tp[:-1]))) / (2 * n_pos * n_neg)


def tau_at_miss(score, y, percent, binary):
    """Highest tau with FN/N_pos <= percent/100, or None."""
    pos = np.sort(score[y])
    if not len(pos):
        return None
    allowed = percent * len(pos) // 100
    if binary:  # the only operating point is score >= 1
        return 1.0 if int((pos < 1.0).sum()) <= allowed else None
    return float(pos[allowed])


def rate(mask):
    return float(mask.mean()) if len(mask) else None


def operating_point(score, y, tau):
    if tau is None:
        return {"tau": None, "fa": None, "miss": None}
    return {"tau": tau, "fa": rate(score[~y] >= tau), "miss": rate(score[y] < tau)}


def before_ignored(ignore, lo, hi):
    """End of the search window [lo, hi): it stops at the first ignored frame."""
    hit = np.flatnonzero(ignore[lo:hi])
    return lo + int(hit[0]) if len(hit) else hi


def first_frame(decision, lo, hi, want):
    hit = np.flatnonzero(decision[lo:hi] == want)
    return lo + int(hit[0]) if len(hit) else None


def onset_events(rec, decision, ignore):
    """[(status, lag_ms or None)] for the eligible onsets of one clip."""
    n, segs, events = len(decision), rec["speech_us"], []
    for i, (s, e) in enumerate(segs):
        prev_end = segs[i - 1][1] if i else 0
        if s - prev_end < ONSET_QUIET_US:
            continue
        if any(a <= s and b >= s - ONSET_QUIET_US for a, b in rec["ignore_us"]):
            continue
        before = s // HOP_US - 1  # last frame ending at or before s
        lo, hi = s // HOP_US, min(n, min(e, s + ONSET_WINDOW_US) // HOP_US)
        hi = before_ignored(ignore, lo, hi)
        if before >= n or ignore[before] or hi <= lo:
            continue
        if decision[before]:
            events.append(("pre_trigger", None))
            continue
        k = first_frame(decision, lo, hi, 1)
        events.append(("missed", None) if k is None
                      else ("measured", ((k + 1) * HOP_US - s) / 1000))
    return events


def offset_events(rec, decision, ignore):
    """[(status, lag_ms or None)] for the eligible offsets of one clip."""
    n, segs, events = len(decision), rec["speech_us"], []
    for i, (s, e) in enumerate(segs):
        next_start = segs[i + 1][0] if i + 1 < len(segs) else rec["end_us"]
        if next_start - e < OFFSET_QUIET_US:
            continue
        if any(a <= e + OFFSET_QUIET_US and b >= e for a, b in rec["ignore_us"]):
            continue
        last = e // HOP_US - 1  # last frame ending at or before e
        lo, hi = e // HOP_US, min(n, min(next_start, e + OFFSET_WINDOW_US) // HOP_US)
        hi = before_ignored(ignore, lo, hi)
        if last < s // HOP_US or last >= n or ignore[last] or hi <= lo:
            continue
        if not decision[last]:
            events.append(("inactive", None))
            continue
        k = first_frame(decision, lo, hi, 0)
        events.append(("unreleased", None) if k is None
                      else ("measured", ((k + 1) * HOP_US - e) / 1000))
    return events


def lag_stats(events, other_statuses):
    lags = [lag for status, lag in events if status == "measured"]
    n = len(events)
    return {
        "eligible": n,
        "measured": len(lags),
        "median_ms": float(np.median(lags)) if lags else None,
        "p90_ms": float(np.percentile(lags, 90)) if lags else None,
        "valid_ratio": len(lags) / n if n else None,
        **{f"{name}_count": sum(s == status for s, _ in events)
           for name, status in other_statuses},
        **{f"{name}_rate": sum(s == status for s, _ in events) / n if n else None
           for name, status in other_statuses},
    }


def lag_summary(clips, kind):
    onsets = [ev for c in clips for ev in c["onset"][kind]]
    offsets = [ev for c in clips for ev in c["offset"][kind]]
    return {
        "onset": lag_stats(onsets, (("pre_trigger", "pre_trigger"), ("miss", "missed"))),
        "offset": lag_stats(offsets, (("inactive_at_end", "inactive"),
                                      ("unreleased", "unreleased"))),
    }


def pooled(clips):
    keep = np.concatenate([~c["ignore"] for c in clips])
    return tuple(np.concatenate([c[key] for c in clips])[keep]
                 for key in ("score", "y", "decision"))


def slice_metrics(clips, taus, binary, has_native):
    score, y, decision = pooled(clips)
    n_pos = int(y.sum())
    out = {"clips": len(clips), "n_pos": n_pos, "n_neg": len(y) - n_pos}
    if has_native:
        out["native"] = {"fa": rate(decision[~y] == 1), "miss": rate(decision[y] == 0)}
    if not n_pos:  # pure negatives: false alarms only
        for p in MISS_PERCENTS:
            out[f"fa_at_global_tau{p}"] = (
                None if taus[p] is None else rate(score >= taus[p]))
        out["score_mean"] = float(score.mean()) if len(score) else None
        out["score_p95"] = float(np.percentile(score, 95)) if len(score) else None
        return out
    out["roc_auc"] = roc_auc(score, y)
    for p in MISS_PERCENTS:
        out[f"global_tau{p}"] = operating_point(score, y, taus[p])
        out[f"local_tau{p}"] = operating_point(score, y, tau_at_miss(score, y, p, binary))
    out["lag"] = {kind: lag_summary(clips, kind) for kind in clips[0]["onset"]}
    return out


def slices_of(records):
    """Ordered {name: [clip indices]}: category, category@snr, category/subcategory."""
    groups = {}
    for i, r in enumerate(records):
        cat, sub, snr = r["category"], r["subcategory"], r.get("snr_db")
        groups.setdefault((cat, 0, 0), (cat, []))[1].append(i)
        if snr is not None and not cat.startswith("hard_neg"):
            groups.setdefault((cat, 1, -snr), (f"{cat}@snr{snr:g}", []))[1].append(i)
        if sub and sub != cat:
            groups.setdefault((cat, 2, sub), (f"{cat}/{sub}", []))[1].append(i)
    return {name: idx for _, (name, idx) in sorted(groups.items(), key=lambda kv: kv[0])}


def in_headline(rec):
    return rec["category"] not in HEADLINE_EXCLUDES


def babble_block(slices):
    """Foreground over babble, "all" and then "snr10", "snr5", ..."""
    return {name.partition("@")[2] or "all": {
                "roc_auc": s["roc_auc"], "local_tau5": s["local_tau5"],
                "native_miss": s.get("native", {}).get("miss")}
            for name, s in slices.items()
            if (name == "babble" or name.startswith("babble@")) and "roc_auc" in s}


def evaluate(det, records, labels, waves, transferred_taus=None):
    clips, seconds, has_native = [], 0.0, False
    score_clip(det, np.zeros(SR // 2, np.int16))  # warm-up, not timed
    for rec, (y, ignore), x in zip(records, labels, waves):
        score, decision, dt = score_clip(det, x)
        seconds += dt
        has_native |= decision is not None
        clips.append({"score": score, "y": y, "ignore": ignore, "rec": rec,
                      "native": decision,
                      "decision": decision if decision is not None else score * 0})
    headline = [c for c in clips if in_headline(c["rec"])]
    score, y, _ = pooled(headline)
    taus = {p: tau_at_miss(score, y, p, det.binary) for p in MISS_PERCENTS}
    for c in clips:
        decisions = {}
        if not det.binary and taus[5] is not None:
            decisions["tau5"] = c["score"] >= taus[5]
        if has_native:
            decisions["native"] = c["decision"]
        c["onset"] = {k: onset_events(c["rec"], d, c["ignore"]) for k, d in decisions.items()}
        c["offset"] = {k: offset_events(c["rec"], d, c["ignore"]) for k, d in decisions.items()}

    overall = slice_metrics(headline, taus, det.binary, has_native)
    for p in MISS_PERCENTS:  # the global tables need no local duplicate
        del overall[f"local_tau{p}"]
    if det.binary:
        overall["miss_at_fixed_point"] = overall["native"]["miss"]
    slices = {name: slice_metrics([clips[i] for i in idx], taus, det.binary, has_native)
              for name, idx in slices_of(records).items()}
    result = {
        "kind": "binary" if det.binary else "continuous",
        "hop_samples": det.hop,
        "primary_lag": "native" if det.binary else "tau5",
        "global": overall,
        "babble": babble_block(slices),
        "slices": slices,
    }
    if transferred_taus is not None:
        def points(group):
            score, y, _ = pooled(group)
            return {f"tau{p}": operating_point(score, y, transferred_taus[p])
                    for p in MISS_PERCENTS}
        result["transferred"] = {"global": points(headline),
                                 "slices": {name: points([clips[i] for i in idx])
                                            for name, idx in slices_of(records).items()}}
    return result, seconds


# --- sizes and RTF -----------------------------------------------------------

def code_rodata_kib():
    out = subprocess.run(["size", "-A", str(ROOT / "build/libcode_vad.a")],
                         capture_output=True, text=True, check=True).stdout
    return sum(int(n) for n in re.findall(r"^\.(?:text|rodata)\S*\s+(\d+)", out, re.M)) / 1024


@functools.cache
def stripped_kib(path):
    """Size of a stripped copy, so every library is measured the same way."""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "stripped"
        subprocess.run(["strip", "-o", str(out), str(path)], check=True, capture_output=True)
        return out.stat().st_size / 1024


def runtime_libs(library):
    """{name: path} of what `library` needs, transitively, beyond SYSTEM_LIBS.
    Paths are those this process loaded, so construct the detector first."""
    maps = Path("/proc/self/maps").read_text().splitlines()
    loaded = sorted({Path(line.split(maxsplit=5)[5]) for line in maps if "/" in line})
    found, todo = {}, [library]
    while todo:
        dynamic = subprocess.run(["readelf", "-d", str(todo.pop())], capture_output=True,
                                 text=True, check=True).stdout
        for need in re.findall(r"\(NEEDED\).*\[(.+)\]", dynamic):
            if need.startswith(SYSTEM_LIBS) or need in found:
                continue
            paths = [p for p in loaded if p.name == need or p.name.startswith(need + ".")]
            if not paths:  # never report a footprint with a piece missing
                raise BenchError(f"cannot size {need}, needed by {library.name}: not loaded")
            found[need] = paths[0]
            todo.append(paths[0])
    return found


def sizes(name, det):
    """core (the detector itself) + runtime (the non-system code it needs)."""
    library = det.lib_path
    runtime = {need: stripped_kib(p) for need, p in runtime_libs(library).items()}
    if det.model_kib is None:
        core = {library.name: stripped_kib(library)}
    else:  # Silero: the model is the detector, ONNX Runtime executes it
        core = {"model": det.model_kib}
        runtime[library.name] = stripped_kib(library)
    core_kib, runtime_kib = sum(core.values()), sum(runtime.values())
    out = {"binary_kib": core_kib + runtime_kib, "core_kib": core_kib,
           "runtime_kib": runtime_kib, "core": core, "runtime": runtime}
    note = f"core {core_kib:.2f} KiB ({', '.join(core)}) + runtime {runtime_kib:.2f} KiB"
    if runtime:
        note += f" ({', '.join(runtime)})"
    if name == "code_vad":
        out["text_rodata_kib"] = code_rodata_kib()
        note += f"; libcode_vad.a .text+.rodata={out['text_rodata_kib']:.2f} KiB"
    out["size_note"] = note
    return out


def c_rtf(binary, waves):
    """Pure-C code_vad RTF from build/bench_rtf, or (None, reason). The verified
    audio goes over stdin: per clip a uint32 LE sample count, then PCM16LE."""
    if not binary.is_file():
        return None, f"{binary} not built (make bench-rtf)"
    newest = max((ROOT / p).stat().st_mtime
                 for p in ("build/libcode_vad.a", "tools/bench_rtf.c"))
    if binary.stat().st_mtime < newest:
        return None, f"{binary} is out of date (make bench-rtf)"
    payload = b"".join(len(x).to_bytes(4, "little") + x.astype("<i2").tobytes() for x in waves)
    run = subprocess.run([str(binary), "--pcm16-stdin"], input=payload, capture_output=True)
    got = dict(line.split("=", 1) for line in run.stdout.decode().splitlines() if "=" in line)
    audio = f"{sum(len(x) // HOP for x in waves) * HOP / SR:.2f}"
    if run.returncode or "c_rtf" not in got:
        return None, f"bench_rtf failed: {run.stderr.decode().strip()}"
    if (got.get("files"), got.get("audio_seconds")) != (str(len(waves)), audio):
        return None, "bench_rtf did not process the audio it was given"
    return float(got["c_rtf"]), None


def require_fresh_build():
    """A stale library would attribute old numbers to the current commit."""
    sources = [p for d in ("src", "include") for p in (ROOT / d).rglob("*.[ch]")]
    newest = max(p.stat().st_mtime for p in sources)
    for name in ("libcode_vad.so", "libcode_vad.a", "libcode_vad.stripped.so"):
        path = ROOT / "build" / name
        if not path.is_file() or path.stat().st_mtime < newest:
            raise BenchError(f"build/{name} is missing or older than the sources: run make size")


# --- causality self-test -----------------------------------------------------

def causality_cuts(n_frames):
    """Frames 0..16 cover every phase against 256- and 512-sample chunks."""
    spread = [23, 31, 47, 63, 99, 127, 149, 150, 151, 174, 199, 223, 255, 281,
              300, 333, 349, 351, 383, 400, 449, n_frames - 2]
    return sorted(set(range(17)) | {k for k in spread if k < n_frames - 1})


def causality(det):
    x = dets.synth()
    n_frames = len(x) // HOP
    cuts = causality_cuts(n_frames)

    def run(signal):  # one (frames, 2) array: score, native decision
        score, decision, _ = score_clip(det, signal)
        return np.stack([score, score * 0 if decision is None else decision], axis=1)

    ref = run(x)
    replay = run(x).tobytes() == ref.tobytes()
    ahead = lambda a: np.concatenate([a[1:], a[-1:]])  # canary: 10 ms of lookahead
    bad, short, visible, canary = [], [], 0, False
    for k in cuts:
        t = HOP * (k + 1)
        y = x.copy()
        y[t:] = np.random.default_rng(1000 + k).integers(-32768, 32768, len(x) - t)
        got = run(y)
        if got[:k + 1].tobytes() != ref[:k + 1].tobytes():
            bad.append(k)
        if run(x[:t]).tobytes() != ref[:k + 1].tobytes():
            short.append(k)
        visible += got.tobytes() != ref.tobytes()
        canary |= ahead(got)[:k + 1].tobytes() != ahead(ref)[:k + 1].tobytes()
    ok = replay and not bad and not short and visible == len(cuts) and canary
    return ok, (f"hop={det.hop:<3}  cuts={len(cuts)}  perturbed_prefix_diffs={len(bad)}  "
                f"truncated_diffs={len(short)}  replay={'ok' if replay else 'FAIL'}  "
                f"perturbation_visible={visible}/{len(cuts)}  "
                f"lookahead_canary={'caught' if canary else 'MISSED'}"
                + (f"  first_bad_cut={(bad + short)[0]}" if bad or short else ""))


def check_causality(names):
    print(f"Causality self-test: synthetic {len(dets.synth()) / SR:g} s signal; for each cut k, "
          "replace (or drop) every sample from 160(k+1) on and compare scores and "
          "decisions of frames 0..k bit for bit.")
    failed = []
    for name in names:
        ok, text = causality(dets.REGISTRY[name][1]())
        print(f"  {name:<10} {text}  {'PASS' if ok else 'FAIL'}")
        if not ok:
            failed.append(name)
    print(f"CAUSALITY {'FAILED: ' + ', '.join(failed) if failed else 'OK'} "
          f"({len(names) - len(failed)}/{len(names)} detectors)")
    return 1 if failed else 0


# --- report ------------------------------------------------------------------

def num(v, spec=".4f"):
    return "-" if v is None else format(v, spec)


def table(header, rows):
    widths = [max(len(str(r[i])) for r in [header, *rows]) for i in range(len(header))]
    line = lambda r: "| " + " | ".join(str(c).ljust(w) for c, w in zip(r, widths)) + " |"
    return "\n".join([line(header), "|" + "|".join("-" * (w + 2) for w in widths) + "|",
                      *map(line, rows)])


def fa_cell(op, miss):
    """FA of an operating point; `miss` is why a binary detector has none."""
    return num(op["fa"]) if op["tau"] is not None else f"N/A (miss={100 * miss:.2f}%)"


def global_fa_cell(overall, res, p):
    return fa_cell(res.get(f"global_tau{p}", overall[f"global_tau{p}"]),
                   overall.get("miss_at_fixed_point"))


def lag_cell(res, kind, side):
    s = res["lag"].get(kind, {}).get(side)
    if not s:
        return "-"
    return f"{num(s['median_ms'], 'g')} ({s['measured']}/{s['eligible']})"


def print_babble(res):
    keys = list(next(iter(res.values()))["babble"]) if res else []
    if not keys:
        return
    rows = [[name, *(num(d["babble"][k]["roc_auc"]) for k in keys),
             *(fa_cell(d["babble"][k]["local_tau5"], d["babble"][k]["native_miss"])
               for k in keys)]
            for name, d in res.items()]
    print("\n## Foreground over babble (not in the headline pool)\n\nROC-AUC, and FA at "
          "each slice's own 5 %-miss threshold. Babble talkers count as non-speech.\n")
    print(table(["detector", *(f"AUC {k}" for k in keys), *(f"FA@5 {k}" for k in keys)], rows))


def print_report(report):
    res = report["detectors"]
    print("\n## Global: headline general-VAD pool (babble excluded)\n")
    print("Lag cells: median ms (measured/eligible). `[fixed]` marks a binary detector: its "
          "ROC-AUC is (TPR+TNR)/2 at the one point given by decision FA and decision miss.\n")
    rows = []
    for name, d in res.items():
        g = d["global"]
        kinds = list(g["lag"])
        for kind in kinds:
            first = kind == d["primary_lag"]
            native = g.get("native", {})
            rows.append([
                name + (" [fixed]" if d["kind"] == "binary" else ""), kind,
                num(g["roc_auc"]) if first else "",
                global_fa_cell(g, g, 1) if first else "",
                global_fa_cell(g, g, 5) if first else "",
                num(native.get("fa")) if first else "",
                num(native.get("miss")) if first else "",
                lag_cell(g, kind, "onset"), num(g["lag"][kind]["onset"]["pre_trigger_rate"], ".2f"),
                lag_cell(g, kind, "offset"),
                num(d["rtf"]["py_rtf"], ".6f") if first else "",
                num(d["rtf"].get("c_rtf"), ".6f") if first else "",
                num(d["binary_kib"], ".2f") if first else "",
            ])
    print(table(["detector", "lag on", "ROC-AUC", "FA@1%miss", "FA@5%miss", "decision FA",
                 "decision miss", "onset", "pre-trig", "offset", "RTF (py)", "c_rtf (pure C)",
                 "binary_KB"], rows))
    print("\nRTF (py) compares detectors; c_rtf is native code with no wrapper and does not. "
          "binary_KB = core + non-system runtime, stripped:")
    for name, d in res.items():
        print(f"- {name}: {d['size_note']}")
    print_babble(res)
    real_rows = [[name, num(d["slices"]["real_world"].get("roc_auc")),
                  num(d["slices"]["real_world"].get("global_tau5", {}).get("fa"))]
                 for name, d in res.items() if "real_world" in d["slices"]]
    if real_rows:
        print("\n## Real-world summary (headline-pool oracle tau5)\n")
        print(table(["detector", "ROC-AUC", "FA@5"], real_rows))
    transferred_rows = []
    for name, d in res.items():
        if "transferred" not in d:
            continue
        t = d["transferred"]
        for slice_name, points in [("global", t["global"]), *t["slices"].items()]:
            transferred_rows.append([name, slice_name, *[num(points[f"tau{p}"][k])
                                     for p in (1, 5) for k in ("tau", "miss", "fa")]])
    if transferred_rows:
        print("\n## Dev-transferred thresholds (realized rates)\n")
        print(table(["detector", "slice", "tau1", "miss@tau1", "FA@tau1",
                     "tau5", "miss@tau5", "FA@tau5"], transferred_rows))

    names = list(next(iter(res.values()))["slices"]) if res else []
    speech = [s for s in names if "roc_auc" in next(iter(res.values()))["slices"][s]]
    negative = [s for s in names if s not in speech]
    if speech:
        rows = []
        for s in speech:
            for name, d in res.items():
                g, kind = d["slices"][s], d["primary_lag"]
                rows.append([s, name, num(g["roc_auc"]),
                             global_fa_cell(d["global"], g, 1), num(g["global_tau1"]["miss"]),
                             fa_cell(g["local_tau1"], g.get("native", {}).get("miss")),
                             global_fa_cell(d["global"], g, 5), num(g["global_tau5"]["miss"]),
                             fa_cell(g["local_tau5"], g.get("native", {}).get("miss")),
                             lag_cell(g, kind, "onset"), lag_cell(g, kind, "offset")])
        print("\n## Slices with speech\n\n`g` = headline-pool tau, `l` = the slice's own tau; "
              "lags on the primary decision.\n")
        print(table(["slice", "detector", "ROC-AUC", "FA@1 g", "miss@tau1", "FA@1 l",
                     "FA@5 g", "miss@tau5", "FA@5 l", "onset", "offset"], rows))
    if negative:
        rows = []
        for s in negative:
            for name, d in res.items():
                g = d["slices"][s]
                rows.append([s, name, g["clips"], g["n_neg"],
                             *("N/A" if g[k] is None else num(g[k])
                               for k in ("fa_at_global_tau1", "fa_at_global_tau5")),
                             num(g.get("native", {}).get("fa")),
                             num(g["score_mean"]), num(g["score_p95"])])
        print("\n## Hard negatives (no speech): false-alarm rate\n")
        print(table(["slice", "detector", "clips", "frames", "FA@tau1", "FA@tau5",
                     "FA@decision", "score mean", "score p95"], rows))


def git_commit():
    def git(*args):
        return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True,
                              text=True).stdout.strip()
    return git("rev-parse", "--short", "HEAD") + ("-dirty" if git("status", "--porcelain") else "")


def ledger_rows(report):
    """Rows for LEDGER.md, printed for review. Nothing here writes the file."""
    used = [int(m) for m in re.findall(r"^\|\s*(\d+)\s*\|", (ROOT / "LEDGER.md").read_text(), re.M)]
    row = max(used, default=0)
    meta, out = report["bench"], []
    for name, d in report["detectors"].items():
        g = d["global"]
        rtf = d["rtf"].get("c_rtf")
        notes = [f"split={meta['split']}", f"sums={meta['sha256sums_sha256'][:12]}",
                 "pinned" if meta["pinned_by"] else "UNPINNED",
                 "global=headline pool without babble"]
        if d["babble"]:
            per_snr = " ".join(f"{k}={num(v['roc_auc'])}" for k, v in d["babble"].items()
                               if k != "all")
            notes.append(f"babble_auc={num(d['babble']['all']['roc_auc'])} ({per_snr})")
        singing = d["slices"].get(SINGING)
        if singing and "fa_at_global_tau5" in singing:
            fa5 = singing["fa_at_global_tau5"]
            notes.append(f"singing_FA@5={num(fa5)}" if fa5 is not None else
                         f"singing_FA@5=N/A (point {num(singing['native']['fa'])})")
        notes += [f"lag on {d['primary_lag']} (measured/eligible)", "RTF=Python-hosted"]
        if rtf is not None:
            notes.append(f"pure-C c_rtf={rtf:.6f}")
        notes.append(d["size_note"])
        if d["kind"] == "binary":
            notes.append(f"fixed point FA={g['native']['fa']:.4f} miss={g['native']['miss']:.4f}")
        for kind, lag in g["lag"].items():
            on, off = lag["onset"], lag["offset"]
            notes.append(f"{kind} onset {lag_cell(g, kind, 'onset')} missed={on['miss_count']} "
                         f"pre_triggered={on['pre_trigger_count']}")
            notes.append(f"{kind} offset {lag_cell(g, kind, 'offset')} "
                         f"inactive={off['inactive_at_end_count']} "
                         f"unreleased={off['unreleased_count']}")
        row += 1
        cells = [row, datetime.date.today().isoformat(), git_commit(),
                 f"{name} ({d['version']})", global_fa_cell(g, g, 1), global_fa_cell(g, g, 5),
                 num(g["roc_auc"]), lag_cell(g, d["primary_lag"], "onset"),
                 lag_cell(g, d["primary_lag"], "offset"), num(d["rtf"]["py_rtf"], ".6f"),
                 num(d["binary_kib"], ".2f"), "; ".join(notes)]
        out.append("| " + " | ".join(map(str, cells)) + " |")
    return "\n".join(out)


# --- main --------------------------------------------------------------------

def parse_detectors(text):
    names = list(dets.REGISTRY) if text == "all" else [t for t in text.split(",") if t]
    unknown = [n for n in names if n not in dets.REGISTRY]
    if unknown or not names:
        raise argparse.ArgumentTypeError(
            f"unknown detector(s) {unknown}; choose from all, {', '.join(dets.REGISTRY)}")
    return list(dict.fromkeys(names))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench-dir", type=Path, default=Path(DEFAULT_BENCH))
    ap.add_argument("--split", choices=("dev", "holdout"), default="dev")
    ap.add_argument("--allow-locked-holdout", action="store_true")
    ap.add_argument("--expected-sha256sums-digest", metavar="HEX",
                    help="pin for SHA256SUMS, in addition to eval/vad_bench.sha256")
    ap.add_argument("--allow-unpinned-bench", action="store_true",
                    help="run with no pin at all: synthetic self-tests only")
    ap.add_argument("--detectors", type=parse_detectors, default="all",
                    help="'all' or a comma-separated list")
    ap.add_argument("--out-json", type=Path)
    ap.add_argument("--thresholds-from", type=Path, help="dev evaluation JSON with saved global thresholds")
    ap.add_argument("--check-causality", action="store_true",
                    help="run only the causality self-test (no benchmark access)")
    ap.add_argument("--ledger-row", action="store_true",
                    help="print LEDGER.md rows to stdout (never edits the file)")
    ap.add_argument("--bench-rtf-bin", type=Path, default=ROOT / "build/bench_rtf")
    args = ap.parse_args(argv)

    if "code_vad" in args.detectors:
        require_fresh_build()

    if args.check_causality:
        return check_causality(args.detectors)

    if args.split == "holdout":  # refused before the benchmark is touched
        if not args.allow_locked_holdout:
            print("ABORT: the holdout split is locked. It is for final reporting only; pass "
                  "--allow-locked-holdout to run it.", file=sys.stderr)
            return 2
        bar = "!" * 72
        print(f"{bar}\n!! LOCKED HOLDOUT RUN. Never tune or iterate on these numbers.\n{bar}",
              flush=True)

    thresholds = None
    if args.thresholds_from:
        try:
            source = json.loads(args.thresholds_from.read_text())
            if source["bench"]["split"] != "dev":
                raise ValueError("threshold source must be a dev evaluation")
            thresholds = {}
            for name, d in source["detectors"].items():
                thresholds[name] = {}
                for p in MISS_PERCENTS:
                    tau = d["global"][f"global_tau{p}"]["tau"]
                    if tau is not None and (isinstance(tau, bool) or
                                            not isinstance(tau, (int, float)) or not np.isfinite(tau)):
                        raise ValueError(f"invalid tau{p} for {name}")
                    thresholds[name][p] = tau
        except (OSError, ValueError, KeyError, TypeError) as e:
            raise BenchError(f"invalid threshold source: {e}") from e
        missing = set(args.detectors) - thresholds.keys()
        if missing:
            print("WARNING: no dev thresholds for " + ", ".join(sorted(missing)), file=sys.stderr)

    bench = args.bench_dir.resolve()
    if args.out_json and args.out_json.resolve().is_relative_to(bench):
        print("ABORT: --out-json is inside the read-only benchmark directory", file=sys.stderr)
        return 2
    manifest = f"manifest_{args.split}.jsonl"
    pins = collect_pins(args.expected_sha256sums_digest)
    sums, sums_digest = verify_bench(bench, manifest, pins, args.allow_unpinned_bench)
    if not pins:
        print("WARNING: UNPINNED benchmark. Valid for synthetic self-tests only.")
    records = load_manifest(bench, sums, args.split)
    print(f"SHA-256 verified: {len(sums)} files under {bench} (SHA256SUMS {sums_digest})",
          flush=True)
    waves, labels = [], []
    for r in records:
        x = load_wav(read_verified(bench, sums, r["wav_path"]), r)
        n = len(x) // HOP
        waves.append(x)
        labels.append((overlap_us(r["speech_us"], n) >= HOP_US // 2,
                       overlap_us(r["ignore_us"], n) > 0))
    y = np.concatenate([lab[~ign] for lab, ign in labels])
    head = [lab[~ign] for r, (lab, ign) in zip(records, labels) if in_headline(r)]
    head_y = np.concatenate(head) if head else y[:0]
    if not head_y.any() or head_y.all():
        raise BenchError("the headline pool needs both speech and non-speech frames")

    audio_seconds = sum(len(x) // HOP for x in waves) * HOP / SR
    ignored = int(sum(ign.sum() for _, ign in labels))
    report = {
        "bench": {"dir": str(bench), "split": args.split, "manifest": manifest,
                  "sha256sums_sha256": sums_digest, "pinned_by": list(pins),
                  "clips": len(records),
                  "frames": len(y) + ignored, "n_pos": int(y.sum()),
                  "n_neg": int(len(y) - y.sum()), "ignored_frames": ignored,
                  "audio_seconds": audio_seconds,
                  "headline": {"excluded_categories": list(HEADLINE_EXCLUDES),
                               "clips": len(head), "n_pos": int(head_y.sum()),
                               "n_neg": int(len(head_y) - head_y.sum())}},
        "env": {"commit": git_commit(), "python": sys.version.split()[0],
                "numpy": np.__version__, "onnxruntime": dets.ort.__version__,
                "cpus": os.cpu_count(), "load_average_1m": os.getloadavg()[0]},
        "detectors": {},
    }
    print(f"split={args.split}: {len(records)} clips, {audio_seconds:.1f} s, "
          f"{len(y) + ignored} frames ({int(y.sum())} speech, {int(len(y) - y.sum())} "
          f"non-speech, {ignored} ignored)", flush=True)
    print(f"headline pool: {len(head)} clips, {int(head_y.sum())} speech and "
          f"{int(len(head_y) - head_y.sum())} non-speech frames; left out: "
          f"{len(records) - len(head)} {'/'.join(HEADLINE_EXCLUDES)} clips", flush=True)

    for name in args.detectors:
        version, make = dets.REGISTRY[name]
        det = make()
        result, seconds = evaluate(det, records, labels, waves,
                                   None if thresholds is None else thresholds.get(name))
        result["version"] = version()
        result["rtf"] = {"py_rtf": seconds / audio_seconds}
        result.update(sizes(name, det))
        if name == "code_vad":
            value, why = c_rtf(args.bench_rtf_bin, waves)
            if value is None:
                print(f"note: no c_rtf for code_vad: {why}", file=sys.stderr)
            else:
                result["rtf"]["c_rtf"] = value
        report["detectors"][name] = result
        print(f"  scored {name}", file=sys.stderr, flush=True)

    report["env"]["process_threads"] = len(os.listdir("/proc/self/task"))
    print_report(report)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=1, allow_nan=False) + "\n")
        print(f"\nJSON: {args.out_json}")
    if args.ledger_row:
        print("\n## Ledger rows (review, then append by hand)\n")
        print(ledger_rows(report))
    return 0


def cli(argv=None):
    try:
        return main(argv)
    except (BenchError, dets.DetectorError) as e:
        print(f"ABORT: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(cli())
