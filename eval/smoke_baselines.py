#!/usr/bin/env python3
"""Smoke-test the baseline VADs and libcode_vad.so on one synthetic signal.

Checks plumbing, streaming behaviour, size and speed. It says nothing about
detection accuracy: the burst is synthetic, not speech.
Setup: eval/setup_venv.sh && make size
"""
import os

# Set before any import. onnxruntime 1.32 otherwise sends telemetry to Microsoft.
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", ORT_DISABLE_TELEMETRY="1")

import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import onnxruntime as ort

# The wrappers live in detectors.py so eval_vad.py runs the same code.
from detectors import ROOT, SR, CodeVad, Silero, Ten, WebRTC, pkg_dir, synth

SECONDS = 5


def frames(x, hop):
    return [x[i:i + hop].copy() for i in range(0, len(x) - hop + 1, hop)]


def run(det, fs):
    return np.array([det(f) for f in fs])


def chunked(det, other, x):
    """Deliver x in irregular chunks, re-frame, interleave a second instance."""
    rng = np.random.default_rng(1)
    det.reset()
    pending, out, pos = x[:0], [], 0
    while pos < len(x):
        n = int(rng.integers(1, 1000))
        pending = np.concatenate([pending, x[pos:pos + n]])
        pos += n
        while len(pending) >= det.hop:
            frame, pending = pending[:det.hop].copy(), pending[det.hop:]
            out.append(det(frame))
            other(frame[::-1].copy())
    return np.array(out)


def check(make, x):
    det, other = make(), make()
    fs = frames(x, det.hop)
    ref = run(det, fs)
    det.reset()
    replay = np.array_equal(ref, run(det, fs))
    split = np.array_equal(ref, chunked(det, other, x))

    cut = int(2.5 * SR) // det.hop  # mid-burst
    changed = x.copy()
    changed[(cut + 1) * det.hop:] = np.random.default_rng(2).integers(
        -32768, 32768, len(x) - (cut + 1) * det.hop)
    det.reset()
    perturbed = run(det, frames(changed, det.hop))
    causal = np.array_equal(ref[:cut + 1], perturbed[:cut + 1])

    det.reset()
    run(det, fs[:cut])
    det.reset()  # drop history mid-stream: a stateful detector answers differently
    stateful = not np.array_equal(ref[cut:], run(det, fs[cut:]))

    wall, cpu = [], []
    for _ in range(11):
        det.reset()
        w, c = time.perf_counter(), time.process_time()
        run(det, fs)
        wall.append(time.perf_counter() - w)
        cpu.append(time.process_time() - c)

    mid = (np.arange(len(fs)) + 0.5) * det.hop / SR
    burst = (mid >= 1.5) & (mid < 3.5)
    return dict(det=det, replay=replay, split=split, causal=causal, stateful=stateful,
                rtf=float(np.median(cpu[1:])) / SECONDS,  # first pass is warm-up
                rtf_wall=float(np.median(wall[1:])) / SECONDS,
                quiet=ref[~burst].mean(), loud=ref[burst].mean(),
                differs=int((ref != perturbed).sum()))


def main():
    v6 = pkg_dir("silero_vad") / "data/silero_vad.onnx"
    v5 = ROOT / ".venv/models/silero_vad_v5.onnx"
    webrtc = f"webrtcvad-wheels {version('webrtcvad-wheels')}"
    specs = [
        ("silero-v5", "silero-vad 5.1.2 onnx", lambda: Silero(v5)),
        ("silero-v6", f"silero-vad {version('silero-vad')} onnx", lambda: Silero(v6)),
        ("ten-vad-160", f"ten-vad {version('ten_vad')}", lambda: Ten(160)),
        ("ten-vad-256", f"ten-vad {version('ten_vad')}", lambda: Ten(256)),
        *[(f"webrtc-m{m}", webrtc, lambda m=m: WebRTC(m)) for m in range(4)],
        ("code-vad", "Phase 0 stub", CodeVad),
    ]
    rows, failed = [], []
    for name, ver, make in specs:
        try:
            rows.append((name, ver, check(make, synth(SECONDS))))
        except Exception as e:  # report every baseline, then exit non-zero
            failed.append(f"{name}: {type(e).__name__}: {e}")

    print(f"python {sys.version.split()[0]}, onnxruntime {ort.__version__}, "
          f"numpy {np.__version__}; {SECONDS} s signal; "
          f"load average {os.getloadavg()[0]:.1f} on {os.cpu_count()} CPUs; "
          f"process threads {len(os.listdir('/proc/self/task'))}\n")
    print(f"{'detector':<12} {'version':<28} {'hop':>4} {'ms':>3} {'model KiB':>9} "
          f"{'lib KiB':>8} {'RTF cpu':>8} {'RTF wall':>8}")
    for name, ver, r in rows:
        d = r["det"]
        model = "in lib" if d.model_kib is None else f"{d.model_kib:.0f}"
        ver += f" (lib {d.lib_version})" if isinstance(d, Ten) else ""
        print(f"{name:<12} {ver:<28} {d.hop:>4} {d.hop / SR * 1000:>3.0f} {model:>9} "
              f"{d.lib_kib:>8.1f} {r['rtf']:>8.5f} {r['rtf_wall']:>8.5f}")

    print(f"\n{'detector':<12} {'replay':>6} {'chunked':>7} {'causal':>6} {'stateful':>8} "
          f"{'mean(quiet)':>11} {'mean(burst)':>11}")
    yn = {True: "ok", False: "FAIL"}
    for name, _, r in rows:
        print(f"{name:<12} {yn[r['replay']]:>6} {yn[r['split']]:>7} {yn[r['causal']]:>6} "
              f"{'yes' if r['stateful'] else 'not seen':>8} {r['quiet']:>11.3f} {r['loud']:>11.3f}")
        if not (r["replay"] and r["split"] and r["causal"] and r["differs"]):
            failed.append(f"{name}: streaming check failed")

    print("\nRTF = median CPU (or wall) seconds per second of audio, Python call overhead "
          "included (dominant for webrtc and code-vad).\nlib KiB: silero = libonnxruntime.so; "
          "ten-vad also needs libc++; code-vad = stripped .so.")
    if failed:
        print("\n".join(["", "FAILED:", *failed]))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
