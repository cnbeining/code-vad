"""Regression tests for eval_vad.py, mostly failures an audit found, on a
throwaway synthetic fixture. Never reads the real benchmark. `make check-eval`."""
import contextlib
import hashlib
import io
import json
import re
import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))
import eval_vad as ev  # noqa: E402  sets thread and telemetry env before numpy

import numpy as np  # noqa: E402

dets = ev.dets
RTF_BIN = ev.ROOT / "build/bench_rtf"


def clip(bench, split, name, category, x, speech, ignore=()):
    rel = f"audio/{split}/{category}/{name}.wav"
    path = bench / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(ev.SR)
        w.writeframes(x.astype("<i2").tobytes())
    return dict(clip_id=name, split=split, category=category, subcategory=None, wav_path=rel,
                sample_rate=ev.SR, num_samples=len(x), duration_ms=len(x) / 16,
                speech_segments_ms=speech, ignore_segments_ms=list(ignore), snr_db=None,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def build(bench):
    speech = dets.synth()
    noise = np.random.default_rng(0).integers(-300, 300, len(speech)).astype(np.int16)
    for split in ("dev", "holdout"):
        records = [
            clip(bench, split, f"{split}_s", "clean_speech", speech, [[1500, 3500]],
                 [[4200.5, 4300.25]]),
            clip(bench, split, f"{split}_n", "hard_neg_non_speech", noise, [])]
        (bench / f"manifest_{split}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in records))
    files = sorted(p for p in bench.rglob("*") if p.is_file())
    (bench / "SHA256SUMS").write_text("".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(bench)}\n" for p in files))
    return hashlib.sha256((bench / "SHA256SUMS").read_bytes()).hexdigest()


def run(bench, *args):
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        rc = ev.cli(["--bench-dir", str(bench), *args])
    return rc, out.getvalue()


def expect(bench, rc, text, *args):
    got, out = run(bench, "--detectors", "code_vad", *args)
    assert got == rc and text in out, (args, got, out)


def pins(tmp, bench, digest):
    pin = ev.PIN_FILE  # pointed at a temporary file by main()
    wrong = "0" * 64
    unpinned = "--allow-unpinned-bench"
    cli = "--expected-sha256sums-digest"
    for content in (None, "# comment\nTBD\n"):
        pin.unlink(missing_ok=True)
        if content:
            pin.write_text(content)
        expect(bench, 2, "no pinned digest")
        expect(bench, 0, "UNPINNED", unpinned)
        expect(bench, 0, "SHA-256 verified", cli, digest)
        expect(bench, 2, "does not match", cli, wrong, unpinned)
        expect(bench, 2, "not a 64-hex", cli, "", unpinned)
    pin.write_text(f"{digest.upper()}  SHA256SUMS\n")
    expect(bench, 0, "SHA-256 verified")
    expect(bench, 2, "does not match", cli, wrong)
    pin.write_text(wrong + "\n")
    for args in ((), (unpinned,), (cli, digest), (cli, digest, unpinned)):
        expect(bench, 2, "does not match", *args)
    for bad in ("", "abc123\n", f"{digest}\n{digest}\n"):
        pin.write_text(bad)
        expect(bench, 2, "need TBD or one 64-hex", unpinned)
    sums = (bench / "SHA256SUMS").read_bytes()
    pin.write_text(digest + "\n")
    (bench / "SHA256SUMS").write_bytes(b"not a checksum file\n")
    expect(bench, 2, "does not match")  # refused before it is parsed
    (bench / "SHA256SUMS").write_bytes(sums)
    pin.write_text("TBD\n")
    print("PASS pin: missing/TBD, match, mismatch (never excused), malformed")


def symlinks(tmp, bench, digest):
    outside = tmp / "outside"
    outside.mkdir()
    for rel in ("audio/dev/clean_speech/dev_s.wav", "audio/dev", "manifest_dev.jsonl",
                "SHA256SUMS"):
        inside, moved = bench / rel, outside / Path(rel).name
        inside.rename(moved)  # identical bytes, so every checksum still matches
        inside.symlink_to(moved)
        expect(bench, 2, "symlink in the benchmark", "--allow-unpinned-bench")
        inside.unlink()
        moved.rename(inside)
    (tmp / "alias").symlink_to(bench)  # the root itself may be a symlink
    expect(tmp / "alias", 0, "SHA-256 verified", "--allow-unpinned-bench")
    sums = (bench / "SHA256SUMS").read_text()
    (bench / "SHA256SUMS").write_text(sums + f"{'0' * 64}  ../outside/x.wav\n")
    expect(bench, 2, "unsafe path", "--allow-unpinned-bench")
    (bench / "SHA256SUMS").write_text(sums)
    print("PASS symlinked file, directory, manifest, SHA256SUMS and ../ are refused")


def ignored_prerequisites():
    def events(fn, speech, ignore, on):
        us = lambda segs: [(round(a * 1000), round(b * 1000)) for a, b in segs]
        rec = {"speech_us": us(speech), "ignore_us": us(ignore), "end_us": 5_000_000}
        decision = np.zeros(500, np.uint8)
        decision[on[0]:on[1]] = 1
        return fn(rec, decision, ev.overlap_us(rec["ignore_us"], 500) > 0)

    # Speech ends off the grid at 2005 ms: the last frame before it is [1990, 2000).
    speech = [[1000, 2005]]
    for on in ((100, 212), (100, 199)):  # would read as measured / inactive
        assert events(ev.offset_events, speech, [[1992.5, 1997.5]], on) == []
    assert events(ev.offset_events, speech, [[1982.5, 1987.5]], (100, 212)) == [
        ("measured", 125.0)]  # an ignored frame further back does not matter
    # Onset at 1003.7 ms: the prerequisite frame is [990, 1000).
    speech = [[1003.7, 2000]]
    assert events(ev.onset_events, speech, [[991.5, 996.25]], (103, 200)) == []
    assert events(ev.onset_events, speech, [[780.5, 799.5]], (103, 200)) == [("measured", 36.3)]
    print("PASS lag events with an ignored prerequisite frame are dropped")


def ten_sentinel():
    frame = np.zeros(256, np.int16)

    def fake(hop, *values):
        det = dets.Ten(hop)
        feed = iter(values)
        det.vad.process = lambda _: (next(feed), 0)
        return det

    det = fake(160, -1.0, 0.5, -1.0)
    assert [det.step(frame)[0] for _ in range(2)] == [0.0, 0.5]
    for det, calls in ((det, 1), (fake(256, -1.0), 1), (fake(160, -0.5), 1),
                       (fake(160, 0.5, -1.0), 2)):
        try:
            for _ in range(calls):
                det.step(frame)
        except dets.DetectorError:
            continue
        raise AssertionError("a stray negative score was accepted")
    print("PASS TEN -1 accepted only on frame 0 at hop 160")


def c_benchmark(tmp):
    waves = [dets.synth(), dets.synth()[:12345], dets.synth()[:7]]
    value, why = ev.c_rtf(RTF_BIN, waves)
    assert value and value > 0, why
    for payload, args, message in (
            (b"\x10\x00\x00\x00\x00\x00", [], "truncated audio"),
            (b"\x00\x00", [], "truncated record"),
            (b"\xff\xff\xff\xff", [], "clip too long"),
            (b"", [], "no whole 10 ms frame"),
            (b"", [str(tmp)], "cannot be combined")):
        got = subprocess.run([str(RTF_BIN), "--pcm16-stdin", *args], input=payload,
                             capture_output=True)
        assert got.returncode == 1 and message in got.stderr.decode(), (payload, got)
    print("PASS bench_rtf takes audio on stdin and rejects malformed streams")


def full_run(tmp, bench, digest):
    """Every detector once: ledger cells carry counts, RTF and size are like for like."""
    out = tmp / "result.json"
    rc, text = run(bench, "--detectors", "all", "--expected-sha256sums-digest", digest,
                   "--out-json", str(out), "--ledger-row")
    assert rc == 0, text
    report = json.loads(out.read_text())["detectors"]
    rows = [line.split(" | ") for line in text.split("## Ledger rows")[1].splitlines()
            if re.match(r"\| \d+ \|", line)]
    assert len(rows) == len(report) == len(dets.REGISTRY)
    for cells, (name, d) in zip(rows, report.items()):
        lag = d["global"]["lag"][d["primary_lag"]]
        for cell, side in zip(cells[7:9], ("onset", "offset")):
            assert cell.endswith(f"({lag[side]['measured']}/{lag[side]['eligible']})"), cells
        assert cells[9] == f"{d['rtf']['py_rtf']:.6f}", (name, cells[9])
        assert cells[10] == f"{d['binary_kib']:.2f}"
        assert d["binary_kib"] == d["core_kib"] + d["runtime_kib"]
        assert d["core_kib"] == sum(d["core"].values())
        assert d["runtime_kib"] == sum(d["runtime"].values())
        assert d["size_note"] in cells[11]
        assert ("c_rtf=" in cells[11]) == (name == "code_vad"), cells[11]
        for kind, stats in d["global"]["lag"].items():
            on, off = stats["onset"], stats["offset"]
            assert on["measured"] + on["miss_count"] + on["pre_trigger_count"] == on["eligible"]
            assert (off["measured"] + off["inactive_at_end_count"] + off["unreleased_count"]
                    == off["eligible"])
            for text in (f"missed={on['miss_count']} pre_triggered={on['pre_trigger_count']}",
                         f"inactive={off['inactive_at_end_count']} "
                         f"unreleased={off['unreleased_count']}"):
                assert f"{kind} " in cells[11] and text in cells[11], (name, text, cells[11])
    needs = {name: sorted(n.split(".so")[0] for n in d["runtime"]) for name, d in report.items()}
    for name in report:
        want = (["libc++", "libc++abi", "libunwind"] if name.startswith("ten_") else
                ["libonnxruntime"] if name.startswith("silero_") else [])
        assert needs[name] == want, (name, needs[name])
    assert list(report["silero_v5"]["core"]) == ["model"]
    assert ".text+.rodata=" in report["code_vad"]["size_note"]
    print(f"PASS all {len(rows)} detectors: lag breakdowns, py_rtf column, core + runtime sizes")


def real_bench_needs_a_pin(tmp, bench, digest):
    """With the fixture standing in for the default benchmark."""
    keep = ev.DEFAULT_BENCH
    (tmp / "default-link").symlink_to(bench)
    flag = "--allow-unpinned-bench"
    for default, given in ((bench, bench), (bench, tmp / "default-link"),
                           (tmp / "default-link", bench), (bench, bench / "audio")):
        ev.DEFAULT_BENCH = str(default)
        expect(given, 2, "refused on", flag)
        expect(given, 2, "refused on", flag, "--expected-sha256sums-digest", digest)
    ev.DEFAULT_BENCH = str(bench)
    out = io.StringIO()
    with contextlib.redirect_stderr(out):  # --bench-dir omitted
        assert ev.cli(["--detectors", "code_vad", flag]) == 2 and "refused on" in out.getvalue()
    expect(bench, 0, "SHA-256 verified", "--expected-sha256sums-digest", digest)
    ev.DEFAULT_BENCH = keep
    print("PASS --allow-unpinned-bench is refused on the default benchmark")


def other_guards(bench):
    wav = bench / "audio/dev/clean_speech/dev_s.wav"
    data = wav.read_bytes()
    wav.write_bytes(data[:1000] + bytes([data[1000] ^ 1]) + data[1001:])
    expect(bench, 2, "SHA-256 mismatch", "--allow-unpinned-bench")
    wav.write_bytes(data)
    expect(bench, 2, "holdout split is locked", "--split", "holdout", "--allow-unpinned-bench")
    print("PASS one flipped byte and the locked holdout abort")


def main():
    with tempfile.TemporaryDirectory(prefix="test-eval-harness-") as name:
        tmp = Path(name).resolve()
        bench = tmp / "bench"
        digest = build(bench)
        assert ev.read_pin(ev.PIN_FILE) is None or len(ev.read_pin(ev.PIN_FILE)) == 64
        ev.PIN_FILE = tmp / "pin"  # the tests must not depend on the real pin
        ev.DEFAULT_BENCH = str(tmp / "no-such-bench")
        pins(tmp, bench, digest)
        symlinks(tmp, bench, digest)
        ignored_prerequisites()
        ten_sentinel()
        c_benchmark(tmp)
        full_run(tmp, bench, digest)
        real_bench_needs_a_pin(tmp, bench, digest)
        other_guards(bench)


if __name__ == "__main__":
    main()
