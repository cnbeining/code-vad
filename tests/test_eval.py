"""Regression tests for eval_vad.py, mostly failures an audit found, on a
throwaway synthetic fixture. Never reads the real benchmark. `make check-eval`."""
import contextlib
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))
import eval_vad as ev  # noqa: E402  sets thread and telemetry env before numpy
import cv_dev as cv  # noqa: E402

import numpy as np  # noqa: E402

dets = ev.dets
RTF_BIN = ev.ROOT / "build/bench_rtf"


def clip(bench, split, name, category, x, speech, ignore=(), sub=None, snr=None):
    rel = f"audio/{split}/{category}/{name}.wav"
    path = bench / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(ev.SR)
        w.writeframes(x.astype("<i2").tobytes())
    return dict(clip_id=name, split=split, category=category, subcategory=sub, wav_path=rel,
                sample_rate=ev.SR, num_samples=len(x), duration_ms=len(x) / 16,
                speech_segments_ms=speech, ignore_segments_ms=list(ignore), snr_db=snr,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())


PROVENANCE = ("DATASET_CARD.md", "recipe/build.py", "recipe/sources.json")


def resum(bench, prefix=""):
    """Write SHA256SUMS over every file, as sha256sum would; return its digest."""
    files = sorted(p for p in bench.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    (bench / "SHA256SUMS").write_text("".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {prefix}{p.relative_to(bench)}\n"
        for p in files))
    return hashlib.sha256((bench / "SHA256SUMS").read_bytes()).hexdigest()


def build(bench):
    speech = dets.synth()
    noise = np.random.default_rng(0).integers(-300, 300, len(speech)).astype(np.int16)
    tone = (3000 * np.sin(2 * np.pi * 330 * np.arange(len(speech)) / ev.SR)).astype(np.int16)
    other = np.roll(speech, 2 * ev.SR)  # a second "talker", outside the target's labels
    for split in ("dev", "holdout"):
        records = [
            clip(bench, split, f"{split}_s", "clean_speech", speech, [[1500, 3500]],
                 [[4200.5, 4300.25]]),
            clip(bench, split, f"{split}_n", "hard_neg_non_speech", noise, []),
            clip(bench, split, f"{split}_v", "hard_neg_music_singing", tone, [],
                 sub="singing_vocal"),
            *(clip(bench, split, f"{split}_b{snr}", "babble",
                   np.clip(speech + other * 10 ** (-snr / 20), -32768, 32767).astype(np.int16),
                   [[1500, 3500]], sub="babble_1spk", snr=snr) for snr in (10, 5, 0))]
        (bench / f"manifest_{split}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in records))
    for rel in PROVENANCE:
        (bench / rel).parent.mkdir(exist_ok=True)
        (bench / rel).write_text(f"provenance: {rel}\n")
    return resum(bench)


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
                "SHA256SUMS", "DATASET_CARD.md", "recipe/build.py", "recipe"):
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
            for part in (f"missed={on['miss_count']} pre_triggered={on['pre_trigger_count']}",
                         f"inactive={off['inactive_at_end_count']} "
                         f"unreleased={off['unreleased_count']}"):
                assert f"{kind} " in cells[11] and part in cells[11], (name, part, cells[11])
    needs = {name: sorted(n.split(".so")[0] for n in d["runtime"]) for name, d in report.items()}
    for name in report:
        want = (["libc++", "libc++abi", "libunwind"] if name.startswith("ten_") else
                ["libonnxruntime"] if name.startswith("silero_") else [])
        assert needs[name] == want, (name, needs[name])
    assert "## Foreground over babble" in text
    for cells, d in zip(rows, report.values()):
        assert list(d["babble"]) == ["all", "snr10", "snr5", "snr0"]
        assert f"babble_auc={d['babble']['all']['roc_auc']:.4f} (snr10=" in cells[11], cells[11]
        assert "singing_FA@5=" in cells[11], cells[11]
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


def babble_is_not_pooled(tmp, bench, digest):
    """The headline figures equal those of a bench with no babble at all."""
    def report(root, sums_digest):
        out = tmp / "pool.json"
        rc, text = run(root, "--detectors", "code_vad,webrtc_0,silero_v5", "--out-json",
                       str(out), "--expected-sha256sums-digest", sums_digest)
        assert rc == 0, text
        return json.loads(out.read_text())

    without = tmp / "no-babble"
    shutil.copytree(bench, without)
    manifest = without / "manifest_dev.jsonl"
    manifest.write_text("".join(line + "\n" for line in manifest.read_text().splitlines()
                                if json.loads(line)["category"] != "babble"))
    a, b = report(bench, digest), report(without, resum(without))
    keep, ev.HEADLINE_EXCLUDES = ev.HEADLINE_EXCLUDES, ()
    pooled = report(bench, digest)
    ev.HEADLINE_EXCLUDES = keep
    assert a["bench"]["headline"]["clips"] == b["bench"]["clips"] == a["bench"]["clips"] - 3
    for name, d in a["detectors"].items():
        assert d["global"] == b["detectors"][name]["global"], name
        assert d["global"] != pooled["detectors"][name]["global"], name  # it would matter
        assert d["slices"]["babble"]["clips"] == 3 and d["babble"]
        assert not b["detectors"][name]["babble"]
    print("PASS babble stays out of the headline pool and is still reported")


def provenance(tmp, bench, digest):
    """Files that are neither audio nor manifest are hashed like any other."""
    pin = "--expected-sha256sums-digest"
    listed = (bench / "SHA256SUMS").read_text()
    assert all(f"  {rel}\n" in listed for rel in PROVENANCE)
    expect(bench, 0, f"SHA-256 verified: {len(listed.splitlines())} files", pin, digest)
    for rel in PROVENANCE:
        path = bench / rel
        data = path.read_bytes()
        path.write_bytes(data + b" ")
        expect(bench, 2, f"{rel}: SHA-256 mismatch", pin, digest)
        path.unlink()
        expect(bench, 2, f"{rel}: No such file", pin, digest)
        os.mkfifo(path)
        expect(bench, 2, f"{rel} is not a regular file", pin, digest)
        path.unlink()
        path.write_bytes(data)
    expect(bench, 0, "SHA-256 verified", pin, resum(bench, prefix="./"))
    assert resum(bench) == digest
    print("PASS provenance files are verified; tampered, missing and FIFO ones abort")


def other_guards(bench):
    wav = bench / "audio/dev/clean_speech/dev_s.wav"
    data = wav.read_bytes()
    wav.write_bytes(data[:1000] + bytes([data[1000] ^ 1]) + data[1001:])
    expect(bench, 2, "SHA-256 mismatch", "--allow-unpinned-bench")
    wav.write_bytes(data)
    expect(bench, 2, "holdout split is locked", "--split", "holdout", "--allow-unpinned-bench")
    print("PASS one flipped byte and the locked holdout abort")


def cv_protocol(tmp):
    """cv_dev.py: no speaker or source recording crosses folds, holdout is
    refused and never parsed, thresholds come from the training folds only."""
    bench = tmp / "cvbench"
    speech = dets.synth()
    noise = np.random.default_rng(1).integers(-300, 300, len(speech)).astype(np.int16)
    records = []
    for j in range(12):  # speech: one speaker and one recording each, ...
        r = clip(bench, "dev", f"s{j:02d}", "clean_speech", speech, [[1500, 3500]])
        records.append(dict(r, speaker_ids=[f"spk{j}"], source_recordings=[f"rec{j}"]))
    records[1]["source_recordings"] = ["rec0"]  # ... but 0-1 share a recording
    records[2]["speaker_ids"] = ["spk1"]        # and 1-2 a speaker: 0 ties to 2
    for j in range(10):
        r = clip(bench, "dev", f"n{j:02d}", "hard_neg_non_speech", noise, [], sub="environmental")
        records.append(dict(r, source_recordings=["hum" if j < 3 else f"noise{j}"]))
    (bench / "manifest_dev.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    (bench / "manifest_holdout.jsonl").write_text("not json: parsing this would abort\n")
    digest = resum(bench)

    def call(*args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            rc = cv.main([*args])
        return rc, out.getvalue()

    lib = str(ev.ROOT / "build/libcode_vad.so")
    folds, result = tmp / "folds.json", tmp / "cv.json"
    common = ["--bench-dir", str(bench), "--expected-sha256sums-digest", digest,
              "--folds-file", str(folds), "--baseline", lib]
    pin, ev.PIN_FILE = ev.PIN_FILE, tmp / "no-pin"
    try:
        for split in ("holdout", "Holdout", "all"):
            rc, out = call("--split", split, "--bench-dir", str(tmp / "nowhere"))
            assert rc == 2 and "holdout is locked" in out, out
        rc, out = call(*common)
        assert rc == 2 and "no frozen fold table" in out, out
        rc, out = call(*common, "--write-folds", "--candidate", lib, "--out-json", str(result))
        assert rc == 0, out
        table = json.loads(folds.read_text())
        fold_of = {c: g["fold"] for g in table["groups"] for c in g["clips"]}
        assert sorted(fold_of) == sorted(r["clip_id"] for r in records)
        keys = {}
        for r in records:
            for key in cv.keys_of(r):
                keys.setdefault(key, set()).add(fold_of[r["clip_id"]])
        assert all(len(f) == 1 for f in keys.values()), "a speaker or source crosses folds"
        assert len({fold_of[c] for c in ("s00", "s01", "s02")}) == 1
        assert len(table["groups"]) == 12 - 2 + 10 - 2 and set(fold_of.values()) == set(range(cv.K))
        delta = json.loads(result.read_text())["delta"]  # a system against itself
        assert delta["auc"] == 0 and delta["fa5"] == 0
        assert delta["auc_ci_conditional"] == [0, 0] and "conditional" in out
        assert not delta["meets"]
        rc, out = call(*common, "--write-folds")
        assert rc == 2 and "frozen, not rewritten" in out, out
        table["groups"][0]["fold"] = (table["groups"][0]["fold"] + 1) % cv.K
        folds.write_text(json.dumps(table))
        rc, out = call(*common)
        assert rc == 2 and "differs from" in out, out
    finally:
        ev.PIN_FILE = pin

    rng = np.random.default_rng(2)  # thresholds must not see the held-out fold
    fold = [i % cv.K for i in range(10)]
    labels = [(rng.random(200) < 0.5, np.zeros(200, bool)) for _ in fold]
    scores = [rng.random(200) for _ in fold]
    before = cv.fit_thresholds(scores, labels, fold, 5)
    for k in range(cv.K):
        moved = [s * 0.5 if fold[i] == k else s for i, s in enumerate(scores)]
        after = cv.fit_thresholds(moved, labels, fold, 5)
        assert after[k] == before[k] and after != before
    # The whole grid path: what fold 0 is given must not depend on fold 0's
    # labels, although the choice made for the other folds does.
    rng = np.random.default_rng(3)
    fold = [i % cv.K for i in range(20)]
    labels = [(rng.random(300) < 0.5, np.zeros(300, bool)) for _ in fold]

    def member(on_fold0, elsewhere, scale):  # how closely scores follow labels
        scores = [scale * (q * y + (1 - q) * rng.random(300))
                  for q, (y, _) in zip((on_fold0 if f == 0 else elsewhere for f in fold), labels)]
        return {"scores": scores, "native": [s > 0 for s in scores]}

    # The first shines on fold 0 only; the second is a little better elsewhere,
    # on another scale.
    members = [member(0.9, 0.1, 1.0), member(0.0, 0.2, 0.5)]
    flipped = [(~y, ig) if f == 0 else (y, ig) for f, (y, ig) in zip(fold, labels)]
    for how in ("fa5", "auc"):
        picks, result = cv.outer_folds(members, labels, fold, how)
        picks2, result2 = cv.outer_folds(members, flipped, fold, how)
        assert picks2[1:] != picks[1:], (how, picks, picks2)  # or this proves nothing
        assert picks2[0] == picks[0], (how, picks, picks2)
        for pct in (5, 1):
            own = cv.fit_thresholds(members[picks[0]]["scores"], labels, fold, pct)[0]
            assert np.float64(result[f"tau{pct}"][0]).tobytes() == np.float64(own).tobytes()
            assert (np.float64(result2[f"tau{pct}"][0]).tobytes()
                    == np.float64(result[f"tau{pct}"][0]).tobytes()), (how, pct)
    print("PASS cv_dev groups speakers and sources without leakage, fits thresholds "
          "on training folds, refuses holdout")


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
        babble_is_not_pooled(tmp, bench, digest)
        provenance(tmp, bench, digest)
        other_guards(bench)
        cv_protocol(tmp)


if __name__ == "__main__":
    main()
