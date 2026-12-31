#!/usr/bin/env python3
"""The gate a builder passes before handing off to audit: `make pre-audit`.

  1  clean-room refit: eval/m2/fit.py --no-cache makes the fitted table of
     src/l4/scorer.c again from vad-train-ext; it must match byte for byte
  2  c_rtf pinned to CPU 0 on a quiet host, make check and check-eval, size,
     causality, and the probes against both baselines
  3  git: LEDGER.md append-only and no Signed-off-by since BASE_REF; changes
     under tests/ are flagged

Exit 0 only if every check passes. Logs are in build/pre_audit/. The load is
read and c_rtf measured before the heavy steps, which would raise the load
themselves. vad-train-ext and vad-bench are only read. The probes verify
vad-bench first, which hashes every file it lists, holdout included; nothing
of holdout is parsed or decoded.
"""
import argparse
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOGS = ROOT / "build/pre_audit"
# 1-min loadavg; scales with the host, since daemons plus one JOBS=2 run pass 1.5 on 8 cores.
LOAD_LIMIT = round(max(1.5, 0.35 * (os.cpu_count() or 1)), 2)
PROBE_BASELINES = ("9e58bbe", "fdff9d0")  # LEDGER.md rows 13 and 19
TESTS_NOTICE = ("NOTICE: tests/ modified — baseline comparator check (Silero v5/v6 + TEN) "
                "required before audit sign-off.")
# The sub-makes must not inherit overrides given to `make pre-audit`.
ENV = {k: v for k, v in os.environ.items()
       if k not in ("MAKEFLAGS", "MFLAGS", "MAKEOVERRIDES", "MAKELEVEL")}
ENV["ORT_DISABLE_TELEMETRY"] = "1"

results = []  # (block, status, name, detail)


class Failed(Exception):
    pass


def banner(text):
    print(f"{'!' * 78}\n!! {text}\n{'!' * 78}", flush=True)


def record(block, status, name, detail="", seconds=None):
    results.append((block, status, name, detail))
    took = "" if seconds is None else f" ({seconds:.1f} s)"
    print(f"[{block}] {status:4s} {name}{took}" + (f": {detail}" if detail else ""), flush=True)


def step(block, name, check, *args):
    """Run one check; whatever goes wrong in it is a failure, and the rest still run."""
    start = time.monotonic()
    try:
        status, detail = "PASS", check(*args)
    except Failed as e:
        status, detail = "FAIL", str(e)
    except Exception as e:
        status, detail = "FAIL", f"{type(e).__name__}: {e}"
    record(block, status, name, detail, time.monotonic() - start)
    return status == "PASS"


def run(log, *cmd):
    """The output of cmd, also kept in LOGS; raises unless it exits 0."""
    path = LOGS / f"{log}.log"
    with open(path, "wb") as f:
        rc = subprocess.run(cmd, cwd=ROOT, env=ENV, stdout=f, stderr=subprocess.STDOUT).returncode
    text = path.read_text(errors="replace")
    if rc:
        raise Failed(f"exit {rc}, see {path}\n" + "\n".join(text.splitlines()[-15:]))
    return text


def sha256(data):
    return hashlib.sha256(data).hexdigest()


# --- 3: git ------------------------------------------------------------------

def git(*args):
    done = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True)
    if done.returncode:
        raise Failed(f"git {' '.join(args)}: {done.stderr.decode(errors='replace').strip()}")
    return done.stdout


def lines(*args):
    return git(*args).decode(errors="replace").splitlines()


def commit(ref):
    return git("rev-parse", "--verify", f"{ref}^{{commit}}").decode().strip()


def ledger(base_ref):
    """Append-only against BASE_REF; when HEAD is BASE_REF, against HEAD^ as well,
    so that the last commit is still looked at."""
    base, head = commit(base_ref), commit("HEAD")
    olds = [(base_ref, base)] + ([("HEAD^", commit("HEAD^"))] if head == base else [])
    committed = git("show", "HEAD:LEDGER.md")
    for name, old in olds:
        if not committed.startswith(git("show", f"{old}:LEDGER.md")):
            raise Failed(f"LEDGER.md of HEAD does not extend that of {name}: a line was changed "
                         f"or removed, or {name} has moved on (then rebase)")
    if not (ROOT / "LEDGER.md").read_bytes().startswith(committed):
        raise Failed("uncommitted edits of LEDGER.md change or remove committed lines")
    return "append-only against " + " and ".join(name for name, _ in olds)


def signoff(base_ref):
    found = lines("rev-list", f"{commit(base_ref)}..HEAD") or [commit("HEAD")]
    bad = [c[:7] for c in found
           if re.search(rb"(?im)^\s*signed-off-by:", git("log", "-1", "--format=%B", c))]
    if bad:
        raise Failed("Signed-off-by: in " + ", ".join(bad))
    return f"none in {len(found)} commit message(s)"


def changed_tests(base_ref):
    since = git("merge-base", base_ref, "HEAD").decode().strip()
    found = set()
    for rev in (since, "HEAD"):
        found.update(lines("diff", "--name-status", "--no-renames", rev, "--", "tests"))
    found.update("?\t" + p for p in lines("ls-files", "--others", "--exclude-standard", "--", "tests"))
    return sorted(found)


def notices(base_ref):
    try:
        tests, dirty = changed_tests(base_ref), lines("status", "--porcelain")
    except Failed as e:
        return record(3, "FAIL", "list changes", str(e))
    if tests:
        banner(TESTS_NOTICE)
        record(3, "NOTE", "tests/ changed", "".join(f"\n      {t}" for t in tests))
    else:
        record(3, "PASS", "tests/ unchanged")
    if dirty:
        record(3, "NOTE", "uncommitted changes, so this run describes the working tree, not HEAD",
               "".join(f"\n      {d}" for d in dirty))


# --- 1: clean-room refit -----------------------------------------------------

def refit():
    source = (ROOT / "eval/m2/fit.py").read_text()
    pin = re.search(r'^PIN="([0-9a-f]{64})"', source, re.M)[1]
    ext = Path(re.search(r'^EXT=m\.Path\("([^"]+)"\)', source, re.M)[1])
    manifest = (ext / "manifest_train.jsonl").read_bytes()
    if sha256(manifest) != pin:
        raise Failed(f"manifest_train.jsonl is {sha256(manifest)}, fit.py pins {pin}")
    clips = len({json.loads(line)["clip_id"] for line in manifest.splitlines()})
    shipped = (ROOT / "src/l4/scorer.c").read_bytes()
    # fit.py wants an empty directory outside build/ and vad-bench.
    with tempfile.TemporaryDirectory(prefix="pre-audit-refit-") as tmp:
        table = Path(tmp) / "scorer.c"
        said = run("refit", sys.executable, "eval/m2/fit.py",
                   "--no-cache", f"{tmp}/work", "--export-to", str(table))
        found = re.search(r"^vad-train-ext manifest ([0-9a-f]{64}) \| (\d+) WAVs verified", said, re.M)
        if not found or found[1] != pin or int(found[2]) != clips:
            raise Failed(f"fit.py did not report manifest {pin[:12]} and {clips} WAVs verified")
        if "no cache read or written" not in said:
            raise Failed("fit.py did not report a run without caches")
        made = table.read_bytes()
    if made != shipped:
        (LOGS / "scorer.c.refit").write_bytes(made)
        raise Failed(f"the refit has sha256 {sha256(made)}, src/l4/scorer.c {sha256(shipped)}; "
                     f"the refit is kept in {LOGS / 'scorer.c.refit'}")
    return (f"scorer.c sha256 {sha256(made)} matches byte for byte; manifest {pin[:12]} and "
            f"{clips} WAVs verified, no cache used")


# --- 2: verification ---------------------------------------------------------

def load_guard(allow_busy):
    load = os.getloadavg()[0]
    if load <= LOAD_LIMIT:
        return f"loadavg={load:.2f} (limit {LOAD_LIMIT}, {os.cpu_count()} CPUs)"
    if not allow_busy:
        raise Failed(f"REFUSED: busy host loadavg={load:.2f} > {LOAD_LIMIT}; wait for a quiet host, "
                     "or pass ALLOW_BUSY_LOAD=1")
    banner(f"WARNING: busy host loadavg={load:.2f} > {LOAD_LIMIT}: c_rtf is not a clean figure")
    return f"loadavg={load:.2f} > {LOAD_LIMIT}, ALLOWED by ALLOW_BUSY_LOAD=1"


def rtf(allow_busy):
    run("build", "make", "-B", "lib", "build/bench_rtf")  # no stale object is measured
    load = load_guard(allow_busy)
    said = run("bench_rtf", "taskset", "-c", "0", "build/bench_rtf")
    got = dict(line.split("=", 1) for line in said.splitlines() if "=" in line)
    return (f"c_rtf={got['c_rtf']} ({got['ns_per_frame']} ns/frame, CPU 0, synthetic audio), {load}")


def make(target, *flags):
    said = run(target, "make", *flags, target)
    return f"exit 0, {len(re.findall(r'^PASS', said, re.M))} PASS lines"


def size():
    said = run("size", "make", "size")
    library = re.search(r"\.text\+\.rodata\s+(\d+) \(", said)[1]
    stripped = re.search(r"stripped file: (\d+) bytes", said)[1]
    room = re.search(r"(\d+) bytes before the file grows", said)[1]
    return (f"libcode_vad.so linked .text+.rodata {library} bytes, stripped .so {stripped} bytes, "
            f"{room} bytes of page room")


def causality():
    said = run("causality", sys.executable, "eval/eval_vad.py",
               "--check-causality", "--detectors", "code_vad")
    if "CAUSALITY OK (1/1 detectors)" not in said:
        raise Failed("no 'CAUSALITY OK' for code_vad")
    return "code_vad OK"


def probes(ref, jobs):
    """probes.py exits 0 with regressions too, so its count is read."""
    said = run(f"probes-{ref}", sys.executable, "eval/probes.py", "--no-cache", "--baseline", ref,
               "--candidate", "build/libcode_vad.so", "--jobs", str(jobs))
    count = re.findall(rf"^\[1\] .*: (\d+) probe regressions vs {ref}\b", said, re.M)
    if count != ["0"]:
        raise Failed("\n".join(said.splitlines()[-12:]) if count else "no regression count in output")
    return f"0 regressions vs {ref}, rebuilt from git"


# -----------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-ref", default="main")
    ap.add_argument("--allow-busy-load", choices=("0", "1"), default="0")
    ap.add_argument("--jobs", type=int, default=2, help="CPUs for the heavy steps (default %(default)s)")
    args = ap.parse_args(argv)
    start, allow, jobs = time.monotonic(), args.allow_busy_load == "1", max(args.jobs, 1)
    LOGS.mkdir(parents=True, exist_ok=True)
    # Every child inherits this cap. CPU 0 is left to benchmarks.
    cpus = sorted(os.sched_getaffinity(0) - {0}) or [0]
    os.sched_setaffinity(0, random.sample(cpus, min(jobs, len(cpus))))

    print(f"pre-audit of {ROOT} against {args.base_ref}, JOBS={jobs}, "
          f"loadavg={os.getloadavg()[0]:.2f}", flush=True)
    step(3, "LEDGER.md append-only", ledger, args.base_ref)
    step(3, "no Signed-off-by", signoff, args.base_ref)
    notices(args.base_ref)

    checks = [(2, "pinned c_rtf", rtf, allow),
              (1, "clean-room refit", refit),
              (2, "make check", make, "check", "-B"),
              (2, "make check-eval", make, "check-eval"),
              (2, "make size", size),
              (2, "causality", causality),
              *((2, f"probes vs {ref}", probes, ref, jobs) for ref in PROBE_BASELINES)]
    if step(2, "host load", load_guard, allow):
        for check in checks:
            print(f"[{check[0]}] ...  {check[1]}", flush=True)
            step(*check)
    else:
        for block, name, *_ in checks:
            record(block, "SKIP", name, "not run: host too busy")

    print("\n=== pre-audit summary")
    for block, title in ((1, "clean-room refit"), (2, "verification and RTF"), (3, "git hygiene")):
        print(f"{block}. {title}")
        for b, status, name, detail in results:
            if b == block:
                first = detail.split("\n")[0]
                print(f"   {status:4s} {name}" + (f": {first}" if first else ""))
    bad = [name for _, status, name, _ in results if status in ("FAIL", "SKIP")]
    if any("ALLOWED by" in detail for *_, detail in results):
        banner(f"WARNING: busy host, loadavg above {LOAD_LIMIT} was allowed: c_rtf is not a clean figure")
    if any(name == "tests/ changed" for _, _, name, _ in results):
        banner(TESTS_NOTICE)
    print(f"pre-audit: {'FAIL (' + ', '.join(bad) + ')' if bad else 'PASS'} "
          f"in {time.monotonic() - start:.0f} s")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
