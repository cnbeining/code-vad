#!/usr/bin/env python3
"""DSM check: a file in src/lK may include only its own header (lK/foo.c ->
lK/foo.h) and headers from src/lJ with J < K; only l6 may include code_vad.h.
Edges only ever go down, so the graph cannot contain a cycle.

Two passes, because each sees what the other cannot:
  text      every #include in every #if branch, after joining spliced lines
  compiler  `cc -M` with the release compile's CC and flags (DSM_FLAGS, set by
            the Makefile from REL, CPPFLAGS and CFLAGS): whatever really gets
            included, however it is spelled or forced (digraphs, macros, -include)
Usage: check_dsm.py [repo_root]"""
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent.parent).resolve()
src, pub = root / "src", root / "include"
CC = shlex.split(os.environ.get("CC") or "cc")
# Run by hand, without the Makefile, only the standard and INC are known.
FLAGS = shlex.split(os.environ.get("DSM_FLAGS") or "-std=c99 -Iinclude -Isrc")
SPLICE = re.compile(r"\\[ \t]*\r?\n")
COMMENT = re.compile(r"/\*.*?\*/|//[^\n]*", re.S)
INCLUDE = re.compile(r'^[ \t]*#[ \t]*include[ \t]*(?:"([^"\n]+)"|<([^>\n]+)>|(\S.*))', re.M)


def layer(path):
    top = path.relative_to(src).parts[0] if path.is_relative_to(src) else ""
    return int(top[1]) if re.fullmatch(r"l[0-6]", top) else None


def violation(f, t):
    if f.is_relative_to(pub):
        return None if t.is_relative_to(pub) else "public header includes a private one"
    if t == pub / "code_vad.h":
        return None if layer(f) == 6 else "only l6 may include code_vad.h"
    if f.suffix == ".c" and t == f.with_suffix(".h"):
        return None
    if layer(t) is None:
        return "include target is outside the layers"
    return None if layer(t) < layer(f) else f"l{layer(f)} must not include l{layer(t)}"


def dependencies(f):
    """Every file the compiler reads for f, or None if f does not preprocess.
    Transitive, which is safe here: what a lower header includes is lower still."""
    run = subprocess.run([*CC, *FLAGS, "-M", "-MF", "-", "-x", "c", str(f.relative_to(root))],
                         cwd=root, capture_output=True, text=True)
    if run.returncode:
        return None
    rule = run.stdout.replace("\\\n", " ").split("\n", 1)[0]  # -MP appends more rules
    words = re.split(r"(?<!\\)\s+", rule.split(":", 1)[1].strip())
    return [(root / w.replace("\\ ", " ")).resolve() for w in words]


errors, edges, flagged = [], 0, set()
files = sorted(p for d in (src, pub) for p in d.rglob("*") if p.is_file())
for f in files:
    where = f.relative_to(root)
    if f.is_relative_to(src) and layer(f) is None:
        errors.append(f"{where}: not inside src/l0..src/l6")
        continue
    text = COMMENT.sub(" ", SPLICE.sub("", f.read_text()))
    for quoted, angled, other in INCLUDE.findall(text):
        dirs = ([f.parent] if quoted else []) + [src, pub]
        name = quoted or angled
        target = next(((d / name).resolve() for d in dirs if name and (d / name).is_file()), None)
        if target:
            edges += 1
            why = violation(f, target)
            flagged.add((f, target))
        else:  # system headers are fine; anything else unresolved is not
            why = "unresolved include" if quoted or other else None
        if why:
            errors.append(f"{where}: {why} ({name or other})")
    if f.suffix not in (".c", ".h"):
        continue
    deps = dependencies(f)
    if deps is None:
        errors.append(f"{where}: does not preprocess")
        continue
    for t in deps:
        if t != f and t.is_relative_to(root) and (f, t) not in flagged:
            why = violation(f, t)
            if why:
                errors.append(f"{where}: {why} ({t.relative_to(root)}, seen by the compiler)")

if not files:
    errors.append(f"no sources under {root}")
print("\n".join(errors) if errors else f"DSM OK: {len(files)} files, {edges} local includes")
sys.exit(1 if errors else 0)
