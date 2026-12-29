#!/usr/bin/env python3
"""DSM check: a file in src/lK may include only its own header (lK/foo.c ->
lK/foo.h) and headers from src/lJ with J < K; only l6 may include code_vad.h.
Edges only ever go down, so the graph cannot contain a cycle.
Usage: check_dsm.py [repo_root]"""
import re
import sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent.parent).resolve()
src, pub = root / "src", root / "include"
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


errors, edges = [], 0
files = sorted(p for d in (src, pub) for p in d.rglob("*") if p.is_file())
for f in files:
    where = f.relative_to(root)
    if f.is_relative_to(src) and layer(f) is None:
        errors.append(f"{where}: not inside src/l0..src/l6")
        continue
    for quoted, angled, other in INCLUDE.findall(COMMENT.sub(" ", f.read_text())):
        dirs = ([f.parent] if quoted else []) + [src, pub]
        name = quoted or angled
        target = next(((d / name).resolve() for d in dirs if name and (d / name).is_file()), None)
        if target:
            edges += 1
            why = violation(f, target)
        else:  # system headers are fine; anything else unresolved is not
            why = "unresolved include" if quoted or other else None
        if why:
            errors.append(f"{where}: {why} ({name or other})")

if not files:
    errors.append(f"no sources under {root}")
print("\n".join(errors) if errors else f"DSM OK: {len(files)} files, {edges} local includes")
sys.exit(1 if errors else 0)
