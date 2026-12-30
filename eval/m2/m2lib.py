"""Shared loading for the M2 prototypes. dev only."""
import subprocess, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cues as cu, cv_dev as cv, eval_vad as ev
import numpy as np
ROOT = ev.ROOT
RAW = ROOT / "build/raw_dump"
SCAL = ["llr", "gap", "voicing", "lag", "glide", "held", "flux", "persist", "conc"]

def build_raw():
    srcs = [str(p) for p in sorted((ROOT / "src").glob("l[0-5]/*.c"))]
    subprocess.run(["cc", "-std=c99", "-O3", "-Iinclude", "-Isrc", "eval/m2/raw_dump.c", *srcs, "-o", str(RAW), "-lm"], cwd=ROOT, check=True)

def raw(wave):
    o = np.frombuffer(subprocess.run([RAW], input=np.asarray(wave).astype("<i2").tobytes(), capture_output=True, check=True).stdout, "<f4").reshape(-1, 2 * 257 + 49)
    d = {"X": o[:, :257] + 1j * o[:, 257:514], "band": o[:, 514:534].astype(float), "noise": o[:, 534:554].astype(float)}
    d.update({k: o[:, 554 + j].astype(float) for j, k in enumerate(SCAL)})
    return d

def kind(r):
    if r["category"] == "hard_neg_music_singing": return r["subcategory"].split("_")[0]
    if r["category"] == "hard_neg_non_speech": return "nonspeech"
    return r["category"]

def auc(neg, pos):
    s = np.r_[neg, pos]; y = np.r_[np.zeros(len(neg), bool), np.ones(len(pos), bool)]
    return ev.roc_auc(s, y)
