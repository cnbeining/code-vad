"""Shared loading for eval/m2. dev only."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cues as cu, cv_dev as cv, eval_vad as ev
import numpy as np
ROOT = ev.ROOT

def kind(r):
    if r["category"] == "hard_neg_music_singing": return r["subcategory"].split("_")[0]
    if r["category"] == "hard_neg_non_speech": return "nonspeech"
    return r["category"]
