"""Verified dev audio with labels and folds, and the #defines of a C source, for
eval/m2. holdout is never opened: only manifest_dev.jsonl is parsed."""
import re

import cv_dev as cv  # imports eval_vad first: thread and telemetry env
import eval_vad as ev

import numpy as np

def constants(path):
    """The numeric #defines of a C source: one copy of every constant."""
    text = (ev.ROOT / path).read_text()
    return {k: float(v) for k, v in
            re.findall(r"^#define (\w+) (-?[\d.]+(?:e-?\d+)?)f?\b", text, re.M)}


class Dev:
    """Dev clips with labels, folds and groups, as cv_dev.py has them. `babble`
    clips are kept apart: nothing is ever fitted on them."""

    def __init__(self, bench=ev.DEFAULT_BENCH):
        bench = ev.Path(bench).resolve()
        sums, self.digest = ev.verify_bench(bench, "manifest_dev.jsonl", ev.collect_pins(None), False)
        everything = ev.load_manifest(bench, sums, "dev")
        self.table = cv.fold_table([r for r in everything if ev.in_headline(r)], self.digest)
        cv.frozen(self.table, cv.FOLDS_FILE, False)
        fold = {c: g["fold"] for g in self.table["groups"] for c in g["clips"]}
        group = {c: j for j, g in enumerate(self.table["groups"]) for c in g["clips"]}
        self.records = [r for r in everything if ev.in_headline(r)]
        self.babble = [r for r in everything if not ev.in_headline(r)]
        self.fold = np.array([fold[r["clip_id"]] for r in self.records])
        self.group = np.array([group[r["clip_id"]] for r in self.records])
        self.waves, self.labels = {}, {}
        for r in everything:
            x = ev.load_wav(ev.read_verified(bench, sums, r["wav_path"]), r)
            n = len(x) // ev.HOP
            self.waves[r["clip_id"]] = x
            self.labels[r["clip_id"]] = (ev.overlap_us(r["speech_us"], n) >= ev.HOP_US // 2,
                                         ev.overlap_us(r["ignore_us"], n) > 0)
