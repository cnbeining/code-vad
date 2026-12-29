"""Per-frame cues of the shipped C detector on verified dev audio, and the parts
of the detector after them (L4 logit, L5 temporal stage) in numpy, so that a
candidate scorer can be judged on the probability the library would return.
holdout is never opened: only manifest_dev.jsonl is parsed."""
import re
import subprocess

import cv_dev as cv  # imports eval_vad first: thread and telemetry env
import eval_vad as ev

import numpy as np

DUMP = ev.ROOT / "build/dump_cues"


def constants(path):
    """The numeric #defines of a C source: one copy of every constant."""
    text = (ev.ROOT / path).read_text()
    return {k: float(v) for k, v in
            re.findall(r"^#define (\w+) (-?[\d.]+(?:e-?\d+)?)f?\b", text, re.M)}


def cue_names():
    text = (ev.ROOT / "src/l4/scorer.h").read_text()
    names = [n.lower() for n in re.findall(r"^\s+CV_CUE_(\w+),", text, re.M)]
    n = int(subprocess.run([DUMP, "--cues"], capture_output=True, check=True).stdout)
    if n != len(names):
        raise ev.BenchError("build/dump_cues does not match src/l4/scorer.h: run make dump-cues")
    return names


def dump(wave, n_cues):
    """(cues, gate, logit, prob) of one int16 clip."""
    out = subprocess.run([DUMP], input=wave.astype("<i2").tobytes(),
                         capture_output=True, check=True).stdout
    rows = np.frombuffer(out, "<f4").reshape(-1, n_cues + 3).astype(np.float64)
    if len(rows) != len(wave) // ev.HOP:
        raise ev.BenchError("dump_cues returned the wrong number of frames")
    return rows[:, :n_cues], rows[:, n_cues], rows[:, n_cues + 1], rows[:, n_cues + 2]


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


def logistic(z):
    return 1 / (1 + np.exp(-z))


def temporal(logits, gates):
    """L5 on many clips at once: lists of per-clip arrays in, probabilities out.
    In float32 like the C: whether `level` ties with the envelope decides if the
    hold restarts, and in quiet it ties only because log(1 + tiny) rounds to 0."""
    f = np.float32
    c = {k: f(v) for k, v in constants("src/l5/temporal.c").items()}
    one = f(1)
    n = max(len(z) for z in logits)
    score, level = np.zeros((n, len(logits)), f), np.zeros((n, len(logits)), f)
    for i, (z, g) in enumerate(zip(logits, gates)):
        score[:len(z), i] = logistic(z.astype(f))
        level[:len(g), i] = logistic(c["ENV_SLOPE"] * (np.log(one + np.maximum(g.astype(f), f(0)))
                                                       - c["ENV_MID"]))
    env, prob, quiet = (np.zeros(len(logits), f) for _ in range(3))
    out = np.zeros_like(score)
    for t in range(n):
        up = level[t] >= env
        quiet = np.where(up, f(0), quiet + one)
        env = np.where(up, level[t], np.where(quiet > c["ENV_HOLD"],
                                              np.maximum(env * c["ENV_RELEASE"], level[t]), env))
        p = score[t] * (c["ENV_FLOOR"] + (one - c["ENV_FLOOR"]) * env)
        prob = prob + np.where(p > prob, c["ATTACK"], c["RELEASE"]) * (p - prob)
        out[t] = prob
    return [out[:len(z), i].astype(np.float64) for i, z in enumerate(logits)]
