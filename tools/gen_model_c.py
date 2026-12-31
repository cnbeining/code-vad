#!/usr/bin/env python3
"""Generate src/l0/model.h and src/l0/model.c, the AVA head's tables, from an
exported_model.json. Deterministic: the same JSON gives the same bytes.

    python3 tools/gen_model_c.py exported_model.json          # write src/l0/model.{h,c}
    python3 tools/gen_model_c.py exported_model.json --check  # exit 1 if they differ
    python3 tools/gen_model_c.py --extract out.json           # the shipped tables as JSON

--extract, then generating from what it wrote, must reproduce src/l0/model.{h,c}
byte for byte (the round trip).

Schema (JSON numbers; floats are rounded to float32, and the bf16 fields to bf16
by round-half-away on the float32 bits, as the fitting scripts do):
  feat       [NU] int     view index (0..294) of each normalised input z[i]; the
                          first len(m2_w[0]) are M2's inputs, the rest only U3's.
                          Each of the two runs is stored sorted (M2's columns,
                          norm_* and v_idx permuted to match), as uint8 steps
                          from 0 at the start of each run; uint16 if a step > 255
  norm_mu    [NU] bf16    z[i] = (view[feat[i]] - norm_mu[i]) * norm_isd[i]
  norm_isd   [NU] bf16
  prior_raw  [59] bf16    start values of the cue EMAs (l3/views.c)
  prior_jit  [59] bf16    start values of the jitter EMAs
  m2_w       [K][N] int8  M2 subclass rows over z[0..N-1]
  m2_b, m2_s [K] float    h[k] = m2_b[k] + m2_s[k] * (m2_w[k] . z)
  m2_ks      int          the first m2_ks subclasses are speech:
                          logit = lse(h[:ks]) - lse(h[ks:])
  m5_w       [9] int8     context combiner over the logit's 9 context values
  m5_b, m5_s float        out = m5_b + m5_s * sum m5_w[i] (c[i] - m5_mu[i]) m5_isd[i]
  m5_mu      [9] bf16
  m5_isd     [9] bf16
  v_w        [2][n] int8  U3 detectors (singing, laughter)
  v_idx      [n] or [2][n] int  positions in z (not view indices) each detector reads
  v_b, v_s   [2] float    x[k] = v_b[k] + v_s[k] * (v_w[k] . z[v_idx])
  u3_th      [2] or [3] float  penalty = th[2] - sum min(th[k] softplus(x[k]), 8);
                          th[2] is 0 when only two are given
  ramp_t0    int >= 0     the veto is off for the first ramp_t0 active frames...
  ramp_len   int >= 1     ...and reaches full strength ramp_len frames later
Optional, with the Stage 3G values as defaults:
  prior      float        train speech prior (start of the logit context)
  k0         int          EMA warm-up: rate max(a, 1 / (t + 1 + k0))
"""
import argparse
import hashlib
import json
import re
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
H, C = ROOT / "src/l0/model.h", ROOT / "src/l0/model.c"
CUES, FEATS, CTX = 59, 295, 9
DEFAULTS = {"prior": 5.246228956e-01, "k0": 30}
BF16 = ("norm_mu", "norm_isd", "prior_raw", "prior_jit", "m5_mu", "m5_isd")


def f32(x):
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def bf16_bits(x):
    u = struct.unpack("<I", struct.pack("<f", float(x)))[0]
    return ((u + 0x8000) & 0xFFFF0000) >> 16


def bf16_float(h):
    return struct.unpack("<f", struct.pack("<I", int(h) << 16))[0]


def flit(x):
    return f"{f32(x):.9e}f"


def int8s(rows, name):
    for r in rows:
        for v in r:
            if not (isinstance(v, int) and -128 <= v <= 127):
                raise SystemExit(f"{name}: {v!r} is not an int8")


def emit(m):
    """The model dict -> (model.h, model.c) text. Validates shapes on the way."""
    def need(cond, msg):
        if not cond:
            raise SystemExit("exported_model.json: " + msg)

    nu, feat = len(m["feat"]), [int(v) for v in m["feat"]]
    need(1 <= nu <= 256, f"feat has {nu} entries, the head supports 1..256")
    need(all(0 <= v < FEATS for v in feat), f"feat values must be view indices 0..{FEATS - 1}")
    need(len(set(feat)) == nu, "feat has repeats")
    for k in ("norm_mu", "norm_isd"):
        need(len(m[k]) == nu, f"{k} must have len(feat) = {nu} entries")
    for k in ("prior_raw", "prior_jit"):
        need(len(m[k]) == CUES, f"{k} must have {CUES} entries")
    m2w = m["m2_w"]
    K, N, ks = len(m2w), len(m2w[0]), int(m["m2_ks"])
    need(all(len(r) == N for r in m2w) and N <= nu, f"m2_w rows must all have N <= {nu} entries")
    need(len(m["m2_b"]) == K and len(m["m2_s"]) == K, "m2_b and m2_s need one entry per m2_w row")
    need(1 <= ks < K, "m2_ks must leave at least one subclass on each side")
    int8s(m2w, "m2_w")
    need(len(m["m5_w"]) == CTX and len(m["m5_mu"]) == CTX and len(m["m5_isd"]) == CTX,
         f"m5_w, m5_mu and m5_isd need {CTX} entries (l3/logit_ctx.h)")
    int8s([m["m5_w"]], "m5_w")
    vw, vidx = m["v_w"], m["v_idx"]
    need(len(vw) == 2 and len(vw[0]) == len(vw[1]), "v_w must be two rows of equal length")
    n = len(vw[0])
    int8s(vw, "v_w")
    rows = vidx if vidx and isinstance(vidx[0], list) else [vidx]
    need(len(rows) in (1, 2) and all(len(r) == n for r in rows), f"v_idx must be [{n}] or [2][{n}]")
    need(all(0 <= int(v) < nu for r in rows for v in r), f"v_idx values are positions in z: 0..{nu - 1}")
    need(len(m["v_b"]) == 2 and len(m["v_s"]) == 2, "v_b and v_s need 2 entries")
    th = list(m["u3_th"])
    need(len(th) in (2, 3), "u3_th needs 2 or 3 entries")
    t0, ln = int(m["ramp_t0"]), int(m["ramp_len"])
    need(t0 >= 0 and ln >= 1, "ramp_t0 >= 0 and ramp_len >= 1")
    prior, k0 = float(m.get("prior", DEFAULTS["prior"])), int(m.get("k0", DEFAULTS["k0"]))
    need(0.0 < prior < 1.0 and k0 >= 0, "prior must be in (0, 1), k0 >= 0")

    # Sort each run; z positions move with their view, so the model is unchanged.
    order = sorted(range(N), key=lambda i: feat[i]) + sorted(range(N, nu), key=lambda i: feat[i])
    if order != list(range(nu)):
        where = {old: new for new, old in enumerate(order)}
        feat = [feat[i] for i in order]
        m = dict(m, norm_mu=[m["norm_mu"][i] for i in order], norm_isd=[m["norm_isd"][i] for i in order])
        m2w = [[r[i] for i in order[:N]] for r in m2w]
        rows = [[where[int(v)] for v in r] for r in rows]
    d = [b - (a if i != N else 0) for i, (a, b) in enumerate(zip([0] + feat, feat))]
    delta = all(0 <= v <= 255 for v in d)
    feat_t, feat_v = ("uint8_t", d) if delta else ("uint16_t", feat)

    ints = lambda v: "{" + ",".join(str(int(x)) for x in v) + "}"
    flts = lambda v: "{" + ",".join(flit(x) for x in v) + "}"
    b16 = lambda v: "{" + ",".join(str(bf16_bits(x)) for x in v) + "}"
    rows_i = lambda R: "{" + ",".join(ints(r) for r in R) + "}"

    decl = [
        ("const uint16_t", "cv_norm_mu", "[CV_NU]", b16(m["norm_mu"])),
        ("const uint16_t", "cv_norm_isd", "[CV_NU]", b16(m["norm_isd"])),
        (f"const {feat_t}", "cv_feat", "[CV_NU]", ints(feat_v)),
        ("const uint16_t", "cv_prior_raw", "[CV_HD_CUES]", b16(m["prior_raw"])),
        ("const uint16_t", "cv_prior_jit", "[CV_HD_CUES]", b16(m["prior_jit"])),
        ("const signed char", "cv_m2_w", "[CV_M2_K][CV_M2_N]", rows_i(m2w)),
        ("const float", "cv_m2_b", "[CV_M2_K]", flts(m["m2_b"])),
        ("const float", "cv_m2_s", "[CV_M2_K]", flts(m["m2_s"])),
        ("const signed char", "cv_m5_w", "[CV_M5_N]", ints(m["m5_w"])),
        ("const uint16_t", "cv_m5_mu", "[CV_M5_N]", b16(m["m5_mu"])),
        ("const uint16_t", "cv_m5_isd", "[CV_M5_N]", b16(m["m5_isd"])),
        ("const signed char", "cv_v_w", "[2][CV_V_N]", rows_i(vw)),
        ("const cv_idx", "cv_v_idx", "[CV_V_ROWS][CV_V_N]", rows_i(rows)),
        ("const float", "cv_v_b", "[2]", flts(m["v_b"])),
        ("const float", "cv_v_s", "[2]", flts(m["v_s"])),
        ("const float", "cv_u3_th", "[2]", flts(th[:2])),
    ]
    h = [
        "/* Generated by tools/gen_model_c.py from exported_model.json: do not edit. */",
        "#ifndef CV_L0_MODEL_H",
        "#define CV_L0_MODEL_H",
        "#include <stdint.h>",
        "",
        f"#define CV_HD_CUES {CUES} /* cues the views see: 32 base + 28 STM, less one duplicate */",
        f"#define CV_HD_FEATS {FEATS} /* views: raw, 0.1, 0.5, 1.5 s means, jitter */",
        f"#define CV_K0 {k0}",
        f"#define CV_PRIOR {flit(prior)}",
        f"#define CV_NU {nu} /* normalised inputs: M2's, then U3's extra ones */",
        f"#define CV_FEAT_DELTA {int(delta)} /* 1: cv_feat holds steps, from 0 again at CV_M2_N */",
        f"#define CV_M2_K {K}",
        f"#define CV_M2_KS {ks} /* the first CV_M2_KS subclasses are speech */",
        f"#define CV_M2_N {N}",
        f"#define CV_M5_N {CTX}",
        f"#define CV_M5_B {flit(m['m5_b'])}",
        f"#define CV_M5_S {flit(m['m5_s'])}",
        f"#define CV_V_N {n}",
        f"#define CV_V_ROWS {len(rows)} /* 1: both U3 detectors read the same inputs */",
        f"#define CV_U3_BIAS {flit(th[2] if len(th) == 3 else 0.0)}",
        f"#define CV_RAMP_T0 {t0} /* U3 veto off for this many active frames... */",
        f"#define CV_RAMP_LEN {ln} /* ...then full after this many more */",
        "",
        "typedef uint8_t cv_idx;",
    ] + [f"extern {t} {nm}{dim};" for t, nm, dim, _ in decl] + ["#endif", ""]
    c = ['#include "l0/model.h"', ""] + [wrap(f"{t} {nm}{dim} = {v};") for t, nm, dim, v in decl] + [""]
    return "\n".join(h), "\n".join(c)


def wrap(line, width=100):
    """Break a long initializer after commas: C99 only promises 4095-character lines."""
    out, cur = [], ""
    for tok in re.split(r"(?<=,)", line):
        if cur and len(cur) + len(tok) > width:
            out.append(cur)
            cur = "    "
        cur += tok
    return "\n".join(out + [cur])


def extract():
    """src/l0/model.{h,c} -> the model dict (the inverse of emit)."""
    h, c = H.read_text(), C.read_text()
    define = lambda k: re.search(rf"^#define {k} (\S+)", h, re.M).group(1).rstrip("f")

    def arr(name):
        body = re.search(rf"\b{name}(?:\[\w+\])+ = (\{{.*?\}});$", c, re.M | re.S).group(1)
        body = re.sub(r"\s+", "", body)
        return json.loads(re.sub(r"(\d)f\b", r"\1", body.replace("{", "[").replace("}", "]")))

    fd, n2 = arr("cv_feat"), int(define("CV_M2_N"))
    if int(define("CV_FEAT_DELTA")):
        feat = [sum(fd[:i + 1]) for i in range(min(n2, len(fd)))]
        feat += [sum(fd[n2:i + 1]) for i in range(n2, len(fd))]
    else:
        feat = fd
    u = lambda v: [bf16_float(x) for x in v]
    th = arr("cv_u3_th") + [float(define("CV_U3_BIAS"))]
    vidx = arr("cv_v_idx")
    return {
        "feat": feat, "norm_mu": u(arr("cv_norm_mu")), "norm_isd": u(arr("cv_norm_isd")),
        "prior_raw": u(arr("cv_prior_raw")), "prior_jit": u(arr("cv_prior_jit")),
        "m2_w": arr("cv_m2_w"), "m2_b": arr("cv_m2_b"), "m2_s": arr("cv_m2_s"),
        "m2_ks": int(define("CV_M2_KS")),
        "m5_w": arr("cv_m5_w"), "m5_b": float(define("CV_M5_B")), "m5_s": float(define("CV_M5_S")),
        "m5_mu": u(arr("cv_m5_mu")), "m5_isd": u(arr("cv_m5_isd")),
        "v_w": arr("cv_v_w"), "v_idx": vidx[0] if len(vidx) == 1 else vidx,
        "v_b": arr("cv_v_b"), "v_s": arr("cv_v_s"), "u3_th": th if th[2] != 0.0 else th[:2],
        "ramp_t0": int(define("CV_RAMP_T0")), "ramp_len": int(define("CV_RAMP_LEN")),
        "prior": float(define("CV_PRIOR")), "k0": int(define("CV_K0")),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", nargs="?", help="exported_model.json")
    ap.add_argument("--check", action="store_true", help="compare with src/l0 instead of writing")
    ap.add_argument("--extract", metavar="OUT", help="write the shipped tables as JSON to OUT")
    ap.add_argument("--out-dir", type=Path, help="write model.{h,c} here instead of src/l0")
    a = ap.parse_args()
    if a.extract:
        Path(a.extract).write_text(json.dumps(extract(), indent=1) + "\n")
        return 0
    if not a.model:
        ap.error("give exported_model.json, or --extract")
    raw = Path(a.model).read_bytes()
    m = json.loads(raw)
    missing = [k for k in ("feat", "norm_mu", "norm_isd", "prior_raw", "prior_jit", "m2_w", "m2_b",
                           "m2_s", "m2_ks", "m5_w", "m5_b", "m5_s", "m5_mu", "m5_isd", "v_w", "v_idx",
                           "v_b", "v_s", "u3_th", "ramp_t0", "ramp_len") if k not in m]
    if missing:
        raise SystemExit(f"{a.model}: missing {', '.join(missing)}")
    for k, v in DEFAULTS.items():
        if k not in m:
            print(f"note: {k} not given, using the Stage 3G value {v}", file=sys.stderr)
    h, c = emit(m)
    hp, cp = (a.out_dir / "model.h", a.out_dir / "model.c") if a.out_dir else (H, C)
    if a.check:
        same = hp.read_text() == h and cp.read_text() == c
        print(("same as " if same else "DIFFERS from ") + f"{hp} and {cp}")
        return 0 if same else 1
    hp.write_text(h)
    cp.write_text(c)
    print(f"wrote {hp} and {cp} from {a.model} (sha256 {hashlib.sha256(raw).hexdigest()[:12]})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
