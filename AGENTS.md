# code-vad

Streaming 16 kHz voice activity detector in pure C99 DSP. ABI: `include/code_vad.h`.

## Commands
- `make check`: DSM check + negative control, ASan/UBSan and zero-alloc invariants, regression tests, release size.
- `eval/setup_venv.sh`: build `.venv` with the baseline VADs.
- `make size && .venv/bin/python eval/smoke_baselines.py`: baseline smoke test.
- `.venv/bin/python eval/cv_dev.py --candidate build/libcode_vad.so`: grouped 5-fold
  CV on dev against the frozen baseline (`eval/cv_folds.json`, `eval/cv_baseline.json`).

## Rules
- **Pure DSP.** No neural network or LLM anywhere in `src/`. Neural VADs (Silero,
  TEN) live only in `.venv`, as comparators.
- **Strict lower-triangular DSM**, `L0 -> L1 -> L2 -> L3 -> L4 -> L5 -> L6`
  (`src/l0`..`src/l6`). A file includes only its own header and lower layers, so
  never a sibling in the same layer: zero L2-to-L2 coupling. Only `l6` includes
  `code_vad.h`. `make check-dsm` enforces this.
  - l0 types/FFT/math, l1 front-end, l2 independent features (pitch, spectral),
    l3 adaptive state (`noise_floor`, `context`), l4 pure frame scorer,
    l5 temporal state machine, l6 C ABI.
  - The two l3 files do not include each other; each consumes only l0-l2, and
    l6 passes the likelihood ratio from one to the other.
- **Anti-tamper firewall.** `/home/beining/data/vad-bench` is external and
  read-only once frozen. Verify its SHA-256 before every eval. The `holdout`
  split is locked: never tune or iterate on it.
- **`LEDGER.md` is append-only.** Judge changes strictly by hard scoreboard
  deltas. No hype, no cheerleading.
- **Minimal testing.** The 5 hard invariants (streaming parity, finite outputs,
  no heap in `push_frame`, ASan+UBSan, DSM), plus regression tests only for
  failures actually observed.
- Every 4-5 accepted hill-climb steps: 2/3 fat-trim + leave-one-feature-out ablation.
- **Never `git push`. Never add `Signed-off-by:`.**
- Set `ORT_DISABLE_TELEMETRY=1` before importing `onnxruntime`: its Linux build
  sends telemetry to Microsoft by default.
