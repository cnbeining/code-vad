# code-vad

Streaming 16 kHz voice activity detector in pure C99 DSP. ABI: `include/code_vad.h`.

## Commands
- `make check`: DSM check + negative control, ASan/UBSan and zero-alloc invariants, regression tests, release size.
- `eval/setup_venv.sh`: build `.venv` with the baseline VADs.
- `make size && .venv/bin/python eval/smoke_baselines.py`: baseline smoke test.
- `.venv/bin/python eval/cv_dev.py --candidate build/libcode_vad.so`: grouped 5-fold
  CV on dev against the frozen baseline (`eval/cv_folds.json`, `eval/cv_baseline.json`).
- `make pre-audit`: a builder passes this before handing off to the independent audit.
  It refits `src/l4/scorer.c` in a clean room, runs check, check-eval, size, causality,
  the probes and a pinned `bench_rtf`, and checks git hygiene against `BASE_REF`
  (default `main`). It refuses a 1-min loadavg above
  `max(1.5, 0.35 * nproc)` (2.8 on 8 cores) unless `ALLOW_BUSY_LOAD=1`;
  `JOBS` (default 2) caps its CPUs. A worktree needs `.venv` symlinked into it.

## Rules
- **Pure DSP.** No neural network or LLM anywhere in `src/`. Neural VADs (Silero,
  TEN) live only in `.venv`, as comparators.
- **Strict lower-triangular DSM**, `L0 -> L1 -> L2 -> L3 -> L4 -> L5 -> L6`
  (`src/l0`..`src/l6`). A file includes only its own header and lower layers, so
  never a sibling in the same layer: zero L2-to-L2 coupling. Only `l6` includes
  `code_vad.h`. `make check-dsm` enforces this.
  - l0 types/FFT/math, l1 front-end, l2 independent features (pitch, shape,
    spectral), l3 adaptive state (`noise_floor`, `activity`, `context`,
    `texture`), l4 pure frame scorer, l5 temporal state machine, l6 C ABI.
  - The l3 files do not include each other; each consumes only l0-l2, and l6
    passes `noise_floor`'s likelihood ratio to the other three (`activity` also
    gets its SNR and level).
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

## Process & Speed Discipline
1. **Bounded builder sprints.** Cap a builder thread at about 25-30 turns or 30 minutes.
   Before stopping, write a brief `HANDOFF.md` (commit, hard metrics, dead ends ruled
   out, the exact next hypothesis) and start the next sprint in a fresh session. No
   session grows to 60-100+ turns or `x1.py`..`x41.py`.
2. **Speed floor first.** Before any exploration or tuning loop, verify a fast inner
   loop: a feature/emission cache keyed by manifest and code SHA; native C or vectorized
   scoring wherever it gains >10x; a continuous low-DOF optimizer (L-BFGS, Powell)
   instead of manual script sweeps.
3. **Lead-owned internal worktrees.** The lead creates each worktree in
   `.worktrees/<name>` of the main checkout before spawning the worker, and passes
   `--cwd` pointing at it. No `/tmp` sandbox prompts, no base-commit races.
4. **CPU budget and clean benchmarks.** Every worker brief sets `JOBS` (2 with 3-4
   workers running, 6 solo). Run `bench_rtf` pinned to one core (`taskset -c 0`), and
   warn or refuse when the 1-min loadavg is above `max(1.5, 0.35 * nproc)` (2.8 on 8 cores).
5. **Kill superseded tracks at once** on a pivot: no sunk-cost runs.
6. **Standing delegation.** Decide reversible engineering calls without asking (worktree
   layout, eval speedups, temporary PoC datasets, keeping `holdout` locked across
   phases, pruning dead branches). Escalate to the user only to unseal `holdout`, to
   push or release publicly, to waive a hard regression gate, or to change the success
   criteria.
