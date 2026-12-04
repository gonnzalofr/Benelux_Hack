# In-Context Neural Corrector

An online, meta-learned Transformer (`benelux_hack.neural_corrector`) that implements the
`bench.Corrector` protocol and learns to correct robot tap errors **purely from the last `K = 16`
taps in context**, rather than memorizing one fixed tablet placement.

## Why In-Context Adaptation Transfers Sim-to-Real

A standard fixed neural policy trained in simulation memorizes the simulator's mount offset,
rotation, and arm calibration — and breaks immediately on real hardware when the iPad is placed
3 mm to the left or nudged during the demo.

Instead, `InContextCorrectorNet` is trained across thousands of **domain-randomized episodes**
(`RandomizedBench` / `EpisodeConfig`) covering:

- **Tablet mounting**: random offset `[-10, +10] mm`, rotation `[-5, +5] deg`, scale `[0.96, 1.04]`.
- **Nonlinear arm error fields**: smooth polar radial + base-gear harmonic errors (`[0.0, 2.0] mm`),
  generalizing `bench_sim.SimTablet.arm_error_mm`.
- **Directional backlash / hysteresis**: `[0.0, 0.8] mm` mechanical lag along the unit approach
  direction `(command - prev_command) / ||command - prev_command||` — an effect that classical
  `AffineCorrector` and `MapCorrector` cannot model.
- **Per-axis tap noise**: `[0.1, 0.7] mm` Gaussian scatter per axis.
- **Mid-episode mechanical bumps**: 1–3 sudden pose shifts (`3–10 mm`, `±4 deg`) per episode.
- **Stray outlier touches**: 0–3% probability of `30–70 mm` glitch touches (plus sub-threshold
  single-tap glitches during training so the attention heads learn bump-vs-outlier discrimination).
- **Optional empirical anchoring**: `EpisodeConfig.from_csv` / `--trials-csv` fits real pose and
  noise statistics from `results/trials.csv` via `bench_fit.fit_sim_config` and mixes perturbed
  empirical episodes into training.

Because every inference call adapts from a live rolling context of `(command, touch)` pairs,
the **design goal** is that weights trained overnight in simulation can transfer to unseen physical
tablet poses and recover from live table bumps without retraining. Only simulation testing has been
completed so far; Dobot hardware validation is still pending.

## Architecture

- **Inputs** (scaled by `POS_SCALE_MM = 100.0` mm and `ERR_SCALE_MM = 10.0` mm):
  - Right-aligned history tensor `(B, K, 7)` (`K = 16`):
    `[cmd_x_norm, cmd_y_norm, err_x_norm, err_y_norm, dcmd_x_norm, dcmd_y_norm, valid_flag]`,
    where `err = touch - command` and `dcmd = command - prev_command`.
  - Query tensor `(B, 2)`: `[target_x_norm, target_y_norm]`.
  - Internally augmented (deterministically in both PyTorch and NumPy) with unit approach vectors
    and query-relative geometry `(cmd_i - target, ||cmd_i - target||)` so attention has direct
    linear access to backlash direction and local spatial proximity.
- **Backbone**: 3-layer Pre-LN Transformer encoder (`d_model = 128`, `nhead = 4`, `d_ff = 256`,
  tanh-approximate GELU for exact NumPy parity, ~411k parameters, ~1.6 MB float32).
- **Heads** (read from the final normalized query token):
  - `correction_head`: 2-layer MLP predicting `correction_mm = (dx, dy)` such that
    `command = target + correction_mm` (trained with Smooth L1 / Huber loss against the exact
    fixed-point inverse `c* - target`, upweighting post-bump recovery steps).
  - `bump_head`: auxiliary binary logit predicting whether a bump occurred on the most recent
    history tap (trained with weighted BCE loss to sharpen 1-tap bump detection).
- **Safety guards**: `NeuralCorrector` enforces the exact same limits as `AffineCorrector` and
  `MapCorrector` (`max_correction_mm = 15.0`, `max_outlier_mm = 25.0`, plus non-finite guards).
- **Portable pure-NumPy inference**: `export_weights_npz()` writes a self-describing `.npz` file
  that `NeuralCorrector.from_npz()` executes in `< 1 ms` per tap on CPU using only NumPy (no
  PyTorch startup or GPU required on the demo laptop, matching PyTorch outputs to `< 1e-4` mm).

## Requirements

- **Pure-Python simulator & protocol (`EpisodeConfig`, `RandomizedBench`, `NeuralCorrector` with a
  custom predictor)**: Python 3.12+ standard library only.
- **Portable CPU inference (`.npz` weights)**: `numpy` (no PyTorch or GPU required on the demo
  laptop).
- **Training (`scripts/train_neural_corrector.py`) & `.pt` checkpoints**: `torch` + `numpy`
  (plus `huggingface_hub` only if uploading with `--push-hf`).

## Validation / Selection Benchmark Suites (Seeds Disjoint From Training)

At every `--eval-every` checkpoint, `scripts/train_neural_corrector.py` evaluates the **in-memory
PyTorch model** (batched inference verified in `tests/test_neural_corrector.py` to match the
pure-NumPy `NeuralCorrector` within `< 1e-4` mm) head-to-head against `NoCorrection`,
`MeanOffsetCorrector`, `AffineCorrector`, and `MapCorrector` on **3 fixed validation/selection
suites** (50 episodes each, `seed = 10_000..10_049`, 80 taps per episode, disjoint from training RNG
streams and used to select `best.pt`/`best.npz`):

1. **`standard_sim`**: Exact `bench_sim.SimTablet(seed=s)` with a bump at tap 40.
2. **`nonlinear_backlash`**: Strong nonlinear arm field (`1.4 mm`) + `0.5 mm` directional backlash
   + randomized mount pose + 2 bumps (taps 30 and 55).
3. **`outlier_stress`**: Standard pose/nonlinearity + bump at tap 40 + 3% stray `40–60 mm` palm
   touches. The corrupted touch is passed to `corrector.update(command, touch)` while error is
   scored at the physical stylus landing so outlier rejection is measured cleanly.

On every evaluation, `<out>/eval_log.csv` logs `step`, `elapsed_s`, `train_loss`, `lr`,
`composite_mean_mm`, per-suite neural `mean_mm`, `final_mm`, and `taps_to_1mm`, and `is_best`.
Whenever the 3-suite composite mean error improves, the trainer stages and commits `<out>/best.pt`,
portable pure-NumPy weights `<out>/best.npz`, and `<out>/best_summary.json` together. See
`<out>/best_summary.json` for the full best-checkpoint breakdown (`start`, `pre_bump`,
`post_bump_peak`, `recovered_frac`, and all 4 classical baselines).

## Running All-Night Training on `sim-l4`

`scripts/train_neural_corrector.py` uses vectorized GPU episode generation with BF16 autocast
(`< 3 GB` VRAM on an NVIDIA L4) and caps CPU threads with `--threads 4` so it runs cleanly
alongside single-CPU simulation jobs such as `overnight_sim.py` without starving them.

```bash
# Quick CPU/GPU smoke check (10 steps, tiny eval)
python scripts/train_neural_corrector.py \
  --max-steps 10 --batch-size 16 --eval-every 10 --eval-episodes 4 \
  --out results/neural_smoke

# Unattended all-night L4 training (14 hours, 8,192 taps/step, safe CPU thread cap)
python scripts/train_neural_corrector.py \
  --hours 14.0 --batch-size 128 --episode-steps 64 --eval-every 200 \
  --threads 4 --out results/neural_corrector

# Resume cleanly after a restart (picks up results/neural_corrector/latest.pt)
python scripts/train_neural_corrector.py \
  --hours 14.0 --batch-size 128 --threads 4 --resume \
  --out results/neural_corrector

# Optional: anchor 25% of training episodes to real hardware logs
python scripts/train_neural_corrector.py \
  --hours 14.0 --trials-csv results/trials.csv --empirical-mix 0.25 \
  --threads 4 --out results/neural_corrector
```

Outputs are written under `results/neural_corrector/` (gitignored):

- `best_pointer.json` + `generations/step_<N>_<id>/`: authoritative atomic generation pointer and
  SHA-256-verified artifact bundle (`best.pt`, `best.npz`, `best_summary.json`), committed in one
  rename so interrupted exports never mix generations. After an interrupted run, resolve and load
  the weights directly from the generation directory named by `best_pointer.json` (or resume
  cleanly to re-sync).
- `best.npz`, `best.pt`, `best_summary.json`: top-level convenience copies refreshed after
  `best_pointer.json` switches (~1.6 MB for `.npz`); these convenience copies may lag behind the
  active generation if training stops right after the pointer switch.
- `latest.pt`: most recent checkpoint for `--resume`.
- `eval_log.csv`: flushed per-checkpoint learning curve across all 3 validation/selection suites.

**Never commit `.pt` or `.npz` checkpoints to git** (`REVIEW.md` rule 2). Share trained weights
via the Hugging Face Hub (opt-in only, using credentials from `HF_TOKEN` or `hf auth login`).
Replace `your-org/your-model` with your Hugging Face model repository ID; upload verifies
`best_pointer.json` and all SHA-256 digests, commits the full generation atomically, and is skipped
if training is interrupted with Ctrl+C:

```bash
# Train and publish on clean completion
python scripts/train_neural_corrector.py \
  --hours 14.0 --out results/neural_corrector \
  --hf-repo your-org/your-model --push-hf

# Or publish an already-trained, verified generation without running training
python scripts/train_neural_corrector.py \
  --upload-only --out results/neural_corrector \
  --hf-repo your-org/your-model
```

## Running Through `scripts/run_tap_bench.py`

Pass `--corrector neural --weights <path>` directly to `scripts/run_tap_bench.py` (works with both
pure-NumPy `.npz` and PyTorch `.pt` checkpoints). `run_tap_bench.py` forwards `--max-correction-mm`
(default `15 mm`) and `--max-outlier-mm` (default `25 mm`) into `NeuralCorrector`, validates and
preloads the weights before opening the arm, and enforces `isfinite()` guards on inputs, loaded
weights, and predicted commands (`REVIEW.md` rule 3):

```bash
# Simulated bench (no hardware)
python scripts/run_tap_bench.py --tapper sim --corrector neural \
  --weights results/neural_corrector/best.npz --trials 60 --bump-at 30

# Real Dobot (after DOBOT_TABLET_Z check; add --calibrate on first run)
python scripts/run_tap_bench.py --tapper dobot --corrector neural \
  --weights results/neural_corrector/best.npz --trials 40 --calibrate --yes
```

## Loading Trained Weights on the Demo Laptop

Drop `best.npz` (or `best.pt`) straight into any `bench.run_trial` loop — no GPU or PyTorch
required for `.npz` (after an interrupted training run, prefer the `best.npz` inside the verified
generation directory named by `best_pointer.json` rather than the top-level convenience copy).

The runnable example below is **simulation-only** (`SimTablet` + `TrialLog`). Before connecting a
real hardware callback (`REVIEW.md` rule 3):

- Check **both** workspace bounds and joint limits inside `tap_fn` before sending any motion
  command (`bench.run_trial` performs no bounds checks, and `DobotArm.tap()` only checks Cartesian
  workspace bounds, not joint limits).
- Wrap the **entire trial session** while torque/hardware is enabled (including time between
  `tap_fn` calls and neural inference) in a hardware context manager (such as
  `with DobotArm.from_config() as arm:`) or a `try/finally` block that disables torque or returns
  the arm to rest on Ctrl+C or any exception.

```python
from pathlib import Path

from benelux_hack.bench import TrialLog, run_trial
from benelux_hack.bench_sim import SimTablet, nominal_frame
from benelux_hack.neural_corrector import NeuralCorrector

# Fast pure-NumPy backend (< 1 ms typical on laptop CPU, no torch import).
# After an interrupted run, use the path inside the generation named by best_pointer.json.
corrector = NeuralCorrector.from_npz("results/neural_corrector/best.npz")

# Or load the PyTorch checkpoint directly (CPU or CUDA)
# corrector = NeuralCorrector.from_pt("results/neural_corrector/best.pt", device="cpu")

# Simulation-only session example. For hardware, wrap the full trial loop in a session-wide
# context manager (e.g. `with DobotArm.from_config() as arm:`) or try/finally covering all
# time while torque is enabled, and check both workspace bounds and joint limits inside tap_fn.
frame = nominal_frame()
tablet = SimTablet(seed=0)
targets = [(210.0, -30.0), (230.0, 20.0)]

with TrialLog(Path("results/neural_sim_check.csv")) as log:

    def sim_tap_fn(command_mm: tuple[float, float]) -> tuple[float, float]:
        return frame.to_mm(tablet.tap(command_mm))

    for trial_id, target in enumerate(targets):
        error_mm = run_trial(
            trial_id=trial_id, target=target, corrector=corrector, tap=sim_tap_fn, log=log
        )
```

## Pure-NumPy CPU Latency Benchmark

Single-tap wall-clock latency is measured outside `pytest` so shared CI runners do not flake on
CPU scheduling or BLAS thread contention. Run the standalone benchmark on the target demo machine
with single-threaded BLAS configured explicitly:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTHONPATH=src python -m benelux_hack.neural_corrector --runs 200 --max-median-ms 5.0
```

Pass `--npz results/neural_corrector/best.npz` to benchmark a trained export directly.
