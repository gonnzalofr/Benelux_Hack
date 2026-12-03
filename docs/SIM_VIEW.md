# Visual tap-bench simulator and real-to-sim calibration

Two hardware-free, pure-Python additions to the [tap bench](TAP_BENCH.md):

- **`src/benelux_hack/bench_fit.py`** — fits `SimTablet` parameters from a real `results/trials.csv`
  run so offline simulation and training match the physical Dobot + tablet setup, and models real
  off-glass / workspace misses.
- **`scripts/sim_bench_view.py`** — local HTML5 Canvas visualizer of the top-down Dobot Magician
  2-link planar arm moving, clicking, adapting online, and recovering from live tablet bumps.

No extra packages are required (Python standard library only), and neither module touches any
serial port or Dobot hardware.

## Run the visual simulator

From the repo root:

```bash
python scripts/sim_bench_view.py --open
python scripts/sim_bench_view.py --from-csv results/trials.csv --open
```

Options:

| Flag | Default | Description |
|---|---|---|
| `--host` | `127.0.0.1` | Bind address for the local HTTP server. |
| `--port` | `SIM_VIEW_PORT` or `8070` | Bind port (reads `SIM_VIEW_PORT` from env / `.env`). |
| `--open` | off | Open the simulator page in your default browser on startup. |
| `--from-csv <path>` | none | Fit `SimTablet` (offset, rotation, scale, noise) and `jump_mm` from a logged `trials.csv`. |
| `--corrector` | `affine` | Initial corrector: `affine`, `offset`, or `none`. |
| `--seed` | `0` | Random seed for targets, noise, and bumps. |

### What you see and what you can do

- **Top-down stage:** Dobot Magician base at `(0, 0)` with a schematic 2-link arm smoothly animating
  to each `(command_x, command_y)` and pulsing when clicking the flat tablet rectangle in mm. The
  arm is only a drawing: the real Magician's links move in a vertical plane, so from above it is a
  straight line from the base. The command, touch and workspace numbers are the real ones.
- **Workspace & bounds:** dashed Dobot workspace box (`x in [150, 300]`, `y in [-150, 150]`,
  `reach <= 310 mm`) and a subtle dashed outline showing the physical tablet's shifted/rotated pose.
- **Targets & landings:** green target ring, red click landing dots (with recent trail), error line
  in mm, and a live error sparkline with a `1.0 mm` guide and bump markers.
- **Controls:**
  - **Start / Pause** and **Step 1 Tap** to run continuously or tap-by-tap.
  - **Bump Tablet** calls `SimTablet.bump()` live so you can watch the error spike and the
    `affine` corrector recover in a few taps.
  - **Corrector** (`affine`, `offset`, `none`) and **Reset** to compare correctors on the same seed.
  - **Speed** slider (`0.5x`–`4.0x`).
  - **Click on the tablet** to pick a custom target in mm and watch the arm move there and click.

### JSON API

The page talks to the Python `SimTablet` and `bench.py` correctors over local JSON endpoints:

- `GET /api/state` — full snapshot (stats, tablet geometry, arm pose, history, fitted config).
- `POST /api/step` — run one tap (`{}` for a random target, or `{"target_mm": [x, y]}`).
- `POST /api/bump` — trigger `SimTablet.bump()` (`{"shift_mm": 4.0, "rotation_deg": 1.0}`).
- `POST /api/reset` — reset the run (`{"corrector": "affine", "seed": 0}`).

## Real-to-sim calibration (`bench_fit.py`)

After collecting a real run in `results/trials.csv` (`LOG_COLUMNS` from `bench.py`), fit an
empirical `SimConfig` and `SimTablet` to train or benchmark correctors offline against the real
setup's mounting offset, rotation, scale, and noise:

```python
from benelux_hack.bench import AffineCorrector
from benelux_hack.bench_fit import fit_sim_tablet, recommend_jump_mm, tap_in_bounds

cfg, tablet = fit_sim_tablet("results/trials.csv", seed=0)
print(cfg)  # offset_mm, rotation_deg, scale, noise_mm, residual_rms_mm, n_trials, bumps

jump_mm = recommend_jump_mm(cfg.noise_mm)
corrector = AffineCorrector(centre=(220.0, 0.0), jump_mm=jump_mm)

# Returns touch pixels (x_px, y_px) or None if off-glass or outside Dobot's workspace.
touch_px = tap_in_bounds(tablet, (220.0, 0.0))
```

- `load_trial_pairs(csv_path)` reads valid `(command_mm, touch_mm)` pairs from a `trials.csv` log.
- `fit_sim_config(pairs, jump_mm=2.0)` first splits the log at bumps (`find_bumps`: two taps in a
  row more than `jump_mm` off the current pose, as `AffineCorrector` does), so a run with a bump in
  it is not fitted as one blended pose. The pose (`offset_mm`, `rotation_deg`, `scale`, about the
  `SimTablet` centre `(220, 0)`) comes from the taps after the last bump, i.e. where the tablet is
  now (`pose_trials` of them); `noise_mm` (per-axis 1-sigma) pools the scatter within each stretch,
  so a bump does not inflate it. `bumps` lists the tap indices where a new pose started.
- `recommend_jump_mm(noise_mm)` returns `max(2.0, round(6.5 * noise_mm, 1))` so noisy hardware runs
  do not trigger false bump resets in `AffineCorrector`.
- `tap_in_bounds(tablet, command_mm)` returns `None` when `command_mm` leaves Dobot's default
  workspace (`x in [150, 300]`, `y in [-150, 150]`, `reach <= 310`) or the simulated touch falls
  outside `[0, w] x [0, h]`.
