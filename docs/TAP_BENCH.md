# Tap bench: correction loop and simulator

The learning part of the [project plan](PROJECT_PLAN.md) (role C), runnable today without the arm
or the tablet app. The same code runs on the real bench: only the `tap` function changes.

## Run the simulator

No extra packages (pure Python). From the repo root:

```bash
python scripts/sim_tap_bench.py                     # 200 taps, bump at tap 100, logs results/trials.csv
python scripts/sim_tap_bench.py --delay 0.5         # one tap every 0.5 s, to develop the live chart
python scripts/sim_tap_bench.py --calibrate         # fit the tablet frame from 4 corner taps first
python scripts/sim_tap_bench.py --plot curve.png    # learning-curve PNG (needs matplotlib)
```

Other options: `--trials`, `--bump-at`, `--bump-mm`, `--bump-deg`, `--seed`, `--log` (which
corrector goes to the CSV: `affine`, `offset` or `none`) and `--out`. `results/` is gitignored.

`results/trials.csv` has the plan's columns: `trial_id, target_x_mm, target_y_mm, command_x_mm,
command_y_mm, touch_x_mm, touch_y_mm, error_mm, time` (Unix seconds). Each row is flushed as soon as
the tap is done, so a chart can re-read the file live.

## How the code is laid out

- `src/benelux_hack/bench.py`: hardware-free core.
  - `TabletFrame`: tablet px <-> arm mm, an affine map. Affine is enough because the screen and
    the arm's tapping plane are both flat: the map is rotation + translation + pixel pitch + the
    axis flip. `calibrate()` taps near the 4 corners and fits it by least squares.
  - Correctors: `NoCorrection` (baseline), `MeanOffsetCorrector` (moving average of the offset) and
    `AffineCorrector` (the one to use, below).
  - `TrialLog` writes `results/trials.csv`; `run_trial()` is one tap: command, tap, learn, log.
- `src/benelux_hack/bench_sim.py`: `SimTablet`, a 10.1" tablet (1920 x 1200 px, 218 x 136 mm)
  centred 220 mm in front of a Dobot-sized arm. A tap lands at the command plus a mounting error
  (3.6 mm offset, 1.5 deg rotation, 1 % scale), a smooth nonlinearity (up to 0.4 mm at the edges)
  and Gaussian noise (0.3 mm per axis). `bump()` shifts it 4 mm in a random direction and turns it
  1 deg. Seeded, so every run repeats.
- `scripts/sim_tap_bench.py`: runs all three correctors on the same targets and bump, prints the
  table below and logs one of them.

## The corrector

`AffineCorrector` keeps an online model of where a tap lands: `touch = command + G (command -
centre) / 100 mm + h`, which covers offset (`h`), rotation and scale (`G`). Every tap updates it with
recursive least squares with a forgetting factor of 0.95 (a memory of about 20 taps, so it follows
slow drift). The command it sends is the inverse of the model, the point that lands on the target.
When a tap misses the model's prediction by more than 2 mm (about 7 sigma of the tap noise), the
setup has moved: it resets the RLS covariance, so the next 2-3 taps re-learn the new pose instead of
being averaged against the old one. Without that reset, recovery took about 27 taps at 0.95
(13 at 0.9), averaged over 30 seeds.

## Measured in sim

`python scripts/sim_tap_bench.py` (seed 0, nominal frame, bump at tap 100). Mean error in mm:
start = taps 0-9, pre-bump = the 20 taps before it, post-bump peak = worst of the 5 taps after it,
taps to <1 mm = taps after the bump until the next 5 average under 1 mm, final = last 20.

| corrector | start | pre-bump | post-bump peak | taps to <1 mm | final |
|---|---|---|---|---|---|
| none | 4.22 | 3.67 | 4.58 | never | 2.13 |
| offset | 2.67 | 1.74 | 5.14 | never | 2.32 |
| **affine** | 1.41 | **0.35** | 4.66 | **2** | **0.48** |

Averaged over 30 seeds, affine: start 1.34, pre-bump 0.42, post-bump peak 3.98, recovers in 2.3
taps, final 0.40. The noise alone gives about 0.38 mm (0.3 mm per axis), so that is the floor. The
mean-offset corrector cannot remove a rotation: 1.5 deg is up to 3 mm at the screen corners.

With `--calibrate` the 4-corner fit absorbs the mounting error, so every corrector starts at about
0.5 mm and only the bump shows a difference (affine back under 1 mm in 3 taps, offset in 91, none
never).

**For the demo:** if the frame is calibrated right before the demo, the start of the chart is flat
and the story is the bump. To also show learning from the start, calibrate earlier (or with the
plan's deliberate fake offset) so the first taps are a few mm off.

## On the real bench

Swap the simulated tap for the real one; the rest stays:

```python
frame = calibrate(tap_px, guess_frame)  # tap_px(mm) moves the arm, returns the touch px
corrector = AffineCorrector(centre=frame.to_mm((w / 2, h / 2)))
with TrialLog() as log:
    for trial_id, target_px in enumerate(targets_px):
        target = frame.to_mm(target_px)
        run_trial(trial_id, target, corrector, lambda mm: frame.to_mm(tap_px(mm)), log)
```

`jump_mm` (2 mm) assumes taps repeat within about 0.3 mm. If the real stylus is noisier, raise it,
or every noisy tap restarts the learning.

## Live tablet and arm loop

1. Copy `.env.example` to `.env`. Set `APP_URL` if the server is not at its default local URL, and
   set the Dobot port and tablet height as described in [docs/DOBOT.md](DOBOT.md).
2. Start the server with `python app/server.py`. Open the server page on the tablet using the laptop's
   address on the shared Wi-Fi. Leave the page open and turn off **finger mode** while the robot runs.
3. Secure the tablet flat in the Dobot workspace, roughly centered 220 mm in front of the base and
   aligned with the nominal tablet frame; calibration refines that initial estimate.
4. Calibrate the real bench and run trials:

   ```bash
   python scripts/run_bench.py --calibrate --trials 100 --corrector affine --yes
   ```

   Calibration displays four corner targets, waits for each tablet touch, and saves the fitted frame
   to `results/tablet_frame.json`. Later runs can omit `--calibrate` and reuse that frame. Use
   `--corrector none`, `offset` or `affine`; each completed trial is appended to
   `results/trials.csv`. If the tablet orientation or browser viewport changes, calibrate again.
   Real-arm mode always requires `--yes`; Ctrl+C exits through `DobotArm`'s context manager.

To run the same app path without moving hardware, start `python app/server.py` and run:

```bash
python scripts/run_bench.py --sim --calibrate --trials 10 --corrector affine
```

`SimTablet` generates each touch, and the script posts it to `/api/tap` in the tablet page's format;
the client then reads it back through `/api/taps`. The app's optional normalized target override is
used only to display the four calibration corners; ordinary trials still use each photo's grab point.
