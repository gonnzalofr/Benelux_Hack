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
python scripts/sim_tap_bench.py --trials 600 --bump-at 300 --window 50   # the slow learning curve
```

Other options: `--trials`, `--bump-at`, `--bump-mm`, `--bump-deg`, `--seed`, `--log` (which
corrector goes to the CSV: `map` (default), `affine`, `offset` or `none`), `--window` (mean
error per N taps) and `--out`. `results/` is gitignored.

`results/trials.csv` has the plan's columns: `trial_id, target_x_mm, target_y_mm, command_x_mm,
command_y_mm, touch_x_mm, touch_y_mm, error_mm, time` (Unix seconds). Each row is flushed as soon as
the tap is done, so a chart can re-read the file live.

## How the code is laid out

- `src/benelux_hack/bench.py`: hardware-free core.
  - `TabletFrame`: tablet px <-> arm mm, an affine map. Affine is enough because the screen and
    the arm's tapping plane are both flat: the map is rotation + translation + pixel pitch + the
    axis flip. `calibrate()` taps near the 4 corners and fits it by least squares.
  - Correctors: `NoCorrection` (baseline), `MeanOffsetCorrector` (moving average of the offset),
    `AffineCorrector` (fast correction) and `MapCorrector` (fast + slow correction, the one to use;
    both below). `ResidualMap` is the grid the slow correction learns.
  - `TrialLog` writes `results/trials.csv`; `run_trial()` is one tap: command, tap, learn, log.
  - `TabletGeometry`: a screen's pixel grid and pitch, and `.frame()` for the guess of where it
    sits (centred at `TABLET_CENTRE_MM` = 220 mm in front of the base). `IPAD_11` is the demo
    tablet; `real_tablet()` is that iPad with `TABLET_PPI` from env or `.env` if set.
- `src/benelux_hack/bench_sim.py`: `SimTablet`, a 10.1" tablet (1920 x 1200 px, 218 x 136 mm;
  the real bench uses the iPad, see below, the simulator keeps this one so its numbers stay put)
  centred 220 mm in front of a Dobot-sized arm. A tap lands at the command plus a mounting error
  (3.6 mm offset, 1.5 deg rotation, 1 % scale), the arm's own position-dependent error (a smooth
  field of about 1 mm fixed in the arm frame, from link-length and base-gear errors; a bump does not
  change it) and Gaussian noise (0.3 mm per axis). `bump()` shifts it 4 mm in a random direction and turns it
  1 deg. Seeded, so every run repeats.
- `scripts/sim_tap_bench.py`: runs all the correctors on the same targets and bump, prints the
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

## Slow correction: the residual map

The affine model cannot follow the arm's own error, which changes smoothly across the workspace
(link lengths, gear eccentricity). `MapCorrector` adds a `ResidualMap`: a coarse grid (5 x 8 cells
over the screen) of the error the affine model leaves over, bilinear between cell centres and held
flat outside them. Each cell keeps a running mean with a memory of about 100 taps' worth of weight,
so it improves over hundreds of taps but still follows slow drift.

- **Indexed in arm coordinates** (by the command), because the error belongs to the arm. A bump
  moves the tablet, not the arm, so the map stays valid and is kept when the affine part resets.
- **Learning is split:** the affine part learns from the touch with the map's error taken out; the
  map learns what the affine prediction leaves over. The map only learns once the affine part has
  settled (10 taps after a start or a bump), so a bump's big errors are never written into it.
- **The command inverts both** with 3 fixed-point steps, `command = affine_inverse(target -
  map(command))`, which converge because the map is smooth.

`python scripts/sim_tap_bench.py --trials 600 --bump-at 300 --window 50` (seed 0), mean error (mm)
per 50 taps:

| taps | affine | affine + map |
|---|---|---|
| 0-49 | 0.81 | 0.88 |
| 50-99 | 0.58 | 0.53 |
| 100-149 | 0.59 | 0.47 |
| 150-199 | 0.53 | 0.43 |
| 200-249 | 0.63 | 0.45 |
| 250-299 | 0.49 | 0.38 |
| 300-349 (bump at 300) | 0.75 | 0.68 |
| 350-399 | 0.52 | 0.36 |
| 400-449 | 0.62 | 0.45 |
| 450-499 | 0.61 | 0.47 |
| 500-549 | 0.59 | 0.45 |
| 550-599 | 0.59 | 0.39 |

The affine corrector levels off around 0.6 mm; with the map the error keeps falling to about
0.4 mm, the noise floor (0.3 mm per axis gives a mean of about 0.38 mm). After the bump the map
corrector is back under 1 mm in 2 taps (affine: 4), and it keeps its map through the bump.

## Measured in sim

`python scripts/sim_tap_bench.py` (seed 0, nominal frame, bump at tap 100). Mean error in mm:
start = taps 0-9, pre-bump = the 20 taps before it, post-bump peak = worst of the 5 taps after it,
taps to <1 mm = taps after the bump until the next 5 average under 1 mm, final = last 20.

| corrector | start | pre-bump | post-bump peak | taps to <1 mm | final |
|---|---|---|---|---|---|
| none | 4.23 | 3.62 | 5.34 | never | 2.45 |
| offset | 2.69 | 2.23 | 5.88 | never | 2.72 |
| affine | 1.86 | 0.58 | 4.75 | 3 | 0.50 |
| **map** | 1.86 | **0.42** | **4.54** | **2** | **0.45** |

The noise alone gives about 0.38 mm (0.3 mm per axis), so that is the floor. The mean-offset
corrector cannot remove a rotation: 1.5 deg is up to 3 mm at the screen corners.

With `--calibrate` the 4-corner fit absorbs the mounting error, so every corrector starts below
about 1 mm and the bump shows the difference: map back under 1 mm in 1 tap, affine in 4, offset and
none never (final 0.45 / 0.58 / 1.41 / 4.24 mm).

**For the demo:** if the frame is calibrated right before the demo, the start of the chart is flat
and the story is the bump. To also show learning from the start, calibrate earlier (or with the
plan's deliberate fake offset) so the first taps are a few mm off.

## On the real bench

Swap the simulated tap for the real one; the rest stays:

```python
frame = calibrate(tap_px, guess_frame)  # tap_px(mm) moves the arm, returns the touch px
w, h = frame.size_px
corrector = MapCorrector(
    AffineCorrector(centre=frame.to_mm((w / 2, h / 2))), ResidualMap(*frame.bounds_mm())
)
with TrialLog() as log:
    for trial_id, target_px in enumerate(targets_px):
        target = frame.to_mm(target_px)
        run_trial(trial_id, target, corrector, lambda mm: frame.to_mm(tap_px(mm)), log)
```

`jump_mm` (2 mm) assumes taps repeat within about 0.3 mm. If the real stylus is noisier, raise it,
or every noisy tap restarts the learning.

## Run against the tablet app

`scripts/run_tap_bench.py` runs the same loop through the tablet app (`app/server.py`, contract in
`app/API.md`). Start the app first (`python app/server.py`), then from the repo root:

```bash
python scripts/run_tap_bench.py --tapper sim --trials 60 --bump-at 30   # no hardware at all
python scripts/run_tap_bench.py --tapper dobot --trials 40 --calibrate --yes   # moves the arm
```

Each trial: `POST /api/next` gives a target (normalised) -> mm -> `corrector.command` -> tap ->
the touch is saved by the app -> `GET /api/taps?since=` reads it back -> mm -> `corrector.update` ->
one row in `results/trials.csv`. Its `trial_id` is the app's, so within one server run it joins
`results/taps.csv` (the app's log, in normalised units) on `trial_id`. Because `trial_id` restarts
at 1 whenever `app/server.py` restarts while `results/taps.csv` keeps earlier rows, filter
`taps.csv` by its `run_id` column (or `server_time`) — or archive/move `results/taps.csv` before
starting the server for a fresh run — so a join does not mix earlier runs into the current one.

- `--tapper sim`: `SimTablet` decides where the stylus lands and the script POSTs that touch to
  `/api/tap` exactly as the page does, so the server, its CSV and the loop all run for real.
  `--bump-at N` knocks the simulated tablet before trial N; `--seed` picks the sim's noise.
- `--tapper dobot`: `DobotArm.from_config()` taps and the page on the tablet POSTs the touch.
  Without `--yes` it only prints a checklist and exits. The arm is opened as a context manager, so
  Ctrl+C (or any error) halts it and lifts the stylus.
- `--server` (default: `APP_URL` from env or `.env`, else `http://127.0.0.1:<APP_PORT or 5000>`),
  `--corrector map|affine|offset|none` (default map), `--calibrate` (4-corner calibration mode in
  the app before the run: corner taps go to `results/calibration.csv`, not `results/taps.csv`, and
  the run stops if the tablet's `screen_px` viewport changes afterwards), `--delay` (seconds between
  trials), `--timeout` (seconds to wait for a touch), `--out`.
- `--jump-mm` (default 2.0, bump-reset threshold for `affine`/`map`; raise if the stylus is
  noisier than ~0.3 mm), `--max-correction-mm` (default 15.0, caps `|command - target|` for
  `map`/`affine`/`offset`), `--max-outlier-mm` (default 25.0, ignores stray touches far from the
  command for `map`/`affine`/`offset`, printing a warning when learning skips a touch; `none`
  stays the unchanged baseline).
- `--vlm` aims at a grab point predicted live by the VLM server ([docs/GPU_VLM.md](GPU_VLM.md))
  instead of the `app/objects.json` one. The trial's picture is read from `app/static/` (else
  fetched from the app), SVGs are rasterised to PNG, and the unrotated prediction is turned by the
  trial's `angle`/`aspect` exactly like `app/server.py:rotate_point`. One query per object, then
  cached (`--vlm-no-cache` asks every trial). On any VLM, network, image or off-screen error the
  trial falls back to the app's own target with a warning, so the run never stops for the VLM.
  `--vlm-url` (implies `--vlm`; default `VLM_URL`, else `http://127.0.0.1:<VLM_PORT or 8090>`),
  `--vlm-timeout` (seconds per request, default 30; use ~5 on a demo). `trials.csv` logs the
  target the arm aimed at; `taps.csv` keeps the app's error against its own grab point.
  With `--tapper dobot`, a trial shown before the page reported its screen shape (`aspect` null)
  uses the app target: the picture's fit on the iPad is unknown. `--tapper sim` assumes the 16:10
  photo shape, as the app does. **On the arm, an on-screen VLM point can still be outside the
  workspace** (the strip nearest the arm, the far corners, see below): `Workspace.check` refuses
  it and the run stops (it does not fall back), so keep `APP_MAX_ANGLE` modest on hardware.
- `--tap-retries N` (default 0) retries a failed trial up to N times, each on a fresh
  `/api/next` trial: a lost touch (no touch within `--timeout`; any other timeout stops the run),
  or a `DobotError` on the local arm after `DobotArm.recover()` halted the queue, waited for rest
  and lifted the stylus (not on the Jetson service, nor without a tablet height). A
  `WorkspaceError` or Ctrl+C is never retried.
- `--level-file results/tablet_level.json` (`--tapper dobot`, local arm only): taps follow the
  probed glass plane `z = a + b x + c y` ([docs/DOBOT.md](DOBOT.md), "Level the tablet") instead
  of one flat `DOBOT_TABLET_Z`, and the frame guess is centred on the file's `centre` (the centroid
  of the probe points: the default frame guess unless you passed `--points`). The file's
  `DOBOT_PRESS_MM` applies unless `DOBOT_PRESS_MM` is set in `.env` or the shell environment
  (likewise `DOBOT_HOVER_MM` and `DOBOT_Z_MIN`); the run prints the press depth it uses. Refused if
  the tilt is over 5 deg, or the plane leaves `[DOBOT_Z_MIN, 0]` (default `TABLET_Z_RANGE`) at the
  centre or at any tap; every move still passes `Workspace.check`.

**Coordinates.** The app's normalised (x, y) has its origin at the top-left of the page, x right,
y down. `TabletFrame` pixels use the same origin and directions, so `bench_app.norm_to_px` is just
`(x * w, y * h)` with `frame.size_px`; the flip onto the arm's axes (screen down = arm -x, screen
right = arm -y) is inside the frame's affine map. The pixel size is only a unit: the browser's CSS
pixels (`screen_px` in taps.csv) need not match it, calibration fits whatever unit is used.

**Before a real run:**
- Every time `DOBOT_TABLET_Z` changes, run `python scripts/dobot_check.py --tap 220 0 --yes` first
  ([docs/DOBOT.md](DOBOT.md), step 5). It stops the stylus 3 mm above the glass and only taps once
  you confirm it is not touching. The bench loop taps without that check, so a wrong tablet height
  would press into the glass on the first trial.
- Leave **finger mode** off (the default; don't open the page with `?finger=1`). It calls
  `/api/next` by itself 0.8 s after every touch, which steals the loop's trials (the script warns
  when trial ids jump).
- Open the page full screen and keep it that way: the touch is normalised by the browser viewport,
  so showing or hiding the address bar changes the mapping. Calibrate after the last layout change.
- The tablet must be roughly where the frame guess puts it so the corner taps land on the screen;
  `--calibrate` then fits the real pose. **What the real path assumes** (`--tapper dobot`,
  `bench.real_tablet()`): an iPad (A16) 11-inch, 2360 x 1640 px at 264 ppi (0.0962 mm/px, a
  227.1 x 157.8 mm screen), flat, landscape, centred 220 mm in front of the base, screen top away
  from the arm. Set `TABLET_PPI` in `.env` for another density (the pixel grid stays 2360 x 1640;
  the app reports normalised touches, so only the mm size matters). `--tapper sim` keeps the
  simulator's 10.1" tablet.
- The calibration corners are 30 mm in from each edge (`CALIBRATION_INSET_MM`): at x 171-269 mm,
  y +-83.5 mm, reach <= 282 mm, inside the Dobot's workspace box (x 150-300, |y| <= 150) and radial
  reach limit (reach <= 310 mm). Not 19 mm (x 160-280, y +-94.5) any more: on the bench the stylus
  could not get down to the glass at the near corners (x ~ 164 mm, the pen holder meets the
  iPad's near rim first), while x ~ 174 mm worked. App targets must satisfy both limits: on the
  iPad, the near edge is at x = 141 mm (the strip within ~9 mm of the edge nearest the arm is below
  x = 150), and the two far corners sit at (298.9, +-113.5) mm with reach 320 mm > 310 mm (clipping
  ~31 mm along the top edge and ~10 mm down each side edge, with only ~1 mm margin to x = 300).
  Keep app targets well inside both the near edge and the far corners.

Measured, `--tapper sim --trials 60 --bump-at 30` against the real Flask app with `--corrector
none` and `affine` (the default is now `map`; mean error in mm):

| corrector | first 10 | 10 before bump | bump peak | last 10 |
|---|---|---|---|---|
| none | 3.93 | 3.52 | 7.72 | 7.44 |
| **affine** | 1.00 | 0.47 | 4.19 | 0.38 |
| affine + `--calibrate` | 0.59 | 0.46 | 3.75 | 0.47 |

The affine corrector is back under 1 mm by the third tap after the bump (4.19, 1.43, 0.62 mm).
These numbers are better than the table above because they were measured when `app/objects.json`
had only 3 fixed targets, so the corrector only had to get 3 points right (the app now ships 5
objects with random rotation); spread grab points across the safe area for a fairer test.
