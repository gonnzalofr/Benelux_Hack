# Setup and calibration: every time, before any run

The bench is put together slightly differently every time (where the tablet lies, how the arm is
clamped, where the cameras are mounted). So **a calibration runs every time the setup is assembled,
before any run, and again after anything is moved.** A run never reuses an old calibration.

Exception: during the demo, a judge bumping the table is the point of the demo. Do not recalibrate
then; the correction loop learns the new pose back by itself ([TAP_BENCH.md](TAP_BENCH.md)).

Work through the steps in order. Each step says what "good" looks like; if a step is not good, fix
it before going on. Steps marked **(PR #32)** or **(proposed)** need code that is not on `main` yet.

## Hardware for the demo

- **Tablet:** iPad (A16) 11-inch, 248.6 x 179.5 x 7 mm, 2360 x 1640 px at 264 ppi, so the screen is
  about 227 x 158 mm. `run_tap_bench.py --tapper dobot` defaults to this iPad (`bench.IPAD_11`,
  264 ppi); set `TABLET_PPI` in `.env` if you use another density (also used by the camera board,
  PR #32).
- **Arm:** Dobot Magician with a grounded capacitive stylus in the pen holder ([DOBOT.md](DOBOT.md)).
- **Cameras:** two Logitech C920s in layout C (`docs/CAMERAS.md`, PR #32).

## 1. Physical placement and Dobot homing

- Arm clamped to the table (G-clamps, never hand-held). It must not rock when you push the forearm.
- Home the arm once per power-on, **before the iPad goes in place**: the homing path is not
  checked against the workspace, so lift the stylus and keep the iPad and hands clear
  ([DOBOT.md](DOBOT.md)).

  ```bash
  python scripts/dobot_check.py                 # connects, prints the pose; nothing moves
  python scripts/dobot_check.py --home --yes    # firmware homing
  ```

- Then the iPad: flat, landscape, centred about 220 mm in front of the arm base, screen top away
  from the arm, taped down at all four sides. Rotation lock on, auto-brightness and auto-lock off.
- Cameras on rigid mounts, about 40 cm apart in front of the arm, 45 deg down.
- Cables clear of the arm's path. Whoever runs the arm keeps a hand on its power switch.

Good: you can tap the table next to every part and nothing moves.

## 2. Camera pose (PR #32)

Done now, while the iPad can still show the board: switching the iPad's page later would change
the app's viewport after calibrating. Intrinsics are done once per camera (they only change with
focus or resolution); the pose is re-run **every setup**, with the iPad in its final spot:

**Open `http://LAPTOP-IP:5000/` once on the iPad** and tap it once for full screen. That is the
only URL the iPad ever needs: from then on the laptop switches what it shows (the tap app, the
calibration board, the latency clock, blank or the centre alignment dot) with
`python scripts/ipad_screen.py MODE`, and the calibration scripts do it themselves, so the viewport
(and full screen) never changes between the board and the app.

```bash
python app/server.py                                    # leave it running; iPad: http://LAPTOP-IP:5000/, tap once
python scripts/camera_calibrate.py pose --cam 1         # shows the board on the iPad, back to the app after
python scripts/camera_calibrate.py pose --cam 2
python scripts/camera_calibrate.py locate --cams 1,2    # check: marker 90 at a known spot
```

Good: reprojection error < 0.5 px per camera, and a marker placed on a known spot reads back within
a few mm. (Without the app server, `python scripts/board_server.py` on port 8060 still works.)

## 3. Tablet app

```bash
python app/server.py          # already running from step 2; the iPad shows http://LAPTOP-IP:5000/
python scripts/ipad_screen.py app   # if a script left it on another screen
```

- **Finger mode off** (the default; never open `/?finger=1` for a robot run).
- **Full screen, and keep it that way.** Touches are normalised by the browser viewport, so showing
  or hiding the address bar, rotating or zooming changes the mapping. Tap the page once with a
  finger to enter full screen (the first tap only requests full screen and is not sent as a trial
  tap), or open it from Add to Home Screen (`standalone` mode). Check the bottom-right viewport
  pill reads `fullscreen` or `standalone`, not `NOT full screen`.

Good: the target shows edge to edge, and a finger tap (finger mode on, briefly) adds a row to
`results/taps.csv`. Turn finger mode off again and reload nothing after this point.

## 4. Tablet height (probe) and one tap check

The arm finds the glass height itself with the probe ([DOBOT.md](DOBOT.md), "Level the tablet
(probe)"); the page stays open with finger mode off. To align the stylus visually over the middle of
the screen, you can run `python scripts/ipad_screen.py centre` (white screen with thin crosshairs
and a red centre dot), then switch back with `python scripts/ipad_screen.py app` before probing
(taps are ignored outside `app` mode). Hold the unlock button, lower the stylus over the **centre**
of the screen just above the glass (not touching), release, and record the anchor (read-only;
nothing moves):

```bash
python scripts/tablet_probe.py --save-anchor                        # writes results/tablet_anchor.json
```

The probe works wherever the iPad sits inside the workspace (not only at `(220, 0)`): the anchor
records `x, y, z_above_glass`, centres the 5 probe points and the 15 mm touch-place check on
`(x, y)`, and starts the probe at `z_above_glass + 5 mm` when `--start-z` is omitted. Only the
probe reads the anchor: steps 5 and 6 (`run_tap_bench.py --calibrate`) still start from the iPad
centred at `(220, 0)`, so for those runs the iPad must sit centred there (screen top away from the
arm). If the stylus/pen-holder
puts the glass below `-80` mm, set `DOBOT_Z_MIN` in `.env` (allowed `[-140, -20]`, e.g.
`DOBOT_Z_MIN=-115`) or pass `--floor`. Then, with a hand on the arm's power switch:

```bash
python scripts/tablet_probe.py --anchor-file                        # plan only; nothing moves
python scripts/tablet_probe.py --anchor-file --max-travel 6 --yes   # first run: short travel
```

(If the iPad is centred at the default `(220, 0)` you can pass `--start-z <z>` directly instead of
using an anchor file, or pass `--anchor X,Y --span 50 --start-z <z>`.)

Put the printed `DOBOT_TABLET_Z`, `DOBOT_PRESS_MM` (and `DOBOT_Z_MIN` if printed) in `.env`, and
check one tap at the probed centre:

```bash
python scripts/dobot_check.py --tap <cx> <cy> --yes   # stops 3 mm above the glass, asks before tapping
```

Good: no tilt or residual warning (tilt under 1 deg, residuals under 0.3 mm), the stylus stops just
above the glass without touching, and the one slow tap registers on the page. If the probe aborts
with "no touch", check the stylus registers (grounding, Pencil paired) before raising
`--max-travel`. Without the app, `--manual` is the paper test by eye; the old hand measurement at
the four corners is still in [DOBOT.md](DOBOT.md).

## 5. Tablet-to-Dobot calibration and a short verification

The 4-corner calibration maps tablet coordinates to the arm's millimetres. It absorbs where the
tablet lies and the arm's error at that moment, so it is the last step before a run.

**Today:** `run_tap_bench.py --calibrate` calibrates at the start of the run, so calibrate and
verify with one short run. `--out` keeps the demo's `results/trials.csv` (opened with `w`) untouched:

```bash
python scripts/run_tap_bench.py --tapper dobot --trials 5 --calibrate --yes --out results/verify.csv
```

It uses the app's 4-corner calibration mode ([app/API.md](../app/API.md), "Calibration mode"): the
iPad shows the calm black calibration ("probe") screen with the 4 corner targets as numbered
white rings near the 4 corners of where the iPad is believed to be (`bench.real_tablet()`,
centred at `(220, 0)` unless `--level-file` gives a probed centre: iPad (A16) 11-inch, 2360 x 1640
px at 264 ppi or `TABLET_PPI`, 227.1 x 157.8 mm, inset 30 mm from each edge), logs those 4 corner
taps to `results/calibration.csv` (keeping `results/taps.csv` clean), fits the frame by least
squares, remembers the viewport `screen_px` (and stops if it changes mid-run), then runs 5 trials.
(`--tapper sim` keeps the 10.1" simulated tablet.)

Good: each of the 5 taps is under about 1-2 mm. If not, re-check steps 3-4 (stylus grounding,
tablet height, full screen, finger mode off). To hand-test calibration without the arm, open
`/?finger=1` and click **Calibrate**.

## 6. The demo run

Only now, with nothing moved since step 5. Always pass `--calibrate` on the real arm: the frame is
not saved between runs, so each run makes its own fresh calibration first.

```bash
python scripts/run_tap_bench.py --tapper dobot --trials 40 --calibrate --yes
```

## What to redo when something moves

| What changed | Redo |
|---|---|
| Tablet moved, re-taped or tilted | 2 (pose), 3, 4, 5 |
| Arm moved, re-clamped, power-cycled or re-homed | 1 (homing, iPad clear), then 2 (pose: the iPad was moved for homing), 3, 4, 5 |
| A camera bumped or re-mounted | 2 (that camera), then 3 and 5 (the iPad left the app) |
| Camera focus or resolution changed | 2 from `views` + `intrinsics` (`docs/CAMERAS.md`) |
| Page reloaded, rotated, address bar shown | 3, 5 |
| `DOBOT_TABLET_Z` changed | the tap check in 4, then 5 |
| Judge bumps the table during the demo | nothing: that is the demo |

## Where calibration results live

| Result | Where |
|---|---|
| Tablet height | `DOBOT_TABLET_Z` (and optional `DOBOT_Z_MIN`) in `.env`; the probe's anchor in `results/tablet_anchor.json` and points/plane in `results/tablet_level.json` |
| Tablet-to-Dobot frame | Fitted fresh per run in memory (and saved to `results/tablet_frame.json` for cameras on real runs); corner taps logged to `results/calibration.csv` ([app/API.md](../app/API.md)) |
| Camera board | `results/board.json` (PR #32) |
| Camera intrinsics and poses | `results/cameras/cam<N>_intrinsics.json`, `cam<N>_pose.json` (PR #32) |

`results/` is gitignored: calibrations belong to one setup and are never committed.
