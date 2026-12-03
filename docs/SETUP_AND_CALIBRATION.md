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
  about 227 x 158 mm. Set `TABLET_PPI=264` in `.env` (used by the camera board, PR #32).
- **Arm:** Dobot Magician with a grounded capacitive stylus in the pen holder ([DOBOT.md](DOBOT.md)).
- **Cameras:** two Logitech C920s in layout C (`docs/CAMERAS.md`, PR #32).

## 1. Physical placement

- Arm clamped to the table (G-clamps, never hand-held). It must not rock when you push the forearm.
- iPad flat, landscape, centred about 220 mm in front of the arm base, screen top away from the arm,
  taped down at all four sides. Rotation lock on, auto-brightness and auto-lock off.
- Cameras on rigid mounts, about 40 cm apart in front of the arm, 45 deg down. Nothing wobbles
  when you touch the table.
- Cables clear of the arm's path. Whoever runs the arm keeps a hand on its power switch.

Good: you can tap the table next to every part and nothing moves.

## 2. Dobot: home and measure the tablet height

```bash
python scripts/dobot_check.py                 # connects, prints the pose; nothing moves
python scripts/dobot_check.py --home --yes    # once per power-on: firmware homing
```

Then measure `DOBOT_TABLET_Z` by hand-guiding the stylus onto the glass at the four corners
([DOBOT.md](DOBOT.md), "Measure the tablet height"), put the highest z in `.env`, and check one tap:

```bash
python scripts/dobot_check.py --tap 220 0 --yes   # stops 3 mm above the glass, asks before tapping
```

Good: the four corner z values agree within about 1 mm, the stylus stops just above the glass
without touching, and the one slow tap registers on the page.

## 3. Tablet app

```bash
python app/server.py          # on the laptop; the iPad opens http://LAPTOP-IP:5000/
```

- **Finger mode off** (the default; never open `/?finger=1` for a robot run).
- **Full screen, and keep it that way.** Touches are normalised by the browser viewport, so showing
  or hiding the address bar, rotating or zooming changes the mapping. The page has no full-screen
  button yet (#25 item 4): hide the browser bars (e.g. open it from Add to Home Screen) first.

Good: the target shows edge to edge, and a finger tap (finger mode on, briefly) adds a row to
`results/taps.csv`. Turn finger mode off again and reload nothing after this point.

## 4. Tablet-to-Dobot calibration (4 corners)

Maps tablet coordinates to the arm's millimetres. It absorbs where the tablet lies and the arm's
error at that moment, so it must be the last thing done before a run.

**Today:** every run calibrates itself when given `--calibrate`. Always pass it on the real arm:

```bash
python scripts/run_tap_bench.py --tapper dobot --trials 40 --calibrate --yes
```

It taps near the 4 corners of where the tablet is believed to be (`bench_sim.nominal_frame`), one
ordinary app trial each, and fits the frame by least squares. Note the guess is still the 10.1"
simulated tablet (1920 x 1200 px, 218 x 136 mm); its corners land on the iPad when it is centred as
in step 1.

**(proposed)** The app gets a calibration mode: it shows the 4 corner targets one at a time and
keeps those taps apart from normal trials. Spec: "PROPOSED: calibration mode" in
[app/API.md](../app/API.md). Owner: Tuana. Not implemented yet.

## 5. Camera pose (PR #32)

Intrinsics are done once per camera (they only change with focus or resolution). The pose is
re-run **every setup**, with the iPad flat in its final spot showing the board:

```bash
python scripts/board_server.py                          # iPad opens http://LAPTOP-IP:8060/, tap once
python scripts/camera_calibrate.py pose --cam 1
python scripts/camera_calibrate.py pose --cam 2
python scripts/camera_calibrate.py locate --cams 1,2    # check: marker 90 at a known spot
```

Good: reprojection error < 0.5 px per camera, and a marker placed on a known spot reads back within
a few mm. Then switch the iPad back to the tablet app (full screen again, step 3).

## 6. Quick verification

Run a few taps with a fresh calibration and check the error before the demo run. `--out` keeps
the demo's `results/trials.csv` (opened with `w`) untouched:

```bash
python scripts/run_tap_bench.py --tapper dobot --trials 5 --calibrate --yes --out results/verify.csv
```

Good: each of the 5 taps is under about 1-2 mm. If not, re-check steps 2-4 (stylus grounding,
tablet height, full screen, finger mode off) before starting the demo run.

## What to redo when something moves

| What changed | Redo |
|---|---|
| Tablet moved, re-taped or tilted | 2 (tablet height + tap check), 4, 5 (pose) |
| Arm moved, re-clamped, power-cycled or re-homed | 2 (home, height, tap check), 4 |
| A camera bumped or re-mounted | 5 (pose, that camera) |
| Camera focus or resolution changed | 5 from `views` + `intrinsics` (`docs/CAMERAS.md`) |
| Page reloaded, rotated, address bar shown | 3, 4 |
| `DOBOT_TABLET_Z` changed | the tap check in 2, then 4 |
| Judge bumps the table during the demo | nothing: that is the demo |

## Where calibration results live

| Result | Where |
|---|---|
| Tablet height | `DOBOT_TABLET_Z` in `.env` |
| Tablet-to-Dobot frame | Today: in memory for that run only, never saved; the corner taps sit in `results/taps.csv` as ordinary trials. Proposed: `results/calibration.csv` (app/API.md) |
| Camera board | `results/board.json` (PR #32) |
| Camera intrinsics and poses | `results/cameras/cam<N>_intrinsics.json`, `cam<N>_pose.json` (PR #32) |

`results/` is gitignored: calibrations belong to one setup and are never committed.
