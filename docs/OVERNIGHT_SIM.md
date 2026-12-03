# Virtual bench: the whole tap bench + cameras, rendered, overnight

`src/benelux_hack/virtual_bench.py` builds the bench in MuJoCo and runs the real pipeline on
rendered camera images: calibrate both cameras on the ChArUco board shown by the tablet, locate
an object by stereo, tap it through the correction loop, get bumped, re-calibrate, recover.
`scripts/overnight_sim.py` sweeps scenarios for hours and writes CSVs. It is the 3D/camera side;
`scripts/sim_bench_view.py` (PR #34) is the separate 2D top-down view of the tap bench.

## What is modelled, and what is not

**Modelled (geometry is the real hardware's):**

- iPad (A16) 11-inch, flat on the table, screen up, landscape, centred 220 mm in front of the
  arm base (`bench_sim.CENTRE_MM`), top edge away from the arm. Body 248.6 x 179.5 x 7 mm;
  display 2360 x 1640 px at 264 ppi (227.1 x 157.8 mm), centred, `BoardSpec((2360, 1640),
  25.4 / 264)`. The display is an emissive textured quad showing either the ChArUco
  `vision.board_image` or a plain "target" page.
- Two C920-like cameras, layout C: beyond the tablet's top edge (the far side from the arm),
  40 cm apart, 330 mm back and 330 mm up from the tablet centre (~45 deg down, ~0.5 m away),
  70.4 deg horizontal FOV. Rendered at 1280 x 720 with 2x supersampling (the C920 is 1920 x 1080;
  `Scenario.width/height`, K scales with them). Pinhole, no lens distortion.
- 30 x 30 x 20 mm blocks with an ArUco marker (DICT_5X5_100, ids 90-99) on top.
- The arm only as the cameras see it: a Dobot-sized base, a forearm and a stylus that go to the
  commanded point. Its kinematics are not modelled.
- Sensor noise (Gaussian, grey levels), blur, light intensity and direction, ambient light,
  screen brightness and glass specularity, camera mounting error, object height, bumps.

**The pipeline is the real code, no ground-truth shortcuts** (ground truth is only used to
measure errors): `vision.calibrate_intrinsics` on tilted-tablet renders (the tablet "held up" in
front of each camera, 10 views over the image incl. corners, 20-45 deg tilt), `vision.camera_pose`
with the tablet flat, `vision.detect_marker` + `vision.triangulate` to locate, `bench.TabletFrame`
and `bench.AffineCorrector` for the taps. After a bump the board is shown again and both cameras
re-run `camera_pose`. With `reframe_on_bump` (default on) the change in the camera poses is turned
into the tablet's motion and the `TabletFrame` is updated at once (`screen_motion_frame`): the
cameras did not move, so the change in their pose is the tablet's.

**Where a tap lands is a model we chose, not a measurement.** The default is `bench_sim.SimTablet`
(3.6 mm offset, 1.5 deg rotation, 1 % scale, 0.4 mm bend, 0.3 mm noise per axis), applied in the
arm frame; the touchscreen then reports that point in the tablet's *true* pose, which bumps change
and the cameras can see. **Runs with the default model only show that the pipeline works.** The
runs that say something about the real bench are the ones with `--from-csv results/trials.csv`,
which fit the error model to real taps with `bench_fit.fit_sim_tablet` (PR #34; the option says
so if that module is not on the branch yet). Every summary row records which model was used
(`error_model`: `default model` or `fitted from <file>`).

**Not modelled / optimistic:**

- Rendered images are much cleaner than real ones: no lens distortion, no rolling shutter, no
  autofocus or auto-exposure, no motion blur from a moving arm, no moire from filming a screen,
  no real screen glare (MuJoCo's specular is mild: the "glare" scenario barely hurts). Expect real
  calibration and locate errors to be several times larger.
- The stylus taps where the object was (the object is lifted away first); the arm never occludes
  the marker during locating (it is parked), and there are no collisions or reach limits.
- The touchscreen reports the exact landing point (no touch quantisation or palm rejection).
- The tablet is bumped in-plane only (shift + yaw), never tilted.

## Run it

Needs `mujoco`, `opencv-contrib-python` (cv2.aruco), `numpy` (all in the project venv).

```bash
python scripts/overnight_sim.py --hours 0.1 --trials-per-run 80          # a few minutes, locally
python scripts/overnight_sim.py --hours 8 --scenarios baseline,noisy     # only some scenarios
python scripts/overnight_sim.py --hours 1 --from-csv results/trials.csv  # fitted error model
pytest -q tests/test_virtual_bench.py                                    # ~3 s
```

Options: `--hours`, `--trials-per-run` (80), `--out` (`results/overnight/`), `--seed`,
`--max-runs`, `--scenarios` (cycled in order: `baseline, noisy, blurry, dim, glare, mount,
big_bump, tall_objects, no_reframe, random`), `--width/--height/--supersample`, `--bump-every`
(20), `--upload gs://BUCKET/prefix`, `--from-csv`.

Output in `--out`: `runs/run_NNNN_<scenario>.csv` (one row per trial: the `trials.csv` columns
in arm mm, plus `marker_id, true_x/y_mm, located_x/y/z_mm` in the screen frame,
`locate_error_mm` (3D), `end_to_end_mm` (touch vs the true object), `bumped`, `missed`),
`summary.csv` (one row per run, flushed after each: locate mean/p95, tap error in the first 5
taps and "settled" = the 5 taps before each bump and before the end, bump peak, recovery taps,
seconds per trial, calibration errors per camera, every scenario parameter), `overnight.log`,
and `frames/<scenario>/cam{0,1}_{board,target}.png` (what each camera saw, first run of each
scenario). A failing run is logged with its traceback and the sweep continues; Ctrl+C stops
cleanly. `results/` is gitignored.

**Windows laptop:** nothing to set; MuJoCo uses its default offscreen context.

**Linux GPU VM (L4), headless:** use EGL. The module sets `MUJOCO_GL=egl` itself on Linux when
there is no `DISPLAY` and the variable is unset; setting it explicitly is clearer:

```bash
MUJOCO_GL=egl nohup python scripts/overnight_sim.py --hours 10 \
    --upload gs://BUCKET/overnight/$(date +%Y%m%d) > overnight.out 2>&1 &
```

`--upload` copies the whole results folder after every run with `gsutil -m cp -r` (or the
`google-cloud-storage` client if gsutil is missing), using the VM's own service account. No
credentials are stored anywhere; an upload failure is logged and the sweep goes on. If EGL fails,
check `nvidia-smi` and that `libEGL` is installed (`apt install libegl1`); `MUJOCO_GL=osmesa` is
the slow CPU fallback.

## Measured locally

`python scripts/overnight_sim.py --hours 0.1 --trials-per-run 80` on the loaner laptop
(Windows 11, MuJoCo's default context, which ran on the laptop's RTX 1000 Ada through WGL): 29
runs, 2320 trials, 0 failed runs, **default error model**, so the tap numbers show that the loop
works, not how good the real bench is. Means over the runs of each scenario (mm unless noted):

| scenario | locate mean | locate p95 | tap, first 5 | tap, settled | end-to-end, settled | bump peak | recovery taps |
|---|---|---|---|---|---|---|---|
| baseline | 0.32 | 0.68 | 2.14 | 0.39 | 0.50 | 0.55 | 0 |
| noisy (6 grey levels) | 0.34 | 0.69 | 2.45 | 0.45 | 0.54 | 0.62 | 0 |
| blurry (1.2 px) | 0.53 | 1.02 | 2.02 | 0.43 | 0.62 | 0.68 | 0 |
| dim | 0.31 | 0.61 | 1.97 | 0.45 | 0.50 | 0.59 | 0 |
| glare | 0.35 | 0.69 | 1.83 | 0.46 | 0.53 | 0.61 | 0 |
| mount (15 mm, 2 deg) | 0.32 | 0.63 | 1.74 | 0.50 | 0.56 | 0.60 | 0 |
| big_bump (10 mm, 3 deg) | 0.33 | 0.65 | 1.66 | 0.41 | 0.49 | 0.66 | 0 |
| tall_objects (60 mm) | 0.31 | 0.60 | 1.77 | 0.46 | 0.52 | 0.59 | 0 |
| **no_reframe** (4 mm, 1 deg) | 0.34 | 0.72 | 2.09 | 0.44 | 0.54 | **4.31** | **3** |
| random (2 runs) | 0.53 | 1.05 | 2.30 | 0.38 | 0.55 | 9.19 | 5.8 |

"Bump peak" is the worst of the 3 taps after a bump; "recovery taps" counts taps after it until
the mean of the next 3 is under 1 mm. Both random runs had reframing off and 9-10 mm bumps.

**Calibration on renders** (baseline, worst of the two cameras): intrinsics RMS 0.06 px, focal
length within 0.04 %, principal point within 0.4 px; pose with the tablet flat: centre within
0.67 mm, rotation within 0.09 deg, reprojection 0.24 px. Blur is what hurts most: at 1.2 px the
principal point is off by up to 5.9 px and the camera centre by 3.3 mm, yet locating still comes
out at 0.53 mm mean, because the board-based pose absorbs much of the intrinsics error.

**Findings:**

- **Bump recovery from the cameras works.** Re-posing both cameras on the board after a bump and
  updating the `TabletFrame` from their change keeps the first tap after a bump at ~0.6 mm (no
  re-learning). Without it, the corrector alone peaks at ~4.3 mm and needs ~3 taps, the same as
  the 2D simulator (docs/TAP_BENCH.md).
- **Lighting matters for the objects, not for the board.** The screen is emissive, so the board
  is always seen; the marker on the object is not. One random run with very dim light (0.13) and
  60 mm blocks lost the marker in 50 of 80 trials. On the real bench: light the objects.
- Locate errors of 0.3-0.5 mm and calibration errors under 1 mm are what a clean pinhole render
  allows; `docs/CAMERAS.md` has the synthetic-warp numbers, and real images will be worse.

**Speed:** 0.16 s per trial (2 renders at 1280 x 720 with 2x supersampling, marker detection,
triangulation, a tap), ~1.5 s of calibration per run (20 tilted views + 2 poses), so an 80-trial
run takes ~13 s and the laptop does ~290 runs (~23,000 trials) an hour. A render is 15-35 ms;
`--supersample 1` halves it, at the cost of ~1.7x larger corner residuals (0.43 vs 0.25 px).
