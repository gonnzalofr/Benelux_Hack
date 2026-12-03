# Cameras

Two Logitech C920 webcams locate objects in 3D for the tap bench. The C920 is a plain 2D colour
camera (1920x1080, ~70 deg horizontal field of view, no depth sensor), so 3D comes from **stereo**:
both cameras see the same point and we triangulate it. Both are calibrated against a ChArUco board
shown on the tablet itself, so every position comes out in the tablet's coordinates, the same ones
the tablet app and the tap bench use.

## Layout: why "C"

`scripts/camera_layout_study.py` compares five layouts of two C920s over the Dobot's workspace
(x 150-300 mm, |y| <= 150 mm, objects 0-60 mm tall), with 0.5 px detection noise and a residual
calibration error of 0.2 deg and 1 mm per camera. These are **model numbers**, not measurements:
they rank the layouts, they do not predict the real error.

| | Layout | 3D error, 95 % (mm) | Table hidden while the arm works |
|---|---|---|---|
| A | 1 camera overhead (flat objects only) | 62 | 10 % |
| B | 2 overhead, 15 cm apart | 25 | 20 % |
| **C** | **2 in front of the arm, 40 cm apart, 45 deg down** | **9** | **18 %** |
| D | overhead + side, 90 deg | 7 | 36 % |
| E | left + right, facing each other | 6.6 | 40 % |

We chose **C**: almost as accurate as D and E, but the arm hides half as much of the table because
both cameras face it from the front. Close cameras (B) are poor at depth; one overhead camera (A)
is excellent for flat objects on the glass (`ray_plane`) but cannot measure height. The residual
calibration error dominates every number above, so the calibration below matters more than the
exact mounting. Mount both cameras rigidly: a bumped camera means re-running the `pose` step.

## At the table

1. `python scripts/board_server.py`, open `http://LAPTOP-IP:8060/` on the tablet and tap once for
   full screen. It sizes the board to the tablet's viewport in physical pixels and writes
   `results/board.json`. `TABLET_PPI` in `.env` sets the pixel pitch (264 for most iPads, 326 for
   an iPad mini).
2. Per camera (`--cam` or `CAMERAS=1,2` in `.env`; index 0 is usually the laptop's own camera):
   - `python scripts/camera_calibrate.py views --cam 1`: a live window shows the detected corners.
     Hold the tablet at 10-15 different tilts and distances, including near the image corners, and
     press SPACE for each. Q quits.
   - `python scripts/camera_calibrate.py intrinsics --cam 1`: the lens model. Good if RMS < 0.5 px.
   - Put the tablet flat where it stays, then `python scripts/camera_calibrate.py pose --cam 1`.
     Good if the reprojection error is < 0.5 px. Repeat whenever a camera or the tablet moves.
3. `python scripts/camera_calibrate.py locate --cams 1,2`: put an object with ArUco marker 90
   (DICT_5X5_100) in view; both windows show its position in mm and in tablet coordinates. With
   one camera it assumes the object's height (`--height`, mm).

Autofocus is switched off and focus fixed (`--focus`, default 20) when a camera opens: refocusing
changes the lens model. Results live in `results/cameras/` (gitignored).

## Calibration maths

Code: `src/benelux_hack/vision.py` (board geometry in `board.py`), tests: `tests/test_vision.py`.

**Frames.** Everything is in the tablet's SCREEN frame: origin at the screen's top-left pixel
corner, x right, y down, mm; z points into the screen, so a point above the glass has z < 0.
The ChArUco board is drawn at `spec.origin_px` with axes parallel to the screen, so its corners
are handed to OpenCV directly in screen-frame mm (`board_corners_screen_mm`) and every pose comes
out in the screen frame. `CameraPose(R, t)` maps screen to camera (`X_cam = R X + t`, OpenCV's
rvec/tvec convention); `pose.center` is where the camera is. Image pixels follow OpenCV (centre of
the top-left pixel is (0, 0)); screen pixels for the tablet app are continuous (`screen_mm_to_px`,
`screen_mm_to_normalised`).

**Procedure.**

1. The tablet shows `board_image(spec)` full screen (DICT_5X5_100, 9x6 squares, ids 0..26).
2. Intrinsics, once per camera: ~10-15 views of the tablet held at different tilts (20-50 deg),
   distances and image positions, including the image corners; `calibrate_intrinsics` (k3 fixed
   at 0) then `Intrinsics.save("cam0_intrinsics.json")`. Expect RMS < 0.5 px.
3. Extrinsics, every time a camera or the tablet moves: tablet flat in its working spot, one frame
   per camera, `camera_pose(img, intr, spec)` then `.save(...)`. Check `pose.rms` (< 0.5 px).
4. Locating: `triangulate([(intr0, pose0, px0), (intr1, pose1, px1)])` (undistorts, DLT, then
   Gauss-Newton on pixel error), or with one camera `ray_plane(intr, pose, px, z=-height_mm)`.
5. Objects carry an ArUco marker from the same dictionary with id 90-99; `detect_marker` returns
   the intersection of its diagonals (the exact projected centre, unlike the corner mean).

**Synthetic accuracy** (iPad Pro 12.9" 2732x2048 at 264 ppi, 28.3 mm squares; C920-like
1920x1080, 70 deg HFOV; layout C cameras 40 cm apart, 45 deg down, 0.5 m from the board):

| Quantity | Result |
| --- | --- |
| Corner detection | 40/40 corners, bias < 0.01 px, RMS 0.11 px |
| Intrinsics from 8 views | RMS 0.10 px, fx/fy within 0.2 %, cx/cy within 1.1 px |
| Pose, true K | centre 0.19 mm, rotation 0.02 deg, reprojection 0.11 px |
| Pose, estimated K | centre 0.86 mm (along the view axis, from the 0.2 % focal error), 0.04 deg |
| Triangulation, 0.3 px noise | RMS x/y/z 0.08/0.15/0.14 mm, max 0.7 mm (1000 points, z 0..-80) |
| Same, estimated K and poses | RMS 0.08/0.15/0.13 mm, max 0.6 mm |
| `ray_plane` on the glass, 0.3 px | RMS 0.13/0.16 mm |

Watch on hardware: OpenCV 4.13's `CharucoDetector` alone returns corners ~0.5 px off; `detect`
re-runs `cornerSubPix` to remove it. Turn off C920 autofocus (refocusing changes K) and keep the
capture resolution equal to `Intrinsics.image_size`. Screen glare and the iPad's auto-brightness
can hide markers; the glass sits a few tenths of a mm above the pixels (z = 0 is the pixels).
