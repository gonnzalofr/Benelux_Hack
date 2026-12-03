# Cameras

Two Logitech C920 webcams locate objects in 3D for the tap bench. The C920 is a plain 2D colour
camera (1920x1080, ~70 deg horizontal field of view, no depth sensor), so 3D comes from **stereo**:
both cameras see the same point and we triangulate it. Both are calibrated against a ChArUco board
shown on the tablet itself, so every position comes out in the tablet's screen frame (mm), which
maps to the tablet app's normalised coordinates and, through the tap bench's 4-corner fit, to the
Dobot's mm (see "From the screen to the arm"). Two conditions: the board page and the tablet app
must use the **same viewport** (both full screen), and the tablet must not move after the fit.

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

## Requirements

- **OpenCV >= 4.7** is required for `cv2.aruco.CharucoDetector`, `ArucoDetector`, and
  `CharucoBoard`.
- **`opencv-python-headless` caveat in the `lerobot` env:** `lerobot` installs
  `opencv-python-headless`, which has no GUI backend (`cv2.imshow` fails on interactive steps
  such as `focus`, `views`, and `locate`). On a laptop running interactive calibration windows,
  uninstall `opencv-python-headless` first and install `opencv-python>=4.7` (or
  `opencv-contrib-python>=4.7`) — do not keep both installed in the same environment.

## At the table

1. `python app/server.py`, open `http://LAPTOP-IP:5000/` on the tablet **once** and tap once for
   full screen. That one page shows the tap app, the board, the latency clock or a blank screen,
   switched from the laptop without touching the tablet (app/API.md "Screen mode"):
   `python scripts/ipad_screen.py board` (and `app`, `latency`, `blank`).
   `camera_calibrate.py focus|views|pose` switch it to the board themselves and back to the app
   at the end; `camera_latency.py` switches it to the clock. (The old standalone pages,
   `python scripts/board_server.py` on 8060 and `scripts/latency_page.py` on 8061, still work
   without the app server; the scripts then warn that they could not switch the tablet.)
   The board view sizes the board to the tablet's viewport in physical pixels and, once the page
   was tapped, saves the viewport it really used to `results/board.json`: physical and CSS pixels,
   `devicePixelRatio` and whether it was full screen (or a Home Screen web app). Opening the page
   on the laptop without tapping saves nothing. The status line shows the square size in mm:
   check one square with a ruler (a wrong `TABLET_PPI` or iPad Display Zoom shows up here).
   `TABLET_PPI` in `.env` sets the pixel pitch (264 for most iPads, 326 for an iPad mini).
   If iPadOS refuses full screen, add the page to the Home Screen and open it from there.
2. **The tablet app must run full screen too.** The app reports touches as fractions of its own
   viewport; with Safari's address bar showing (~75 CSS px on an iPad) its viewport is shorter
   than the full-screen board's, and every camera position lands up to ~14 mm off in y. `pose`
   and `locate` refuse a board that was not full screen (`--allow-windowed` overrides). The app
   side (a full-screen button) is issue #25.
3. Plug each C920 into its own USB port, not a shared hub: two 1080p streams on one controller
   often fall back to 640x480, and `camera_calibrate.py` then exits (`--allow-resolution`
   overrides, but the calibration is only valid at the resolution it was made at).
4. Per camera (`--cam 1`, then `--cam 2`; without `--cam` these steps use only the first index
   in `CAMERAS`; index 0 is usually the laptop's own camera):
   - `python scripts/camera_calibrate.py focus --cam 1`: sweeps a few focus values with the
     tablet at its working distance and prints a sharpness score of the board area; fine-tune with
     +/- in the window. Put the value in `.env` as `CAMERA_FOCUS` (or pass `--focus` to every
     step): the lens model is only valid at the focus it was made with.
   - `python scripts/camera_calibrate.py views --cam 1`: a live window shows the detected corners.
     Hold the tablet at 10-15 different tilts and distances, including near the image corners, and
     press SPACE for each. Q quits. The views folder keeps a copy of `board.json`; `views` refuses
     to mix views of a different board.
   - `python scripts/camera_calibrate.py intrinsics --cam 1`: the lens model. Good if RMS < 0.5 px.
     Views whose corners are too few or lie along one line are skipped (and counted). The saved
     `cam<id>_intrinsics.json` also records that camera's focus, so `pose` and `locate` reuse each
     camera's own calibrated focus automatically when `--focus` is not passed.
   - Put the tablet flat where it stays, then `python scripts/camera_calibrate.py pose --cam 1`.
     It averages 10 frames, prints how far single-frame poses spread, and does not save if the
     reprojection error is over 0.5 px (`--max-rms`). The last frame is saved next to it to look
     at. Repeat whenever a camera or the tablet moves.
5. `python scripts/camera_calibrate.py locate --cams 1,2`: put an object with ArUco marker 90
   (DICT_5X5_100) in view; both windows show its position in mm, in tablet coordinates and, if the
   tap bench saved a tablet frame, in arm mm. It also shows how well the cameras agree
   (reprojection, px); above `--max-reproj` (10 px) it shows no position rather than a wrong one,
   and with 3+ cameras it drops the one that disagrees. With one camera it assumes the object's
   height (`--height`, mm).

Autofocus is switched off and focus fixed (`--focus`, `CAMERA_FOCUS`, default 50) when a camera
opens: refocusing changes the lens model. C920 focus runs 0 (infinity) to 250 (~10 cm) in steps of
5; if the steps are roughly linear in dioptres, 40-70 cm is about 35-60, so 50 is a **guess** for
~50 cm. Use the `focus` step. Results live in `results/cameras/` (gitignored).

## Cameras on the Jetson (Wendy)

The C920s can also plug into the Jetson (WendyOS) instead of the laptop. The calibration still
runs on the laptop: `src/benelux_hack/wendy_camera.py` streams each camera through the `wendy`
CLI and hands `camera_calibrate.py` the same frames a local webcam would (`--cam wendy:0` instead
of `--cam 1`). It only ever talks to `WENDY_DEVICE` from `.env`, passed explicitly as `--device`.

1. Plug both C920s into the Jetson's USB ports (one per port, no hub).
2. `python scripts/camera_calibrate.py list` (or `wendy device camera list --device <ours>`)
   shows each camera with the spec to pass: `wendy:0`, `wendy:2`, or the stable form
   `wendy:by-id:usb-046d_HD_Pro_Webcam_C920_<serial>-video-index0`, which survives re-plugging
   and reboots. `wendy --json device camera list` reports each camera's real `id` (omitting `id`
   only when it is `0`, so a camera without an `id` field is `wendy:0`); IDs are **not** list
   positions (for example, two C920s can appear as `wendy:0` and `wendy:2`).
3. Use it like a webcam index: `camera_calibrate.py focus --cam wendy:0`, then `views`,
   `intrinsics`, `pose`, and `locate --cams wendy:0,wendy:1` (or `CAMERAS=wendy:0,wendy:1` in
   `.env`). Results go to `results/cameras/camwendy0_*`, apart from any laptop webcam's.

**Focus.** Opening a camera runs
`wendy device camera set-control <id> focus_automatic_continuous=0 focus_absolute=<focus>` on the
Jetson (control names from `wendy device camera controls <id>`), with the same `--focus` /
`CAMERA_FOCUS` rounding as a local C920. The value persists on the Jetson across reconnects and
reboots; `wendy device camera set-control <id> --reset focus_automatic_continuous,focus_absolute`
gives autofocus back.

**Raw or encoded.** Wendy offers two streams. Raw (`--raw`) is uncompressed and best for sub-pixel
corners, but Wendy caps one raw frame at 4 MiB - 64 KiB: 1920x1080 YUYV is 4.1 MB, so raw only
works up to 1280x720 (and only when Wendy captures the camera raw rather than MJPEG). At 1080p the
camera is therefore read as encoded video (H.264) and decoded on the laptop, in-process by PyAV
(`pip install av`), or by `ffmpeg` on PATH without it. `WendyCamera` tries raw whenever the size could fit, falls back to encoded and
says which one it got. Compression softens fine detail, so check the `intrinsics` RMS (< 0.5 px)
and `pose` reprojection as usual; if they are worse than with the same camera on the laptop, plug
it into the laptop for calibration.

**Latency.** `read()` always returns the newest frame (older ones are dropped), and
`WendyCamera.read_timed()` returns `(ok, frame, arrival_time)` from the same locked snapshot
(`WendyCamera.frame_time` is also updated when each frame reaches the laptop; Wendy's stream
carries no capture time).
The C920s are captured as MJPEG, so Wendy has no raw frames for them at any size: they always
come as H.264, software-encoded on the Jetson, with no B-frames and a delimiter before each frame.
`WendyCamera` cuts the stream at those delimiters and decodes each frame the moment it arrives
(PyAV, about 2-6 ms a frame at 1080p); only the newest picture is converted to BGR. Measured on
our Jetson with the clock below (median / p90, both cameras open, nothing else streaming):

| | fps per camera | latency |
| --- | --- | --- |
| 1080p, before (ffmpeg pipe, default probing) | 7.7 | over 5 s and growing |
| 1080p, PyAV | 10-11 (15 with one camera) | 245 / 300 ms (215 / 265 with one) |
| 1080p, ffmpeg fallback (no PyAV) | 10 | 445-495 / 530-590 ms |
| 1280x720, PyAV | 16-17 | 205-225 / 260-275 ms |

The old delay was all on the laptop: ffmpeg read 5 MB / 5 s ahead before decoding (a ~6 s
backlog), and a 1080p `bgr24` pipe out of ffmpeg carries only ~8 fps on Windows, fewer than
arrive, so the backlog never drained. What is left (~0.2 s) is the camera, the Jetson's encoder
and the link. For a live view or tracking, 1280x720 gives more fps and a bit less delay; keep
1080p for calibration (intrinsics are per resolution).

### Measuring camera latency

End to end, from the light leaving the tablet to the frame in Python, with a clock on the tablet:

1. Close anything else using the cameras (e.g. `camera_view.py`; `netstat -ano | findstr 8092`).
2. The iPad shows the clock on the app's one URL (`http://LAPTOP-IP:5000/`, opened once and tapped
   once for full screen): `camera_latency.py` switches it to `latency` itself (or
   `python scripts/ipad_screen.py latency`) and back to `app` at the end. Lay it in view of both
   cameras. (Standalone alternative: `python scripts/latency_page.py`, port `LATENCY_PORT`,
   default 8061, `http://LAPTOP-IP:8061/`.) The page shows ArUco marker `floor(laptop_ms / 100) % 50` from `DICT_4X4_50` (not the
   board's dictionary), synced to the laptop's clock over HTTP: the corner shows the sync round
   trip, and the clock is good to about half of it.
3. `python scripts/camera_latency.py --cams wendy:0,wendy:1 --seconds 10` (or local indices).
   All cameras stream at once. Per camera: fps, frames with and without the marker, and median,
   p90, min, max of `latency` (laptop time right after `read()` minus the marker's time slot
   midpoint), of `arrival` (the same at `WendyCamera.frame_time`, when the frame reached the
   laptop; `latency - arrival` is time spent waiting on the laptop) and of `read()` itself.

One frame is good to +-50 ms (a 100 ms slot) plus the iPad's 60 Hz refresh; the median over a
few hundred frames is much better. The clock wraps every 5 s, so a latency over 5 s reads as a
short one. Maths and tests: `src/benelux_hack/latency.py`, `tests/test_latency.py`.

## From the screen to the arm

`python scripts/run_tap_bench.py --tapper dobot --calibrate --yes` taps the 4 corners and fits the
`TabletFrame` (app coordinates -> arm mm); it now saves it to `results/tablet_frame.json`.
`board.screen_mm_to_arm_mm(spec, frame, x, y)` maps a camera result through the app's normalised
coordinates into that frame; an object's arm z is `DOBOT_TABLET_Z - z` (screen z is negative above
the glass). `board.check_tablet_frame_scale(spec, frame)` compares the fit's pixel pitch with
25.4 / `TABLET_PPI` on both axes (5 %) and checks the axis flip: a wrong PPI, Display Zoom or a
board/app viewport mismatch fails it before anything moves. `locate` runs that check and shows arm
mm when the file exists. Before trusting it, stick marker 90 on the glass and compare `locate`'s
arm x, y with where the stylus touches. Re-run the 4-corner fit whenever the tablet moves.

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
   Views with too few corners, or corners along one line (`view_problem`), are skipped.
3. Extrinsics, every time a camera or the tablet moves: tablet flat in its working spot,
   `camera_pose_frames(frames, intr, spec)` (corners averaged over the frames, one fit) or
   `camera_pose(img, intr, spec)` for one frame, then `.save(...)`. Check `pose.rms` (< 0.5 px).
   Both refuse a frame whose size is not `intr.image_size`, too few or collinear corners, a NaN
   fit and a camera behind the screen.
4. Locating: `triangulate([(intr0, pose0, px0), (intr1, pose1, px1)])` (undistorts, DLT, then
   Gauss-Newton on pixel error; refuses the same camera twice, near-parallel rays and points
   behind a camera), or `triangulate_robust(...)`, which also returns each camera's reprojection
   error, refuses a disagreement over `max_reproj_px` and with 3+ cameras drops the outlier. With
   one camera, `ray_plane(intr, pose, px, z=-height_mm)`.
5. Objects carry an ArUco marker from the same dictionary with id 90-99; `detect_marker` returns
   the intersection of its diagonals (the exact projected centre, unlike the corner mean).

**Synthetic accuracy** (iPad Pro 12.9" 2732x2048 at 264 ppi, 28.3 mm squares; C920-like
1920x1080, 70 deg HFOV; layout C cameras 40 cm apart, 45 deg down, 0.5 m from the board). The
renders have no lens distortion and no image noise, so these are best cases; measured with
`detect(refine_win=5)`, the default 3 gives the same corner RMS within 0.01 px:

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
