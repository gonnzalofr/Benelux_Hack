# Camera field view

A live page showing what each camera sees and the 3D field it builds: where the cameras are, the
tablet and the board, the patch of table each camera covers, and the marked objects
(ArUco 90-99) triangulated in 3D. The cameras can be put anywhere and moved: each one works out
its pose again from the ChArUco board on the iPad whenever it sees enough of it. Read-only: it
never moves the arm and never changes a camera setting (focus, exposure), so it cannot spoil a
calibration.

```bash
python scripts/camera_view.py --sim --open                       # two virtual cameras, no hardware
python scripts/camera_view.py --cams wendy:0,wendy:2 --open      # the C920s on the Jetson
python scripts/camera_view.py --size 1280x720                     # less delay: ~16 fps, ~0.2 s
python scripts/camera_view.py --results ../Benelux_Hack/results  # another checkout's calibration
```

At 1920x1080 the Jetson cameras run at ~10 fps each with ~0.25 s delay (PR #48). `--size
1280x720` is the low-delay live mode; a lens calibrated at 1080p is scaled to it (the page logs
it), but calibrate at 1080p. The preview is published before detection runs, so a slow frame
never delays the picture.

`--cams` defaults to CAMERAS in `.env`, `--device` to WENDY_DEVICE. The page is
http://127.0.0.1:8080/ (`--host`, `--port`; avoids the VLM tunnel on `8090`). Lens models and saved poses are read from
`<results>/cameras/cam<slug>_intrinsics.json` and `_pose.json` (the names
`camera_calibrate.py` writes). Without intrinsics a nominal C920 lens is assumed and the page says
"lens guessed". The Dobot is drawn from `results/tablet_frame.json` (the 4-corner fit) when it is
there and its scale matches the board, else at the documented placement (iPad centred 220 mm in
front of the base).

**Don't run it during `camera_calibrate.py views`**: every program reading a Jetson camera starts
its own `wendy` + `ffmpeg` stream, and two of them halve the frame rate.

## What it shows

- **Each camera:** the detected board corners (green), the screen outline and x/y/up axes from
  the pose (dashed when the pose is held, not live), each object marker (amber), and a white
  cross where its 3D position projects back, with the error in px. Below: fps, corners seen, pose
  fit, sharpness against the best seen so far (for setting focus), drift from the saved
  calibration pose and the camera's position.
- **3D view:** drag to orbit, shift- or right-drag to pan, wheel to zoom. Keys: `1` 3D, `2` top,
  `3` from the arm, `4`/`5` through each camera, `E` error map, `F` footprints, `S` snapshot,
  `D` demo mode (hides the diagnostics, for the projector).
- **Camera placement:** how much of the screen both cameras see, the angle between their lines of
  sight at the screen centre (good 30-120 deg, weak below 15), and the expected 3D error over the
  table (orange map). The map is first-order geometry with 1 px of marker noise: use it to compare
  placements. Calibration error comes on top of it.
- **Objects:** each marker in the screen frame and in the arm's frame, its height, how it was
  located (stereo, or one camera at an assumed height `--height`), how well the cameras agree and
  the time between their frames. "Check against a known point" averages the last 20 positions and
  shows the error against a point you type in (or the board centre).

## Pose: live, held, locked, saved

A live pose is only taken from a good view: at least 12 corners spread over 3 x 2 squares and a fit
under 1.5 px (4 px with a guessed lens). A single frame that jumps is ignored. A camera that keeps
moving shows "moving", then "settled, N mm from before". When the board is hidden (the iPad shows
the tap app, the arm is in the way) the last pose is held.

- **Lock pose** keeps the current pose whatever the camera sees (use it during tap runs). The page
  still measures the live pose and shows its drift from the saved one.
- **Save as calibration pose** averages the corners of the last good frames of a still camera
  (like `camera_calibrate.py pose`) and writes `cam<slug>_pose.json`. The previous file is kept as
  `cam<slug>_pose.prev.json`. It needs calibrated intrinsics.
- **Snapshot** writes every camera's full-resolution frame and the scene JSON to
  `results/camera_view/snap_<time>/`.

Code: `scripts/camera_view.py` (camera threads, the server, the `--sim` cameras),
`src/benelux_hack/camera_scene.py` (detection, poses, triangulation, placement), the page
`viz/camera_view.html`, tests `tests/test_camera_scene.py`.
