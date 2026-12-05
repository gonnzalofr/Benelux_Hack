# Camera view of the tablet: corner markers (optional)

A camera above the iPad finds the screen, notices a bumped tablet, and gives a top-down picture of
what is displayed (for a VLM to pick a grab point). Code: `src/benelux_hack/screen_camera.py`.
Nothing here moves the arm. **Optional and off by default**: nothing in the demo or the tap bench
uses it, and the tablet page draws no markers unless you ask for them.

## How it relates to the ChArUco pipeline (docs/CAMERAS.md)

The main camera pipeline ([`docs/CAMERAS.md`](CAMERAS.md): `board.py`, `camera_scene.py`,
`camera_target.py`) calibrates two C920s against a ChArUco board shown in the `board` screen mode
and works in 3D, in the tablet's screen frame (mm). Use it for anything the arm acts on.

This page is a lighter alternative for quick 2D checks with one camera: no lens or pose
calibration, no board screen, just four markers drawn over the normal app screen while it runs.
It gives only the screen plane (camera px <-> screen px), does not correct lens distortion, and
cannot measure height. The markers use `DICT_4X4_50` (like the latency clock, never shown at the
same time); the board uses `DICT_5X5_100`, so the two never mix up.

## Turning the markers on: `/?markers=1`

The corner markers are a URL switch on the tablet page, like `/?finger=1`:

- `http://LAPTOP-IP:5000/` (default): no markers. The page is exactly as without this feature.
- `http://LAPTOP-IP:5000/?markers=1`: the four markers are drawn over the app screen. Any other
  value (`?markers=0`, `?markers`) leaves them off. It combines with the other address settings,
  e.g. `/?finger=1&markers=1`.

The markers sit under the screen-mode layer (`app/API.md` "Screen mode"), so the `board`,
`latency`, `blank`, `centre` and `probe` screens never show them. They take no touches (taps pass
through to the app) and are resized when the viewport changes (full screen). To turn them off,
reload the page without `markers=1`.

The marker images are `app/static/markers/m0.png` to `m3.png`, made by `python scripts/make_markers.py`
(step 1 below). If they are missing, the app screen shows a red line at the top saying so; check
that the four files exist, run the script, then reload the page.

Do not leave `markers=1` on while `camera_target.py` locates tap targets: it fits the screen from
the lit display's edges, and white marker squares in the corners can disturb that fit.

## How it works

With `/?markers=1` the page draws four ArUco markers (DICT_4X4_50, ids 0..3 = top-left, top-right,
bottom-right, bottom-left) in the screen corners, 20% of the short screen side each (`MARKER_FRAC`
in `app/static/index.html`, `padded_frac` in `marker_layout`), with a white quiet zone. OpenCV finds them, and a homography camera px -> screen px is
fitted from the marker corners (16 points; 8 with only two markers visible).

Screen pixels here are the page's CSS pixels (`screen_px` in `app/API.md`); normalised 0..1 is
`px / (w, h)`. A point picked in the rectified image (`rectify_screen(..., scale)`) is
`(x / scale, y / scale)` screen px; `camera_to_screen` and `screen_to_camera` map any points.
Camera px -> Dobot mm goes through the screen: normalised screen -> arm mm is the 4-corner tap
calibration (`results/tablet_frame.json`, see "From the screen to the arm" in `docs/CAMERAS.md`).

## Setup

1. `python scripts/make_markers.py` once per clone (writes the gitignored `app/static/markers/*.png`;
   needs OpenCV).
2. Start the app server, open `/?markers=1` on the iPad, full screen, auto-brightness off.
3. Choose the camera with `--cam N` (or `wendy:0` for a Jetson camera), or leave it out to use the
   first entry of `CAMERAS` in `.env`, as the other camera scripts do (`docs/CAMERAS.md`). It opens
   the camera the same way (fixed focus `CAMERA_FOCUS`), but accepts any resolution and autofocus:
   it only looks. `python scripts/camera_calibrate.py list` lists only the Jetson's cameras
   (`wendy:N`). For a laptop USB camera, try `--cam 1`, `--cam 2`, ... with `--save` and look at
   the saved image (index 0 is usually the laptop's own camera).
4. `python scripts/camera_check.py --save out.png --screen W H` where W H is the page size in CSS px
   (the `screen_w` and `screen_h` columns in `results/taps.csv`; the default 1280 800 is only a
   guess). Output: markers
   found, homography, RMS reprojection error, and the frame next to the rectified screen.
   `--image frame.png` re-runs on a saved frame. Exit code 2 means fewer than 2 markers were found.

## Recommended mount

- Use a 1080p USB camera (for example one of the C920s), fixed on a stand, not the laptop camera.
- About 50 cm above the screen, looking straight down (within ~15 degrees). A 70 degree lens then
  sees about 70 cm across, so the iPad is ~700 px wide: ~0.35 mm per camera px.
- Keep the whole iPad plus a margin in view and keep the arm base out of the markers' line of sight:
  the arm and stylus must not cover the markers (they are in the corners on purpose).
- Fix exposure and focus (manual if the driver allows) so the screen does not pump when the arm
  moves. Medium screen brightness, matte screen protector or light from the side, lamp not behind
  the camera, to avoid glare spots over a marker. Tilting the camera slightly off the vertical moves
  the reflection of the lamp out of the image.
- Marker side of ~2.5 cm or more (20% of the iPad short side is ~3.5 cm) gives ~40 camera px per
  marker, enough for detection and sub-pixel corners.

## What was measured

Synthetic (tests, no real iPad): a 1280x800 screen warped into a 1920x1080 tilted view with blur and
sensor noise. The homography maps points within 0.9 screen px (mean 0.7), reprojection RMS 0.25 px.
At ~0.18 mm per screen px (10.9" iPad, 1280 px wide) that is about 0.15 mm, so the marker fit is not
the limiting factor. Real accuracy will be worse: lens distortion, screen glass thickness (parallax
of the glass over the LCD is small), and the camera not being exactly sharp.

Real cameras on the Windows laptop (OpenCV, DirectShow), one brief test on 3 Dec, no iPad in
view: index 0 gave a grey placeholder (probably a virtual camera), index 1 a black frame (cover or
shutter), nothing at index 2 and up. **Marker detection on a real screen is still untested.**

## Limitations

- Needs at least 2 of the 4 markers; with fewer, `estimate_homography` returns None. With 2 markers
  the extrapolation to the other corners is less accurate.
- Lens distortion is not corrected. If edges bend, calibrate the camera (`cv2.calibrateCamera`) and
  undistort frames first, or use more markers along the edges.
- `has_moved` compares the screen corners between two homographies (default threshold 3 camera px)
  and cannot tell a moved tablet from a moved camera.
- The markers cover the corners of the picture: objects' grab points near the corners are hidden.
  Open `/?markers=1` only for the check, or use a smaller `MARKER_FRAC` in the page with the same
  `--marker-frac` in `camera_check.py` (the page has no margin, so keep `--margin-frac 0`).
- Moire or glare can wash out a marker; reduce brightness or move the light, then rerun.
