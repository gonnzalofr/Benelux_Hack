# Camera view of the tablet

A camera above the iPad finds the screen, notices a bumped tablet, and gives a top-down picture of
what is displayed (for a VLM to pick a grab point). Code: `src/benelux_hack/screen_camera.py`.
Nothing here moves the arm.

## How it works

The page, opened as `http://LAPTOP-IP:5000/?markers=1`, draws four ArUco markers (DICT_4X4_50, ids
0..3 = top-left, top-right, bottom-right, bottom-left) in the screen corners, 20% of the short screen
side each, with a white quiet zone. OpenCV finds them, and a homography camera px -> screen px is
fitted from the marker corners (16 points; 8 with only two markers visible).

Screen pixels here are the page's CSS pixels (`screen_px` in `app/API.md`); normalised 0..1 is
`px / (w, h)`. A point picked in the rectified image (`rectify_screen(..., scale)`) is
`(x / scale, y / scale)` screen px; `camera_to_screen` and `screen_to_camera` map any points.
Camera px -> Dobot mm goes through the screen: screen px -> mm is the 4-corner tap calibration (PR #24).

## Setup

1. `python scripts/make_markers.py` once per clone (writes the gitignored `app/static/markers/*.png`).
2. Start the app server, open `/?markers=1` on the iPad, full screen, auto-brightness off.
3. Put `CAMERA_INDEX=N` in `.env` (or pass `--camera N`). Find N with `python scripts/camera_check.py --list`.
4. `python scripts/camera_check.py --save out.png --screen W H` where W H is the page size in CSS px
   (the `screen_px` in `results/taps.csv`; the default 1280 800 is only a guess). Output: markers
   found, homography, RMS reprojection error, and the frame next to the rectified screen.
   `--image frame.png` re-runs on a saved frame. Exit code 2 means fewer than 2 markers were found.

## Recommended mount

- Use the USB Poly Camera Pro (1080p, better optics), fixed on a stand, not the laptop camera.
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

Real cameras on the Windows laptop (OpenCV, DirectShow), one brief test, no iPad in view:
- index 0: opens, 1280x720; returned a grey placeholder with a spinner (not a real image, probably
  a virtual camera or one still starting).
- index 1: opens, accepted 1920x1080; the frame was black (cover, privacy shutter or still warming up).
- index 2 and up: not present.
I could not tell which index is the Poly and which the HP camera. Check with `--list` and `--save`.
Marker detection on a real screen is still untested.

## Limitations

- Needs at least 2 of the 4 markers; with fewer, `estimate_homography` returns None. With 2 markers
  the extrapolation to the other corners is less accurate.
- Lens distortion is not corrected. If edges bend, calibrate the camera (`cv2.calibrateCamera`) and
  undistort frames first, or use more markers along the edges.
- `has_moved` compares the screen corners between two homographies (default threshold 3 camera px)
  and cannot tell a moved tablet from a moved camera.
- The markers cover the corners of the picture: objects' grab points near the corners are hidden.
  Use a smaller `--marker-frac` plus a margin, or show markers only during calibration/bump checks.
- Moire or glare can wash out a marker; reduce brightness or move the light, then rerun.
