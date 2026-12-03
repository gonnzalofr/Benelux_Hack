# Jetson / WendyOS Cameras

Our laptop does not have enough independent USB controllers to run the Dobot Magician and two
1080p Logitech C920 webcams at the same time (sharing a hub makes C920s fall back to 640x480).
The Jetson Orin Nano (running WendyOS) has 4 USB-A ports and connects to the laptop over a single
USB-C cable, freeing up the laptop's USB ports for the Dobot.

**No Docker, no BuildKit, and no container deploys are needed.** The backend uses the native
`wendy device camera` CLI commands piped directly into `ffmpeg` (already installed in the
`lerobot` conda environment) to decode raw `bgr24` frames on the laptop.

## 1. Hardware Wiring

1. Plug both Logitech C920 webcams into two separate **USB-A** ports on the Jetson Orin Nano.
2. Plug the Jetson's **USB-C** port into the Windows laptop (it appears as a USB link-local
   network adapter).
3. Plug the Dobot Magician directly into a free USB port on the laptop.

## 2. Discover the Jetson and Save `WENDY_DEVICE`

Find the Jetson's hostname:

```powershell
wendy discover
```

Copy `.env.example` to `.env` (gitignored) if you have not already, and set `WENDY_DEVICE`:

```dotenv
WENDY_DEVICE=<hostname-from-wendy-discover>
```

If `WENDY_DEVICE` is not set and `--device` is omitted, `benelux_hack.wendy_camera` automatically
runs `wendy discover --json` and selects the Jetson when exactly one WendyOS device is found.
Setting `WENDY_DEVICE` in `.env` avoids the ~5 s discovery scan on every command.

## 3. Verify Cameras and Controls

All commands below are read-only with respect to robot motion (nothing on the Dobot moves).

List the cameras attached to the Jetson (prints `id`, `transport`, `name`, `path`, and `stable_id`):

```powershell
python scripts/wendy_camera_check.py --list
```

Inspect a camera's V4L2 controls (focus and exposure controls are starred and listed first):

```powershell
python scripts/wendy_camera_check.py --controls 0
```

Lock manual focus on a C920 (autofocus off, `focus_absolute` rounded to the C920's step of 5 in
`[0, 250]`; `--no-persist` is the default, add `--persist` to save on the Jetson):

```powershell
python scripts/wendy_camera_check.py --set-focus 0 50
```

## 4. Live Preview and Headless Snapshot

Preview one or two Jetson cameras simultaneously at 1920x1080 @ 30 fps:

```powershell
python scripts/wendy_camera_check.py --preview 0
python scripts/wendy_camera_check.py --preview 0,2
```

Window shortcuts:

- `+` / `-`: nudge manual focus by ±5 live (0 = infinity, 250 = closest, ~50 for ~50 cm)
- `S`: save full-resolution PNG snapshot(s) to `results/cameras/`
- `Q` or `Esc`: stop both streams and close cleanly

Capture a single headless PNG frame (prints actual resolution and startup timing):

```powershell
python scripts/wendy_camera_check.py --save results/cameras/test.png --id 0
```

### Stable IDs across reboots

Numeric V4L2 IDs (`0`, `2`, ...) can swap after a reboot or USB re-plug. When `wendy_camera_check.py --list`
shows a `stable_id` (such as `by-path:...` for a specific USB-A port), you can target it directly:

```powershell
python scripts/wendy_camera_check.py --save results/cameras/left.png --stable-id by-path:...
```

Note that WendyOS V4L2 control commands (`--controls`, `--set-focus`) still use the current
numeric camera ID from `--list`.

### Strict resolution check

By default, `WendyCameraCapture` parses `ffmpeg`'s actual decoded stream dimensions and raises
`WendyCameraError` if the camera silently falls back (for example from 1920x1080 to 640x480),
because a 1080p calibration is invalid at 480p. Pass `--allow-resolution` (or
`allow_resolution=True`) only when intentionally working at a different resolution.

## 5. Plugging Into `camera_calibrate.py` (PR #32)

`WendyCameraCapture` implements the same `isOpened()`, `read()`, `get()`, `set()`, `release()`,
and context-manager interface as `cv2.VideoCapture`, including `cv2.CAP_PROP_FOCUS` and
`cv2.CAP_PROP_AUTOFOCUS`.

`parse_camera_spec` turns mixed local and Jetson camera specs into `(kind, identifier)`:

- `"0"` / `"1"` -> `("local", 0)` / `("local", 1)`
- `"wendy:0"` / `"jetson:0"` -> `("wendy", 0)`
- `"wendy:by-path:..."` -> `("wendy_stable", "by-path:...")`

So `src/benelux_hack/cameras.py` (PR #32) can support Jetson cameras in a few lines:

```python
from benelux_hack.wendy_camera import WendyCameraCapture, parse_camera_spec

kind, ident = parse_camera_spec(spec)
if kind == "wendy":
    cap = WendyCameraCapture(cam_id=ident, focus=focus, allow_resolution=allow_resolution)
elif kind == "wendy_stable":
    cap = WendyCameraCapture(stable_id=ident, focus=focus, allow_resolution=allow_resolution)
else:
    cap = open_local_camera(ident, focus=focus, allow_resolution=allow_resolution)
```

After that, `camera_calibrate.py` works unchanged with `--cam wendy:0` or `--cams wendy:0,wendy:2`
(or `CAMERAS=wendy:0,wendy:2` in `.env`).

## Troubleshooting

- **No WendyOS device found:** check the USB-C cable, run `wendy discover`, and put the hostname
  in `.env` as `WENDY_DEVICE=<hostname>`.
- **`wendy` or `ffmpeg` not found on PATH:** ensure the Wendy CLI is installed and the `lerobot`
  conda environment (which ships `ffmpeg`) is active.
- **Stream delivers 640x480 instead of 1920x1080:** make sure each C920 is plugged into its own
  USB-A port on the Jetson rather than a passive USB hub, or pass `--allow-resolution` when testing.
- **Camera busy:** close any other `wendy device camera view` window or running Wendy app holding
  the same camera, then retry.
