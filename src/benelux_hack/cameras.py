"""Open the Logitech C920 webcams with fixed focus, so a calibration stays valid.

Camera indices come from `--cam` or CAMERAS in .env (e.g. `CAMERAS=1,2`), never from code.
Autofocus must be off: every refocus changes the focal length and breaks the calibration.

C920 focus (CAP_PROP_FOCUS, DirectShow on Windows, V4L2 focus_absolute on Linux): 0..250 in
steps of 5, 0 is infinity and 250 the closest (~10 cm). Assuming the steps are roughly linear in
dioptres (25 steps per 1/m), focus ~ 25 / distance_m: 40-70 cm is about 35-60, so the default 50
is a guess for ~50 cm. It varies unit to unit: pick it with `camera_calibrate.py focus` and use
the same value (CAMERA_FOCUS in .env) for every step, since focus changes the lens model.
"""

from __future__ import annotations

import sys

import cv2

from benelux_hack import config

WIDTH, HEIGHT = 1920, 1080
FPS = 30
DEFAULT_FOCUS = 50  # a guess for 40-70 cm, see above; pick it with `camera_calibrate.py focus`
WARMUP_FRAMES = 15  # ~0.5 s for exposure to settle


def camera_indices(arg: str | None = None) -> list[int]:
    raw = arg or config.get("CAMERAS")
    if not raw:
        raise SystemExit("No camera given: pass --cam 1 (or --cams 1,2) or set CAMERAS=1,2 in .env")
    try:
        indices = [int(part) for part in raw.split(",") if part.strip()]
    except ValueError:
        raise SystemExit(f"Camera indices must be integers like 1,2, not {raw!r}") from None
    if not indices:
        raise SystemExit(f"No camera index in {raw!r}: use e.g. 1,2")
    return indices


def default_focus() -> int:
    return int(config.get("CAMERA_FOCUS") or DEFAULT_FOCUS)


def set_focus(cap: cv2.VideoCapture, focus: int) -> int:
    """Autofocus off, focus fixed at `focus` rounded to the C920's step of 5; returns it."""
    focus = int(5 * round(focus / 5))
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
    cap.set(cv2.CAP_PROP_FOCUS, focus)
    return focus


def open_camera(
    index: int, focus: int = DEFAULT_FOCUS, allow_resolution: bool = False
) -> cv2.VideoCapture:
    """1080p MJPG capture with autofocus off and a fixed focus.

    Exits if the camera does not deliver 1920x1080 (two C920s on one USB controller often fall
    back to 640x480, which no calibration made at 1080p fits) unless `allow_resolution`.
    Warns if the driver does not confirm autofocus off and the focus value.
    """
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        raise SystemExit(f"Camera {index} did not open: is it plugged in and not used elsewhere?")
    try:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))  # 1080p at 30 fps over USB
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
        cap.set(cv2.CAP_PROP_FPS, FPS)
        cap.read()  # some DirectShow drivers reset focus when the stream starts: start it first
        focus = set_focus(cap, focus)
        frame = None
        for _ in range(WARMUP_FRAMES):  # let exposure settle
            ok, f = cap.read()
            if ok:
                frame = f
        if frame is None:
            raise SystemExit(f"Camera {index} opened but delivers no frames")
        h, w = frame.shape[:2]
        if (w, h) != (WIDTH, HEIGHT):
            message = (
                f"Camera {index} gives {w}x{h}, not {WIDTH}x{HEIGHT}. Put each C920 on its own "
                "USB port (not a shared hub), or pass --allow-resolution and calibrate at that "
                "size."
            )
            if not allow_resolution:
                raise SystemExit(message)
            print(f"warning: {message}", file=sys.stderr)
        autofocus, got_focus = cap.get(cv2.CAP_PROP_AUTOFOCUS), cap.get(cv2.CAP_PROP_FOCUS)
        if autofocus != 0 or got_focus != focus:
            print(
                f"warning: camera {index} reports autofocus {autofocus:g}, focus {got_focus:g} "
                f"(asked 0, {focus}): check the image stays sharp and does not refocus",
                file=sys.stderr,
            )
    except BaseException:
        cap.release()
        raise
    return cap


def grab(cap: cv2.VideoCapture):
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError("camera stopped delivering frames")
    return frame
