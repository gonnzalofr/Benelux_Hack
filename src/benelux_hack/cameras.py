"""Open the Logitech C920 webcams with fixed focus, so a calibration stays valid.

Camera indices come from `--cam` or CAMERAS in .env (e.g. `CAMERAS=1,2`), never from code.
A spec `wendy:0` (or `wendy:<stable-id>`) is a C920 plugged into the Jetson instead, read
through the wendy CLI (wendy_camera.py); plain integers are webcams on this laptop.
Autofocus must be off: every refocus changes the focal length and breaks the calibration.

C920 focus (CAP_PROP_FOCUS, DirectShow on Windows, V4L2 focus_absolute on Linux): 0..250 in
steps of 5, 0 is infinity and 250 the closest (~10 cm). Assuming the steps are roughly linear in
dioptres (25 steps per 1/m), focus ~ 25 / distance_m: 40-70 cm is about 35-60, so the default 50
is a guess for ~50 cm. It varies unit to unit: pick it with `camera_calibrate.py focus` and use
the same value (CAMERA_FOCUS in .env) for every step, since focus changes the lens model.
"""

from __future__ import annotations

import math
import sys

import cv2

from benelux_hack import config
from benelux_hack.wendy_camera import WendyCamera, is_wendy_spec, parse_spec, spec_slug

WIDTH, HEIGHT = 1920, 1080
FPS = 30
MIN_FOCUS, MAX_FOCUS = 0, 250
DEFAULT_FOCUS = 50  # a guess for 40-70 cm, see above; pick it with `camera_calibrate.py focus`
WARMUP_FRAMES = 15  # ~0.5 s for exposure to settle
WENDY_WARMUP_FRAMES = 5  # Jetson camera: already streaming, just let the lens settle


Camera = int | str  # a local webcam index, or a Jetson camera spec like "wendy:0"


def parse_camera(part: str) -> Camera:
    """`1` -> 1 (local webcam), `wendy:0` / `wendy:<stable-id>` -> that spec (Jetson)."""
    part = part.strip()
    if is_wendy_spec(part):
        try:
            return str(parse_spec(part))
        except ValueError as error:
            raise SystemExit(str(error)) from None
    try:
        return int(part)
    except ValueError:
        raise SystemExit(
            f"Camera must be an integer like 1 or a Jetson camera like wendy:0, not {part!r}"
        ) from None


def camera_indices(arg: str | None = None) -> list[Camera]:
    raw = arg or config.get("CAMERAS")
    if not raw:
        raise SystemExit("No camera given: pass --cam 1 (or --cams 1,2) or set CAMERAS=1,2 in .env")
    indices = [parse_camera(part) for part in raw.split(",") if part.strip()]
    if not indices:
        raise SystemExit(f"No camera index in {raw!r}: use e.g. 1,2 or wendy:0,wendy:1")
    return indices


def camera_slug(cam: Camera) -> str:
    """File-name-safe label: 1 -> "1" (unchanged result paths), "wendy:0" -> "wendy0"."""
    return spec_slug(cam)


def normalize_focus(focus: int | float) -> int:
    """Validate `focus`, round to the C920's step of 5, and clamp to [0, 250]."""
    if isinstance(focus, bool) or not isinstance(focus, (int, float)) or not math.isfinite(focus):
        raise ValueError(
            f"focus must be a finite number in {MIN_FOCUS}..{MAX_FOCUS}, got {focus!r}"
        )
    return max(MIN_FOCUS, min(MAX_FOCUS, int(5 * round(focus / 5))))


def default_focus() -> int:
    raw = config.get("CAMERA_FOCUS")
    if not raw:
        return DEFAULT_FOCUS
    try:
        value = int(raw)
    except ValueError:
        raise SystemExit(
            f"CAMERA_FOCUS={raw!r} in .env must be an integer in {MIN_FOCUS}..{MAX_FOCUS}"
        ) from None
    if not MIN_FOCUS <= value <= MAX_FOCUS:
        raise SystemExit(f"CAMERA_FOCUS={raw!r} in .env must be in {MIN_FOCUS}..{MAX_FOCUS}")
    return value


def set_focus(cap: cv2.VideoCapture, focus: int) -> int:
    """Autofocus off, focus fixed at `focus` clamped to [0, 250] and rounded to a step of 5."""
    focus = normalize_focus(focus)
    if isinstance(cap, WendyCamera):
        return cap.set_focus(focus)
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
    cap.set(cv2.CAP_PROP_FOCUS, focus)
    return focus


def check_resolution(index: Camera, frame, allow_resolution: bool) -> None:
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


def open_wendy_camera(spec: str, focus: int, allow_resolution: bool) -> WendyCamera:
    """A C920 on the Jetson: fixed focus (it persists on the Jetson), then 1080p video."""
    cap = WendyCamera(spec, WIDTH, HEIGHT)
    try:
        focus = set_focus(cap, focus)
        frame = None
        for _ in range(WENDY_WARMUP_FRAMES):  # the lens moves after set-control
            frame = grab(cap)
        check_resolution(spec, frame, allow_resolution)
        print(f"camera {spec}: {cap.mode} stream from the Jetson, focus {focus}", file=sys.stderr)
    except BaseException:
        cap.release()
        raise
    return cap


def open_camera(
    index: Camera,
    focus: int = DEFAULT_FOCUS,
    allow_resolution: bool = False,
    allow_autofocus: bool = False,
) -> cv2.VideoCapture | WendyCamera:
    """1080p MJPG capture with autofocus off and a fixed focus; `wendy:N` is a Jetson camera.

    Exits if the camera does not deliver 1920x1080 (two C920s on one USB controller often fall
    back to 640x480, which no calibration made at 1080p fits) unless `allow_resolution`.
    Exits if the driver explicitly reports autofocus still enabled (`== 1`) unless
    `allow_autofocus`; keeps warning-only when the driver does not report autofocus (`-1`) or
    reports a different focus value.
    """
    if is_wendy_spec(index):
        return open_wendy_camera(str(index), focus, allow_resolution)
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
        check_resolution(index, frame, allow_resolution)
        autofocus, got_focus = cap.get(cv2.CAP_PROP_AUTOFOCUS), cap.get(cv2.CAP_PROP_FOCUS)
        if autofocus == 1 and not allow_autofocus:
            raise SystemExit(
                f"Camera {index} still has autofocus enabled (CAP_PROP_AUTOFOCUS={autofocus:g}): "
                "autofocus breaks calibration; disable it in the camera driver or pass "
                "allow_autofocus=True (--allow-autofocus) to override"
            )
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
