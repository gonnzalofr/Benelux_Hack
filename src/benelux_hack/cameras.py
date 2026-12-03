"""Open the Logitech C920 webcams with fixed focus, so a calibration stays valid.

Camera indices come from `--cam` or CAMERAS in .env (e.g. `CAMERAS=1,2`), never from code.
Autofocus must be off: every refocus changes the focal length and breaks the calibration.
"""

from __future__ import annotations

import sys

import cv2

from benelux_hack import config

WIDTH, HEIGHT = 1920, 1080
DEFAULT_FOCUS = 20  # C920 focus steps (0..255, multiples of 5); ~20 suits 40-70 cm


def camera_indices(arg: str | None = None) -> list[int]:
    raw = arg or config.get("CAMERAS")
    if not raw:
        raise SystemExit("No camera given: pass --cam 1 (or --cams 1,2) or set CAMERAS=1,2 in .env")
    return [int(part) for part in raw.split(",") if part.strip()]


def open_camera(index: int, focus: int = DEFAULT_FOCUS) -> cv2.VideoCapture:
    """1080p MJPG capture with autofocus off and a fixed focus."""
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        raise SystemExit(f"Camera {index} did not open: is it plugged in and not used elsewhere?")
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))  # 1080p at 30 fps over USB
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
    cap.set(cv2.CAP_PROP_FOCUS, focus)
    for _ in range(5):  # let exposure settle
        cap.read()
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if (w, h) != (WIDTH, HEIGHT):
        print(f"warning: camera {index} gives {w}x{h}, not {WIDTH}x{HEIGHT}", file=sys.stderr)
    return cap


def grab(cap: cv2.VideoCapture):
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError("camera stopped delivering frames")
    return frame
