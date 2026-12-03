"""Find the tablet screen in a camera image using four ArUco markers drawn in its corners.

Pure functions (numpy + OpenCV only, no camera needed except `open_camera`):

- `marker_layout` says where each marker sits on the screen, in screen pixels.
- `detect_markers` finds them in a BGR frame.
- `estimate_homography` fits camera px -> screen px.
- `rectify_screen`, `camera_to_screen`, `screen_to_camera` use it.
- `homography_shift` / `has_moved` compare two homographies to notice a bumped tablet.

Marker ids 0..3 are top-left, top-right, bottom-right, bottom-left (DICT_4X4_50). Each marker is
drawn with a one-cell white quiet zone; the page must place that padded square exactly as
`marker_layout` does (see docs/CAMERA.md).
"""

from __future__ import annotations

import cv2
import numpy as np

from benelux_hack import config

DICTIONARY = cv2.aruco.DICT_4X4_50
MARKER_CELLS = 6  # 4x4 data cells plus the black border
QUIET_CELLS = 1  # white margin around the marker, in cells
PADDED_CELLS = MARKER_CELLS + 2 * QUIET_CELLS
CORNER_IDS = (0, 1, 2, 3)  # top-left, top-right, bottom-right, bottom-left


def camera_source(arg: str | None = None) -> int | str:
    """Camera index (or device path) from the CLI argument, else `CAMERA_INDEX` in .env."""
    value = arg if arg else config.get("CAMERA_INDEX")
    if value is None:
        raise RuntimeError("No camera chosen. Pass --camera N or add `CAMERA_INDEX=N` to .env.")
    return int(value) if value.strip().lstrip("-").isdigit() else value


def open_camera(source: int | str, width: int = 1920, height: int = 1080) -> cv2.VideoCapture:
    """Open a camera (DirectShow on Windows) and ask for a resolution; raise if it won't open."""
    backend = cv2.CAP_DSHOW if isinstance(source, int) else cv2.CAP_ANY
    cap = cv2.VideoCapture(source, backend)
    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open camera {source!r}. Check CAMERA_INDEX and that no other app uses it."
        )
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def marker_layout(
    screen_w: float, screen_h: float, padded_frac: float = 0.2, margin_frac: float = 0.0
) -> dict[int, np.ndarray]:
    """Screen-pixel corners (4x2, TL,TR,BR,BL) of each marker's black square.

    The padded square (marker plus quiet zone) has side `padded_frac * min(w, h)` and sits
    `margin_frac * min(w, h)` from the screen edges. The black marker is inset by one cell.
    """
    short = min(screen_w, screen_h)
    pad = padded_frac * short
    margin = margin_frac * short
    inner = pad * MARKER_CELLS / PADDED_CELLS
    inset = pad * QUIET_CELLS / PADDED_CELLS
    left, top = margin + inset, margin + inset
    right, bottom = screen_w - margin - inset - inner, screen_h - margin - inset - inner
    origins = [(left, top), (right, top), (right, bottom), (left, bottom)]
    layout = {}
    for marker_id, (x, y) in zip(CORNER_IDS, origins, strict=True):
        layout[marker_id] = np.array(
            [[x, y], [x + inner, y], [x + inner, y + inner], [x, y + inner]], dtype=np.float64
        )
    return layout


def make_marker_image(marker_id: int, px: int) -> np.ndarray:
    """Grayscale marker with its quiet zone, about `px` pixels per side (multiple of 8)."""
    cell = max(px // PADDED_CELLS, 1)
    dictionary = cv2.aruco.getPredefinedDictionary(DICTIONARY)
    inner = cv2.aruco.generateImageMarker(dictionary, marker_id, cell * MARKER_CELLS)
    return cv2.copyMakeBorder(inner, cell, cell, cell, cell, cv2.BORDER_CONSTANT, value=255)


def detect_markers(bgr: np.ndarray, ids: tuple[int, ...] = CORNER_IDS) -> dict[int, np.ndarray]:
    """Find the corner markers in a BGR frame: {id: 4x2 camera-px corners (TL,TR,BR,BL)}."""
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(DICTIONARY), params)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    corners, found, _ = detector.detectMarkers(gray)
    result: dict[int, np.ndarray] = {}
    if found is None:
        return result
    for quad, marker_id in zip(corners, found.ravel(), strict=True):
        if int(marker_id) in ids:
            result[int(marker_id)] = quad.reshape(4, 2).astype(np.float64)
    return result


def apply_homography(homography: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Map Nx2 points through a 3x3 homography."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, homography).reshape(-1, 2)


def estimate_homography(
    detected: dict[int, np.ndarray], layout: dict[int, np.ndarray], min_markers: int = 2
) -> tuple[np.ndarray, float, int] | None:
    """Fit camera px -> screen px from the detected markers.

    Returns (H, rms_reprojection_error_in_screen_px, markers_used), or None when fewer than
    `min_markers` are visible (e.g. the arm covers some).
    """
    used = sorted(set(detected) & set(layout))
    if len(used) < min_markers:
        return None
    cam = np.concatenate([detected[i] for i in used])
    scr = np.concatenate([layout[i] for i in used])
    homography, _ = cv2.findHomography(cam, scr, method=0)
    if homography is None:
        return None
    err = np.linalg.norm(apply_homography(homography, cam) - scr, axis=1)
    return homography, float(np.sqrt(np.mean(err**2))), len(used)


def camera_to_screen(homography: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Camera px -> screen px."""
    return apply_homography(homography, points)


def screen_to_camera(homography: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Screen px -> camera px."""
    return apply_homography(np.linalg.inv(homography), points)


def screen_corners(screen_w: float, screen_h: float) -> np.ndarray:
    """Screen corners TL, TR, BR, BL in screen px."""
    return np.array([[0, 0], [screen_w, 0], [screen_w, screen_h], [0, screen_h]], dtype=np.float64)


def rectify_screen(
    bgr: np.ndarray, homography: np.ndarray, screen_w: int, screen_h: int, scale: float = 1.0
) -> np.ndarray:
    """Top-down view of the screen as the camera sees it, `scale * screen` pixels in size.

    A point (x, y) in this image is the screen point (x / scale, y / scale).
    """
    zoom = np.diag([scale, scale, 1.0])
    size = (round(screen_w * scale), round(screen_h * scale))
    return cv2.warpPerspective(bgr, zoom @ homography, size)


def homography_shift(
    h_old: np.ndarray, h_new: np.ndarray, screen_w: float, screen_h: float
) -> float:
    """Largest distance (camera px) between where the four screen corners were and are now."""
    corners = screen_corners(screen_w, screen_h)
    moved = screen_to_camera(h_new, corners) - screen_to_camera(h_old, corners)
    return float(np.linalg.norm(moved, axis=1).max())


def has_moved(
    h_old: np.ndarray,
    h_new: np.ndarray,
    screen_w: float,
    screen_h: float,
    threshold_px: float = 3.0,
) -> bool:
    """True when the screen corners shifted by more than `threshold_px` in the camera image.

    Cannot tell a moved tablet from a moved camera: both change the homography.
    """
    return homography_shift(h_old, h_new, screen_w, screen_h) > threshold_px
