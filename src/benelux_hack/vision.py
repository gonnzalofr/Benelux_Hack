"""Camera maths: ChArUco on the tablet, intrinsics, camera poses, triangulation, markers.

Frames (see board.py and docs/CAMERAS.md):

* SCREEN frame: origin at the tablet screen's top-left pixel corner, x right, y down, mm;
  z = x cross y points INTO the screen, so a point above the glass has a negative z.
* BOARD frame (OpenCV's ChArUco object frame): origin at the board's top-left corner, axes
  parallel to the screen's. It is the screen frame shifted by `spec.board_to_screen_mm(0, 0)`,
  so we hand OpenCV object points already in the screen frame and never convert poses.
* CAMERA frame (OpenCV): x right, y down in the image, z along the optical axis, mm.
  `CameraPose(R, t)` maps screen to camera: X_cam = R @ X_screen + t (OpenCV rvec/tvec style);
  `CameraPose.center` is the camera's position in the screen frame.
* Image pixels use OpenCV's convention: the centre of the top-left pixel is (0, 0).
  Screen pixels for the tablet app are continuous coordinates whose pixel i spans [i, i + 1),
  matching `BoardSpec.px_to_mm`.

Object markers: single ArUco markers from the same dictionary as the board, with ids 90-99
(OBJECT_MARKER_IDS). A 9x6 board uses ids 0..26, so they never collide.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .board import DICTIONARY, BoardSpec

OBJECT_MARKER_IDS = range(90, 100)  # ids for markers stuck on objects (not used by the board)


def _dictionary(name: str = DICTIONARY) -> cv2.aruco.Dictionary:
    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name))


def n_board_markers(spec: BoardSpec) -> int:
    cols, rows = spec.squares
    return cols * rows // 2


# ---------------------------------------------------------------------------------------------
# Board


def charuco_board(spec: BoardSpec) -> cv2.aruco.CharucoBoard:
    """The ChArUco board in mm (square/marker lengths are whole pixels times the pixel pitch)."""
    return cv2.aruco.CharucoBoard(spec.squares, spec.square_mm, spec.marker_mm, _dictionary())


def board_image(spec: BoardSpec) -> np.ndarray:
    """Full-screen uint8 image (h, w) for the tablet: board at `spec.origin_px`, white around."""
    w, h = spec.screen_px
    bw, bh = spec.board_px
    img = np.full((h, w), 255, np.uint8)
    board = charuco_board(spec).generateImage((bw, bh), marginSize=0, borderBits=1)
    ox, oy = spec.origin_px
    img[oy : oy + bh, ox : ox + bw] = board
    return img


def board_corners_screen_mm(spec: BoardSpec) -> np.ndarray:
    """(N, 3) inner chessboard corners in the screen frame, indexed by ChArUco corner id."""
    pts = np.asarray(charuco_board(spec).getChessboardCorners(), np.float64).reshape(-1, 3)
    ox, oy = spec.board_to_screen_mm(0.0, 0.0)
    return pts + np.array([ox, oy, 0.0])


def detect(
    image: np.ndarray, spec: BoardSpec, refine_win: int = 5
) -> tuple[np.ndarray, np.ndarray]:
    """ChArUco corners in `image`: (N, 2) float pixels and (N,) int corner ids (N may be 0).

    OpenCV 4.13's CharucoDetector returns corners about +0.5 px off in x and y (measured on
    synthetic views); a final cornerSubPix with half-window `refine_win` removes that bias.
    Set refine_win=0 to keep OpenCV's raw corners.
    """
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    corners, ids, _, _ = cv2.aruco.CharucoDetector(charuco_board(spec)).detectBoard(gray)
    if ids is None or len(ids) == 0:
        return np.zeros((0, 2)), np.zeros(0, int)
    if refine_win > 0:
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4)
        win = (refine_win, refine_win)
        corners = cv2.cornerSubPix(gray, corners.astype(np.float32), win, (-1, -1), criteria)
    return corners.reshape(-1, 2).astype(np.float64), ids.ravel().astype(int)


# ---------------------------------------------------------------------------------------------
# Intrinsics


@dataclass
class Intrinsics:
    K: np.ndarray  # 3x3 camera matrix
    dist: np.ndarray  # OpenCV distortion coefficients (k1, k2, p1, p2, k3)
    rms: float  # calibration RMS reprojection error, px
    image_size: tuple[int, int]  # (width, height) px

    def to_dict(self) -> dict:
        return {
            "K": np.asarray(self.K).tolist(),
            "dist": np.asarray(self.dist).ravel().tolist(),
            "rms": float(self.rms),
            "image_size": list(self.image_size),
        }

    @classmethod
    def from_dict(cls, d: dict) -> Intrinsics:
        return cls(
            np.array(d["K"], float),
            np.array(d["dist"], float),
            float(d["rms"]),
            (int(d["image_size"][0]), int(d["image_size"][1])),
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> Intrinsics:
        return cls.from_dict(json.loads(Path(path).read_text()))


def calibrate_intrinsics(
    images: Iterable[np.ndarray],
    spec: BoardSpec,
    min_corners: int = 8,
    flags: int = cv2.CALIB_FIX_K3,
) -> Intrinsics:
    """Intrinsics from several views of the board (vary tilt, distance and image position).

    Views with fewer than `min_corners` corners are skipped. k3 is fixed at 0 by default: the
    C920 has mild distortion and a free k3 overfits with a planar target and few views.
    """
    obj_all = board_corners_screen_mm(spec).astype(np.float32)
    obj_pts, img_pts, size = [], [], None
    for image in images:
        size = (image.shape[1], image.shape[0])
        px, ids = detect(image, spec)
        if len(ids) >= min_corners:
            obj_pts.append(obj_all[ids])
            img_pts.append(px.astype(np.float32).reshape(-1, 1, 2))
    if len(obj_pts) < 3:
        raise ValueError(f"need at least 3 usable views, got {len(obj_pts)}")
    rms, K, dist, _, _ = cv2.calibrateCamera(obj_pts, img_pts, size, None, None, flags=flags)
    return Intrinsics(K, dist.ravel(), float(rms), size)


# ---------------------------------------------------------------------------------------------
# Extrinsics


@dataclass
class CameraPose:
    """Screen -> camera transform: X_cam = R @ X_screen + t (mm)."""

    R: np.ndarray  # 3x3
    t: np.ndarray  # (3,)
    rms: float = 0.0  # reprojection error of the fit, px
    n_points: int = 0

    @property
    def center(self) -> np.ndarray:
        """Camera centre in the screen frame (mm)."""
        return -self.R.T @ self.t

    def to_dict(self) -> dict:
        return {
            "R": np.asarray(self.R).tolist(),
            "t": np.asarray(self.t).ravel().tolist(),
            "rms": float(self.rms),
            "n_points": int(self.n_points),
        }

    @classmethod
    def from_dict(cls, d: dict) -> CameraPose:
        return cls(
            np.array(d["R"], float),
            np.array(d["t"], float),
            float(d.get("rms", 0.0)),
            int(d.get("n_points", 0)),
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> CameraPose:
        return cls.from_dict(json.loads(Path(path).read_text()))


def project(intr: Intrinsics, pose: CameraPose, xyz_mm: np.ndarray) -> np.ndarray:
    """Screen-frame points (N, 3) or (3,) to image pixels (N, 2), with lens distortion."""
    pts = np.asarray(xyz_mm, np.float64).reshape(-1, 3)
    rvec, _ = cv2.Rodrigues(pose.R)
    px, _ = cv2.projectPoints(pts, rvec, pose.t.reshape(3, 1), intr.K, intr.dist)
    return px.reshape(-1, 2)


def camera_pose(
    image: np.ndarray, intr: Intrinsics, spec: BoardSpec, min_corners: int = 6
) -> CameraPose:
    """Pose of the camera in the screen frame from one view of the board on the tablet.

    The board lies in the screen plane, so OpenCV's planar solver is used and refined with
    Levenberg-Marquardt. `CameraPose.rms` is the reprojection error (px); a good fit is < 0.5 px.
    """
    px, ids = detect(image, spec)
    if len(ids) < min_corners:
        raise ValueError(f"only {len(ids)} board corners found, need {min_corners}")
    obj = board_corners_screen_mm(spec)[ids]
    ok, rvec, tvec = cv2.solvePnP(obj, px, intr.K, intr.dist, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        raise RuntimeError("solvePnP failed")
    rvec, tvec = cv2.solvePnPRefineLM(obj, px, intr.K, intr.dist, rvec, tvec)
    R, _ = cv2.Rodrigues(rvec)
    pose = CameraPose(R, tvec.ravel(), 0.0, len(ids))
    pose.rms = float(np.sqrt(np.mean(np.sum((project(intr, pose, obj) - px) ** 2, axis=1))))
    return pose


# ---------------------------------------------------------------------------------------------
# Locating points


def _normalised(intr: Intrinsics, px) -> np.ndarray:
    """Pixels (N, 2) to undistorted normalised camera coordinates (N, 2)."""
    pts = np.asarray(px, np.float64).reshape(-1, 1, 2)
    return cv2.undistortPoints(pts, intr.K, intr.dist).reshape(-1, 2)


def triangulate(
    observations: Sequence[tuple[Intrinsics, CameraPose, Sequence[float]]],
) -> np.ndarray:
    """3D point (screen frame, mm) seen at pixel `px` by 2+ calibrated cameras.

    Linear least squares (DLT) on undistorted normalised coordinates, then a few Gauss-Newton
    steps on the pixel reprojection error.
    """
    if len(observations) < 2:
        raise ValueError("need observations from at least 2 cameras")
    rows = []
    for intr, pose, px in observations:
        x, y = _normalised(intr, px)[0]
        P = np.hstack([pose.R, pose.t.reshape(3, 1)])
        rows += [x * P[2] - P[0], y * P[2] - P[1]]
    _, _, vt = np.linalg.svd(np.array(rows))
    X = vt[-1, :3] / vt[-1, 3]
    for _ in range(5):  # Gauss-Newton on reprojection error (pixels, undistorted)
        J, r = [], []
        for intr, pose, px in observations:
            u = _normalised(intr, px)[0]
            c = pose.R @ X + pose.t
            f = np.array([intr.K[0, 0], intr.K[1, 1]])
            r += list(f * (c[:2] / c[2] - u))
            dproj = np.array([[1 / c[2], 0, -c[0] / c[2] ** 2], [0, 1 / c[2], -c[1] / c[2] ** 2]])
            J += list(f[:, None] * (dproj @ pose.R))
        step = np.linalg.lstsq(np.array(J), -np.array(r), rcond=None)[0]
        X = X + step
        if np.linalg.norm(step) < 1e-6:
            break
    return X


def ray_plane(
    intr: Intrinsics, pose: CameraPose, px: Sequence[float], z: float = 0.0
) -> np.ndarray:
    """Single camera: where the pixel's ray meets the plane z = `z` (screen frame, mm).

    z = 0 is the glass; an object of height h resting on the glass has its top at z = -h.
    """
    x, y = _normalised(intr, px)[0]
    d = pose.R.T @ np.array([x, y, 1.0])
    c = pose.center
    if abs(d[2]) < 1e-9:
        raise ValueError("ray is parallel to the plane")
    s = (z - c[2]) / d[2]
    if s <= 0:
        raise ValueError("plane is behind the camera")
    return c + s * d


def screen_mm_to_px(spec: BoardSpec, x_mm: float, y_mm: float) -> tuple[float, float]:
    """Screen frame (mm) to screen pixels; the tablet app wants (x_px / w, y_px / h)."""
    return (x_mm / spec.mm_per_px, y_mm / spec.mm_per_px)


def screen_mm_to_normalised(spec: BoardSpec, x_mm: float, y_mm: float) -> tuple[float, float]:
    """Screen frame (mm) to the tablet app's normalised coordinates (0..1 across the screen)."""
    x_px, y_px = screen_mm_to_px(spec, x_mm, y_mm)
    return (x_px / spec.screen_px[0], y_px / spec.screen_px[1])


# ---------------------------------------------------------------------------------------------
# Object markers


def detect_marker(
    image: np.ndarray, marker_id: int, dictionary: str = DICTIONARY
) -> tuple[float, float] | None:
    """Centre pixel of ArUco marker `marker_id` in `image`, or None if it is not seen.

    The centre is the intersection of the marker's diagonals, which (unlike the mean of the
    corners) is the exact image of the marker's centre under perspective.
    """
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = cv2.aruco.ArucoDetector(_dictionary(dictionary)).detectMarkers(gray)
    if ids is None:
        return None
    for c, i in zip(corners, ids.ravel(), strict=True):
        if int(i) == marker_id:
            p = c.reshape(4, 2).astype(np.float64)
            l1 = np.cross([*p[0], 1.0], [*p[2], 1.0])
            l2 = np.cross([*p[1], 1.0], [*p[3], 1.0])
            h = np.cross(l1, l2)
            return (float(h[0] / h[2]), float(h[1] / h[2]))
    return None


# ---------------------------------------------------------------------------------------------
# Synthetic views (tests and simulation)


def look_at(center_mm, target_mm, roll_deg: float = 0.0) -> CameraPose:
    """Pose of a camera at `center_mm` looking at `target_mm` (screen frame), image x ~ screen x."""
    c, t = np.asarray(center_mm, float), np.asarray(target_mm, float)
    z = (t - c) / np.linalg.norm(t - c)
    x = np.array([1.0, 0.0, 0.0]) - z[0] * z
    if np.linalg.norm(x) < 1e-6:
        x = np.array([0.0, -1.0, 0.0]) - z[1] * z
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    a = np.radians(roll_deg)
    x, y = np.cos(a) * x + np.sin(a) * y, -np.sin(a) * x + np.cos(a) * y
    R = np.vstack([x, y, z])
    return CameraPose(R, -R @ c)


def render_screen(
    screen: np.ndarray, spec: BoardSpec, intr: Intrinsics, pose: CameraPose, supersample: int = 2
) -> np.ndarray:
    """What an ideal (distortion-free) camera sees of a screen image lying in the z = 0 plane.

    Rendered at `supersample` times the resolution and area-averaged down, to avoid aliasing.
    Outside the screen is black.
    """
    s, p = supersample, spec.mm_per_px
    # screen pixel centre (u, v) -> screen mm ((u + 0.5) p, (v + 0.5) p, 0)
    S = np.array([[p, 0, 0.5 * p], [0, p, 0.5 * p], [0, 0, 1]])
    K = intr.K.copy()
    # camera pixel centre u -> supersampled pixel centre s u + (s - 1) / 2
    K[:2] *= s
    K[0, 2] += (s - 1) / 2
    K[1, 2] += (s - 1) / 2
    H = K @ np.column_stack([pose.R[:, 0], pose.R[:, 1], pose.t]) @ S
    w, h = intr.image_size
    big = cv2.warpPerspective(screen, H, (w * s, h * s), flags=cv2.INTER_LINEAR)
    return cv2.resize(big, (w, h), interpolation=cv2.INTER_AREA) if s > 1 else big
