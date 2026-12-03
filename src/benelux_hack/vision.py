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
import warnings
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

from .board import DICTIONARY, BoardSpec

OBJECT_MARKER_IDS = range(90, 100)  # ids for markers stuck on objects (not used by the board)


def _require_aruco(*attrs: str):
    """Return cv2.aruco after checking OpenCV >= 4.7 exposes the required ArUco APIs."""
    aruco = getattr(cv2, "aruco", None)
    missing = [attr for attr in attrs if aruco is None or not hasattr(aruco, attr)]
    if aruco is None or missing:
        version = getattr(cv2, "__version__", "unknown")
        detail = "cv2.aruco module" if aruco is None else ", ".join(missing)
        raise RuntimeError(
            f"OpenCV {version} is missing {detail}: install OpenCV >= 4.7 with ArUco support "
            "(e.g. `pip install 'opencv-python>=4.7'` or `'opencv-contrib-python>=4.7'`; "
            "see docs/CAMERAS.md)"
        )
    return aruco


def _dictionary(name: str = DICTIONARY) -> cv2.aruco.Dictionary:
    aruco = _require_aruco("getPredefinedDictionary", name)
    return aruco.getPredefinedDictionary(getattr(aruco, name))


def n_board_markers(spec: BoardSpec) -> int:
    cols, rows = spec.squares
    return cols * rows // 2


# ---------------------------------------------------------------------------------------------
# Board


def charuco_board(spec: BoardSpec) -> cv2.aruco.CharucoBoard:
    """The ChArUco board in mm (square/marker lengths are whole pixels times the pixel pitch)."""
    aruco = _require_aruco("CharucoBoard")
    return aruco.CharucoBoard(spec.squares, spec.square_mm, spec.marker_mm, _dictionary())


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
    image: np.ndarray, spec: BoardSpec, refine_win: int = 3
) -> tuple[np.ndarray, np.ndarray]:
    """ChArUco corners in `image`: (N, 2) float pixels and (N,) int corner ids (N may be 0).

    OpenCV 4.13's CharucoDetector returns corners about +0.5 px off in x and y (measured on
    synthetic views); a final cornerSubPix with half-window `refine_win` removes that bias.
    3 (a 7x7 window) is as good as 5 on a big, near board and stays inside the white gap next
    to each corner on a small or far one, where 5 reaches into the markers.
    Set refine_win=0 to keep OpenCV's raw corners.
    """
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    aruco = _require_aruco("CharucoDetector")
    corners, ids, _, _ = aruco.CharucoDetector(charuco_board(spec)).detectBoard(gray)
    if ids is None or len(ids) == 0:
        return np.zeros((0, 2)), np.zeros(0, int)
    if refine_win > 0:
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4)
        win = (refine_win, refine_win)
        corners = cv2.cornerSubPix(gray, corners.astype(np.float32), win, (-1, -1), criteria)
    return corners.reshape(-1, 2).astype(np.float64), ids.ravel().astype(int)


def view_problem(ids: np.ndarray, spec: BoardSpec, min_corners: int) -> str | None:
    """Why these detected corner ids cannot fit a pose or a calibration, or None if they can.

    Needs `min_corners` corners that span the plane: corners along one row (glare, the arm or the
    image edge hiding the rest) give a NaN pose and crash OpenCV's calibration.
    """
    ids = np.asarray(ids, int).ravel()
    if len(ids) < min_corners:
        return f"only {len(ids)} board corners found, need {min_corners}"
    xy = board_corners_screen_mm(spec)[ids, :2]
    spread = np.linalg.svd(xy - xy.mean(axis=0), compute_uv=False) / np.sqrt(len(xy))
    if spread[1] < 0.25 * spec.square_mm:
        return f"the {len(ids)} board corners found lie along a line: show more of the board"
    return None


def check_image_size(image: np.ndarray, image_size: Sequence[int]) -> None:
    """Raise ValueError if `image` is not `image_size` (width, height)."""
    size = (image.shape[1], image.shape[0])
    if size != tuple(image_size):
        raise ValueError(
            f"image is {size[0]}x{size[1]} but the calibration is for "
            f"{image_size[0]}x{image_size[1]}: capture at the calibrated resolution"
        )


def sharpness(image: np.ndarray) -> float:
    """Focus score: variance of the Laplacian. Higher is sharper; compare one scene only."""
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _write_json(path: str | Path, data: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2))


# ---------------------------------------------------------------------------------------------
# Intrinsics


@dataclass
class Intrinsics:
    K: np.ndarray  # 3x3 camera matrix
    dist: np.ndarray  # OpenCV distortion coefficients (k1, k2, p1, p2, k3)
    rms: float  # calibration RMS reprojection error, px
    image_size: tuple[int, int]  # (width, height) px
    n_views: int = 0  # views the calibration actually used
    focus: int | None = None  # fixed C920 focus used when calibrated, if known

    def to_dict(self) -> dict:
        data = {
            "K": np.asarray(self.K).tolist(),
            "dist": np.asarray(self.dist).ravel().tolist(),
            "rms": float(self.rms),
            "image_size": list(self.image_size),
            "n_views": int(self.n_views),
        }
        if self.focus is not None:
            data["focus"] = int(self.focus)
        return data

    @classmethod
    def from_dict(cls, d: dict) -> Intrinsics:
        raw_focus = d.get("focus")
        return cls(
            np.array(d["K"], float),
            np.array(d["dist"], float),
            float(d["rms"]),
            (int(d["image_size"][0]), int(d["image_size"][1])),
            int(d.get("n_views", 0)),
            None if raw_focus is None else int(raw_focus),
        )

    def save(self, path: str | Path) -> None:
        _write_json(path, self.to_dict())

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

    Views that are unreadable (None), have fewer than `min_corners` corners or whose corners lie
    along one line are skipped with a warning; `Intrinsics.n_views` counts the views used. All
    views must have the same size (ValueError otherwise). k3 is fixed at 0 by default: the C920
    has mild distortion and a free k3 overfits with a planar target and few views.
    """
    obj_all = board_corners_screen_mm(spec).astype(np.float32)
    obj_pts, img_pts, size = [], [], None
    for k, image in enumerate(images):
        if image is None:
            warnings.warn(f"view {k}: unreadable image, skipped", stacklevel=2)
            continue
        if size is None:
            size = (image.shape[1], image.shape[0])
        check_image_size(image, size)
        px, ids = detect(image, spec)
        problem = view_problem(ids, spec, min_corners)
        if problem:
            warnings.warn(f"view {k}: {problem}, skipped", stacklevel=2)
            continue
        obj_pts.append(obj_all[ids])
        img_pts.append(px.astype(np.float32).reshape(-1, 1, 2))
    if len(obj_pts) < 3:
        raise ValueError(f"need at least 3 usable views, got {len(obj_pts)}")
    rms, K, dist, _, _ = cv2.calibrateCamera(obj_pts, img_pts, size, None, None, flags=flags)
    return Intrinsics(K, dist.ravel(), float(rms), size, len(obj_pts))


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
        _write_json(path, self.to_dict())

    @classmethod
    def load(cls, path: str | Path) -> CameraPose:
        return cls.from_dict(json.loads(Path(path).read_text()))


def project(intr: Intrinsics, pose: CameraPose, xyz_mm: np.ndarray) -> np.ndarray:
    """Screen-frame points (N, 3) or (3,) to image pixels (N, 2), with lens distortion."""
    pts = np.asarray(xyz_mm, np.float64).reshape(-1, 3)
    rvec, _ = cv2.Rodrigues(pose.R)
    px, _ = cv2.projectPoints(pts, rvec, pose.t.reshape(3, 1), intr.K, intr.dist)
    return px.reshape(-1, 2)


def _solve_pose(
    px: np.ndarray, ids: np.ndarray, intr: Intrinsics, spec: BoardSpec, min_corners: int
) -> CameraPose:
    problem = view_problem(ids, spec, min_corners)
    if problem:
        raise ValueError(problem)
    obj = board_corners_screen_mm(spec)[ids]
    ok, rvec, tvec = cv2.solvePnP(obj, px, intr.K, intr.dist, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        raise ValueError("solvePnP failed")
    rvec, tvec = cv2.solvePnPRefineLM(obj, px, intr.K, intr.dist, rvec, tvec)
    R, _ = cv2.Rodrigues(rvec)
    pose = CameraPose(R, tvec.ravel(), 0.0, len(ids))
    pose.rms = float(np.sqrt(np.mean(np.sum((project(intr, pose, obj) - px) ** 2, axis=1))))
    if not (np.isfinite(pose.rms) and np.all(np.isfinite(pose.t))):
        raise ValueError("the pose fit did not converge (NaN)")
    if pose.center[2] >= 0:
        raise ValueError("the pose puts the camera behind the screen: bad detection")
    return pose


def camera_pose(
    image: np.ndarray, intr: Intrinsics, spec: BoardSpec, min_corners: int = 6
) -> CameraPose:
    """Pose of the camera in the screen frame from one view of the board on the tablet.

    The board lies in the screen plane, so OpenCV's planar solver is used and refined with
    Levenberg-Marquardt. `CameraPose.rms` is the reprojection error (px); a good fit is < 0.5 px.
    Raises ValueError if the image is not `intr.image_size`, or if the corners found are too few
    or lie along one line.
    """
    check_image_size(image, intr.image_size)
    px, ids = detect(image, spec)
    return _solve_pose(px, ids, intr, spec, min_corners)


def camera_pose_frames(
    images: Sequence[np.ndarray], intr: Intrinsics, spec: BoardSpec, min_corners: int = 6
) -> tuple[CameraPose, float, int]:
    """Pose from several frames of a still scene: (pose, spread_mm, frames_used).

    Each corner's pixel position is averaged over the usable frames that saw it (it must be seen
    in at least half of them), then one pose is fitted. `spread_mm` is the largest distance from
    that pose's centre to a single frame's pose centre: several mm means noisy images (exposure,
    focus, glare) or something moved. Raises ValueError if no frame is usable.
    """
    n_ids = (spec.squares[0] - 1) * (spec.squares[1] - 1)
    sums, counts = np.zeros((n_ids, 2)), np.zeros(n_ids, int)
    centers, last_error = [], "no frames"
    for image in images:
        check_image_size(image, intr.image_size)
        px, ids = detect(image, spec)
        try:
            centers.append(_solve_pose(px, ids, intr, spec, min_corners).center)
        except ValueError as error:
            last_error = str(error)
            continue
        np.add.at(sums, ids, px)
        np.add.at(counts, ids, 1)
    if not centers:
        raise ValueError(f"no usable frame: {last_error}")
    ids = np.flatnonzero(counts * 2 >= len(centers))
    pose = _solve_pose(sums[ids] / counts[ids, None], ids, intr, spec, min_corners)
    spread = max(float(np.linalg.norm(c - pose.center)) for c in centers)
    return pose, spread, len(centers)


# ---------------------------------------------------------------------------------------------
# Locating points


def _normalised(intr: Intrinsics, px) -> np.ndarray:
    """Pixels (N, 2) to undistorted normalised camera coordinates (N, 2)."""
    pts = np.asarray(px, np.float64).reshape(-1, 1, 2)
    return cv2.undistortPoints(pts, intr.K, intr.dist).reshape(-1, 2)


Observation = tuple[Intrinsics, CameraPose, Sequence[float]]


@dataclass
class Triangulation:
    xyz: np.ndarray  # (3,) screen frame, mm
    reproj_px: np.ndarray  # reprojection error of each observation used, px
    used: tuple[int, ...]  # indices of the observations used


def _reproj_px(intr: Intrinsics, pose: CameraPose, u: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Residual (2,) in pixels (undistorted) of point X against normalised observation u."""
    c = pose.R @ X + pose.t
    return np.array([intr.K[0, 0], intr.K[1, 1]]) * (c[:2] / c[2] - u)


def _triangulate(observations: Sequence[Observation]) -> tuple[np.ndarray, np.ndarray]:
    if len(observations) < 2:
        raise ValueError("need observations from at least 2 cameras")
    centers = [pose.center for _, pose, _ in observations]
    for i in range(len(centers)):
        for j in range(i):
            if np.linalg.norm(centers[i] - centers[j]) < 1.0:
                raise ValueError(f"observations {j} and {i} come from the same camera position")
    us = [_normalised(intr, px)[0] for intr, _, px in observations]
    rows = []
    for (_, pose, _), (x, y) in zip(observations, us, strict=True):
        P = np.hstack([pose.R, pose.t.reshape(3, 1)])
        rows += [x * P[2] - P[0], y * P[2] - P[1]]
    _, _, vt = np.linalg.svd(np.array(rows))
    if abs(vt[-1, 3]) < 1e-12:
        raise ValueError("the rays meet at infinity (parallel)")
    X = vt[-1, :3] / vt[-1, 3]

    def check_in_front(X: np.ndarray) -> None:
        if not np.all(np.isfinite(X)):
            raise ValueError("triangulation produced a non-finite point")
        for k, (_, pose, _) in enumerate(observations):
            if not ((pose.R @ X + pose.t)[2] > 1.0):
                raise ValueError(f"the rays meet behind camera {k}: they see different things")

    for _ in range(5):  # Gauss-Newton on reprojection error (pixels, undistorted)
        check_in_front(X)
        J, r = [], []
        for (intr, pose, _), u in zip(observations, us, strict=True):
            c = pose.R @ X + pose.t
            f = np.array([intr.K[0, 0], intr.K[1, 1]])
            r += list(_reproj_px(intr, pose, u, X))
            dproj = np.array([[1 / c[2], 0, -c[0] / c[2] ** 2], [0, 1 / c[2], -c[1] / c[2] ** 2]])
            J += list(f[:, None] * (dproj @ pose.R))
        sv = np.linalg.svd(np.array(J), compute_uv=False)
        if not np.all(np.isfinite(sv)) or sv[0] == 0 or sv[-1] < 1e-3 * sv[0]:
            raise ValueError("the rays are almost parallel: the cameras are too close together")
        step = np.linalg.lstsq(np.array(J), -np.array(r), rcond=None)[0]
        X = X + step
        if np.linalg.norm(step) < 1e-6:
            break
    check_in_front(X)
    errors = np.array(
        [
            np.linalg.norm(_reproj_px(intr, pose, u, X))
            for (intr, pose, _), u in zip(observations, us, strict=True)
        ]
    )
    return X, errors


def triangulate(observations: Sequence[Observation]) -> np.ndarray:
    """3D point (screen frame, mm) seen at pixel `px` by 2+ calibrated cameras.

    Linear least squares (DLT) on undistorted normalised coordinates, then a few Gauss-Newton
    steps on the pixel reprojection error. Raises ValueError if two observations come from the
    same camera position, if the rays are (almost) parallel, or if the point lands behind a
    camera (the cameras saw different things). Use `triangulate_robust` to also check how well
    the cameras agree.
    """
    return _triangulate(observations)[0]


def triangulate_robust(
    observations: Sequence[Observation], max_reproj_px: float = 10.0
) -> Triangulation:
    """`triangulate` plus an agreement check and, with 3+ cameras, outlier rejection.

    Tries all the observations first, then every subset one smaller, down to pairs, and keeps
    the first size whose best subset is in front of all its cameras with every reprojection
    error <= `max_reproj_px`. With 2 cameras a disagreement cannot be pinned on one of them, so
    it raises ValueError (a false marker detection or a bumped camera) instead of guessing.
    """
    n, last_error = len(observations), "need observations from at least 2 cameras"
    for size in range(n, 1, -1):
        best = None
        for used in combinations(range(n), size):
            try:
                X, errors = _triangulate([observations[k] for k in used])
            except ValueError as error:
                last_error = str(error)
                continue
            if not np.all(np.isfinite(errors)) or errors.max() > max_reproj_px:
                last_error = f"the cameras disagree by {errors.max():.0f} px"
                continue
            if best is None or errors.max() < best.reproj_px.max():
                best = Triangulation(X, errors, used)
        if best is not None:
            return best
    raise ValueError(last_error)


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
    aruco = _require_aruco("ArucoDetector")
    corners, ids, _ = aruco.ArucoDetector(_dictionary(dictionary)).detectMarkers(gray)
    if ids is None:
        return None
    for c, i in zip(corners, ids.ravel(), strict=True):
        if int(i) == marker_id:
            p = c.reshape(4, 2).astype(np.float64)
            l1 = np.cross([*p[0], 1.0], [*p[2], 1.0])
            l2 = np.cross([*p[1], 1.0], [*p[3], 1.0])
            h = np.cross(l1, l2)
            if not np.isfinite(h[2]) or abs(h[2]) < 1e-12:
                continue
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
