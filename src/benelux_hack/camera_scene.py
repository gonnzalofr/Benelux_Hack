"""Live camera scene: where each camera is, what it sees, and where the marked objects are in 3D.

The core of scripts/camera_view.py, kept free of threads, sockets and camera handles so it can be
tested. Every camera frame goes through `FrameDetector.process` (one ArUco pass for the ChArUco
board and the object markers 90-99, a live pose when the board is seen well, a sharpness score);
`Scene` keeps the latest result per camera, tells moving cameras from pose jitter, triangulates
the markers seen by two or more cameras at about the same time, rates the camera placement and
turns everything into one JSON-ready dict for the page.

Frames are vision.py's: the SCREEN frame (mm, origin at the screen's top-left pixel corner, x
right, y down, z into the screen, so a point above the glass has z < 0). Cameras can be anywhere:
a camera's pose is solved again from the board on every frame that shows enough of it. When the
board is not visible (the tablet shows the tap app, the arm covers it), or the pose is locked,
the last good pose is kept, or the one saved by `camera_calibrate.py pose`, and the scene says so.
"""

from __future__ import annotations

import math
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from benelux_hack.bench import TabletFrame
from benelux_hack.board import BoardSpec, screen_mm_to_arm_mm
from benelux_hack.vision import (
    OBJECT_MARKER_IDS,
    CameraPose,
    Intrinsics,
    _dictionary,
    _solve_pose,
    board_corners_screen_mm,
    charuco_board,
    n_board_markers,
    project,
    ray_plane,
    triangulate_robust,
)

C920_HFOV_DEG = 70.4  # Logitech C920 horizontal field of view (16:9)
POSE_MIN_CORNERS = 6
# A live pose is only trusted from a good view: enough corners, spread over the board, and a
# tight fit. A guessed lens (no intrinsics: no distortion model) cannot fit as tightly.
GOOD_POSE_CORNERS = 12
GOOD_POSE_SPAN = (3, 2)  # the corners seen must span at least this many squares across x, y
GOOD_POSE_RMS_PX = 1.5  # calibration wants < 0.5 px; a live pose may be a little looser
GOOD_POSE_RMS_GUESS_PX = 4.0
# Moving vs jitter: a pose this far from the settled one, two frames running, means the camera
# (or the tablet) is moving; it has settled again after SETTLE_FRAMES poses within SETTLE_MM.
MOVED_MM = 8.0
MOVED_DEG = 1.0
MOVED_FRAMES = 2
SETTLE_MM = 2.0
SETTLE_DEG = 0.3
SETTLE_FRAMES = 5
AVERAGE_FRAMES = 10  # good views kept for "save pose" (corners averaged, like camera_calibrate)
NOISE_PX = 1.0  # marker detection noise assumed by the expected-error map (H.264, sub-pixel)
MAX_COND = 1e7  # cells whose stereo geometry is this ill-conditioned are left out of the map
STEREO_WINDOW_S = 0.5  # observations of one marker closer than this in time are triangulated
MARKER_TTL_S = 2.0  # a located object is dropped from the scene after this long unseen
TRAIL_LEN = 60
MAX_REPROJ_PX = 10.0
LOG_REPEAT_S = 10.0  # the same warning is logged at most this often


def nominal_intrinsics(size: tuple[int, int], hfov_deg: float = C920_HFOV_DEG) -> Intrinsics:
    """A distortion-free pinhole guess for an uncalibrated camera (C920 field of view)."""
    w, h = size
    f = (w / 2) / math.tan(math.radians(hfov_deg) / 2)
    K = np.array([[f, 0.0, (w - 1) / 2], [0.0, f, (h - 1) / 2], [0.0, 0.0, 1.0]])
    return Intrinsics(K, np.zeros(5), float("nan"), (int(w), int(h)), 0)


def scaled_intrinsics(
    intr: Intrinsics, size: tuple[int, int], max_aspect_diff: float = 0.02
) -> Intrinsics:
    """The same lens at another capture size of the same aspect (the C920 scales its sensor).

    Raises ValueError if the aspect ratio changes (e.g. 16:9 -> 4:3 USB fallback).
    """
    if size[0] <= 0 or size[1] <= 0 or intr.image_size[0] <= 0 or intr.image_size[1] <= 0:
        raise ValueError(f"invalid image size: {intr.image_size} -> {size}")
    sx, sy = size[0] / intr.image_size[0], size[1] / intr.image_size[1]
    if abs(sx - sy) > max_aspect_diff * max(sx, sy):
        raise ValueError(
            f"aspect ratio mismatch: {intr.image_size[0]}x{intr.image_size[1]} -> "
            f"{size[0]}x{size[1]}"
        )
    K = intr.K.copy()
    K[0] *= sx
    K[1] *= sy
    K[0, 2] = (intr.K[0, 2] + 0.5) * sx - 0.5
    K[1, 2] = (intr.K[1, 2] + 0.5) * sy - 0.5
    return Intrinsics(K, intr.dist.copy(), intr.rms, (int(size[0]), int(size[1])), intr.n_views)


def _marker_centre(corners: np.ndarray) -> tuple[float, float] | None:
    """Intersection of the marker's diagonals: the exact image of its centre (vision.py)."""
    p = corners.reshape(4, 2).astype(np.float64)
    h = np.cross(np.cross([*p[0], 1.0], [*p[2], 1.0]), np.cross([*p[1], 1.0], [*p[3], 1.0]))
    if abs(h[2]) < 1e-12:
        return None
    return (float(h[0] / h[2]), float(h[1] / h[2]))


def sharpness_score(gray: np.ndarray, box: tuple[int, int, int, int] | None = None) -> float:
    """Variance of the Laplacian (higher = sharper) in `box` (x0, y0, x1, y1), else the centre."""
    h, w = gray.shape[:2]
    if box is None:
        box = (w // 4, h // 4, 3 * w // 4, 3 * h // 4)
    x0, y0, x1, y1 = (int(v) for v in box)
    roi = gray[max(y0, 0) : min(y1, h), max(x0, 0) : min(x1, w)]
    if roi.size < 100:
        return 0.0
    try:
        return float(cv2.Laplacian(roi, cv2.CV_64F).var())
    except cv2.error:
        return 0.0


@dataclass
class FrameResult:
    """What one frame of one camera showed."""

    time: float  # when the frame was read (before processing)
    size: tuple[int, int]
    corners_px: np.ndarray  # (N, 2)
    corner_ids: np.ndarray  # (N,)
    pose: CameraPose | None  # solved from this frame, if the board was visible enough
    pose_problem: str | None
    markers: dict[int, dict]
    sharpness: float = 0.0
    process_ms: float = 0.0


class FrameDetector:
    """ChArUco corners, object markers and the live pose of one camera's frames.

    One ArUco pass finds every marker; the board's markers go to the ChArUco interpolation and
    ids 90-99 become objects. Detectors are cached, so keep one FrameDetector per camera thread
    (OpenCV detectors are not shared between threads). Corners get the same cornerSubPix
    refinement as `vision.detect`, so they match it exactly.
    """

    def __init__(self, spec: BoardSpec, refine_win: int = 3) -> None:
        self.spec = spec
        self.refine_win = refine_win
        self.n_board = n_board_markers(spec)
        self.aruco = cv2.aruco.ArucoDetector(_dictionary())
        self.charuco = cv2.aruco.CharucoDetector(charuco_board(spec))

    def process(self, image: np.ndarray, intr: Intrinsics, at: float | None = None) -> FrameResult:
        start = time.perf_counter()
        stamp = time.time() if at is None else at
        h, w = image.shape[:2]
        try:
            gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            corners, ids, _ = self.aruco.detectMarkers(gray)
            ids = np.zeros(0, int) if ids is None else ids.ravel().astype(int)
            board = [k for k, i in enumerate(ids) if i < self.n_board]
            markers: dict[int, dict] = {}
            for k, i in enumerate(ids):
                if int(i) in OBJECT_MARKER_IDS:
                    centre = _marker_centre(corners[k])
                    if centre is not None:
                        markers[int(i)] = {
                            "center": centre,
                            "corners": corners[k].reshape(4, 2).astype(float).tolist(),
                        }
            px, cids = np.zeros((0, 2)), np.zeros(0, int)
            if board:
                cc, ci, _, _ = self.charuco.detectBoard(
                    gray,
                    markerCorners=tuple(corners[k] for k in board),
                    markerIds=ids[board].reshape(-1, 1).astype(np.int32),
                )
                if ci is not None and len(ci):
                    if self.refine_win > 0:
                        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4)
                        win = (self.refine_win, self.refine_win)
                        cc = cv2.cornerSubPix(gray, cc.astype(np.float32), win, (-1, -1), criteria)
                    px, cids = cc.reshape(-1, 2).astype(np.float64), ci.ravel().astype(int)
        except cv2.error as error:
            return FrameResult(
                stamp,
                (w, h),
                np.zeros((0, 2)),
                np.zeros(0, int),
                None,
                f"detection error: {error}",
                {},
                0.0,
                (time.perf_counter() - start) * 1000,
            )
        pose, problem = None, None
        if len(cids) == 0:
            problem = "board not visible"  # e.g. the tablet shows the tap app
        else:
            try:
                pose = _solve_pose(px, cids, intr, self.spec, POSE_MIN_CORNERS)
            except (ValueError, cv2.error) as error:
                problem = str(error)
        box = None
        if len(px) >= 4:
            (x0, y0), (x1, y1) = px.min(axis=0), px.max(axis=0)
            box = (int(x0), int(y0), int(x1) + 1, int(y1) + 1)
        return FrameResult(
            stamp,
            (w, h),
            px,
            cids,
            pose,
            problem,
            markers,
            sharpness_score(gray, box),
            (time.perf_counter() - start) * 1000,
        )


def process_frame(
    image: np.ndarray, intr: Intrinsics, spec: BoardSpec, at: float | None = None
) -> FrameResult:
    """One-off `FrameDetector(spec).process` (tests, scripts); threads keep their detector."""
    return FrameDetector(spec).process(image, intr, at)


def corner_span(ids: np.ndarray, spec: BoardSpec) -> tuple[int, int]:
    """How many squares the seen corners span across the board's x and y."""
    if len(ids) == 0:
        return (0, 0)
    per_row = spec.squares[0] - 1
    cols, rows = ids % per_row, ids // per_row
    return (int(cols.max() - cols.min()), int(rows.max() - rows.min()))


def pose_change(a: CameraPose, b: CameraPose) -> tuple[float, float]:
    """(distance between the camera centres in mm, rotation between them in degrees)."""
    d = float(np.linalg.norm(a.center - b.center))
    cos = (np.trace(a.R.T @ b.R) - 1) / 2
    return d, math.degrees(math.acos(max(-1.0, min(1.0, cos))))


def average_pose(
    views: list[tuple[np.ndarray, np.ndarray]], intr: Intrinsics, spec: BoardSpec
) -> tuple[CameraPose, float]:
    """Pose from several frames of a still camera: each corner averaged over the frames that saw
    it in at least half of them (as `vision.camera_pose_frames`), and the spread (mm) of the
    single-frame camera centres around the averaged one."""
    sums: dict[int, np.ndarray] = {}
    counts: dict[int, int] = {}
    centres = []
    for px, ids in views:
        for p, i in zip(px, ids, strict=True):
            sums[int(i)] = sums.get(int(i), np.zeros(2)) + p
            counts[int(i)] = counts.get(int(i), 0) + 1
        try:
            centres.append(_solve_pose(px, ids, intr, spec, POSE_MIN_CORNERS).center)
        except (ValueError, cv2.error):
            pass
    keep = sorted(i for i, n in counts.items() if n * 2 >= len(views))
    px = np.array([sums[i] / counts[i] for i in keep])
    try:
        pose = _solve_pose(px, np.array(keep, int), intr, spec, POSE_MIN_CORNERS)
    except cv2.error as error:
        raise ValueError(f"pose fit failed: {error}") from error
    spread = max((float(np.linalg.norm(c - pose.center)) for c in centres), default=0.0)
    return pose, spread


def footprint(intr: Intrinsics, pose: CameraPose, z: float = 0.0, far_mm: float = 1500.0):
    """The part of the plane z = `z` the camera sees: its image border projected onto the plane.

    Border rays that never reach the plane (the camera looks over the horizon) are cut at
    `far_mm` along the plane, so the polygon stays finite. Returns a list of (x, y) in mm.
    """
    w, h = intr.image_size
    n = 12
    border = (
        [(w * k / n, 0) for k in range(n)]
        + [(w, h * k / n) for k in range(n)]
        + [(w - w * k / n, h) for k in range(n)]
        + [(0, h - h * k / n) for k in range(n)]
    )
    pts = cv2.undistortPoints(np.array(border, np.float64).reshape(-1, 1, 2), intr.K, intr.dist)
    c = pose.center
    out = []
    for x, y in pts.reshape(-1, 2):
        d = pose.R.T @ np.array([x, y, 1.0])
        s = (z - c[2]) / d[2] if abs(d[2]) > 1e-9 else -1.0
        if s <= 0:  # parallel or away from the plane: go far along the ray's direction instead
            flat = np.array([d[0], d[1]])
            norm = np.linalg.norm(flat)
            if norm < 1e-9:
                continue
            p = c[:2] + far_mm * flat / norm
        else:
            p = (c + s * d)[:2]
            if np.linalg.norm(p - c[:2]) > far_mm:
                p = c[:2] + far_mm * (p - c[:2]) / np.linalg.norm(p - c[:2])
        out.append((float(p[0]), float(p[1])))
    return out


def screen_outline_mm(spec: BoardSpec, per_edge: int = 16) -> np.ndarray:
    """The screen's border in the screen frame, sampled so a distorted lens bends it right."""
    w, h = spec.px_to_mm(*spec.screen_px)
    t = np.linspace(0, 1, per_edge, endpoint=False)
    edges = [
        np.column_stack([t * w, 0 * t]),
        np.column_stack([w + 0 * t, t * h]),
        np.column_stack([w - t * w, h + 0 * t]),
        np.column_stack([0 * t, h - t * h]),
    ]
    xy = np.vstack(edges)
    return np.column_stack([xy, np.zeros(len(xy))])


def _sees(intr: Intrinsics, pose: CameraPose, xyz: np.ndarray) -> np.ndarray:
    """(N,) bool: which points land inside the image, in front of the camera (no distortion)."""
    cam = xyz @ pose.R.T + pose.t
    z = cam[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = intr.K[0, 0] * cam[:, 0] / z + intr.K[0, 2]
        v = intr.K[1, 1] * cam[:, 1] / z + intr.K[1, 2]
    w, h = intr.image_size
    return (z > 1.0) & (u >= 0) & (u < w) & (v >= 0) & (v < h)


def expected_error_map(
    cams: list[tuple[Intrinsics, CameraPose]],
    lo: tuple[float, float],
    hi: tuple[float, float],
    z: float = -20.0,
    step_mm: float = 15.0,
    noise_px: float = NOISE_PX,
) -> dict:
    """Expected 3D error of a stereo-located point over a grid of the plane z = `z`.

    First-order: the 2x3 Jacobian of each camera's projection (pinhole, focal length in px)
    stacked over the cameras that see the point; covariance noise_px^2 (J^T J)^-1, and the map
    holds sqrt(trace) in mm (3D RMS). Cells seen by fewer than two cameras, or whose rays are
    nearly parallel (ill-conditioned), get None. It ranks placements; it leaves out calibration
    error, which dominates on the real bench.
    """
    xs = np.arange(lo[0] + step_mm / 2, hi[0], step_mm)
    ys = np.arange(lo[1] + step_mm / 2, hi[1], step_mm)
    gx, gy = np.meshgrid(xs, ys)
    pts = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, z)])
    info = np.zeros((len(pts), 3, 3))
    count = np.zeros(len(pts), int)
    for intr, pose in cams:
        sees = _sees(intr, pose, pts)
        cam = pts @ pose.R.T + pose.t
        cx, cy, cz = cam[:, 0], cam[:, 1], np.where(cam[:, 2] > 1.0, cam[:, 2], 1.0)
        f = np.array([intr.K[0, 0], intr.K[1, 1]])
        d = np.zeros((len(pts), 2, 3))  # d(pixel) / d(camera coords)
        d[:, 0, 0] = f[0] / cz
        d[:, 0, 2] = -f[0] * cx / cz**2
        d[:, 1, 1] = f[1] / cz
        d[:, 1, 2] = -f[1] * cy / cz**2
        J = d @ pose.R  # d(pixel) / d(screen-frame point)
        info[sees] += np.transpose(J[sees], (0, 2, 1)) @ J[sees]
        count += sees
    values: list[float | None] = []
    for k in range(len(pts)):
        if count[k] < 2 or np.linalg.cond(info[k]) > MAX_COND:
            values.append(None)
            continue
        cov = noise_px**2 * np.linalg.inv(info[k])
        values.append(round(float(np.sqrt(max(np.trace(cov), 0.0))), 3))
    return {
        "x": np.round(xs, 1).tolist(),
        "y": np.round(ys, 1).tolist(),
        "z": z,
        "step_mm": step_mm,
        "noise_px": noise_px,
        "rms_mm": values,  # row-major: y outer, x inner
        "cameras_seeing": count.tolist(),
    }


def ray_angle_deg(a: CameraPose, b: CameraPose, point: np.ndarray) -> float:
    """Angle between the two cameras' lines of sight to `point` (stereo is weak below ~15 deg)."""
    u, v = a.center - point, b.center - point
    denom = float(np.linalg.norm(u) * np.linalg.norm(v))
    if denom < 1e-12:
        return 0.0
    cos = float(u @ v) / denom
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


class ArmFrame:
    """Screen frame <-> the Dobot's frame on the table, from a fitted (or nominal) TabletFrame."""

    def __init__(self, spec: BoardSpec, frame: TabletFrame, source: str) -> None:
        self.spec, self.frame, self.source = spec, frame, source

    def to_arm(self, x_mm: float, y_mm: float) -> tuple[float, float]:
        return screen_mm_to_arm_mm(self.spec, self.frame, x_mm, y_mm)

    def to_screen(self, x_arm: float, y_arm: float) -> tuple[float, float]:
        u, v = self.frame.to_px((x_arm, y_arm))
        w, h = self.spec.screen_px
        su, sv = u / self.frame.size_px[0], v / self.frame.size_px[1]
        return (su * w * self.spec.mm_per_px, sv * h * self.spec.mm_per_px)

    def to_dict(self) -> dict:
        """The base, the workspace box and the reach arc, drawn in the screen frame (mm)."""
        box = [(150.0, -150.0), (300.0, -150.0), (300.0, 150.0), (150.0, 150.0)]
        arc = [
            (310.0 * math.cos(math.radians(a)), 310.0 * math.sin(math.radians(a)))
            for a in range(-90, 91, 3)
        ]
        return {
            "source": self.source,
            "base": self.to_screen(0.0, 0.0),
            "forward": self.to_screen(100.0, 0.0),
            "box": [self.to_screen(*p) for p in box],
            "reach": [self.to_screen(*p) for p in arc],
        }


def nominal_arm_frame(spec: BoardSpec, centre_mm: float = 220.0) -> ArmFrame:
    """The documented placement: screen centred `centre_mm` in front of the base, top edge away
    from the arm; screen right is arm -y, screen down is arm -x (bench_sim.nominal_frame)."""
    from benelux_hack.bench import Affine

    w, h = spec.screen_px
    p = spec.mm_per_px
    affine = Affine(0.0, -p, centre_mm + p * h / 2, -p, 0.0, p * w / 2)
    return ArmFrame(spec, TabletFrame(affine, (w, h)), "nominal (not measured)")


@dataclass
class CameraTrack:
    """Everything the scene knows about one camera."""

    name: str
    intr: Intrinsics
    intr_source: str  # "calibrated" (a file) or "guess" (nominal C920)
    slug: str = ""
    pose: CameraPose | None = None
    pose_source: str = ""  # "live", "held", "locked", "saved" or ""
    pose_time: float = 0.0
    saved_pose: CameraPose | None = None  # the calibration file's pose, for drift
    measured: CameraPose | None = None  # latest good live pose, even while locked
    last: FrameResult | None = None
    frames: int = 0
    frame_times: deque = field(default_factory=lambda: deque(maxlen=30))
    centres: deque = field(default_factory=lambda: deque(maxlen=TRAIL_LEN))
    jitter: deque = field(default_factory=lambda: deque(maxlen=20))
    good_views: deque = field(default_factory=lambda: deque(maxlen=AVERAGE_FRAMES))
    sharp_peak: float = 0.0
    error: str | None = None
    locked: bool = False
    moving: bool = False
    settled_pose: CameraPose | None = None  # where it was when it last stood still
    far_frames: int = 0  # consecutive poses far from `settled_pose`
    still_frames: int = 0  # consecutive poses close to the previous one


@dataclass
class LocatedObject:
    marker_id: int
    xyz: np.ndarray
    time: float
    cameras: list[str]
    reproj_px: list[float]
    method: str  # "stereo" or "one camera at z=..."
    dt_ms: float = 0.0  # time between the frames it was triangulated from
    trail: deque = field(default_factory=lambda: deque(maxlen=TRAIL_LEN))


class Scene:
    """The latest view of every camera, the located objects and an event log. Not thread-safe:
    the caller serialises every call (camera_view.py holds one lock)."""

    def __init__(
        self, spec: BoardSpec, object_height_mm: float = 20.0, arm: ArmFrame | None = None
    ) -> None:
        self.spec = spec
        self.object_height_mm = object_height_mm
        self.arm = arm or nominal_arm_frame(spec)
        self.tracks: dict[str, CameraTrack] = {}
        self.objects: dict[int, LocatedObject] = {}
        self.events: deque = deque(maxlen=60)
        self.started = time.time()
        self._logged: dict[str, float] = {}
        self._board_mm = board_corners_screen_mm(spec)
        self._static = {
            "screen_mm": list(spec.px_to_mm(*spec.screen_px)),
            "board_corners_mm": np.round(self._board_mm, 2).tolist(),
            "arm": self.arm.to_dict(),
        }
        self._placement_key: tuple | None = None
        self._placement: dict | None = None

    def log(
        self, text: str, level: str = "info", at: float | None = None, key: str | None = None
    ) -> None:
        """Add an event; with `key`, the same kind of event is logged at most every 10 s."""
        stamp = time.time() if at is None else at
        if key is not None:
            if stamp - self._logged.get(key, -math.inf) < LOG_REPEAT_S:
                return
            self._logged[key] = stamp
        self.events.append({"time": stamp, "text": text, "level": level})

    def add_camera(
        self,
        name: str,
        intr: Intrinsics,
        intr_source: str,
        saved_pose: CameraPose | None = None,
        slug: str = "",
    ) -> CameraTrack:
        track = CameraTrack(name, intr, intr_source, slug)
        if saved_pose is not None:
            track.pose, track.pose_source, track.pose_time = saved_pose, "saved", 0.0
            track.saved_pose = saved_pose
            track.settled_pose = saved_pose
            track.centres.append(saved_pose.center.copy())
        self.tracks[name] = track
        lens = "calibrated lens" if intr_source == "calibrated" else "lens GUESSED (no intrinsics)"
        self.log(f"{name}: added, {lens}" + (", saved pose loaded" if saved_pose else ""))
        return track

    def adapt_intrinsics(self, name: str, size: tuple[int, int]) -> None:
        """Adjust a camera's lens model when frames arrive at a different size.

        Same-aspect resizes scale K and keep `intr_source`; an aspect-ratio mismatch (e.g.
        16:9 -> 4:3 USB fallback) downgrades to a nominal pinhole guess and logs a warning.
        """
        track = self.tracks[name]
        if tuple(track.intr.image_size) == size:
            return
        old = track.intr.image_size
        track.good_views.clear()
        try:
            track.intr = scaled_intrinsics(track.intr, size)
            self.log(
                f"{name}: frames are {size[0]}x{size[1]}, lens model scaled from {old[0]}x{old[1]}",
                "warn",
            )
        except ValueError as error:
            track.intr = nominal_intrinsics(size)
            track.intr_source = "guess"
            self.log(
                f"{name}: frames are {size[0]}x{size[1]} ({error}); "
                "downgrading lens to nominal guess",
                "warn",
            )

    def camera_error(self, name: str, message: str) -> None:
        track = self.tracks[name]
        if track.error != message:
            self.log(f"{name}: {message}", "bad")
        track.error = message

    def set_lock(self, name: str, locked: bool) -> None:
        track = self.tracks[name]
        if track.locked == locked:
            return
        track.locked = locked
        if locked and track.pose is not None:
            track.pose_source = "locked"
        elif not locked and track.pose_source == "locked":
            track.pose_source = (
                "saved" if track.pose_time == 0.0 and track.saved_pose is not None else "held"
            )
        self.log(f"{name}: pose {'locked' if locked else 'unlocked'}")

    def save_pose(
        self, name: str, writer: Callable[[CameraPose], None] | None = None
    ) -> tuple[CameraPose, float]:
        """The pose to save as the camera's calibration: corners averaged over the last good
        views. If `writer` is provided, it runs before in-memory state or the event log change so
        disk errors leave both untouched. ValueError if the lens is guessed or too few views."""
        track = self.tracks[name]
        if track.intr_source != "calibrated":
            raise ValueError("the lens is guessed: run camera_calibrate.py intrinsics first")
        if len(track.good_views) < AVERAGE_FRAMES // 2:
            raise ValueError("not enough good views of the board yet: hold still and show it")
        n_views = len(track.good_views)
        pose, spread = average_pose(list(track.good_views), track.intr, self.spec)
        if writer is not None:
            writer(pose)
        track.saved_pose = pose
        self.log(
            f"{name}: pose saved ({pose.n_points} corners averaged over "
            f"{n_views} frames, {pose.rms:.2f} px, spread {spread:.1f} mm)"
        )
        return pose, spread

    def update(self, name: str, result: FrameResult) -> None:
        track = self.tracks[name]
        if track.error:
            self.log(f"{name}: frames again")
        track.error = None
        track.last = result
        track.frames += 1
        track.frame_times.append(result.time)
        track.sharp_peak = max(track.sharp_peak * 0.995, result.sharpness)
        new = result.pose
        if new is not None:
            limit = GOOD_POSE_RMS_GUESS_PX if track.intr_source == "guess" else GOOD_POSE_RMS_PX
            span = corner_span(result.corner_ids, self.spec)
            if new.n_points < GOOD_POSE_CORNERS or new.rms > limit:
                result.pose_problem = (
                    f"weak view ({new.n_points} corners, {new.rms:.2f} px): pose not updated"
                )
                new = None
            elif span[0] < GOOD_POSE_SPAN[0] or span[1] < GOOD_POSE_SPAN[1]:
                result.pose_problem = "the corners seen are bunched up: pose not updated"
                new = None
        if new is not None:
            if track.measured is not None:
                jump, jump_deg = pose_change(track.measured, new)
                if jump > SETTLE_MM or jump_deg > SETTLE_DEG:
                    track.good_views.clear()  # only average views of one camera position
            track.measured = new
            track.good_views.append((result.corners_px.copy(), result.corner_ids.copy()))
            if not track.locked:
                self._live_pose(track, new, result.time)
        elif track.pose_source == "live":
            track.pose_source = "held"
            self.log(
                f"{name}: {result.pose_problem}; holding the last pose",
                at=result.time,
                key=f"held:{name}",
            )
        self._locate(result.time)

    def _live_pose(self, track: CameraTrack, new: CameraPose, at: float) -> None:
        name, old = track.name, track.pose
        if old is None:
            self.log(f"{name}: posed from {new.n_points} corners, {new.rms:.2f} px", at=at)
            track.settled_pose = new
        if old is not None:
            step, step_deg = pose_change(old, new)
            track.jitter.append(step)
            track.still_frames = (
                track.still_frames + 1 if step < SETTLE_MM and step_deg < SETTLE_DEG else 0
            )
        ref = track.settled_pose or new
        far, far_deg = pose_change(ref, new)
        track.far_frames = track.far_frames + 1 if far > MOVED_MM or far_deg > MOVED_DEG else 0
        if not track.moving and 0 < track.far_frames < MOVED_FRAMES:
            return  # one odd frame: wait for a second one before believing the jump
        if old is not None and track.pose_source not in ("live", ""):
            self.log(f"{name}: board visible again, pose is live", at=at, key=f"live:{name}")
        if not track.moving and track.far_frames >= MOVED_FRAMES:
            track.moving = True
            self.log(f"{name}: moving (or the tablet is)", "warn", at=at)
        elif track.moving and track.still_frames >= SETTLE_FRAMES:
            track.moving = False
            moved, turned = pose_change(ref, new)
            track.settled_pose = new
            self.log(
                f"{name}: settled, {moved:.0f} mm / {turned:.1f} deg from before; "
                f"now at {', '.join(f'{v:.0f}' for v in new.center)} mm",
                at=at,
            )
        track.pose, track.pose_source, track.pose_time = new, "live", at
        if not track.centres or np.linalg.norm(track.centres[-1] - new.center) > 1.0:
            track.centres.append(new.center.copy())

    def _locate(self, now: float) -> None:
        seen: dict[int, list[tuple[str, tuple[float, float], float]]] = {}
        for name, track in self.tracks.items():
            last = track.last
            if last is None or track.pose is None or now - last.time > STEREO_WINDOW_S:
                continue
            for marker_id, m in last.markers.items():
                seen.setdefault(marker_id, []).append((name, m["center"], last.time))
        for marker_id, obs in seen.items():
            names = [n for n, _, _ in obs]
            observations = [(self.tracks[n].intr, self.tracks[n].pose, px) for n, px, _ in obs]
            times = [t for _, _, t in obs]
            try:
                if len(obs) >= 2:
                    tri = triangulate_robust(observations, MAX_REPROJ_PX)
                    xyz, errors = tri.xyz, [float(e) for e in tri.reproj_px]
                    used = [names[k] for k in tri.used]
                    method = "stereo"
                else:
                    intr, pose, px = observations[0]
                    xyz = ray_plane(intr, pose, px, z=-self.object_height_mm)
                    errors, used = [], names
                    method = f"one camera, assumes {self.object_height_mm:g} mm tall"
            except ValueError as error:
                self.log(f"marker {marker_id}: {error}", "warn", at=now, key=f"tri:{marker_id}")
                continue
            obj = self.objects.get(marker_id)
            if obj is None:
                obj = self.objects[marker_id] = LocatedObject(
                    marker_id, xyz, now, used, errors, method
                )
                self.log(f"marker {marker_id}: located ({method}, {', '.join(used)})", at=now)
            obj.xyz, obj.time, obj.cameras, obj.reproj_px, obj.method = (
                xyz,
                now,
                used,
                errors,
                method,
            )
            obj.dt_ms = (max(times) - min(times)) * 1000 if len(times) > 1 else 0.0
            if not obj.trail or np.linalg.norm(obj.trail[-1] - xyz) > 1.0:
                obj.trail.append(xyz.copy())
        for marker_id in [k for k, o in self.objects.items() if now - o.time > MARKER_TTL_S]:
            del self.objects[marker_id]
            self.log(f"marker {marker_id}: lost", at=now, key=f"lost:{marker_id}")

    # -- JSON --------------------------------------------------------------------------------

    def _camera_dict(self, track: CameraTrack, now: float) -> dict:
        last, intr = track.last, track.intr
        d: dict = {
            "name": track.name,
            "error": track.error,
            "frames": track.frames,
            "fps": _fps(track.frame_times),
            "locked": track.locked,
            "intrinsics": {
                "source": track.intr_source,
                "K": intr.K.tolist(),
                "size": list(intr.image_size),
                "rms": None if not math.isfinite(intr.rms) else intr.rms,
            },
            "pose": None,
            "frame": None,
            "drift": None,
            "can_save": track.intr_source == "calibrated"
            and len(track.good_views) >= AVERAGE_FRAMES // 2,
        }
        if track.saved_pose is not None and track.measured is not None:
            mm, deg = pose_change(track.saved_pose, track.measured)
            d["drift"] = {"mm": mm, "deg": deg}
        if track.pose is not None:
            pose = track.pose
            d["pose"] = {
                "R": pose.R.tolist(),
                "t": pose.t.tolist(),
                "center": pose.center.tolist(),
                "rms": pose.rms,
                "n_points": pose.n_points,
                "source": track.pose_source,
                "age_s": None
                if track.pose_source == "saved"
                or (track.pose_time == 0.0 and track.saved_pose is not None)
                else now - track.pose_time,
                "jitter_mm": float(np.median(track.jitter)) if track.jitter else None,
                "moving": track.moving,
                "trail": [c.tolist() for c in track.centres],
                "footprint": footprint(intr, pose),
                "overlay": self._overlay(track),
            }
        if last is not None:
            d["frame"] = {
                "time": last.time,
                "age_s": now - last.time,
                "size": list(last.size),
                "corners": np.round(last.corners_px, 1).tolist(),
                "corner_ids": last.corner_ids.tolist(),
                "corner_count": int(len(last.corner_ids)),
                "board_corners": int(len(self._board_mm)),
                "pose_problem": last.pose_problem,
                "markers": {str(k): v for k, v in last.markers.items()},
                "sharpness": round(last.sharpness, 1),
                "sharpness_peak": round(track.sharp_peak, 1),
                "process_ms": round(last.process_ms, 1),
            }
        return d

    def _overlay(self, track: CameraTrack) -> dict:
        """Screen outline, board axes and located objects projected into this camera."""
        intr, pose = track.intr, track.pose
        assert pose is not None
        axes = np.array([[0, 0, 0], [50, 0, 0], [0, 50, 0], [0, 0, -50]], float)
        out = {
            "screen": _proj(intr, pose, screen_outline_mm(self.spec)),
            "axes": _proj(intr, pose, axes),
            "objects": {},
        }
        for marker_id, obj in self.objects.items():
            p = _proj(intr, pose, obj.xyz.reshape(1, 3))
            if p:
                out["objects"][str(marker_id)] = p[0]
        return out

    def to_dict(self, now: float | None = None) -> dict:
        now = time.time() if now is None else now
        objects = []
        for o in self.objects.values():
            ax, ay = self.arm.to_arm(float(o.xyz[0]), float(o.xyz[1]))
            objects.append(
                {
                    "id": o.marker_id,
                    "xyz": o.xyz.tolist(),
                    "arm_xy": [ax, ay],
                    "age_s": now - o.time,
                    "cameras": o.cameras,
                    "reproj_px": o.reproj_px,
                    "dt_ms": o.dt_ms,
                    "method": o.method,
                    "trail": [p.tolist() for p in o.trail],
                }
            )
        return {
            "time": now,
            **self._static,
            "cameras": [self._camera_dict(t, now) for t in self.tracks.values()],
            "objects": objects,
            "events": list(self.events)[-25:],
            "placement": self.placement(),
        }

    def placement(self) -> dict | None:
        """How good the current camera layout is: overlap, ray angle and the expected-error map.

        Recomputed only when a camera moves by a millimetre or turns by about 0.5 deg.
        """
        posed = [(t.name, t.intr, t.pose) for t in self.tracks.values() if t.pose is not None]
        key = tuple(
            (
                n,
                *np.round(p.center).astype(int).tolist(),
                *np.round(p.R * 100).astype(int).ravel().tolist(),
                *i.image_size,
            )
            for n, i, p in posed
        )
        if key == self._placement_key:
            return self._placement
        self._placement_key = key
        if len(posed) < 2:
            self._placement = None
            return None
        w, h = self.spec.px_to_mm(*self.spec.screen_px)
        margin = 45.0
        grid = expected_error_map(
            [(i, p) for _, i, p in posed],
            (-margin, -margin),
            (w + margin, h + margin),
            z=-self.object_height_mm,
        )
        xs, ys = np.array(grid["x"]), np.array(grid["y"])
        gx, gy = np.meshgrid(xs, ys)
        on_screen = ((gx >= 0) & (gx <= w) & (gy >= 0) & (gy <= h)).ravel()
        values = np.array([np.nan if v is None else v for v in grid["rms_mm"]])
        both = on_screen & np.isfinite(values)
        centre = np.array([w / 2, h / 2, -self.object_height_mm])
        angles = [
            {"cameras": [a[0], b[0]], "deg": round(ray_angle_deg(a[2], b[2], centre), 1)}
            for k, a in enumerate(posed)
            for b in posed[k + 1 :]
        ]
        self._placement = {
            "map": grid,
            "screen_seen_by_two_pct": round(100.0 * both.sum() / max(on_screen.sum(), 1), 1),
            "screen_error_median_mm": float(np.median(values[both])) if both.any() else None,
            "screen_error_worst_mm": float(np.max(values[both])) if both.any() else None,
            "ray_angles": angles,
        }
        return self._placement


def _proj(intr: Intrinsics, pose: CameraPose, xyz: np.ndarray) -> list[list[float]]:
    """Project points that are in front of the camera; [] if none is."""
    cam = (pose.R @ xyz.T).T + pose.t
    if np.any(cam[:, 2] <= 1.0):
        return []
    return np.round(project(intr, pose, xyz), 1).tolist()


def _fps(times: deque) -> float | None:
    if len(times) < 2 or times[-1] <= times[0]:
        return None
    return (len(times) - 1) / (times[-1] - times[0])


def load_json_or_none(loader, path: Path):
    try:
        return loader(path) if path.exists() else None
    except (ValueError, KeyError, TypeError, IndexError, AttributeError, OSError):
        return None
