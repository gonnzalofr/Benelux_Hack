"""Find the tap target with the cameras: where is the object's grab point on the tablet?

The tablet app (app mode) shows one object picture (mug, pen, screw, spoon or key) turned by a
random angle. The arm is told WHICH object to tap ("tap the mug") but not where it is: this module
finds it in the camera images.

Method (all on the glass plane z = 0 of the screen frame, see docs/CAMERAS.md):

1. Rectify. Each camera's pose gives a homography screen-mm -> image px (K [r1 r2 t]). The
   pose can be a few mm off (a bumped camera, a guessed lens), so it is first corrected with the
   screen's own outline: the lit display against its black border is found along all four edges
   and the homography is re-fitted to the true screen rectangle (`refine_screen_homography`).
   The image is then resampled onto a top-down grid of the screen (PPM pixels per mm).
2. Objectness. Each rectified pixel gets a 0..1 "differs from the background" score: colour
   distance (Lab, lightness down-weighted so the drop shadow and light gradient count less) from
   a large-window median background, which follows the app's textured backgrounds and lamp glow.
3. Combine cameras. Things printed on the glass land on the same rectified pixel in both views;
   the arm and stylus stand above the glass, so parallax puts them in different places. The
   per-pixel minimum over the cameras (an AND) keeps the object and drops most of the arm.
4. Fit the known object. The object's silhouette (traced from its SVG in app/static/images, at
   the size the app draws it: object-fit: contain on the screen) is slid over the combined map at
   every angle: score = mean objectness inside the silhouette - mean in a band around it. Coarse
   search at 1 px/mm and 5 deg, then a local refine at 2 px/mm and 1 deg with sub-pixel peaks.
5. Grab point. The model's grab point (app/objects.json) is mapped through the found position and
   angle. Confidence: the fit score, the IoU of the silhouette with the thresholded map, and how
   well each camera alone agrees with the combined fit.

The trial's own `target` and `angle` are never used here (only by the evaluation, for scoring).

The live client (`CameraTargetClient`) only GETs from the camera panel (scripts/camera_view.py,
which owns the cameras): /api/scene for the poses and /cam/<i>.jpg for the latest frames.
"""

from __future__ import annotations

import json
import math
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
OBJECTS_FILE = REPO_ROOT / "app" / "objects.json"

# All object SVGs use viewBox="0 0 1600 1000" (16:10), drawn with object-fit: contain.
SVG_W, SVG_H = 1600.0, 1000.0
PHOTO_ASPECT = SVG_W / SVG_H

COARSE_PPM = 1.0  # px per mm for the full search
FINE_PPM = 2.0  # px per mm for the local refine
COARSE_STEP_DEG = 5.0
FINE_SPAN_DEG = 4.0
FINE_STEP_DEG = 1.0
BAND_MM = 4.0  # width of the "should be background" band around the silhouette
EDGE_INSET_MM = 7.0  # ignore the screen border (status bar, UI pills, display edge)
BG_WINDOW_MM = 61.0  # median background window (bigger than the mug, 50 mm)
L_BRIGHT = 0.8  # weight of "lighter than the background" (shadows never lighten)
L_DARK = 0.3  # weight of "darker than the background" (drop shadow, lamp falloff)
MIN_NOISE = 9.0  # Lab units: colour differences below ~this are background texture
MIN_SCORE = 0.30  # fit score below this is "not found"
MIN_IOU = 0.35
CLUSTER_DEG = 30.0  # coarse poses this far apart in angle are different candidates
CANDIDATE_DROP = 0.25  # only candidates within this of the best silhouette score
MAX_CANDIDATES = 4
# The screen outline is only a check by default: with a good, freshly locked pose the fit is
# more accurate without it. Refusing on it is off: on dark backgrounds it misreads by ~16 mm.
POSE_OFF_REFUSE_MM = float("inf")
UNIQUE_WEIGHT = 0.5  # weight of the contrast of the parts only one candidate covers
APPEARANCE_WEIGHT = 0.5  # weight of the rendered-SVG correlation in the final pick
AMBIGUOUS_MM = 5.0  # a runner-up pose whose grab point is this far away ...
AMBIGUOUS_MARGIN = 0.04  # ... and scores within this of the best: refuse as ambiguous


# ---------------------------------------------------------------------------------------------
# Object silhouettes, traced from app/static/images/*.svg (SVG units, 1600 x 1000 viewBox).
# Each shape is a list of (polygon, fill) drawn in order; fill 0 cuts a hole.


def _circle(cx: float, cy: float, r: float, n: int = 72) -> np.ndarray:
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.column_stack([cx + r * np.cos(a), cy + r * np.sin(a)])


def _ellipse(cx: float, cy: float, rx: float, ry: float, n: int = 72) -> np.ndarray:
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.column_stack([cx + rx * np.cos(a), cy + ry * np.sin(a)])


def _rect(x: float, y: float, w: float, h: float) -> np.ndarray:
    return np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], float)


def _round_rect(x0: float, y0: float, x1: float, y1: float, r: float, n: int = 10) -> np.ndarray:
    pts = []
    for cx, cy, a0 in ((x1 - r, y0 + r, -90), (x1 - r, y1 - r, 0), (x0 + r, y1 - r, 90)):
        a = np.radians(np.linspace(a0, a0 + 90, n))
        pts.append(np.column_stack([cx + r * np.cos(a), cy + r * np.sin(a)]))
    a = np.radians(np.linspace(180, 270, n))
    pts.append(np.column_stack([x0 + r + r * np.cos(a), y0 + r + r * np.sin(a)]))
    return np.vstack(pts)


def _quad(p0, p1, p2, n: int = 12) -> np.ndarray:
    t = np.linspace(0, 1, n)[:, None]
    p0, p1, p2 = (np.asarray(p, float) for p in (p0, p1, p2))
    return (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t**2 * p2


def _rotate_svg(pts: np.ndarray, deg: float, cx: float, cy: float) -> np.ndarray:
    """SVG rotate(deg cx cy): clockwise on screen for deg > 0 (y points down)."""
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    d = pts - [cx, cy]
    return np.column_stack([cx + c * d[:, 0] - s * d[:, 1], cy + s * d[:, 0] + c * d[:, 1]])


def _shapes() -> dict[str, list[tuple[np.ndarray, int]]]:
    pen = [
        _rect(440, 478, 70, 44),
        _rect(500, 476, 520, 48),
        _rect(1000, 478, 70, 44),
        np.array([[1068, 480], [1128, 496], [1128, 504], [1068, 520]], float),
        _rect(520, 462, 190, 14),
    ]
    spoon_handle = np.vstack(
        [
            _quad((440, 485), (455, 470), (505, 472)),
            _quad((900, 488), (915, 500), (900, 512)),
            _quad((505, 528), (455, 530), (440, 515)),
            _quad((440, 515), (430, 500), (440, 485)),
        ]
    )
    return {
        "mug": [
            (_circle(760, 500, 180), 1),
            (_round_rect(914, 459, 1051, 541, 35), 1),
            (_round_rect(952, 484, 1024, 516, 14), 0),
        ],
        "pen": [(_rotate_svg(p, -25, 800, 500), 1) for p in pen],
        "screw": [
            (np.array([[620, 471], [1040, 471], [1106, 500], [1040, 529], [620, 529]], float), 1),
            (_circle(570, 500, 80), 1),
        ],
        "spoon": [(spoon_handle, 1), (_ellipse(1010, 500, 129, 91), 1)],
        "key": [
            (
                np.array(
                    [
                        [640, 475],
                        [1081, 475],
                        [1081, 525],
                        [1061, 525],
                        [1061, 561],
                        [1019, 561],
                        [1019, 525],
                        [991, 525],
                        [991, 576],
                        [949, 576],
                        [949, 525],
                        [640, 525],
                    ],
                    float,
                ),
                1,
            ),
            (_circle(580, 500, 116), 1),
            (_circle(530, 500, 30), 0),
        ],
    }


SHAPES = _shapes()


def load_grab_points(path: Path = OBJECTS_FILE) -> dict[str, tuple[float, float]]:
    """Object name -> grab point in SVG units, from app/objects.json (photo-normalised x, y)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {o["object"]: (o["grab"]["x"] * SVG_W, o["grab"]["y"] * SVG_H) for o in data}


def svg_mm_per_unit(screen_mm: tuple[float, float]) -> float:
    """How many screen mm one SVG unit covers when the photo is fitted with object-fit: contain."""
    return min(screen_mm[0] / SVG_W, screen_mm[1] / SVG_H)


def photo_to_screen_mm(
    pts_svg: np.ndarray,
    centre_mm: tuple[float, float],
    angle_deg: float,
    mm_per_unit: float,
) -> np.ndarray:
    """SVG units -> screen mm for a photo centred at `centre_mm`, turned `angle_deg` clockwise."""
    p = (np.asarray(pts_svg, float).reshape(-1, 2) - [SVG_W / 2, SVG_H / 2]) * mm_per_unit
    a = math.radians(angle_deg)
    c, s = math.cos(a), math.sin(a)
    return np.column_stack(
        [centre_mm[0] + c * p[:, 0] - s * p[:, 1], centre_mm[1] + s * p[:, 0] + c * p[:, 1]]
    )


def model_mask(
    name: str,
    angle_deg: float,
    ppm: float,
    mm_per_unit: float,
    pad_mm: float = BAND_MM + 1.0,
) -> tuple[np.ndarray, tuple[float, float]]:
    """Silhouette of `name` turned `angle_deg`, rasterised at `ppm` px/mm.

    Returns (uint8 mask 0/1, (cx, cy)): the pixel position (continuous, pixel centres at
    integers) of the photo centre (SVG (800, 500)) inside the mask image.
    """
    shapes = SHAPES[name]
    allpts = np.vstack(
        [photo_to_screen_mm(p, (0.0, 0.0), angle_deg, mm_per_unit) for p, _ in shapes]
    )
    lo = allpts.min(axis=0) - pad_mm
    hi = allpts.max(axis=0) + pad_mm
    w = int(math.ceil((hi[0] - lo[0]) * ppm))
    h = int(math.ceil((hi[1] - lo[1]) * ppm))
    mask = np.zeros((h, w), np.uint8)
    shift = 4
    for pts, fill in shapes:
        mm = photo_to_screen_mm(pts, (0.0, 0.0), angle_deg, mm_per_unit)
        px = (mm - lo) * ppm - 0.5  # pixel centres at integer coordinates
        poly = np.round(px * (1 << shift)).astype(np.int32)
        cv2.fillPoly(mask, [poly], int(fill), lineType=cv2.LINE_8, shift=shift)
    cx, cy = -lo[0] * ppm - 0.5, -lo[1] * ppm - 0.5
    return mask, (cx, cy)


# ---------------------------------------------------------------------------------------------
# Cameras and rectification


@dataclass
class CameraView:
    """One camera frame with the homography from screen mm (z = 0) to its image pixels."""

    image: np.ndarray  # BGR
    H: np.ndarray  # 3x3, [x_mm, y_mm, 1] -> image px (homogeneous)
    name: str = ""
    refined: bool = False  # H was corrected with the screen outline
    note: str = ""
    pose_off_mm: float | None = None  # how far the screen outline says H is off (check only)


def plane_homography(K: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Screen mm on the glass (z = 0) -> image px: K [r1 r2 t] (X_cam = R X + t)."""
    R = np.asarray(R, float)
    return np.asarray(K, float) @ np.column_stack([R[:, 0], R[:, 1], np.asarray(t, float).ravel()])


def scale_K(K: np.ndarray, from_size: tuple[int, int], to_size: tuple[int, int]) -> np.ndarray:
    """The same lens at another image size (pixel centres at integers, like scaled_intrinsics)."""
    K = np.asarray(K, float)
    sx, sy = to_size[0] / from_size[0], to_size[1] / from_size[1]
    K2 = K.copy()
    K2[0] *= sx
    K2[1] *= sy
    K2[0, 2] = (K[0, 2] + 0.5) * sx - 0.5
    K2[1, 2] = (K[1, 2] + 0.5) * sy - 0.5
    return K2


def views_from_scene(scene: dict, images: list[np.ndarray | None]) -> list[CameraView]:
    """CameraViews for /cam/0, /cam/1, ... (`images` in that order) from GET /api/scene.

    Cameras without a pose or image are left out.
    """
    by_name = {c.get("name"): c for c in scene.get("cameras", [])}
    order = scene.get("camera_order") or [c.get("name") for c in scene.get("cameras", [])]
    views = []
    for i, image in enumerate(images):
        if image is None or i >= len(order):
            continue
        cam = by_name.get(order[i])
        if not cam or not cam.get("pose") or not cam.get("intrinsics"):
            continue
        intr = cam["intrinsics"]
        size = tuple(intr["size"])
        K = scale_K(np.array(intr["K"], float), size, (image.shape[1], image.shape[0]))
        H = plane_homography(K, cam["pose"]["R"], cam["pose"]["t"])
        views.append(CameraView(image=image, H=H, name=str(order[i])))
    return views


def rect_matrix(ppm: float, margin_mm: float = 0.0) -> np.ndarray:
    """Rectified pixel (u, v) -> screen mm: x = (u + 0.5) / ppm - margin."""
    return np.array(
        [[1 / ppm, 0, 0.5 / ppm - margin_mm], [0, 1 / ppm, 0.5 / ppm - margin_mm], [0, 0, 1]]
    )


def rectify(
    image: np.ndarray, H: np.ndarray, screen_mm: tuple[float, float], ppm: float, margin_mm=0.0
) -> np.ndarray:
    """Top-down view of the screen (plus `margin_mm` around it) at `ppm` px per mm."""
    w = int(round((screen_mm[0] + 2 * margin_mm) * ppm))
    h = int(round((screen_mm[1] + 2 * margin_mm) * ppm))
    M = H @ rect_matrix(ppm, margin_mm)
    return cv2.warpPerspective(
        image, M, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=(0, 0, 0)
    )


def _line_fit_ransac(s: np.ndarray, d: np.ndarray, tol: float, iters: int = 200, seed: int = 0):
    """Robust d = a s + b. Returns (a, b, inlier mask) or None."""
    n = len(s)
    if n < 6:
        return None
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(iters):
        i, j = rng.choice(n, 2, replace=False)
        if abs(s[j] - s[i]) < 1e-6:
            continue
        a = (d[j] - d[i]) / (s[j] - s[i])
        b = d[i] - a * s[i]
        inl = np.abs(a * s + b - d) < tol
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None or best.sum() < 6:
        return None
    a, b = np.polyfit(s[best], d[best], 1)
    inl = np.abs(a * s + b - d) < tol
    a, b = np.polyfit(s[inl], d[inl], 1)
    return a, b, inl


def refine_screen_homography(
    image: np.ndarray,
    H: np.ndarray,
    screen_mm: tuple[float, float],
    search_mm: float = 22.0,
    n_samples: int = 48,
    min_inlier_frac: float = 0.3,
    max_shift_mm: float = 25.0,
    min_step: float = 14.0,
) -> tuple[np.ndarray | None, dict]:
    """Correct H with the screen outline: the lit display is brighter than its black border.

    Along each edge of the screen rectangle (as H predicts it), look across the edge for the
    strongest dark-to-bright step (outside -> inside), fit a line robustly, intersect the four
    lines and re-fit the homography to the true corners. Returns (H_new or None, info).
    """
    W, Hh = screen_mm
    # Brightest channel: a dim blue or green screen still stands out from the black border.
    gray = image.max(axis=2) if image.ndim == 3 else image
    gray = cv2.GaussianBlur(gray, (3, 3), 0).astype(np.float32)
    step = 0.25
    offs = np.arange(-search_mm, search_mm + 1e-9, step)  # + = inward
    # (edge name, start point, direction along, inward normal, length)
    edges = [
        ("top", (0.0, 0.0), (1.0, 0.0), (0.0, 1.0), W),
        ("bottom", (0.0, Hh), (1.0, 0.0), (0.0, -1.0), W),
        ("left", (0.0, 0.0), (0.0, 1.0), (1.0, 0.0), Hh),
        ("right", (W, 0.0), (0.0, 1.0), (-1.0, 0.0), Hh),
    ]
    info: dict = {"edges": {}}
    lines = {}
    for name, p0, along, normal, length in edges:
        s = np.linspace(0.08 * length, 0.92 * length, n_samples)
        p0, along, normal = (np.asarray(v, float) for v in (p0, along, normal))
        pts = p0 + s[:, None] * along  # (n, 2)
        grid = pts[:, None, :] + offs[None, :, None] * normal  # (n, m, 2)
        g = np.concatenate([grid.reshape(-1, 2), np.ones((grid.shape[0] * grid.shape[1], 1))], 1)
        px = g @ H.T
        px = px[:, :2] / px[:, 2:3]
        mx = px[:, 0].reshape(len(s), len(offs)).astype(np.float32)
        my = px[:, 1].reshape(len(s), len(offs)).astype(np.float32)
        prof = cv2.remap(gray, mx, my, cv2.INTER_LINEAR, borderValue=-1.0)
        valid = (prof >= 0).all(axis=1)
        prof = cv2.GaussianBlur(prof, (1, 5), 0, sigmaY=0)  # smooth along the profile only
        k = 4  # step over 1 mm
        diff = prof[:, 2 * k :] - prof[:, : -2 * k]  # inside minus outside
        best = diff.argmax(axis=1)
        strength = diff[np.arange(len(s)), best]
        d = offs[k:-k][best]
        ok = valid & (strength > min_step)
        fit = _line_fit_ransac(s[ok], d[ok], tol=1.0) if ok.sum() >= 6 else None
        frac = 0.0 if fit is None else fit[2].sum() / n_samples
        info["edges"][name] = {"found": int(ok.sum()), "inlier_frac": round(float(frac), 2)}
        if fit is None or frac < min_inlier_frac:
            info["problem"] = f"{name} edge not found"
            return None, info
        a, b, _ = fit
        lines[name] = (p0, along, normal, a, b)

    def edge_line(name):
        # points p0 + s along + (a s + b) normal: return point and direction in mm
        p0, along, normal, a, b = lines[name]
        return p0 + b * normal, along + a * normal

    def intersect(n1, n2):
        q1, d1 = edge_line(n1)
        q2, d2 = edge_line(n2)
        A = np.column_stack([d1, -d2])
        st = np.linalg.solve(A, q2 - q1)
        return q1 + st[0] * d1

    found = np.array(
        [
            intersect("top", "left"),
            intersect("top", "right"),
            intersect("bottom", "right"),
            intersect("bottom", "left"),
        ]
    )
    true = np.array([[0, 0], [W, 0], [W, Hh], [0, Hh]], float)
    shift = np.linalg.norm(found - true, axis=1)
    info["corner_shift_mm"] = [round(float(v), 2) for v in shift]
    if shift.max() > max_shift_mm:
        info["problem"] = f"outline moved {shift.max():.0f} mm: not trusted"
        return None, info
    # true mm -> nominal mm (where the outline really is in H's frame), then H on top.
    C = cv2.getPerspectiveTransform(true.astype(np.float32), found.astype(np.float32))
    return H @ C, info


# ---------------------------------------------------------------------------------------------
# Objectness and fitting


def objectness(rect_bgr: np.ndarray, ppm: float, inset_mm: float = EDGE_INSET_MM) -> np.ndarray:
    """0..1 per rectified pixel: how clearly it differs from the (local) screen background."""
    lab = cv2.cvtColor(rect_bgr, cv2.COLOR_BGR2LAB)
    k = int(BG_WINDOW_MM * ppm) | 1
    # The median over a big window ignores the object; a downscaled median is much faster.
    f = 4
    small = cv2.resize(lab, (lab.shape[1] // f, lab.shape[0] // f), interpolation=cv2.INTER_AREA)
    bg = cv2.medianBlur(small, max(3, (k // f) | 1))
    bg = cv2.resize(bg, (lab.shape[1], lab.shape[0]), interpolation=cv2.INTER_LINEAR)
    d = lab.astype(np.float32) - bg.astype(np.float32)
    dl = d[..., 0] * np.where(d[..., 0] > 0, L_BRIGHT, L_DARK)
    dist = np.sqrt(dl**2 + d[..., 1] ** 2 + d[..., 2] ** 2)
    inner = np.zeros(dist.shape, bool)
    m = int(round(inset_mm * ppm))
    inner[m:-m, m:-m] = True
    # Pixels outside the image (warp border) are black in every channel: not trustworthy.
    blank = rect_bgr.max(axis=2) < 3
    inner &= ~blank
    noise = max(MIN_NOISE, float(np.median(dist[inner])) * 2.5) if inner.any() else MIN_NOISE
    score = np.clip((dist - noise) / (2.0 * noise), 0.0, 1.0)
    score[~inner] = 0.0
    return score.astype(np.float32)


def _template(mask: np.ndarray, ppm: float) -> np.ndarray:
    """Zero-mean matching kernel: +1/|in| inside, -1/|band| in the band around the silhouette."""
    r = max(1, int(round(BAND_MM * ppm)))
    band = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    band = band.astype(bool) & ~mask.astype(bool)
    t = np.zeros(mask.shape, np.float32)
    t[mask.astype(bool)] = 1.0 / max(1, int(mask.sum()))
    t[band] = -1.0 / max(1, int(band.sum()))
    return t


def _angle_diff(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


def _subpixel(m: np.ndarray, y: int, x: int) -> tuple[float, float]:
    def peak(a, b, c):
        den = a - 2 * b + c
        return 0.0 if abs(den) < 1e-12 else float(np.clip(0.5 * (a - c) / den, -0.5, 0.5))

    dx = peak(m[y, x - 1], m[y, x], m[y, x + 1]) if 0 < x < m.shape[1] - 1 else 0.0
    dy = peak(m[y - 1, x], m[y, x], m[y + 1, x]) if 0 < y < m.shape[0] - 1 else 0.0
    return x + dx, y + dy


@dataclass
class TargetResult:
    ok: bool
    object: str
    point_mm: tuple[float, float] | None = None
    point_norm: tuple[float, float] | None = None
    centre_mm: tuple[float, float] | None = None  # where the photo centre was found
    angle_deg: float | None = None
    score: float = 0.0  # fit contrast inside vs around the silhouette, 0..1
    iou: float = 0.0
    camera_scores: list[float] = field(default_factory=list)
    confidence: float = 0.0
    message: str = ""
    ms: float = 0.0
    debug: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k != "debug"}
        return d


class TargetLocator:
    """Finds a known object's grab point on the tablet screen from posed camera views."""

    def __init__(
        self,
        screen_mm: tuple[float, float],
        grab_points: dict[str, tuple[float, float]] | None = None,
        refine_outline: bool = False,
    ) -> None:
        self.screen_mm = (float(screen_mm[0]), float(screen_mm[1]))
        self.grab = grab_points if grab_points is not None else load_grab_points()
        self.mpu = svg_mm_per_unit(self.screen_mm)
        self.refine_outline = refine_outline
        self._cache: dict = {}
        # Last good outline correction per camera name (the black background hides the outline).
        self.outline_H: dict[str, np.ndarray] = {}

    def _templates(self, name: str, ppm: float, angles: np.ndarray):
        out = []
        for a in angles:
            key = (name, ppm, round(float(a), 3))
            if key not in self._cache:
                mask, c = model_mask(name, float(a), ppm, self.mpu)
                self._cache[key] = (mask, c, _template(mask, ppm))
            out.append(self._cache[key])
        return out

    def prepare(self, views: list[CameraView]) -> list[CameraView]:
        """Apply the outline correction (or the last good one for that camera)."""
        out = []
        for v in views:
            H2, info = refine_screen_homography(v.image, v.H, self.screen_mm)
            shift = max(info.get("corner_shift_mm") or [0.0])
            if not self.refine_outline:
                # Check only: the screen outline says how far off the pose is.
                v = CameraView(v.image, v.H, v.name, False, f"outline {shift:.1f} mm")
                v.pose_off_mm = shift if H2 is not None else None
                out.append(v)
                continue
            if H2 is not None:
                # Keep the correction relative to the pose homography, for frames without outline.
                self.outline_H[v.name] = np.linalg.inv(v.H) @ H2
                out.append(CameraView(v.image, H2, v.name, True, str(info.get("corner_shift_mm"))))
            elif v.name in self.outline_H:
                H2 = v.H @ self.outline_H[v.name]
                out.append(CameraView(v.image, H2, v.name, True, "cached outline correction"))
            else:
                out.append(CameraView(v.image, v.H, v.name, False, info.get("problem", "")))
        return out

    def locate(self, views: list[CameraView], name: str, debug: bool = False) -> TargetResult:
        t0 = time.perf_counter()
        if name not in SHAPES or name not in self.grab:
            return TargetResult(False, name, message=f"no model for object {name!r}")
        if not views:
            return TargetResult(False, name, message="no camera views")
        views = self.prepare(views)
        W, Hs = self.screen_mm

        # Objectness per camera at the fine resolution; the coarse map is a resize.
        rects = [rectify(v.image, v.H, self.screen_mm, FINE_PPM) for v in views]
        obj_fine = [objectness(r, FINE_PPM) for r in rects]
        combined_fine = np.minimum.reduce(obj_fine) if len(obj_fine) > 1 else obj_fine[0]
        cw, ch = int(round(W * COARSE_PPM)), int(round(Hs * COARSE_PPM))
        combined = cv2.resize(combined_fine, (cw, ch), interpolation=cv2.INTER_AREA)

        grays = [cv2.cvtColor(r, cv2.COLOR_BGR2GRAY).astype(np.float32) for r in rects]

        # Coarse: every angle, every position; keep each angle's best place.
        angles = np.arange(0.0, 360.0, COARSE_STEP_DEG)
        per_angle = []
        for a, (_mask, c, tpl) in zip(
            angles, self._templates(name, COARSE_PPM, angles), strict=False
        ):
            th, tw = tpl.shape
            if th > ch or tw > cw:
                continue
            res = cv2.matchTemplate(combined, tpl, cv2.TM_CCORR)
            _, mv, _, ml = cv2.minMaxLoc(res)
            x_mm = (ml[0] + c[0] + 0.5) / COARSE_PPM  # photo centre in mm
            y_mm = (ml[1] + c[1] + 0.5) / COARSE_PPM
            per_angle.append((mv, float(a), x_mm, y_mm))
        if not per_angle:
            return TargetResult(False, name, message="object model larger than the screen")

        # Candidates: the best pose of each angle cluster (> CLUSTER_DEG apart), strongest first.
        per_angle.sort(key=lambda p: -p[0])
        seeds = []
        for p in per_angle:
            if p[0] < per_angle[0][0] - CANDIDATE_DROP:
                break
            if all(_angle_diff(p[1], s[1]) > CLUSTER_DEG for s in seeds):
                seeds.append(p)
            if len(seeds) >= MAX_CANDIDATES:
                break

        gx, gy = self.grab[name]
        cands = []
        for _, a0, x0, y0 in seeds:
            fit = self._refine(name, combined_fine, a0, x0, y0)
            if fit is None:
                continue
            score, a, cx, cy, place = fit
            look = self._appearance(name, grays, a, cx, cy)
            gp = photo_to_screen_mm(np.array([[gx, gy]]), (cx, cy), a, self.mpu)[0]
            cands.append((score + APPEARANCE_WEIGHT * look, score, look, a, cx, cy, place, gp))
        if not cands:
            return TargetResult(False, name, message="no fit inside the screen")
        cands = self._unique_parts(cands, combined_fine)
        cands.sort(key=lambda c: -c[0])
        total, score, look, a, cx, cy, place, gp = cands[0]
        a = (a + 180.0) % 360.0 - 180.0

        # Confidence: IoU with the thresholded map, and each camera's own fit contrast here.
        px, py, mask, tpl = place
        th, tw = mask.shape
        mb = mask.astype(bool)
        patch = combined_fine[py : py + th, px : px + tw] > 0.5
        inter = (patch & mb).sum()
        # Union only within the silhouette plus its band (other things on screen don't count).
        near = tpl != 0
        union = ((patch & near) | mb).sum()
        iou = float(inter / union) if union else 0.0
        cam_scores = [float((o[py : py + th, px : px + tw] * tpl).sum()) for o in obj_fine]
        conf = float(min(score / 0.6, 1.0) * min(iou / 0.6, 1.0))
        ok = score >= MIN_SCORE and iou >= MIN_IOU and 0 <= gp[0] <= W and 0 <= gp[1] <= Hs
        msg = "" if ok else f"weak fit (score {score:.2f}, IoU {iou:.2f})"
        # Ambiguity guard: another angle fits almost as well but puts the grab point elsewhere.
        runner = None
        for c in cands[1:]:
            if math.dist(c[7], gp) > AMBIGUOUS_MM:
                runner = c
                break
        margin = total - runner[0] if runner is not None else float("inf")
        if ok and margin < AMBIGUOUS_MARGIN:
            ok = False
            msg = (
                f"ambiguous: a pose {_angle_diff(runner[3], a):.0f} deg off scores within "
                f"{margin:.3f} and puts the grab point {math.dist(runner[7], gp):.0f} mm away"
            )
        off = [(v.name, v.pose_off_mm) for v in views if v.pose_off_mm is not None]
        bad = [(n, d) for n, d in off if d > POSE_OFF_REFUSE_MM]
        if ok and bad:
            ok = False
            msg = (
                "camera pose looks stale (screen outline off by "
                + ", ".join(f"{n} {d:.0f} mm" for n, d in bad)
                + "): re-lock the pose in the camera panel"
            )
        result = TargetResult(
            ok=bool(ok),
            object=name,
            point_mm=(float(gp[0]), float(gp[1])),
            point_norm=(float(gp[0] / W), float(gp[1] / Hs)),
            centre_mm=(float(cx), float(cy)),
            angle_deg=float(a),
            score=float(score),
            iou=iou,
            camera_scores=cam_scores,
            confidence=conf,
            message=msg,
            ms=(time.perf_counter() - t0) * 1000.0,
        )
        result.debug["outline"] = [(v.name, v.refined, v.note) for v in views]
        result.debug["appearance"] = float(look)
        result.debug["margin"] = float(margin)
        result.debug["candidates"] = [
            (round(c[0], 3), round(c[1], 3), round(c[2], 3), round(c[3], 1)) for c in cands
        ]
        if debug:
            result.debug.update(rects=rects, objectness=obj_fine, combined=combined_fine)
        return result

    def _unique_parts(self, cands: list, combined_fine: np.ndarray) -> list:
        """Add to each candidate the contrast of the parts ONLY it covers (e.g. the mug's handle
        at that angle): there the candidates really differ, while the shared body (the mug's
        circle) scores the same for all and drowns the difference in the whole-silhouette fit."""
        if len(cands) < 2:
            return cands
        h, w = combined_fine.shape
        masks = []
        for c in cands:
            px, py, mask, _ = c[6]
            full = np.zeros((h, w), np.uint8)
            th, tw = mask.shape
            full[py : py + th, px : px + tw] = mask[: h - py, : w - px]
            masks.append(full.astype(bool))
        union = np.logical_or.reduce(masks)
        r = max(1, int(round(BAND_MM * FINE_PPM)))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        out = []
        for i, c in enumerate(cands):
            others = np.logical_or.reduce([m for j, m in enumerate(masks) if j != i])
            own = masks[i] & ~others
            uniq = 0.0
            if own.sum() >= 8:
                band = cv2.dilate(own.astype(np.uint8), kernel).astype(bool) & ~union
                inside = float(combined_fine[own].mean())
                around = float(combined_fine[band].mean()) if band.any() else 0.0
                uniq = inside - around
            out.append((c[0] + UNIQUE_WEIGHT * uniq, *c[1:]))
        return out

    def _refine(self, name: str, combined_fine: np.ndarray, a0: float, x0: float, y0: float):
        """Local search at FINE_PPM around a coarse pose: (score, angle, cx, cy, place)."""
        fangles = np.arange(a0 - FINE_SPAN_DEG, a0 + FINE_SPAN_DEG + 1e-9, FINE_STEP_DEG)
        win_mm = 6.0
        scores = []
        for a, (mask, c, tpl) in zip(
            fangles, self._templates(name, FINE_PPM, fangles), strict=False
        ):
            th, tw = tpl.shape
            # Window in fine px so that template positions cover centre +- win_mm.
            ux = int(round(x0 * FINE_PPM - 0.5 - c[0] - win_mm * FINE_PPM))
            uy = int(round(y0 * FINE_PPM - 0.5 - c[1] - win_mm * FINE_PPM))
            span = int(2 * win_mm * FINE_PPM) + 1
            x_lo, y_lo = max(0, ux), max(0, uy)
            x_hi = min(combined_fine.shape[1], ux + span + tw)
            y_hi = min(combined_fine.shape[0], uy + span + th)
            sub = combined_fine[y_lo:y_hi, x_lo:x_hi]
            if sub.shape[0] < th or sub.shape[1] < tw:
                scores.append((-np.inf, a, 0, 0, None))
                continue
            res = cv2.matchTemplate(sub, tpl, cv2.TM_CCORR)
            _, mv, _, ml = cv2.minMaxLoc(res)
            sx, sy = _subpixel(res, ml[1], ml[0])
            cx = (x_lo + sx + c[0] + 0.5) / FINE_PPM
            cy = (y_lo + sy + c[1] + 0.5) / FINE_PPM
            scores.append((mv, float(a), cx, cy, (x_lo + ml[0], y_lo + ml[1], mask, tpl)))
        vals = np.array([s[0] for s in scores])
        if not np.isfinite(vals).any():
            return None
        i = int(np.argmax(vals))
        score, a, cx, cy, place = scores[i]
        if 0 < i < len(vals) - 1 and np.isfinite(vals[i - 1]) and np.isfinite(vals[i + 1]):
            den = vals[i - 1] - 2 * vals[i] + vals[i + 1]
            if abs(den) > 1e-12:
                step = float(np.clip(0.5 * (vals[i - 1] - vals[i + 1]) / den, -0.5, 0.5))
                a += step * FINE_STEP_DEG
        return float(score), float(a), cx, cy, place

    def _appearance(self, name: str, grays: list[np.ndarray], a: float, cx: float, cy: float):
        """Mean over cameras of the normalised correlation, inside the silhouette, between the
        rectified grey image and the object's rendered SVG at this pose (-1..1; 0 if unknown).
        This sees the handle, rim, highlights and other details that the silhouette misses."""
        look = self._render(name)
        if look is None:
            return 0.0
        img, sil = look
        # rendered px (u, v) -> SVG units (u su, v sv) -> screen mm -> fine px (rotated, scaled)
        su, sv = SVG_W / img.shape[1], SVG_H / img.shape[0]
        r = math.radians(a)
        c, s = math.cos(r) * self.mpu * FINE_PPM, math.sin(r) * self.mpu * FINE_PPM
        A = np.array([[c * su, -s * sv, 0.0], [s * su, c * sv, 0.0]])
        # Offset so that the photo centre (SVG 800, 500) lands on (cx, cy).
        centre_px = np.array([SVG_W / 2 / su, SVG_H / 2 / sv])
        A[:, 2] = np.array([cx * FINE_PPM - 0.5, cy * FINE_PPM - 0.5]) - A[:, :2] @ centre_px
        h, w = grays[0].shape
        tpl = cv2.warpAffine(img, A, (w, h), flags=cv2.INTER_LINEAR)
        m = cv2.warpAffine(sil, A, (w, h), flags=cv2.INTER_NEAREST) > 0
        if m.sum() < 20:
            return 0.0
        t = tpl[m] - tpl[m].mean()
        out = []
        for g in grays:
            o = g[m] - g[m].mean()
            den = float(np.sqrt((t * t).sum() * (o * o).sum()))
            out.append(float((t * o).sum() / den) if den > 1e-6 else 0.0)
        return float(np.mean(out))

    def _render(self, name: str):
        """(grey render, inner silhouette mask) of the object's SVG at 400 x 250 px, cached."""
        key = ("render", name)
        if key not in self._cache:
            self._cache[key] = None
            try:
                import io

                from PIL import Image

                from benelux_hack.vlm_grab import rasterize_svg_to_png

                svg = (REPO_ROOT / "app" / "static" / "images" / f"{name}.svg").read_bytes()
                png = rasterize_svg_to_png(svg, 400, 250, "#808080")
                if png:
                    img = np.array(Image.open(io.BytesIO(png)).convert("L"), np.float32)
                    sil = np.zeros(img.shape, np.uint8)
                    k = img.shape[1] / SVG_W
                    for pts, fill in SHAPES[name]:
                        poly = np.round((pts * k - 0.5) * 16).astype(np.int32)
                        cv2.fillPoly(sil, [poly], int(fill), shift=4)
                    # Only the object's inside, away from its anti-aliased edge.
                    sil = cv2.erode(sil, np.ones((3, 3), np.uint8))
                    self._cache[key] = (img, sil)
            except Exception:  # no renderer: the silhouette fit still works
                self._cache[key] = None
        return self._cache[key]


def debug_image(result: TargetResult, screen_mm, true_mm=None, locator=None) -> np.ndarray:
    """Rectified views, objectness maps and the fitted silhouette with predicted / true point."""
    rects = result.debug.get("rects", [])
    objs = result.debug.get("objectness", [])
    comb = result.debug.get("combined")
    ppm = FINE_PPM
    tiles = []
    for r, o in zip(rects, objs, strict=False):
        tiles.append(np.hstack([r, cv2.cvtColor((o * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)]))
    if comb is not None:
        cm = cv2.cvtColor((comb * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        over = rects[-1].copy() if rects else cm.copy()
        if result.centre_mm is not None and result.angle_deg is not None:
            mpu = svg_mm_per_unit(screen_mm)
            for pts, fill in SHAPES[result.object]:
                mm = photo_to_screen_mm(pts, result.centre_mm, result.angle_deg, mpu)
                poly = np.round((mm * ppm - 0.5) * 16).astype(np.int32)
                for img in (cm, over):
                    color = (0, 255, 255) if fill else (255, 0, 255)
                    cv2.polylines(img, [poly], True, color, 1, cv2.LINE_AA, shift=4)
        for img in (cm, over):
            if true_mm is not None:
                c = (int(true_mm[0] * ppm), int(true_mm[1] * ppm))
                cv2.circle(img, c, 7, (0, 255, 0), 2)
            if result.point_mm is not None:
                c = (int(result.point_mm[0] * ppm), int(result.point_mm[1] * ppm))
                cv2.drawMarker(img, c, (0, 0, 255), cv2.MARKER_CROSS, 16, 2)
        tiles.append(np.hstack([over, cm]))
    return np.vstack(tiles) if tiles else np.zeros((10, 10, 3), np.uint8)


# ---------------------------------------------------------------------------------------------
# Live client: GET-only from the camera panel (it owns the cameras; never open one here).

DEFAULT_CAMERA_VIEW_URL = "http://127.0.0.1:8092"


class CameraTargetMiss(RuntimeError):
    """The cameras did not find the object with enough confidence: skip this trial."""


def _get(url: str, timeout: float) -> bytes:
    with urllib.request.urlopen(url, timeout=timeout) as reply:  # noqa: S310 (local panel URL)
        return reply.read()


class CameraTargetClient:
    """Fetches the scene and the latest frames from the camera panel and locates objects."""

    def __init__(self, url: str = DEFAULT_CAMERA_VIEW_URL, timeout_s: float = 2.0) -> None:
        self.url = url.rstrip("/")
        self.timeout_s = timeout_s
        self.scene: dict | None = None
        self.locator: TargetLocator | None = None

    def load_scene(self) -> dict:
        """GET /api/scene: camera poses and the screen size (fresh, never from a file)."""
        self.scene = json.loads(_get(self.url + "/api/scene", self.timeout_s))
        screen = self.scene.get("screen_mm")
        if not screen:
            raise CameraTargetMiss("camera panel scene has no screen_mm")
        size = (float(screen[0]), float(screen[1]))
        if self.locator is None or self.locator.screen_mm != size:
            self.locator = TargetLocator(size)
        return self.scene

    def frames(self) -> list[np.ndarray | None]:
        """The latest preview JPEG of every camera (None where a camera has no frame)."""
        if self.scene is None:
            self.load_scene()
        n = len(self.scene.get("camera_order") or self.scene.get("cameras", []))
        out: list[np.ndarray | None] = []
        for i in range(n):
            try:
                raw = _get(f"{self.url}/cam/{i}.jpg", self.timeout_s)
                img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            except OSError:
                img = None
            out.append(img)
        return out

    def locate_once(self, name: str) -> TargetResult:
        if self.scene is None:
            self.load_scene()
        views = views_from_scene(self.scene, self.frames())
        if not views:
            return TargetResult(False, name, message="no posed camera with a frame")
        return self.locator.locate(views, name)

    def wait_for(
        self,
        name: str,
        *,
        not_before: float,
        timeout_s: float = 1.5,
        agree_mm: float = 1.5,
        previous: TargetResult | None = None,
        sleep=time.sleep,
        clock=time.monotonic,
    ) -> tuple[TargetResult, list[TargetResult]]:
        """Detect until two consecutive good detections agree within `agree_mm`.

        Frames are only fetched from `not_before` (monotonic clock) on, so the page has drawn the
        new picture. A detection that matches `previous` (the last trial's answer: same object at
        the same place and angle) is taken as the old picture still showing. Raises
        CameraTargetMiss after `timeout_s`; returns (result, all attempts).
        """
        wait = not_before - clock()
        if wait > 0:
            sleep(wait)
        deadline = clock() + timeout_s
        tries: list[TargetResult] = []
        last_good: TargetResult | None = None
        while True:
            try:
                res = self.locate_once(name)
            except (OSError, ValueError) as error:
                res = TargetResult(False, name, message=f"camera panel: {error}")
            tries.append(res)
            stale = bool(
                res.ok
                and previous is not None
                and previous.object == name
                and previous.point_mm is not None
                and math.dist(res.point_mm, previous.point_mm) < agree_mm
                and abs((res.angle_deg - previous.angle_deg + 180) % 360 - 180) < 3.0
            )
            if res.ok and not stale:
                if (
                    last_good is not None
                    and math.dist(res.point_mm, last_good.point_mm) <= agree_mm
                ):
                    mean = (
                        (res.point_mm[0] + last_good.point_mm[0]) / 2,
                        (res.point_mm[1] + last_good.point_mm[1]) / 2,
                    )
                    W, H = self.locator.screen_mm
                    res.point_mm = mean
                    res.point_norm = (mean[0] / W, mean[1] / H)
                    return res, tries
                last_good = res
            else:
                last_good = None
            if clock() >= deadline:
                why = "old picture still showing" if stale else (res.message or "no agreement")
                raise CameraTargetMiss(
                    f"camera could not find the {name} ({len(tries)} tries in "
                    f"{timeout_s:.1f} s; last: {why})"
                )


class CameraTargetResolver:
    """`target_resolver` for the tap bench: the arm aims where the CAMERAS find the object.

    The trial's own `target` is never used for aiming; it is kept only to print how far the
    camera point is from it (the app scores the tap against its own target anyway).
    It only GETs camera frames: it never asks the app for a new trial or changes the screen.
    Raises CameraTargetMiss when the object is not found within `timeout_s` of re-detecting on
    fresh frames of the same picture: the caller stops the run (no fallback to the app target).
    """

    # The bench logs and scores each tap against the app's own target (start_app_trial), so the
    # logged error is the honest camera + arm error, not just the arm's.
    score_against_app = True

    def __init__(
        self,
        client: CameraTargetClient,
        *,
        settle_s: float = 0.6,
        timeout_s: float = 2.0,
        agree_mm: float = 1.5,
        on_miss: str = "stop",
    ) -> None:
        self.client = client
        self.settle_s = settle_s
        self.timeout_s = timeout_s
        self.agree_mm = agree_mm
        self.total = 0
        self.found = 0
        self.misses = 0
        self.distances_mm: list[float] = []
        self.latencies_ms: list[float] = []
        self.last: TargetResult | None = None
        self.last_distance_mm: float | None = None
        self.last_error: str | None = None
        self._previous: TargetResult | None = None
        self._previous_trial_id: int | None = None
        if on_miss not in ("stop", "fallback"):
            raise ValueError(f"on_miss must be 'stop' or 'fallback', got {on_miss!r}")
        self.on_miss = on_miss
        self.fallbacks = 0
        self.last_source = ""  # "camera" or "app_fallback" for the trial just resolved

    def start(self) -> None:
        """Read the camera poses fresh from the panel (call at run start)."""
        self.client.load_scene()

    def __call__(self, trial) -> tuple[float, float]:
        self.total += 1
        self.last, self.last_distance_mm, self.last_error = None, None, None
        self.last_source = ""
        started = time.monotonic()
        name = getattr(trial, "object", None)
        trial_id = getattr(trial, "trial_id", None)
        # Re-resolving the same trial (a retry re-taps the same picture): the last answer is
        # this picture's, not an old one still on screen.
        previous = None if trial_id == self._previous_trial_id else self._previous
        try:
            if not name:
                raise CameraTargetMiss("trial has no object name")
            if self.client.scene is None:
                self.client.load_scene()
            res, _ = self.client.wait_for(
                name,
                not_before=started + self.settle_s,
                timeout_s=self.timeout_s,
                agree_mm=self.agree_mm,
                previous=previous,
            )
        except (CameraTargetMiss, OSError, ValueError) as error:
            self.misses += 1
            self.last_error = (
                str(error)
                if isinstance(error, CameraTargetMiss)
                else f"camera panel unreachable: {error}"
            )
            true = getattr(trial, "target", None)
            if self.on_miss == "fallback" and true is not None and true[0] is not None:
                # Labelled everywhere: trial line, CSV target_source, summary.
                self.fallbacks += 1
                self.last_source = "app_fallback"
                return (float(true[0]), float(true[1]))
            if isinstance(error, CameraTargetMiss):
                raise
            raise CameraTargetMiss(self.last_error) from error
        self.found += 1
        self.last_source = "camera"
        self.last = self._previous = res
        self._previous_trial_id = trial_id
        self.latencies_ms.append((time.monotonic() - started) * 1000.0)
        true = getattr(trial, "target", None)
        if true is not None and true[0] is not None:
            W, H = self.client.locator.screen_mm
            d = math.hypot((res.point_norm[0] - true[0]) * W, (res.point_norm[1] - true[1]) * H)
            self.last_distance_mm = d
            self.distances_mm.append(d)
        return res.point_norm

    def summary(self) -> str:
        line = f"Camera targets: {self.found}/{self.total} found, {self.fallbacks} fallbacks"
        if self.on_miss == "stop" and self.misses:
            line += f", {self.misses} misses (run stopped)"
        if self.distances_mm:
            d = np.array(self.distances_mm)
            line += f", mean camera-vs-app distance {d.mean():.2f} mm (max {d.max():.2f} mm)"
        if self.latencies_ms:
            line += f"; mean wait {np.mean(self.latencies_ms):.0f} ms"
        return line
