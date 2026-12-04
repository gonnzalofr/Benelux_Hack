"""Camera target finder: synthetic projections, the captured set, and the live resolver logic.

No cameras, no network: frames are rendered from the object SVGs and the resolver's client is
faked.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")  # CI installs no OpenCV: these tests then skip

from benelux_hack.camera_target import (  # noqa: E402
    RING_OBJECT,
    SHAPES,
    CameraTargetClient,
    CameraTargetMiss,
    CameraTargetResolver,
    CameraView,
    TargetLocator,
    TargetResult,
    load_grab_points,
    photo_to_screen_mm,
    plane_homography,
    scale_K,
    svg_mm_per_unit,
    views_from_scene,
)
from benelux_hack.vision import look_at  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
SCREEN_MM = (227.06, 145.28)
SET2 = REPO / "results" / "camtarget_set2"


def _render_screen(name: str, angle: float, ppm: float = 4.0, bg=(200, 120, 60)) -> np.ndarray:
    """The tablet screen (BGR, ppm px per mm) with the object drawn like the app does:
    fitted with object-fit: contain and turned `angle` degrees clockwise around the centre."""
    w, h = int(SCREEN_MM[0] * ppm), int(SCREEN_MM[1] * ppm)
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = bg
    mpu = svg_mm_per_unit(SCREEN_MM)
    centre = (SCREEN_MM[0] / 2, SCREEN_MM[1] / 2)
    colours = [(40, 40, 40), (230, 230, 230), (90, 160, 220)]
    for k, (pts, fill) in enumerate(SHAPES[name]):
        mm = photo_to_screen_mm(pts, centre, angle, mpu)
        poly = np.round((mm * ppm - 0.5) * 16).astype(np.int32)
        colour = colours[k % len(colours)] if fill else bg
        cv2.fillPoly(img, [poly], colour, lineType=cv2.LINE_AA, shift=4)
    return img


def _camera_view(screen: np.ndarray, centre_mm, ppm: float = 4.0) -> CameraView:
    """What a 1280x720 pinhole camera at `centre_mm` (screen frame) sees of the screen."""
    pose = look_at(np.array(centre_mm, float), np.array([SCREEN_MM[0] / 2, SCREEN_MM[1] / 2, 0]))
    K = np.array([[900.0, 0, 639.5], [0, 900.0, 359.5], [0, 0, 1]])
    H = plane_homography(K, pose.R, pose.t)
    S = np.array([[1 / ppm, 0, 0.5 / ppm], [0, 1 / ppm, 0.5 / ppm], [0, 0, 1]])
    img = cv2.warpPerspective(screen, H @ S, (1280, 720), flags=cv2.INTER_AREA)
    return CameraView(image=img, H=H, name=str(centre_mm))


def _true_grab_mm(name: str, angle: float) -> np.ndarray:
    gx, gy = load_grab_points()[name]
    centre = (SCREEN_MM[0] / 2, SCREEN_MM[1] / 2)
    return photo_to_screen_mm(np.array([[gx, gy]]), centre, angle, svg_mm_per_unit(SCREEN_MM))[0]


@pytest.mark.parametrize(("name", "angle"), [("pen", 38.0), ("key", -120.0), ("spoon", 75.0)])
def test_synthetic_two_cameras(name, angle):
    screen = _render_screen(name, angle)
    views = [
        _camera_view(screen, (360.0, -180.0, -300.0)),
        _camera_view(screen, (-90.0, -200.0, -250.0)),
    ]
    res = TargetLocator(SCREEN_MM).locate(views, name)
    assert res.ok, res.message
    true = _true_grab_mm(name, angle)
    assert math.dist(res.point_mm, true) < 1.5
    assert abs((res.angle_deg - angle + 180) % 360 - 180) < 3.0
    assert res.point_norm == pytest.approx((res.point_mm[0] / 227.06, res.point_mm[1] / 145.28))


def test_blank_screen_is_refused():
    screen = np.full((int(145.28 * 4), int(227.06 * 4), 3), (200, 120, 60), np.uint8)
    views = [_camera_view(screen, (360.0, -180.0, -300.0))]
    res = TargetLocator(SCREEN_MM).locate(views, "mug")
    assert not res.ok


def test_unknown_object_and_no_views():
    loc = TargetLocator(SCREEN_MM)
    assert not loc.locate([], "pen").ok
    assert "no model" in loc.locate([], "banana").message


def test_views_from_scene_scales_K():
    K = [[900.0, 0, 639.5], [0, 900.0, 359.5], [0, 0, 1]]
    pose = {"R": np.eye(3).tolist(), "t": [0, 0, 500]}
    scene = {
        "camera_order": ["a", "b"],
        "cameras": [
            {"name": "b", "intrinsics": {"K": K, "size": [1280, 720]}, "pose": pose},
            {"name": "a", "intrinsics": {"K": K, "size": [1280, 720]}, "pose": None},
        ],
    }
    small = np.zeros((540, 960, 3), np.uint8)
    views = views_from_scene(scene, [small, small])
    assert [v.name for v in views] == ["b"]  # "a" has no pose
    # screen origin projects to the principal point, scaled to 960x540
    p = views[0].H @ [0, 0, 1]
    assert p[:2] / p[2] == pytest.approx([(639.5 + 0.5) * 0.75 - 0.5, (359.5 + 0.5) * 0.75 - 0.5])


@pytest.mark.skipif(not (SET2 / "scene.json").exists(), reason="captured set not present")
def test_captured_set2_accuracy():
    scene = json.loads((SET2 / "scene.json").read_text(encoding="utf-8"))
    loc = TargetLocator(scene["screen_mm"])
    W, H = scene["screen_mm"]
    errors = []
    for path in sorted(SET2.glob("t[0-9][0-9].json")):
        trial = json.loads(path.read_text(encoding="utf-8"))
        imgs = [cv2.imread(str(SET2 / f"{path.stem}_cam{i}.jpg")) for i in range(2)]
        res = loc.locate(views_from_scene(scene, imgs), trial["object"])
        if res.ok:
            true = (trial["target"]["x"] * W, trial["target"]["y"] * H)
            errors.append(math.dist(res.point_mm, true))
    assert len(errors) >= 5
    assert max(errors) < 3.0  # an accepted detection is never far off


# -- live resolver (fake client) --------------------------------------------------------------


class _Trial:
    def __init__(self, trial_id, obj="pen", target=(0.5, 0.5)):
        self.trial_id, self.object, self.target = trial_id, obj, target


class _FakeClient(CameraTargetClient):
    """Returns queued results instead of fetching frames."""

    def __init__(self, results):
        super().__init__("http://127.0.0.1:1")
        self.results = list(results)
        self.scene = {"screen_mm": list(SCREEN_MM)}
        self.locator = TargetLocator(SCREEN_MM)

    def load_scene(self):
        return self.scene

    def locate_once(self, name):
        return self.results.pop(0) if len(self.results) > 1 else self.results[0]


def _hit(x, y, angle=10.0):
    return TargetResult(
        True, "pen", (x, y), (x / SCREEN_MM[0], y / SCREEN_MM[1]), (100, 70), angle, 0.8, 0.8
    )


def test_resolver_needs_two_agreeing_detections():
    client = _FakeClient([_hit(100, 50), _hit(110, 50), _hit(110.5, 50)])
    r = CameraTargetResolver(client, settle_s=0.0, timeout_s=1.0)
    x, y = r(_Trial(1, target=(110 / SCREEN_MM[0], 50 / SCREEN_MM[1])))
    assert x * SCREEN_MM[0] == pytest.approx(110.25)
    assert r.found == 1 and r.last_distance_mm == pytest.approx(0.25, abs=1e-6)


def test_resolver_miss_raises_and_counts():
    bad = TargetResult(False, "pen", message="weak fit")
    r = CameraTargetResolver(_FakeClient([bad]), settle_s=0.0, timeout_s=0.05)
    with pytest.raises(CameraTargetMiss, match="could not find the pen"):
        r(_Trial(1))
    assert r.misses == 1 and r.found == 0


def test_resolver_fallback_taps_app_target_and_labels_it():
    bad = TargetResult(False, "pen", message="weak fit")
    r = CameraTargetResolver(_FakeClient([bad]), settle_s=0.0, timeout_s=0.05, on_miss="fallback")
    assert r(_Trial(3, target=(0.25, 0.75))) == (0.25, 0.75)
    assert r.last_source == "app_fallback" and r.fallbacks == 1 and r.found == 0
    assert "1 fallbacks" in r.summary()
    with pytest.raises(ValueError):
        CameraTargetResolver(_FakeClient([bad]), on_miss="maybe")


def test_trial_log_writes_target_source(tmp_path):
    import csv

    from benelux_hack.bench import TrialLog

    path = tmp_path / "t.csv"
    with TrialLog(path, overwrite=True) as log:
        log.target_source = lambda: "camera"
        log.write(1, (0.0, 0.0), (0.0, 0.0), (1.0, 0.0))
    row = next(csv.DictReader(path.open(encoding="utf-8")))
    assert row["target_source"] == "camera" and row["error_mm"] == "1.000"


def test_resolver_same_trial_again_is_not_stale_but_old_picture_is():
    client = _FakeClient([_hit(100, 50)])
    r = CameraTargetResolver(client, settle_s=0.0, timeout_s=0.05)
    r(_Trial(7))
    r(_Trial(7))  # a retry re-taps the same picture: same answer is fine
    assert r.found == 2
    with pytest.raises(CameraTargetMiss, match="old picture"):
        r(_Trial(8))  # a new trial but the same detection: the old picture is still showing


# -- ring mode (the plain page: black, one white ring + crosshair, red touch dots) -------------

# The two locked C920 poses of results/camtarget_set2/scene.json (copied: results/ is not in git).
RING_SCREEN = (227.06060606060606, 145.28030303030303)
_K = [[907.2578345528356, 0.0, 639.5], [0.0, 907.2578345528356, 359.5], [0.0, 0.0, 1.0]]
RING_SCENE = {
    "screen_mm": list(RING_SCREEN),
    "camera_order": ["C920 E1EB123F", "C920 762B1F5F"],
    "cameras": [
        {
            "name": "C920 E1EB123F",
            "intrinsics": {"K": _K, "size": [1280, 720]},
            "pose": {
                "R": [
                    [-0.7381877266708594, -0.6744372209207624, -0.014605315100573668],
                    [0.3470210562579382, -0.3982110385501194, 0.8491197532094398],
                    [-0.5784939642780496, 0.6217414284198165, 0.5279984180661456],
                ],
                "t": [146.94675764039775, 50.94903420628804, 489.5214411559022],
            },
        },
        {
            "name": "C920 762B1F5F",
            "intrinsics": {"K": _K, "size": [1280, 720]},
            "pose": {
                "R": [
                    [-0.8030318697116423, 0.5957196927829862, -0.016058139928659176],
                    [-0.31207214295824587, -0.39741272186302007, 0.8629450191587374],
                    [0.5076916326047456, 0.6979836503328499, 0.505042602214068],
                ],
                "t": [45.515878114901284, 100.44462308297784, 321.27308604401367],
            },
        },
    ],
}
ARM_BASE_MM = (113.5, 292.6)  # nominal Dobot base in the screen frame (scene.json "arm")


def render_plain_page(rings, dots=(), ppm: float = 8.0, second_ring: bool = True, scale=1.0):
    """The plain page (BGR, `ppm` px per mm): black, each ring 14 mm outer / 1.5 mm stroke with
    a thin inner ring (r 3.5 mm) and a 0.35 mm crosshair from 1.5 to 10 mm off the centre;
    `dots` = (x, y, alpha) red touch marks (1.7 mm, #ff2b2b). `scale` draws the whole target
    bigger or smaller."""
    w, h = int(round(RING_SCREEN[0] * ppm)), int(round(RING_SCREEN[1] * ppm))
    img = np.full((h, w, 3), 6, np.uint8)
    s = 16

    def P(x, y):
        return (int(round((x * ppm - 0.5) * s)), int(round((y * ppm - 0.5) * s)))

    def r(mm):
        return int(round(mm * scale * ppm * s))

    white = (245, 245, 245)
    fine = max(1, int(round(0.35 * ppm)))
    for x, y in rings:
        cv2.circle(img, P(x, y), r(6.25), white, int(round(1.5 * scale * ppm)), cv2.LINE_AA, 4)
        if second_ring:
            cv2.circle(img, P(x, y), r(3.5), white, fine, cv2.LINE_AA, 4)
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            a = P(x + 1.5 * scale * dx, y + 1.5 * scale * dy)
            b = P(x + 10 * scale * dx, y + 10 * scale * dy)
            cv2.line(img, a, b, white, fine, cv2.LINE_AA, 4)
    for x, y, alpha in dots:
        layer = img.copy()
        cv2.circle(layer, P(x, y), r(0.85), (43, 43, 255), -1, cv2.LINE_AA, 4)
        img = cv2.addWeighted(layer, alpha, img, 1 - alpha, 0)
    return img


def _project(K: np.ndarray, R: np.ndarray, t: np.ndarray, pts: np.ndarray) -> np.ndarray:
    cam = pts @ R.T + t
    px = cam @ K.T
    return px[:, :2] / px[:, 2:3]


def _arm_parts(tip_mm, hover_mm: float):
    """3D points (screen frame, z < 0 above the glass) of a white stylus over `tip_mm` and the
    arm's forearm reaching back towards the base."""
    x, y = tip_mm
    a = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    c = np.column_stack([4.0 * np.cos(a), 4.0 * np.sin(a)])
    stylus = np.vstack(
        [
            np.column_stack([x + c[:, 0], y + c[:, 1], np.full(24, -hover_mm)]),
            np.column_stack([x + 2 * c[:, 0], y + 2 * c[:, 1], np.full(24, -80.0)]),
        ]
    )
    d = np.array(ARM_BASE_MM) - (x, y)
    d /= np.linalg.norm(d)
    n = np.array([-d[1], d[0]])
    box = []
    for along in (0.0, 160.0):
        for side in (-22.0, 22.0):
            for z in (-80.0, -125.0):
                p = np.array([x, y]) + along * d + side * n
                box.append([p[0], p[1], z])
    return [stylus, np.array(box)]


def render_cameras(
    page: np.ndarray, ppm: float = 8.0, arm=None, seed: int = 0, glare=True, reflection=0.0
):
    """What the two C920 previews (960x540 JPEG) see of `page` lying on the glass, with an optional
    white arm (tip_mm, hover_mm) above it and its mirror image in the glossy glass (`reflection`
    = its strength 0..1; a virtual arm below the glass): 2x supersampled, area-averaged, blurred,
    noisy."""
    rng = np.random.default_rng(seed)
    S = np.array([[1 / ppm, 0, 0.5 / ppm], [0, 1 / ppm, 0.5 / ppm], [0, 0, 1]])
    out = []
    for i, cam in enumerate(RING_SCENE["cameras"]):
        K = scale_K(np.array(cam["intrinsics"]["K"]), (1280, 720), (1920, 1080))
        R, t = np.array(cam["pose"]["R"]), np.array(cam["pose"]["t"])
        H = plane_homography(K, R, t)
        img = cv2.warpPerspective(
            page, H @ S, (1920, 1080), flags=cv2.INTER_LINEAR, borderValue=(70, 75, 80)
        ).astype(np.float32)
        if glare:  # a lamp reflected in the glass: a soft bright patch, different per camera
            yy, xx = np.mgrid[0:1080, 0:1920]
            cx, cy = (700 + 600 * i, 400 + 200 * i)
            img += 40.0 * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * 160.0**2))[..., None]
        if arm is not None and reflection > 0:
            ghost = np.zeros_like(img)
            for part in _arm_parts(*arm):
                mirrored = part * [1.0, 1.0, -1.0]  # z -> -z: the virtual image under the glass
                hull = cv2.convexHull(_project(K, R, t, mirrored).astype(np.float32))
                poly = np.round(hull * 16).astype(np.int32)
                cv2.fillConvexPoly(ghost, poly, (225, 228, 230), cv2.LINE_AA, 4)
            img = np.maximum(img, img * (1 - reflection) + ghost * reflection)
        if arm is not None:
            for part in _arm_parts(*arm):
                hull = cv2.convexHull(_project(K, R, t, part).astype(np.float32))
                poly = np.round(hull * 16).astype(np.int32)
                cv2.fillConvexPoly(img, poly, (225, 228, 230), cv2.LINE_AA, 4)
        img = cv2.resize(np.clip(img, 0, 255), (960, 540), interpolation=cv2.INTER_AREA)
        img = cv2.GaussianBlur(img, (0, 0), 0.7)
        img = np.clip(img + rng.normal(0, 2.5, img.shape), 0, 255).astype(np.uint8)
        _, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        out.append(cv2.imdecode(jpg, cv2.IMREAD_COLOR))
    return out


def _locate_ring(images):
    return TargetLocator(RING_SCREEN).locate(views_from_scene(RING_SCENE, images), RING_OBJECT)


@pytest.mark.parametrize("centre", [(60.0, 40.0), (150.3, 90.7), (180.2, 120.6), (35.5, 110.1)])
def test_ring_found_sub_half_mm(centre):
    res = _locate_ring(render_cameras(render_plain_page([centre]), seed=1))
    assert res.ok, res.message
    assert res.object == RING_OBJECT and res.angle_deg == 0.0
    assert math.dist(res.point_mm, centre) < 0.5
    assert res.diameter_mm == pytest.approx(14.0, abs=1.0)
    assert res.point_norm == pytest.approx(
        (res.point_mm[0] / RING_SCREEN[0], res.point_mm[1] / RING_SCREEN[1])
    )


def test_ring_with_arm_over_old_target_and_red_dots():
    """The stylus hovers just above the old target (white, above the glass); red touch dots, one
    on the new ring's stroke: the new ring is still found, the arm and the dots are ignored."""
    new, old = (140.0, 70.0), (80.0, 95.0)
    dots = [(80.4, 95.3, 1.0), (146.25, 70.0, 0.5), (30.0, 30.0, 0.35), (200.0, 120.0, 0.3)]
    page = render_plain_page([new], dots=dots)
    res = _locate_ring(render_cameras(page, arm=(old, 4.0), seed=2))
    assert res.ok, res.message
    assert math.dist(res.point_mm, new) < 0.5


@pytest.mark.parametrize("hover", [2.0, 8.0])
def test_ring_with_the_arm_mirrored_in_the_glass(hover):
    """The glossy glass mirrors the white stylus and arm (a virtual image below the glass, with
    parallax like the real one): the AND over the cameras drops it."""
    new, old = (70.0, 35.0), (120.0, 80.0)
    page = render_plain_page([new], dots=[(120.2, 79.8, 1.0)])
    res = _locate_ring(render_cameras(page, arm=(old, hover), seed=8, reflection=0.5))
    assert res.ok, res.message
    assert math.dist(res.point_mm, new) < 0.5


def test_ring_with_arm_hovering_next_to_it():
    new = (110.0, 60.0)
    res = _locate_ring(render_cameras(render_plain_page([new]), arm=((125.0, 62.0), 10.0), seed=3))
    assert res.ok, res.message
    assert math.dist(res.point_mm, new) < 0.5


def test_red_dots_alone_are_not_a_ring():
    dots = [(60 + 9 * k, 50 + 4 * k, 1.0 if k == 0 else 0.4) for k in range(11)]
    res = _locate_ring(render_cameras(render_plain_page([], dots=dots), seed=4))
    assert not res.ok and "no white ring" in res.message


def test_no_ring_is_refused_even_with_the_arm():
    res = _locate_ring(render_cameras(render_plain_page([]), arm=((100.0, 70.0), 4.0), seed=5))
    assert not res.ok and res.point_mm is None


def test_two_rings_are_refused():
    res = _locate_ring(render_cameras(render_plain_page([(60.0, 50.0), (160.0, 100.0)]), seed=6))
    assert not res.ok and "2 ring-like" in res.message


@pytest.mark.parametrize("scale", [0.6, 1.5])
def test_wrong_size_ring_is_refused(scale):
    res = _locate_ring(render_cameras(render_plain_page([(100.0, 70.0)], scale=scale), seed=7))
    assert not res.ok


def test_resolver_uses_ring_mode_without_a_picture():
    class _Plain:
        trial_id, object, image, target = 1, "target", None, (0.5, 0.5)

    seen = []

    class _Client(_FakeClient):
        def locate_once(self, name):
            seen.append(name)
            res = _hit(100.0, 50.0, angle=0.0)
            res.object = name
            return res

    r = CameraTargetResolver(_Client([None]), settle_s=0.0, timeout_s=1.0)
    r(_Plain())
    _Plain.object = None  # no name and no picture: still the ring
    r(_Plain())
    assert seen and set(seen) == {RING_OBJECT}
    seen.clear()
    r(_Trial(9, obj="pen", target=(0.4, 0.4)))  # an old-style trial still asks for its object
    assert set(seen) == {"pen"}
