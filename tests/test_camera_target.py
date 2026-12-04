"""Camera target finder: synthetic projections, the captured set, and the live resolver logic.

No cameras, no network: frames are rendered from the object SVGs and the resolver's client is
faked.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from benelux_hack.camera_target import (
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
    svg_mm_per_unit,
    views_from_scene,
)
from benelux_hack.vision import look_at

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
