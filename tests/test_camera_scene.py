import importlib.util
import json
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import pytest

from benelux_hack.board import BoardSpec
from benelux_hack.camera_scene import (
    FrameDetector,
    Scene,
    corner_span,
    expected_error_map,
    nominal_arm_frame,
    nominal_intrinsics,
    pose_change,
)
from benelux_hack.vision import CameraPose, board_image, detect, look_at, render_screen

SPEC = BoardSpec((2360, 1640), 25.4 / 264)  # iPad 11 at 264 ppi
SIZE = (1280, 720)
W_MM, H_MM = SPEC.px_to_mm(*SPEC.screen_px)
CENTRE = (W_MM / 2, H_MM / 2, 0.0)
MARKER_XY = (60.0, 50.0)  # screen mm where marker 90 is drawn, on the glass


def screen_with_marker() -> np.ndarray:
    img = cv2.cvtColor(board_image(SPEC), cv2.COLOR_GRAY2BGR)
    side = int(round(25.0 / SPEC.mm_per_px))
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
    marker = cv2.aruco.generateImageMarker(dictionary, 90, side, borderBits=1)
    pad = side // 5
    u = int(round(MARKER_XY[0] / SPEC.mm_per_px)) - side // 2
    v = int(round(MARKER_XY[1] / SPEC.mm_per_px)) - side // 2
    img[v - pad : v + side + pad, u - pad : u + side + pad] = 255
    img[v : v + side, u : u + side] = cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR)
    return img


SCREEN = screen_with_marker()
INTR = nominal_intrinsics(SIZE)
POSES = {
    "left": look_at((W_MM / 2 - 200, H_MM / 2 - 330, -330), CENTRE),
    "right": look_at((W_MM / 2 + 200, H_MM / 2 - 330, -330), CENTRE),
}


def render(pose: CameraPose) -> np.ndarray:
    return render_screen(SCREEN, SPEC, INTR, pose, supersample=2)


@pytest.fixture(scope="module")
def frames():
    return {name: render(pose) for name, pose in POSES.items()}


def test_detector_matches_vision_detect_and_finds_pose_and_marker(frames):
    image = frames["left"]
    result = FrameDetector(SPEC).process(image, INTR, at=1.0)
    px, ids = detect(image, SPEC)
    assert sorted(result.corner_ids.tolist()) == sorted(ids.tolist())
    order = np.argsort(ids)
    assert np.allclose(result.corners_px[np.argsort(result.corner_ids)], px[order], atol=1e-6)
    assert result.pose is not None and result.pose.rms < 0.5
    moved, turned = pose_change(result.pose, POSES["left"])
    assert moved < 3.0 and turned < 0.3
    assert 90 in result.markers
    assert result.sharpness > 0 and result.time == 1.0


def test_scene_triangulates_the_marker_and_rates_the_placement(frames):
    scene = Scene(SPEC)
    for name in POSES:
        scene.add_camera(name, INTR, "calibrated")
    detector = FrameDetector(SPEC)
    for _ in range(2):
        for name, image in frames.items():
            scene.update(name, detector.process(image, INTR, at=10.0))
    data = json.loads(json.dumps(scene.to_dict(now=10.1)))
    (obj,) = data["objects"]
    assert obj["method"] == "stereo" and obj["id"] == 90
    assert np.allclose(obj["xyz"], [*MARKER_XY, 0.0], atol=1.0)
    place = data["placement"]
    assert place["screen_seen_by_two_pct"] > 95
    assert 30 < place["ray_angles"][0]["deg"] < 90
    assert place["screen_error_median_mm"] < 2.0
    assert all(c["pose"]["source"] == "live" for c in data["cameras"])


def test_one_odd_frame_does_not_move_the_pose_but_two_do():
    scene = Scene(SPEC)
    track = scene.add_camera("cam", INTR, "calibrated")
    still, jumped = POSES["left"], look_at((W_MM / 2 - 170, H_MM / 2 - 330, -330), CENTRE)
    scene._live_pose(track, still, 1.0)
    scene._live_pose(track, jumped, 2.0)
    assert track.pose is still and not track.moving
    scene._live_pose(track, jumped, 3.0)
    assert track.pose is jumped and track.moving
    for t in range(4, 10):
        scene._live_pose(track, jumped, float(t))
    assert not track.moving
    assert any("settled" in e["text"] for e in scene.events)


def test_locked_pose_holds_and_save_needs_a_calibrated_lens(frames):
    scene = Scene(SPEC)
    scene.add_camera("guess", INTR, "guess")
    detector = FrameDetector(SPEC)
    for t in range(6):
        scene.update("guess", detector.process(frames["left"], INTR, at=float(t)))
    with pytest.raises(ValueError, match="lens is guessed"):
        scene.save_pose("guess")
    track = scene.add_camera("cal", INTR, "calibrated")
    scene.update("cal", detector.process(frames["left"], INTR, at=0.0))
    scene.set_lock("cal", True)
    held = track.pose
    scene.update("cal", detector.process(frames["right"], INTR, at=1.0))
    assert track.pose is held and track.pose_source == "locked"
    for t in range(2, 8):
        scene.update("cal", detector.process(frames["left"], INTR, at=float(t)))
    pose, spread = scene.save_pose("cal")
    assert pose.rms < 0.5 and spread < 5.0


def test_expected_error_map_needs_two_cameras():
    one = expected_error_map([(INTR, POSES["left"])], (0, 0), (W_MM, H_MM))
    assert all(v is None for v in one["rms_mm"])
    two = expected_error_map([(INTR, p) for p in POSES.values()], (0, 0), (W_MM, H_MM))
    values = [v for v in two["rms_mm"] if v is not None]
    assert values and max(values) < 5.0


def test_corner_span_and_nominal_arm_frame():
    assert corner_span(np.array([0, 1, 2]), SPEC) == (2, 0)
    arm = nominal_arm_frame(SPEC)
    ax, ay = arm.to_arm(W_MM / 2, H_MM / 2)
    assert abs(ax - 220.0) < 1e-6 and abs(ay) < 1e-6
    bx, by = arm.to_screen(0.0, 0.0)
    assert abs(bx - W_MM / 2) < 1e-6 and abs(by - (H_MM / 2 + 220.0)) < 1e-6


def load_script(name):
    path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_server_serves_the_scene_and_refuses_unknown_cameras(tmp_path):
    view = load_script("camera_view")
    scene = Scene(SPEC)
    scene.add_camera("sim", INTR, "calibrated")
    hub = view.Hub(scene, tmp_path, {"sim": ""})
    hub.names = ["sim"]
    page = tmp_path / "page.html"
    page.write_text("<title>view</title>", encoding="utf-8")
    server = view.make_server("127.0.0.1", 0, hub, page)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        with urllib.request.urlopen(f"{base}/api/scene") as res:
            data = json.loads(res.read())
        assert data["camera_order"] == ["sim"] and data["saving"] == {"sim": False}
        request = urllib.request.Request(
            f"{base}/api/save_pose", data=b'{"camera": "sim"}', method="POST"
        )
        with pytest.raises(urllib.error.HTTPError) as refused:
            urllib.request.urlopen(request)
        assert refused.value.code == 400
        assert "not saved" in json.loads(refused.value.read())["message"]
        snap = urllib.request.Request(f"{base}/api/snapshot", data=b"{}", method="POST")
        with urllib.request.urlopen(snap) as res:
            folder = Path(json.loads(res.read())["path"])
        assert (folder / "scene.json").exists()
        # MJPEG: every part is followed at once by the next boundary, so browsers show it now
        with urllib.request.urlopen(f"{base}/cam/0.mjpg", timeout=5) as stream:
            assert stream.read(9) == b"--frame\r\n"
            hub.publish("sim", np.zeros((72, 128, 3), np.uint8))
            head = stream.readline() + stream.readline() + stream.readline()
            length = int(head.split(b"Content-Length: ")[1].split(b"\r\n")[0])
            body = stream.read(length + 11)
        assert head.startswith(b"Content-Type: image/jpeg") and body.endswith(b"\r\n--frame\r\n")
    finally:
        hub.stop.set()
        server.shutdown()
        server.server_close()
