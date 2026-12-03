import http.client
import importlib.util
import json
import math
import sys
import threading
import urllib.error
import urllib.request
import warnings
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")

from benelux_hack.board import BoardSpec  # noqa: E402
from benelux_hack.camera_scene import (  # noqa: E402
    FrameDetector,
    Scene,
    corner_span,
    expected_error_map,
    nominal_arm_frame,
    nominal_intrinsics,
    pose_change,
    ray_angle_deg,
    scaled_intrinsics,
)
from benelux_hack.vision import (  # noqa: E402
    CameraPose,
    board_image,
    detect,
    look_at,
    render_screen,
)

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
        json_hdr = {"Content-Type": "application/json"}
        request = urllib.request.Request(
            f"{base}/api/save_pose", data=b'{"camera": "sim"}', headers=json_hdr, method="POST"
        )
        with pytest.raises(urllib.error.HTTPError) as refused:
            urllib.request.urlopen(request)
        assert refused.value.code == 400
        assert "not saved" in json.loads(refused.value.read())["message"]
        snap = urllib.request.Request(
            f"{base}/api/snapshot", data=b"{}", headers=json_hdr, method="POST"
        )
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


def test_saved_pose_tracks_outlier_and_move_settle():
    scene = Scene(SPEC)
    still = POSES["left"]
    jumped = look_at((W_MM / 2 - 170, H_MM / 2 - 330, -330), CENTRE)
    track = scene.add_camera("cam", INTR, "calibrated", saved_pose=still)
    assert track.settled_pose is still
    # One odd frame is ignored instead of jumping immediately
    scene._live_pose(track, jumped, 1.0)
    assert track.pose is still and not track.moving
    # Two consecutive shifted frames trigger moving, then SETTLE_FRAMES settle it
    scene._live_pose(track, jumped, 2.0)
    assert track.pose is jumped and track.moving
    for t in range(3, 9):
        scene._live_pose(track, jumped, float(t))
    assert not track.moving
    assert track.settled_pose is jumped
    assert any("settled" in e["text"] for e in scene.events)


def test_unlock_saved_pose_restores_saved_source_and_none_age(frames):
    scene = Scene(SPEC)
    track = scene.add_camera("cam", INTR, "calibrated", saved_pose=POSES["left"])
    now = 1_700_000_000.0
    scene.set_lock("cam", True)
    locked_data = scene.to_dict(now=now)["cameras"][0]["pose"]
    assert locked_data["source"] == "locked"
    assert locked_data["age_s"] is None
    scene.set_lock("cam", False)
    assert track.pose_source == "saved"
    unlocked_data = scene.to_dict(now=now)["cameras"][0]["pose"]
    assert unlocked_data["source"] == "saved"
    assert unlocked_data["age_s"] is None
    # Once seen live, lock -> unlock restores "held" with real age_s
    scene.update("cam", FrameDetector(SPEC).process(frames["left"], INTR, at=100.0))
    scene.set_lock("cam", True)
    scene.set_lock("cam", False)
    assert track.pose_source == "held"
    assert scene.to_dict(now=105.0)["cameras"][0]["pose"]["age_s"] == pytest.approx(5.0)


def test_scene_json_sanitizes_non_finite_floats_and_numpy_scalars(tmp_path):
    view = load_script("camera_view")
    scene = Scene(SPEC)
    bad_pose = CameraPose(
        POSES["left"].R.copy(), POSES["left"].t.copy(), rms=float("nan"), n_points=12
    )
    track = scene.add_camera("cam", INTR, "calibrated", saved_pose=bad_pose)
    track.sharp_peak = float("inf")
    track.jitter.append(np.float64("nan"))
    hub = view.Hub(scene, tmp_path, {"cam": ""})
    hub.names = ["cam"]
    raw = hub.scene_json()
    parsed = json.loads(raw)
    cam = parsed["cameras"][0]
    assert cam["pose"]["rms"] is None
    assert cam["pose"]["jitter_mm"] is None
    sanitized = view._sanitize_json(
        {"a": float("inf"), "b": [np.float64("-inf"), np.float32("nan"), np.int64(3)]}
    )
    assert sanitized == {"a": None, "b": [None, None, 3]}


def test_post_security_content_type_origin_length_and_non_dict(tmp_path):
    view = load_script("camera_view")
    scene = Scene(SPEC)
    scene.add_camera("sim", INTR, "calibrated")
    hub = view.Hub(scene, tmp_path, {"sim": ""})
    hub.names = ["sim"]
    page = tmp_path / "page.html"
    page.write_text("<title>view</title>", encoding="utf-8")
    server = view.make_server("127.0.0.1", 0, hub, page)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]

    def raw_post(path, body: bytes, headers: dict[str, str]):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            conn.putrequest("POST", path)
            for k, v in headers.items():
                conn.putheader(k, v)
            conn.endheaders()
            if body:
                conn.send(body)
            resp = conn.getresponse()
            return resp.status, resp.read()
        finally:
            conn.close()

    try:
        # Missing / non-JSON Content-Type refused (CSRF protection)
        status, _ = raw_post("/api/snapshot", b"{}", {"Content-Length": "2"})
        assert status == 415
        status, _ = raw_post(
            "/api/lock",
            b'{"camera": "sim", "locked": true}',
            {"Content-Type": "text/plain", "Content-Length": "33"},
        )
        assert status == 415
        status, _ = raw_post(
            "/api/save_pose",
            b'{"camera": "sim"}',
            {"Content-Type": "application/x-www-form-urlencoded", "Content-Length": "17"},
        )
        assert status == 415
        # Cross-origin Origin header refused
        status, _ = raw_post(
            "/api/snapshot",
            b"{}",
            {
                "Content-Type": "application/json",
                "Content-Length": "2",
                "Origin": "https://evil.example",
            },
        )
        assert status == 403
        # Non-dict JSON payloads return 400 (never 500 AttributeError)
        for bad_body in (b"[]", b"null", b"123", b'"hello"', b'{"camera": []}'):
            status, payload = raw_post(
                "/api/lock",
                bad_body,
                {"Content-Type": "application/json", "Content-Length": str(len(bad_body))},
            )
            assert status == 400
            assert json.loads(payload)["ok"] is False
        # Negative and oversized Content-Length refused
        status, _ = raw_post(
            "/api/snapshot",
            b"",
            {"Content-Type": "application/json", "Content-Length": "-5"},
        )
        assert status == 400
        status, _ = raw_post(
            "/api/snapshot",
            b"",
            {"Content-Type": "application/json", "Content-Length": "70000"},
        )
        assert status == 413
        # Loopback check for non-loopback --host warning
        assert view._is_loopback_host("127.0.0.1") is True
        assert view._is_loopback_host("localhost") is True
        assert view._is_loopback_host("::1") is True
        assert view._is_loopback_host("0.0.0.0") is False
        assert view._is_loopback_host("192.168.1.50") is False
    finally:
        hub.stop.set()
        server.shutdown()
        server.server_close()


def test_jpg_endpoint_encodes_on_demand_without_mjpg_viewer(tmp_path):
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
        with pytest.raises(urllib.error.HTTPError) as no_frame:
            urllib.request.urlopen(f"{base}/cam/0.jpg")
        assert no_frame.value.code == 503
        # Publish with no active .mjpg viewers: .jpg must still encode on demand
        black = np.zeros((72, 128, 3), np.uint8)
        hub.publish("sim", black)
        with urllib.request.urlopen(f"{base}/cam/0.jpg") as res:
            assert res.headers.get_content_type() == "image/jpeg"
            jpg1 = res.read()
        assert jpg1[:2] == b"\xff\xd8"
        # A newer frame must be re-encoded even without any .mjpg viewer
        white = np.full((72, 128, 3), 255, np.uint8)
        hub.publish("sim", white)
        with urllib.request.urlopen(f"{base}/cam/0.jpg") as res:
            jpg2 = res.read()
        assert jpg2[:2] == b"\xff\xd8" and jpg2 != jpg1
    finally:
        hub.stop.set()
        server.shutdown()
        server.server_close()


def test_save_pose_disk_error_leaves_memory_and_log_unchanged(tmp_path, frames, monkeypatch):
    view = load_script("camera_view")
    scene = Scene(SPEC)
    old_pose = POSES["right"]
    track = scene.add_camera("cal", INTR, "calibrated", saved_pose=old_pose, slug="0")
    detector = FrameDetector(SPEC)
    for t in range(6):
        scene.update("cal", detector.process(frames["left"], INTR, at=float(t + 1)))
    hub = view.Hub(scene, tmp_path, {"cal": "0"})
    hub.names = ["cal"]
    events_before = len(scene.events)

    def fail_save(self, path):
        raise OSError("disk full")

    monkeypatch.setattr(CameraPose, "save", fail_save)
    with pytest.raises(OSError, match="disk full"):
        hub.save_pose("cal")
    assert track.saved_pose is old_pose
    assert len(scene.events) == events_before
    assert not any("pose saved" in e["text"] for e in scene.events)


def test_aspect_ratio_mismatch_downgrades_intrinsics_to_guess():
    intr_1080 = nominal_intrinsics((1920, 1080))
    # Same 16:9 aspect succeeds and stays calibrated
    scaled = scaled_intrinsics(intr_1080, (1280, 720))
    assert scaled.image_size == (1280, 720)
    # 16:9 -> 4:3 USB fallback raises ValueError in scaled_intrinsics
    with pytest.raises(ValueError, match="aspect"):
        scaled_intrinsics(intr_1080, (640, 480))
    # Scene.adapt_intrinsics keeps calibrated on 1280x720, downgrades to guess on 640x480
    scene = Scene(SPEC)
    track = scene.add_camera("cam", intr_1080, "calibrated")
    scene.adapt_intrinsics("cam", (1280, 720))
    assert track.intr_source == "calibrated" and track.intr.image_size == (1280, 720)
    scene.adapt_intrinsics("cam", (640, 480))
    assert track.intr_source == "guess" and track.intr.image_size == (640, 480)
    assert any(e["level"] == "warn" and "guess" in e["text"].lower() for e in scene.events)


def test_cv2_error_in_detector_and_worker_release_guard(tmp_path, frames, monkeypatch):
    import benelux_hack.camera_scene as cs

    view = load_script("camera_view")

    def boom(*args, **kwargs):
        raise cv2.error("synthetic solvePnP error")

    monkeypatch.setattr(cs, "_solve_pose", boom)
    res = FrameDetector(SPEC).process(frames["left"], INTR, at=1.0)
    assert res.pose is None and res.pose_problem is not None

    # Worker survives cap.release() failing on reconnect and records track.error
    scene = Scene(SPEC)
    track = scene.add_camera("cam", INTR, "calibrated")
    hub = view.Hub(scene, tmp_path, {"cam": ""})
    hub.names = ["cam"]
    monkeypatch.setattr(view, "RECONNECT_S", 0.0)
    released = []

    class BrokenCap:
        def read(self):
            return False, None

        def release(self):
            released.append(True)
            hub.stop.set()
            raise RuntimeError("broken usb handle")

    view.camera_worker(hub, "cam", lambda: BrokenCap())
    assert released
    assert track.error is not None and "reconnecting" in track.error


def test_quick_nits_ray_angle_board_spec_snapshot_and_html(tmp_path):
    view = load_script("camera_view")
    # Zero-norm vector in ray_angle_deg returns finite 0.0 without RuntimeWarning
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ang = ray_angle_deg(POSES["left"], POSES["right"], POSES["left"].center)
    assert math.isfinite(ang) and ang == 0.0 and not caught
    # Malformed board.json falls back cleanly to iPad 11 default
    for bad in ("{}", "[]", '{"screen_px": [100]}', '{"screen_px": "bad", "mm_per_px": 0.1}'):
        (tmp_path / "board.json").write_text(bad, encoding="utf-8")
        spec = view.board_spec(tmp_path)
        assert spec.screen_px == view.IPAD_11_PX
    # Back-to-back snapshots within the same second do not collide
    scene = Scene(SPEC)
    scene.add_camera("sim", INTR, "calibrated")
    hub = view.Hub(scene, tmp_path, {"sim": ""})
    hub.names = ["sim"]
    p1 = Path(hub.snapshot()["path"])
    p2 = Path(hub.snapshot()["path"])
    assert p1 != p2 and (p1 / "scene.json").exists() and (p2 / "scene.json").exists()
    # HTML escaping checks
    html = (Path(__file__).resolve().parents[1] / "viz" / "camera_view.html").read_text(
        encoding="utf-8"
    )
    assert "&#39;" in html
    assert 'class="${esc(e.level)}"' in html
    assert "${esc(label)}</text>" in html
