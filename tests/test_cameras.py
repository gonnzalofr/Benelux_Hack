"""Camera opening, the calibration CLI's helpers and the board page server, without hardware."""

import importlib.util
import json
import threading
import urllib.request
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")

from benelux_hack import cameras  # noqa: E402

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeCapture:
    """cv2.VideoCapture stand-in that delivers `size` frames and remembers what was set."""

    size = (1920, 1080)
    instances: list = []

    def __init__(self, index, backend=None):
        self.props, self.released = {}, False
        FakeCapture.instances.append(self)

    def isOpened(self):  # noqa: N802 (OpenCV naming)
        return True

    def set(self, prop, value):
        self.props[prop] = value
        return True

    def get(self, prop):
        return float(self.props.get(prop, 0.0))

    def read(self):
        w, h = self.size
        return True, np.zeros((h, w, 3), np.uint8)

    def release(self):
        self.released = True


@pytest.fixture
def fake_capture(monkeypatch):
    FakeCapture.instances = []
    monkeypatch.setattr(cameras.cv2, "VideoCapture", FakeCapture)
    return FakeCapture


def test_open_camera_fixes_focus(fake_capture):
    cap = cameras.open_camera(1, focus=23)
    assert cap.props[cv2.CAP_PROP_AUTOFOCUS] == 0
    assert cap.props[cv2.CAP_PROP_FOCUS] == 25  # the C920 steps by 5
    assert cap.props[cv2.CAP_PROP_FPS] == 30 and not cap.released


def test_open_camera_refuses_a_lower_resolution(fake_capture, monkeypatch):
    monkeypatch.setattr(fake_capture, "size", (640, 480))
    with pytest.raises(SystemExit, match="640x480"):
        cameras.open_camera(1)
    assert fake_capture.instances[-1].released
    cap = cameras.open_camera(1, allow_resolution=True)
    assert not cap.released


def test_camera_indices():
    assert cameras.camera_indices("1, 2") == [1, 2]
    with pytest.raises(SystemExit):
        cameras.camera_indices(",")
    with pytest.raises(SystemExit):
        cameras.camera_indices("left")


def test_camera_indices_mix_local_and_jetson_cameras():
    assert cameras.camera_indices("1, wendy:0,WENDY:2") == [1, "wendy:0", "wendy:2"]
    stable = "wendy:by-id:usb-046d_HD_Pro_Webcam_C920_762B1F5F-video-index0"
    assert cameras.camera_indices(stable) == [stable]
    with pytest.raises(SystemExit):
        cameras.camera_indices("wendy:")
    cal = load_script("camera_calibrate")
    assert cal.views_dir(1).name == "cam1_views"  # local paths unchanged
    assert cal.pose_path("wendy:0").name == "camwendy0_pose.json"


def test_open_camera_routes_wendy_specs(monkeypatch):
    opened = []

    class FakeWendy(cameras.WendyCamera):
        def __init__(self, spec, width, height):
            opened.append((spec, width, height))
            self.mode, self.focus = "encoded", None

        def set_focus(self, focus):
            self.focus = focus
            return focus

        def read(self):
            return True, np.zeros((1080, 1920, 3), np.uint8)

        def release(self):
            pass

    monkeypatch.setattr(cameras, "WendyCamera", FakeWendy)
    monkeypatch.setattr(cameras.cv2, "VideoCapture", None)  # must not open a local webcam
    cap = cameras.open_camera("wendy:1", focus=52)
    assert opened == [("wendy:1", 1920, 1080)] and cap.focus == 50


def test_next_view_index_never_overwrites(tmp_path):
    cal = load_script("camera_calibrate")
    assert cal.next_view_index(tmp_path) == 0
    for name in ("view_00.png", "view_01.png", "view_04.png", "notes.png"):
        (tmp_path / name).write_bytes(b"")
    assert cal.next_view_index(tmp_path) == 5


def test_load_spec_refuses_a_windowed_board_for_pose(tmp_path, monkeypatch):
    cal = load_script("camera_calibrate")
    board = tmp_path / "board.json"
    monkeypatch.setattr(cal, "BOARD_FILE", board)
    record = {"screen_px": [2732, 2048], "mm_per_px": 25.4 / 264, "fullscreen": False}
    board.write_text(json.dumps(record))

    class Args:
        allow_windowed = False

    with pytest.raises(SystemExit, match="NOT full screen"):
        cal.load_spec(Args, need_fullscreen=True)
    assert cal.load_spec(Args, need_fullscreen=False).screen_px == (2732, 2048)  # warns only
    Args.allow_windowed = True
    assert cal.load_spec(Args, need_fullscreen=True).screen_px == (2732, 2048)
    record["fullscreen"] = True
    board.write_text(json.dumps(record))
    Args.allow_windowed = False
    assert cal.load_spec(Args, need_fullscreen=True).screen_px == (2732, 2048)


@pytest.fixture
def board_server(tmp_path):
    module = load_script("board_server")
    spec_file = tmp_path / "board.json"
    server = module.make_server("127.0.0.1", 0, 25.4 / 264, spec_file)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}", spec_file
    server.shutdown()
    server.server_close()


def test_board_server_saves_only_when_asked(board_server):
    url, spec_file = board_server
    with urllib.request.urlopen(f"{url}/board.png?w=1366&h=1024") as reply:
        assert reply.headers["Content-Type"] == "image/png"
        assert float(reply.headers["X-Square-Mm"]) > 0
    assert not spec_file.exists()  # e.g. the laptop opening the page

    query = "w=2732&h=2048&css_w=1366&css_h=1024&dpr=2&display=fullscreen&save=1"
    urllib.request.urlopen(f"{url}/board.png?{query}").read()
    record = json.loads(spec_file.read_text())
    assert record["screen_px"] == [2732, 2048] and record["css_px"] == [1366, 1024]
    assert record["device_pixel_ratio"] == 2 and record["fullscreen"] is True
    assert record["client"] == "127.0.0.1" and "saved_at" in record

    query = "w=2732&h=1898&css_w=1366&css_h=949&dpr=2&display=browser&save=1"
    urllib.request.urlopen(f"{url}/board.png?{query}").read()
    assert json.loads(spec_file.read_text())["fullscreen"] is False


def test_board_server_rejects_out_of_bounds_dimensions(board_server):
    import urllib.error

    url, _ = board_server
    for query in ("w=100000&h=100000", "w=8192&h=8192", "w=50&h=50", "w=199&h=400", "w=400&h=199"):
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(f"{url}/board.png?{query}")
        assert exc.value.code == 400
    with urllib.request.urlopen(f"{url}/board.png?w=200&h=200") as reply:
        assert reply.status == 200 and reply.headers["Content-Type"] == "image/png"


def test_board_server_cli_rejects_non_positive_ppi(monkeypatch):
    import sys

    module = load_script("board_server")
    for bad in ("0", "-264", "nan"):
        monkeypatch.setattr(sys, "argv", ["board_server.py", "--ppi", bad])
        with pytest.raises(SystemExit) as exc:
            module.main()
        assert exc.value.code != 0


def test_set_focus_clamps_and_validates(fake_capture, monkeypatch):
    cap = fake_capture(1)
    assert cameras.set_focus(cap, -25) == 0 and cap.props[cv2.CAP_PROP_FOCUS] == 0
    assert cameras.set_focus(cap, 300) == 250 and cap.props[cv2.CAP_PROP_FOCUS] == 250
    for bad in (True, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            cameras.set_focus(cap, bad)
    monkeypatch.setenv("CAMERA_FOCUS", "300")
    with pytest.raises(SystemExit, match="CAMERA_FOCUS"):
        cameras.default_focus()
    monkeypatch.setenv("CAMERA_FOCUS", "abc")
    with pytest.raises(SystemExit, match="CAMERA_FOCUS"):
        cameras.default_focus()


def test_open_camera_autofocus_readback_policy(monkeypatch, capsys):
    class StuckAF(FakeCapture):
        af_readback = 1.0

        def get(self, prop):
            if prop == cv2.CAP_PROP_AUTOFOCUS:
                return self.af_readback
            return super().get(prop)

    FakeCapture.instances = []
    monkeypatch.setattr(cameras.cv2, "VideoCapture", StuckAF)
    with pytest.raises(SystemExit, match="autofocus"):
        cameras.open_camera(1)
    assert FakeCapture.instances[-1].released

    cap = cameras.open_camera(1, allow_autofocus=True)
    assert not cap.released
    assert "autofocus" in capsys.readouterr().err

    # -1 means the driver does not report CAP_PROP_AUTOFOCUS: warning only, do not fail.
    StuckAF.af_readback = -1.0
    cap2 = cameras.open_camera(1)
    assert not cap2.released
    assert "autofocus -1" in capsys.readouterr().err


def test_load_arm_bridge_returns_none_on_failed_scale_or_corrupt_json(tmp_path, monkeypatch):
    from benelux_hack.bench import Affine, TabletFrame
    from benelux_hack.bench_sim import MM_PER_PX, SIZE_PX, nominal_frame
    from benelux_hack.board import BoardSpec

    cal = load_script("camera_calibrate")
    frame_file = tmp_path / "tablet_frame.json"
    monkeypatch.setattr(cal, "DEFAULT_FRAME", frame_file)
    spec = BoardSpec((2 * SIZE_PX[0], 2 * SIZE_PX[1]), MM_PER_PX / 2)

    # Mirrored frame fails check_tablet_frame_scale -> must return None (not the rejected frame).
    m = nominal_frame().px_to_mm
    TabletFrame(Affine(m.a, -m.b, m.c, m.d, m.e, m.f), SIZE_PX).save(frame_file)
    assert cal.load_arm_bridge(spec) is None

    # Corrupt JSON -> must return None (not crash).
    frame_file.write_text("{corrupt json")
    assert cal.load_arm_bridge(spec) is None

    # Consistent frame -> returned cleanly.
    good = nominal_frame()
    good.save(frame_file)
    assert cal.load_arm_bridge(spec) == good


def test_cmd_views_saves_validated_board_record_snapshot(tmp_path, monkeypatch):
    cal = load_script("camera_calibrate")
    board_file = tmp_path / "board.json"
    cams_dir = tmp_path / "cameras"
    monkeypatch.setattr(cal, "BOARD_FILE", board_file)
    monkeypatch.setattr(cal, "CAMERAS_DIR", cams_dir)

    rec_a = {"screen_px": [2360, 1640], "mm_per_px": 25.4 / 264, "fullscreen": True}
    rec_b = {"screen_px": [1000, 800], "mm_per_px": 25.4 / 264, "fullscreen": True}
    board_file.write_text(json.dumps(rec_a))

    class Args:
        cam = "1"
        focus = 50
        allow_resolution = False
        allow_windowed = False

    spec, record = cal.load_board_spec(Args, need_fullscreen=False)
    # Tablet overwrites results/board.json AFTER load_board_spec() validated rec_a!
    board_file.write_text(json.dumps(rec_b))

    class DummyCap:
        def read(self):
            return True, np.zeros((1080, 1920, 3), np.uint8)

        def release(self):
            pass

    monkeypatch.setattr(cal, "open_camera", lambda *a, **kw: DummyCap())
    monkeypatch.setattr(cal, "detect", lambda frame, s: (np.zeros((10, 2)), np.arange(10)))
    keys = iter([ord(" "), ord("q")])
    monkeypatch.setattr(cal, "show", lambda *a, **kw: next(keys))
    monkeypatch.setattr(cal.cv2, "destroyAllWindows", lambda: None)

    cal.cmd_views(Args, spec, board_record=record)
    saved = json.loads((cams_dir / "cam1_views" / "board.json").read_text())
    assert saved["screen_px"] == [2360, 1640]


def test_main_restores_app_screen_on_ctrl_c_during_board_wait(tmp_path, monkeypatch):
    import sys

    cal = load_script("camera_calibrate")
    monkeypatch.setattr(cal, "BOARD_FILE", tmp_path / "board.json")
    calls = []

    def fake_try_set_screen(mode, wait=2.0, server=None):
        calls.append(mode)
        return True

    monkeypatch.setattr(cal, "try_set_screen", fake_try_set_screen)

    def interrupt(_seconds):
        raise KeyboardInterrupt

    monkeypatch.setattr(cal.time, "sleep", interrupt)
    monkeypatch.setattr(sys, "argv", ["camera_calibrate.py", "pose", "--cam", "1"])

    with pytest.raises(KeyboardInterrupt):
        cal.main()
    assert calls == ["board", "app"]


def test_camera_calibrate_per_camera_focus_and_cli_validation(tmp_path, monkeypatch):
    from benelux_hack.board import BoardSpec
    from benelux_hack.vision import Intrinsics

    cal = load_script("camera_calibrate")
    spec = BoardSpec((2360, 1640), 25.4 / 264)
    intr1 = Intrinsics(np.eye(3), np.zeros(5), 0.1, (1920, 1080), 8, focus=45)
    intr2 = Intrinsics(np.eye(3), np.zeros(5), 0.1, (1920, 1080), 8, focus=70)

    class Args:
        cam = "1"
        focus = None
        values = " , "
        frames = 0
        allow_resolution = False

    assert cal.resolve_focus(Args, intr1) == 45
    assert cal.resolve_focus(Args, intr2) == 70
    Args.focus = 60
    assert cal.resolve_focus(Args, intr1) == 60

    with pytest.raises(SystemExit, match="--values"):
        cal.cmd_focus(Args, spec)
    with pytest.raises(SystemExit, match="--frames"):
        cal.cmd_pose(Args, spec)
