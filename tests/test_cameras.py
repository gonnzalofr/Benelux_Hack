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
