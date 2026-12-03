"""Screen modes of the tablet app (app/API.md "Screen mode"): one URL shows app, board, clock."""

import importlib.util
import json
import threading
import time
from pathlib import Path

import pytest

pytest.importorskip("flask")

ROOT = Path(__file__).resolve().parents[1]
SERVER = ROOT / "app" / "server.py"


@pytest.fixture
def server(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("task_b_server_screen", SERVER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "TAPS_FILE", tmp_path / "taps.csv")
    monkeypatch.setattr(module, "BOARD_FILE", tmp_path / "board.json")
    monkeypatch.setenv("TABLET_PPI", "264")
    return module


def test_screen_starts_in_app_mode(server):
    state = server.app.test_client().get("/api/screen").get_json()
    assert state["mode"] == "app" and state["version"] == 0
    assert state["modes"] == ["app", "board", "latency", "blank"]


def test_switching_modes_bumps_the_version(server):
    client = server.app.test_client()
    for i, mode in enumerate(["board", "latency", "blank", "board", "app"], start=1):
        reply = client.post("/api/screen", json={"mode": mode})
        assert reply.status_code == 200 and reply.get_json()["version"] == i
        assert client.get("/api/screen").get_json()["mode"] == mode


def test_unknown_mode_is_refused(server):
    client = server.app.test_client()
    for body in ({"mode": "disco"}, {}, None):
        assert client.post("/api/screen", json=body).status_code == 400
    state = client.get("/api/screen").get_json()
    assert state["mode"] == "app" and state["version"] == 0


def test_page_reports_what_it_shows(server):
    client = server.app.test_client()
    client.post("/api/screen", json={"mode": "board"})
    client.get("/api/screen?shown=1&mode=board&display=fullscreen&w=1180&h=820")
    shown = client.get("/api/screen").get_json()["shown"]
    assert shown["version"] == 1 and shown["mode"] == "board"
    assert shown["display"] == "fullscreen" and shown["css_px"] == [1180, 820]


@pytest.mark.parametrize("mode", ["board", "latency", "blank"])
def test_taps_are_not_recorded_outside_app_mode(server, mode):
    client = server.app.test_client()
    trial = client.post("/api/next").get_json()
    client.post("/api/screen", json={"mode": mode})
    tap = {"trial_id": trial["trial_id"], "touch": {"x": 0.5, "y": 0.5}}
    reply = client.post("/api/tap", json=tap)
    assert reply.status_code == 423 and reply.get_json()["ignored"] is True
    assert not server.TAPS_FILE.exists()
    # Back in app mode the same trial still takes its one tap.
    client.post("/api/screen", json={"mode": "app"})
    assert client.post("/api/tap", json=tap).status_code == 200
    assert len(client.get("/api/taps").get_json()) == 1


def test_shell_page_loads_the_screen_script(server):
    client = server.app.test_client()
    page = client.get("/").get_data(as_text=True)
    assert 'id="screenLayer"' in page and "/static/screen.js" in page
    assert client.get("/static/screen.js").status_code == 200


def test_time_is_the_laptop_clock(server):
    before = time.time() * 1000
    ms = server.app.test_client().get("/time").get_json()["ms"]
    assert before - 1 <= ms <= time.time() * 1000 + 1


def test_board_png_needs_a_size(server):
    client = server.app.test_client()
    assert client.get("/board.png").status_code == 400
    assert client.get("/board.png?w=0&h=10").status_code == 400
    assert client.get("/board.png?w=99999&h=10").status_code == 400


def test_board_png_writes_board_json_only_when_asked(server):
    pytest.importorskip("cv2")
    from benelux_hack.board import spec_from_record

    client = server.app.test_client()
    q = "w=2360&h=1640&css_w=1180&css_h=820&dpr=2&display=fullscreen"
    reply = client.get(f"/board.png?{q}")
    assert reply.status_code == 200 and reply.mimetype == "image/png"
    assert reply.data[:8] == b"\x89PNG\r\n\x1a\n"
    assert not server.BOARD_FILE.exists()  # a laptop tab looking at it saves nothing

    reply = client.get(f"/board.png?{q}&save=1")
    record = json.loads(server.BOARD_FILE.read_text())
    assert record["screen_px"] == [2360, 1640] and record["fullscreen"] is True
    assert record["css_px"] == [1180, 820] and record["device_pixel_ratio"] == 2
    assert record["display"] == "fullscreen"
    spec = spec_from_record(record)
    assert reply.headers["X-Square-Mm"] == f"{spec.square_mm:.2f}"
    assert record["mm_per_px"] == pytest.approx(25.4 / 264)


def test_board_png_records_a_windowed_board(server):
    pytest.importorskip("cv2")
    client = server.app.test_client()
    client.get("/board.png?w=2360&h=1500&css_w=1180&css_h=750&dpr=2&display=browser&save=1")
    assert json.loads(server.BOARD_FILE.read_text())["fullscreen"] is False


def test_latency_markers_match_the_standalone_page(server):
    pytest.importorskip("cv2")
    from benelux_hack.latency import N_IDS, SLOT_MS, marker_bits

    data = server.app.test_client().get("/api/latency_markers").get_json()
    assert data["slot_ms"] == SLOT_MS and data["n"] == N_IDS
    assert data["bits"] == marker_bits()


def test_set_screen_helper_against_a_live_server(server):
    from werkzeug.serving import make_server

    from benelux_hack.screen import ScreenError, get_screen, set_screen

    http = make_server("127.0.0.1", 0, server.app, threaded=True)
    thread = threading.Thread(target=http.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{http.server_port}"
    try:
        state = set_screen("latency", server=url)
        assert state["mode"] == "latency" and get_screen(url)["mode"] == "latency"
        # No page polling: waiting for the iPad times out with confirmed False.
        assert set_screen("board", server=url, wait=0.3)["confirmed"] is False
        with pytest.raises(ScreenError):
            set_screen("disco", server=url)
    finally:
        http.shutdown()
    with pytest.raises(ScreenError, match="not reachable"):
        set_screen("app", server=url, timeout=0.5)
