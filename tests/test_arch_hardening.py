"""Architectural hardening tests for local HTTP servers and port invariants."""

from __future__ import annotations

import http.client
import importlib.util
import json
import sys
import threading
from pathlib import Path

import pytest

from benelux_hack import config

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(f"arch_{name}", SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[f"arch_{name}"] = module
    spec.loader.exec_module(module)
    return module


def _raw_post(port: int, path: str, body: bytes, headers: dict[str, str]):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.putrequest("POST", path, skip_host="Host" in headers)
        for k, v in headers.items():
            conn.putheader(k, v)
        conn.endheaders()
        if body:
            conn.send(body)
        resp = conn.getresponse()
        return resp.status, resp.read()
    finally:
        conn.close()


# -- live_chart.py ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_port", ["0", "-1", "65536", "99999", "notaport"])
def test_live_chart_default_port_rejects_out_of_range(monkeypatch, tmp_path, bad_port):
    live_chart = _load_script("live_chart")
    monkeypatch.setattr(config, "ENV_FILE", tmp_path / "missing.env")
    monkeypatch.setenv("CHART_PORT", bad_port)
    with pytest.raises(SystemExit):
        live_chart.default_port()


# -- board_server.py & latency_page.py -------------------------------------------------------


def test_board_server_sets_daemon_threads_and_handler_timeout(tmp_path):
    board_server = _load_script("board_server")
    server = board_server.make_server("127.0.0.1", 0, 0.1, spec_file=tmp_path / "board.json")
    try:
        assert server.daemon_threads is True
        assert getattr(server.RequestHandlerClass, "timeout", None) is not None
        assert server.RequestHandlerClass.timeout > 0
    finally:
        server.server_close()


def test_latency_page_sets_handler_timeout_and_validates_port(monkeypatch, tmp_path):
    latency_page = _load_script("latency_page")
    assert getattr(latency_page.Handler, "timeout", None) is not None
    assert latency_page.Handler.timeout > 0

    monkeypatch.setattr(config, "ENV_FILE", tmp_path / "missing.env")
    monkeypatch.delenv("LATENCY_PORT", raising=False)
    assert latency_page.default_port() == 8061

    for bad in ("0", "-1", "70000", "abc"):
        monkeypatch.setenv("LATENCY_PORT", bad)
        with pytest.raises(SystemExit):
            latency_page.default_port()


# -- sim_bench_view.py -----------------------------------------------------------------------


def test_sim_bench_view_server_hardening_and_bool_rejection():
    sim_view = _load_script("sim_bench_view")
    session = sim_view.SimBenchSession()
    server = sim_view.make_server("127.0.0.1", 0, session)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_address[1]
    try:
        assert server.daemon_threads is True
        assert getattr(server.RequestHandlerClass, "timeout", None) is not None
        assert server.RequestHandlerClass.timeout > 0

        # Non-ASCII or signed Content-Length rejected cleanly.
        for bad_len in ("+2", "-1", " 2 ", "²"):
            status, _ = _raw_post(
                port,
                "/api/bump",
                b"{}",
                {"Content-Type": "application/json", "Content-Length": bad_len},
            )
            assert status == 400

        # Booleans and huge overflow ints rejected for bump numeric parameters and step targets.
        for path, payload in (
            ("/api/bump", {"shift_mm": True}),
            ("/api/bump", {"rotation_deg": False}),
            ("/api/bump", {"shift_mm": 10**400}),
            ("/api/step", {"target_mm": [True, 0.0]}),
            ("/api/step", {"target_mm": [10**400, 0.0]}),
            ("/api/step", {"target_x_mm": 220.0, "target_y_mm": False}),
        ):
            raw = json.dumps(payload).encode("utf-8")
            status, _ = _raw_post(
                port,
                path,
                raw,
                {"Content-Type": "application/json", "Content-Length": str(len(raw))},
            )
            assert status == 400
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


# -- camera_view.py --------------------------------------------------------------------------


def test_camera_view_default_port_avoids_vlm_collision_and_post_hardening(tmp_path):
    pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    from benelux_hack.board import BoardSpec
    from benelux_hack.camera_scene import Scene, nominal_intrinsics

    view = _load_script("camera_view")
    assert view.DEFAULT_PORT == 8080
    assert view._is_loopback_host("localhost.") is True

    spec = BoardSpec((2360, 1640), 25.4 / 264)
    intr = nominal_intrinsics((1280, 720))
    scene = Scene(spec)
    scene.add_camera("sim", intr, "calibrated")
    hub = view.Hub(scene, tmp_path, {"sim": ""})
    hub.names = ["sim"]
    page = tmp_path / "page.html"
    page.write_text("<title>view</title>", encoding="utf-8")
    server = view.make_server("127.0.0.1", 0, hub, page)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_address[1]
    try:
        assert getattr(server.RequestHandlerClass, "timeout", None) is not None
        assert server.RequestHandlerClass.timeout > 0

        # DNS-rebinding: non-loopback Host header refused on loopback-bound server.
        status, _ = _raw_post(
            port,
            "/api/snapshot",
            b"{}",
            {
                "Host": "evil.example:8080",
                "Content-Type": "application/json",
                "Content-Length": "2",
            },
        )
        assert status == 403

        # Malformed IPv6 Host/Origin and Host smuggling return 400/403 JSON (never drop connection).
        for bad_host in (
            "[::1",
            "127.0.0.1:99999",
            "127.0.0.1:0",
            "127.0.0.1:abc",
            "user@127.0.0.1:8080",
            "user:pass@127.0.0.1:8080",
            "127.0.0.1:8080/evil",
            "127.0.0.1:8080?x=1",
            "127.0.0.1:8080#frag",
            "127.0.0.1:",
        ):
            status, body = _raw_post(
                port,
                "/api/snapshot",
                b"{}",
                {
                    "Host": bad_host,
                    "Content-Type": "application/json",
                    "Content-Length": "2",
                },
            )
            assert status in (400, 403), f"bad Host {bad_host!r} returned {status}"
            assert json.loads(body)["ok"] is False

        # Malformed IPv6 Origin header returns 400 JSON instead of dropping connection.
        status, body = _raw_post(
            port,
            "/api/snapshot",
            b"{}",
            {
                "Host": f"127.0.0.1:{port}",
                "Origin": "http://[::1",
                "Content-Type": "application/json",
                "Content-Length": "2",
            },
        )
        assert status in (400, 403)
        assert json.loads(body)["ok"] is False

        # Valid trailing-dot FQDN localhost.:<port> is accepted.
        status, body = _raw_post(
            port,
            "/api/snapshot",
            b"{}",
            {
                "Host": f"localhost.:{port}",
                "Origin": f"http://localhost.:{port}",
                "Content-Type": "application/json",
                "Content-Length": "2",
            },
        )
        assert status == 200
        assert json.loads(body)["ok"] is True

        # Non-ASCII or signed Content-Length refused.
        for bad_len in ("+2", " 2 ", "²"):
            status, _ = _raw_post(
                port,
                "/api/snapshot",
                b"{}",
                {
                    "Host": f"127.0.0.1:{port}",
                    "Content-Type": "application/json",
                    "Content-Length": bad_len,
                },
            )
            assert status == 400
    finally:
        hub.stop.set()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_camera_view_mjpeg_stream_handles_timeout_and_decrements_viewers(tmp_path):
    pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    from benelux_hack.board import BoardSpec
    from benelux_hack.camera_scene import Scene, nominal_intrinsics

    view = _load_script("camera_view")
    spec = BoardSpec((2360, 1640), 25.4 / 264)
    intr = nominal_intrinsics((1280, 720))
    scene = Scene(spec)
    scene.add_camera("sim", intr, "calibrated")
    hub = view.Hub(scene, tmp_path, {"sim": ""})
    hub.names = ["sim"]
    page = tmp_path / "page.html"
    page.write_text("<title>view</title>", encoding="utf-8")
    server = view.make_server("127.0.0.1", 0, hub, page)
    try:
        handler_cls = server.RequestHandlerClass
        handler = handler_cls.__new__(handler_cls)

        class TimeoutWfile:
            def write(self, _data):
                raise TimeoutError("stalled MJPEG viewer")

            def flush(self):
                pass

        handler.send_response = lambda *_a, **_kw: None
        handler.send_header = lambda *_a, **_kw: None
        handler.end_headers = lambda *_a, **_kw: None
        handler.wfile = TimeoutWfile()

        # Must catch TimeoutError cleanly (no uncaught exception) and restore viewer count to 0.
        handler._stream("sim")
        assert hub.viewers["sim"] == 0
    finally:
        hub.stop.set()
        server.server_close()
