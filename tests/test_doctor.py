"""Unit tests for scripts/doctor.py (Friday Dobot/iPad/Jetson/VLM stack + --so101)."""

from __future__ import annotations

import importlib.util
import json
import socket
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from benelux_hack import config, preflight

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def load_doctor():
    spec = importlib.util.spec_from_file_location("doctor_script", SCRIPTS / "doctor.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["doctor_script"] = module
    spec.loader.exec_module(module)
    return module


def _unused_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _start_json_server(routes: dict[str, tuple[int, Any]], *, expected_auth: str | None = None):
    seen: list[tuple[str, str, str | None]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            auth = self.headers.get("Authorization")
            seen.append(("GET", self.path, auth))
            if expected_auth is not None and auth != expected_auth:
                body = json.dumps({"error": "unauthorized"}).encode("utf-8")
                self.send_response(401)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            status, payload = routes.get(self.path, (404, {"error": "not found"}))
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{server.server_port}", seen


def _patch_env(monkeypatch: pytest.MonkeyPatch, env: dict[str, str]) -> None:
    monkeypatch.setattr(config, "get", lambda name, path=config.ENV_FILE: env.get(name))


def _patch_packages(monkeypatch: pytest.MonkeyPatch, versions: dict[str, str]) -> None:
    monkeypatch.setattr(preflight, "package_version", lambda name: versions.get(name))


def test_default_mode_passes_friday_stack_without_so101_tools(monkeypatch, capsys):
    doctor = load_doctor()
    app_port = _unused_port()
    _patch_env(
        monkeypatch,
        {
            "DOBOT_PORT": "FAKE_DOBOT_PORT",
            "DOBOT_TABLET_Z": "-52.5",
            "APP_PORT": str(app_port),
            "ROBOT_FOLLOWER_PORT": "UNPLUGGED_SO101_PORT",
        },
    )
    _patch_packages(monkeypatch, {"flask": "3.1.0", "pyserial": "3.5", "pydobot": "1.3.2"})
    monkeypatch.setattr(
        preflight, "list_serial_ports", lambda: {"FAKE_DOBOT_PORT": "USB-SERIAL CH9102"}
    )
    monkeypatch.setattr(doctor.shutil, "which", lambda _cmd: None)
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)

    rc = doctor.main([])
    out = capsys.readouterr().out
    assert rc == 0
    assert "FAIL" not in out
    assert "DOBOT_PORT=FAKE_DOBOT_PORT is connected" in out
    assert "DOBOT_TABLET_Z=-52.5 mm" in out
    assert "WARN  tablet app not reachable" in out
    assert "INFO  lerobot not installed" in out
    assert "INFO  ffmpeg not on PATH" in out
    assert "WARN  HF token not found" in out
    assert "WARN  ROBOT_FOLLOWER_PORT=UNPLUGGED_SO101_PORT is not connected" in out


def test_so101_flag_fails_when_so101_tools_or_ports_missing(monkeypatch, capsys):
    doctor = load_doctor()
    _patch_env(
        monkeypatch,
        {
            "DOBOT_PORT": "FAKE_DOBOT_PORT",
            "DOBOT_TABLET_Z": "-50.0",
            "APP_PORT": str(_unused_port()),
            "ROBOT_FOLLOWER_PORT": "UNPLUGGED_SO101_PORT",
        },
    )
    _patch_packages(monkeypatch, {"flask": "3.1.0", "pyserial": "3.5", "pydobot": "1.3.2"})
    monkeypatch.setattr(preflight, "list_serial_ports", lambda: {"FAKE_DOBOT_PORT": "USB-SERIAL"})
    monkeypatch.setattr(doctor.shutil, "which", lambda _cmd: None)
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)

    rc = doctor.main(["--so101"])
    out = capsys.readouterr().out
    assert rc == 1
    assert "FAIL  lerobot not installed" in out
    assert "FAIL  ffmpeg not on PATH" in out
    assert "FAIL  HF token not found" in out
    assert "FAIL  ROBOT_FOLLOWER_PORT=UNPLUGGED_SO101_PORT is not connected" in out


def test_missing_flask_and_disconnected_dobot_port_fail(monkeypatch):
    doctor = load_doctor()
    _patch_env(
        monkeypatch,
        {
            "DOBOT_PORT": "MISSING_DOBOT_PORT",
            "DOBOT_TABLET_Z": "-50.0",
            "APP_PORT": str(_unused_port()),
        },
    )
    _patch_packages(monkeypatch, {"pyserial": "3.5"})
    monkeypatch.setattr(preflight, "list_serial_ports", lambda: {})
    monkeypatch.setattr(doctor.shutil, "which", lambda _cmd: None)
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)

    rep = doctor.run_checks(quiet=True)
    fails = [r.message for r in rep.results if r.level == "FAIL"]
    assert any("flask not installed" in m for m in fails)
    assert any("pydobot not installed" in m for m in fails)
    assert any("DOBOT_PORT=MISSING_DOBOT_PORT is not connected" in m for m in fails)


def test_dobot_url_health_probe_and_bearer_token(monkeypatch):
    doctor = load_doctor()
    dobot_srv, dobot_url, seen_dobot = _start_json_server(
        {
            "/health": (
                200,
                {
                    "ok": True,
                    "connected": False,
                    "busy": False,
                    "fault": None,
                    "tablet": {"surface_z": -53.2},
                },
            )
        },
        expected_auth="Bearer test-dobot-secret",
    )
    app_srv, app_url, _ = _start_json_server(
        {"/api/current": (200, {"trial_id": 3, "run_id": "2026-12-04T09:00:00+01:00"})}
    )
    vlm_srv, vlm_url, _ = _start_json_server(
        {"/health": (200, {"ok": True, "backend": "mock", "model": "mock", "device": "cpu"})}
    )
    try:
        _patch_env(
            monkeypatch,
            {
                "DOBOT_URL": dobot_url,
                "DOBOT_API_TOKEN": "test-dobot-secret",
                "APP_URL": app_url,
                "VLM_URL": vlm_url,
            },
        )
        # With DOBOT_URL set, missing pydobot/pyserial is INFO (not FAIL).
        _patch_packages(monkeypatch, {"flask": "3.1.0"})
        monkeypatch.setattr(preflight, "list_serial_ports", lambda: None)
        monkeypatch.setattr(doctor.shutil, "which", lambda _cmd: None)
        monkeypatch.setitem(sys.modules, "huggingface_hub", None)

        rep = doctor.run_checks(quiet=True)
        assert rep.failures == 0
        assert seen_dobot == [("GET", "/health", "Bearer test-dobot-secret")]
        levels = {r.message: r.level for r in rep.results}
        assert any(
            lvl == "OK" and "DOBOT_URL=" in msg and "tablet=z=-53.2 mm" in msg
            for msg, lvl in levels.items()
        )
        assert any(
            lvl == "OK" and "remote Dobot service reports surface_z=-53.2" in msg
            for msg, lvl in levels.items()
        )
        assert any(lvl == "OK" and "tablet app reachable" in msg for msg, lvl in levels.items())
        assert any(lvl == "OK" and "VLM_URL=" in msg for msg, lvl in levels.items())
        assert any(lvl == "INFO" and "pydobot not installed" in msg for msg, lvl in levels.items())
    finally:
        for srv in (dobot_srv, app_srv, vlm_srv):
            srv.shutdown()
            srv.server_close()


def test_dobot_url_fault_and_unauthorized_fail(monkeypatch):
    doctor = load_doctor()
    fault_srv, fault_url, _ = _start_json_server(
        {"/health": (200, {"ok": False, "fault": "lift timed out"})}
    )
    auth_srv, auth_url, _ = _start_json_server(
        {"/health": (200, {"ok": True})}, expected_auth="Bearer right-token"
    )
    try:
        _patch_env(monkeypatch, {"DOBOT_URL": fault_url})
        rep = doctor.Reporter(quiet=True)
        preflight.check_dobot_connection(rep, None, timeout=2.0)
        assert rep.failures == 1
        assert "fault: lift timed out" in rep.results[0].message

        _patch_env(monkeypatch, {"DOBOT_URL": auth_url, "DOBOT_API_TOKEN": "wrong-token"})
        rep2 = doctor.Reporter(quiet=True)
        preflight.check_dobot_connection(rep2, None, timeout=2.0)
        assert rep2.failures == 1
        assert "401 Unauthorized" in rep2.results[0].message
    finally:
        for srv in (fault_srv, auth_srv):
            srv.shutdown()
            srv.server_close()


@pytest.mark.parametrize(
    ("env", "expect_level"),
    [
        ({}, "WARN"),
        ({"DOBOT_TABLET_Z": "-52.0"}, "OK"),
        ({"DOBOT_TABLET_Z": "nan"}, "FAIL"),
        ({"DOBOT_TABLET_Z": "inf"}, "FAIL"),
        ({"DOBOT_TABLET_Z": "not-a-number"}, "FAIL"),
        ({"DOBOT_TABLET_Z": "5.0"}, "FAIL"),
        ({"DOBOT_TABLET_Z": "-95.0"}, "FAIL"),
        ({"DOBOT_Z_MIN": "-110", "DOBOT_TABLET_Z": "-95.0"}, "OK"),
        ({"DOBOT_Z_MIN": "-110", "DOBOT_TABLET_Z": "-115.0"}, "FAIL"),
        ({"DOBOT_Z_MIN": "5", "DOBOT_TABLET_Z": "-50.0"}, "FAIL"),
        ({"DOBOT_Z_MIN": "nan", "DOBOT_TABLET_Z": "-50.0"}, "FAIL"),
        ({"DOBOT_TABLET_Z": "-79.5", "DOBOT_PRESS_MM": "2.0"}, "FAIL"),
        ({"DOBOT_Z_MIN": "-100", "DOBOT_TABLET_Z": "-79.5", "DOBOT_PRESS_MM": "2.0"}, "OK"),
        ({"DOBOT_TABLET_Z": "-50.0", "DOBOT_PRESS_MM": "9.0"}, "FAIL"),
    ],
)
def test_dobot_tablet_z_validation_respects_dobot_z_min(monkeypatch, env, expect_level):
    doctor = load_doctor()
    _patch_env(monkeypatch, env)
    rep = doctor.Reporter(quiet=True)
    doctor.check_dobot_tablet_z(rep)
    levels = [r.level for r in rep.results if r.level != "INFO"]
    assert levels == [expect_level], rep.results


def test_vlm_unreachable_is_warn_and_malformed_url_is_fail(monkeypatch):
    doctor = load_doctor()
    _patch_env(monkeypatch, {"VLM_URL": f"http://127.0.0.1:{_unused_port()}"})
    rep = doctor.Reporter(quiet=True)
    preflight.check_vlm_health(rep, timeout=0.5)
    assert rep.failures == 0
    assert rep.warnings == 1

    _patch_env(monkeypatch, {"VLM_URL": "not-a-url"})
    rep2 = doctor.Reporter(quiet=True)
    preflight.check_vlm_health(rep2, timeout=0.5)
    assert rep2.failures == 1
