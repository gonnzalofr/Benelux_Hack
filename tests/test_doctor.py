"""Unit tests for scripts/doctor.py and src/benelux_hack/preflight.py."""

from __future__ import annotations

import importlib.util
import json
import sys
import threading
import time
import types
import urllib.error
from datetime import datetime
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


def _fail_probe(url: str, **kwargs: Any) -> dict[str, Any]:
    raise preflight.ProbeError("connection refused")


def test_default_mode_passes_friday_stack_without_so101_tools(monkeypatch, capsys):
    doctor = load_doctor()
    _patch_env(
        monkeypatch,
        {
            "DOBOT_PORT": "FAKE_DOBOT_PORT",
            "DOBOT_TABLET_Z": "-52.5",
            "ROBOT_FOLLOWER_PORT": "UNPLUGGED_SO101_PORT",
        },
    )
    _patch_packages(monkeypatch, {"flask": "3.1.0", "pyserial": "3.5", "pydobot": "1.3.2"})
    monkeypatch.setattr(
        preflight, "list_serial_ports", lambda: {"FAKE_DOBOT_PORT": "USB-SERIAL CH9102"}
    )
    monkeypatch.setattr(preflight, "probe_http_json", _fail_probe)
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


def test_so101_flag_fails_when_so101_tools_or_ports_missing_or_unset(monkeypatch, capsys):
    doctor = load_doctor()
    _patch_env(
        monkeypatch,
        {
            "DOBOT_PORT": "FAKE_DOBOT_PORT",
            "DOBOT_TABLET_Z": "-50.0",
            "ROBOT_FOLLOWER_PORT": "UNPLUGGED_SO101_PORT",
        },
    )
    _patch_packages(monkeypatch, {"flask": "3.1.0", "pyserial": "3.5", "pydobot": "1.3.2"})
    monkeypatch.setattr(preflight, "list_serial_ports", lambda: {"FAKE_DOBOT_PORT": "USB-SERIAL"})
    monkeypatch.setattr(preflight, "probe_http_json", _fail_probe)
    monkeypatch.setattr(doctor.shutil, "which", lambda _cmd: None)
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)

    rc = doctor.main(["--so101"])
    out = capsys.readouterr().out
    assert rc == 1
    assert "FAIL  lerobot not installed" in out
    assert "FAIL  ffmpeg not on PATH" in out
    assert "FAIL  HF token not found" in out
    assert "FAIL  ROBOT_FOLLOWER_PORT=UNPLUGGED_SO101_PORT is not connected" in out
    assert "FAIL  ROBOT_LEADER_PORT not set" in out

    # Even with all SO-101 tools and HF token present, unset SO-101 ports must fail --so101.
    fake_hf = types.ModuleType("huggingface_hub")
    fake_hf.get_token = lambda: "fake-token"  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)
    monkeypatch.setattr(doctor.shutil, "which", lambda _cmd: "/usr/bin/ffmpeg")
    _patch_packages(
        monkeypatch,
        {
            "flask": "3.1.0",
            "pyserial": "3.5",
            "pydobot": "1.3.2",
            "lerobot": "0.7.0",
            "av": "15.0.0",
        },
    )
    _patch_env(monkeypatch, {"DOBOT_PORT": "FAKE_DOBOT_PORT", "DOBOT_TABLET_Z": "-50.0"})
    rc_unset = doctor.main(["--so101"])
    out_unset = capsys.readouterr().out
    assert rc_unset == 1
    assert "FAIL  ROBOT_FOLLOWER_PORT not set" in out_unset
    assert "FAIL  ROBOT_LEADER_PORT not set" in out_unset


def test_missing_flask_and_disconnected_dobot_port_fail(monkeypatch):
    doctor = load_doctor()
    _patch_env(monkeypatch, {"DOBOT_PORT": "MISSING_DOBOT_PORT", "DOBOT_TABLET_Z": "-50.0"})
    _patch_packages(monkeypatch, {"pyserial": "3.5"})
    monkeypatch.setattr(preflight, "list_serial_ports", lambda: {})
    monkeypatch.setattr(preflight, "probe_http_json", _fail_probe)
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
            lvl == "OK" and "remote Dobot surface_z=-53.2" in msg for msg, lvl in levels.items()
        )
        assert any(
            lvl == "OK" and "tablet app /api/current OK" in msg for msg, lvl in levels.items()
        )
        assert any(lvl == "OK" and "VLM_URL=" in msg for msg, lvl in levels.items())
        assert any(lvl == "INFO" and "pydobot not installed" in msg for msg, lvl in levels.items())
    finally:
        for srv in (dobot_srv, app_srv, vlm_srv):
            srv.shutdown()
            srv.server_close()


def test_dobot_url_fault_and_unauthorized_fail(monkeypatch):
    fault_srv, fault_url, _ = _start_json_server(
        {"/health": (200, {"ok": False, "fault": "lift timed out"})}
    )
    auth_srv, auth_url, _ = _start_json_server(
        {"/health": (200, {"ok": True})}, expected_auth="Bearer right-token"
    )
    try:
        _patch_env(monkeypatch, {"DOBOT_URL": fault_url})
        rep = preflight.Reporter(quiet=True)
        preflight.check_dobot_connection(rep, None, timeout=2.0)
        assert rep.failures == 1
        assert "fault: lift timed out" in rep.results[0].message

        _patch_env(monkeypatch, {"DOBOT_URL": auth_url, "DOBOT_API_TOKEN": "wrong-token"})
        rep2 = preflight.Reporter(quiet=True)
        preflight.check_dobot_connection(rep2, None, timeout=2.0)
        assert rep2.failures == 1
        assert "401 Unauthorized" in rep2.results[0].message
    finally:
        for srv in (fault_srv, auth_srv):
            srv.shutdown()
            srv.server_close()


def test_remote_mode_requires_jetson_tablet_height_even_if_local_env_set(monkeypatch):
    _patch_env(monkeypatch, {"DOBOT_URL": "http://127.0.0.1:8070", "DOBOT_TABLET_Z": "-52.0"})
    rep = preflight.Reporter(quiet=True)
    status = preflight.DobotStatus(mode="remote", healthy=True, remote_surface_z=None)
    active = preflight.check_dobot_tablet_z(rep, status=status, require_present=True)
    assert active is None
    assert rep.failures == 1
    assert any("tablet=null" in r.message for r in rep.results if r.level == "FAIL")

    # When Jetson has its own height, active height is Jetson's (not laptop's -52.0).
    rep2 = preflight.Reporter(quiet=True)
    status2 = preflight.DobotStatus(mode="remote", healthy=True, remote_surface_z=-55.5)
    active2 = preflight.check_dobot_tablet_z(rep2, status=status2, require_present=True)
    assert active2 == pytest.approx(-55.5)
    assert rep2.failures == 0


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
        # DOBOT_Z_MIN shifts DobotArm's floor within HARD_Z_MIN_RANGE (-140..-20 mm).
        ({"DOBOT_Z_MIN": "-60", "DOBOT_TABLET_Z": "-52.0"}, "OK"),
        ({"DOBOT_Z_MIN": "-60", "DOBOT_TABLET_Z": "-65.0"}, "FAIL"),
        ({"DOBOT_TABLET_Z": "-79.5"}, "FAIL"),
        ({"DOBOT_Z_MIN": "-100", "DOBOT_TABLET_Z": "-79.5"}, "OK"),
        ({"DOBOT_Z_MIN": "-100", "DOBOT_TABLET_Z": "-99.5"}, "FAIL"),
        ({"DOBOT_Z_MIN": "-100", "DOBOT_TABLET_Z": "-52.0"}, "OK"),
        ({"DOBOT_Z_MIN": "-150", "DOBOT_TABLET_Z": "-52.0"}, "FAIL"),
        ({"DOBOT_Z_MIN": "-10", "DOBOT_TABLET_Z": "-52.0"}, "FAIL"),
        ({"DOBOT_Z_MIN": "5", "DOBOT_TABLET_Z": "-50.0"}, "FAIL"),
        ({"DOBOT_Z_MIN": "nan", "DOBOT_TABLET_Z": "-50.0"}, "FAIL"),
        ({"DOBOT_TABLET_Z": "-79.5", "DOBOT_PRESS_MM": "2.0"}, "FAIL"),
        ({"DOBOT_TABLET_Z": "-50.0", "DOBOT_PRESS_MM": "9.0"}, "FAIL"),
    ],
)
def test_dobot_tablet_z_validation_uses_driver_floor_and_optional_z_min(
    monkeypatch, env, expect_level
):
    _patch_env(monkeypatch, env)
    rep = preflight.Reporter(quiet=True)
    preflight.check_dobot_tablet_z(rep)
    levels = [r.level for r in rep.results if r.level != "INFO"]
    assert levels == [expect_level], rep.results


def test_validate_http_url_checks_explicit_ports():
    assert preflight.validate_http_url("APP_URL", "http://example.local/") == "http://example.local"
    assert preflight.validate_http_url("APP_URL", "https://127.0.0.1:8070") == (
        "https://127.0.0.1:8070"
    )
    for bad in (
        "http://127.0.0.1:70000",
        "http://127.0.0.1:0",
        "http://127.0.0.1:abc",
        "ftp://127.0.0.1:5000",
    ):
        with pytest.raises(ValueError):
            preflight.validate_http_url("APP_URL", bad)


def test_credentialed_probe_rejects_redirects_without_forwarding_token(monkeypatch):
    target_srv, target_url, target_seen = _start_json_server({"/steal": (200, {"ok": True})})

    class RedirectHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            self.send_response(302)
            self.send_header("Location", f"{target_url}/steal")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *args: object) -> None:
            pass

    redir_srv = ThreadingHTTPServer(("127.0.0.1", 0), RedirectHandler)
    redir_srv.daemon_threads = True
    threading.Thread(target=redir_srv.serve_forever, daemon=True).start()
    redir_url = f"http://127.0.0.1:{redir_srv.server_port}"
    try:
        _patch_env(monkeypatch, {"DOBOT_URL": redir_url, "DOBOT_API_TOKEN": "top-secret"})
        rep = preflight.Reporter(quiet=True)
        preflight.check_dobot_connection(rep, None, timeout=2.0)
        assert rep.failures == 1
        assert "redirect" in rep.results[0].message.lower()
        assert target_seen == []
    finally:
        redir_srv.shutdown()
        redir_srv.server_close()
        target_srv.shutdown()
        target_srv.server_close()


def test_probe_http_json_enforces_total_elapsed_deadline():
    stop_trickle = threading.Event()

    class TrickleHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", "100")
            self.end_headers()
            try:
                for _ in range(100):
                    if stop_trickle.is_set():
                        break
                    self.wfile.write(b" ")
                    self.wfile.flush()
                    time.sleep(0.05)
            except OSError:
                pass

        def log_message(self, *args: object) -> None:
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), TrickleHandler)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        started = time.monotonic()
        with pytest.raises(preflight.ProbeError):
            preflight.probe_http_json(f"http://127.0.0.1:{srv.server_port}/health", timeout=0.25)
        elapsed = time.monotonic() - started
        assert elapsed < 1.5
    finally:
        stop_trickle.set()
        srv.shutdown()
        srv.server_close()


def test_probe_http_json_preserves_http_status_when_error_body_read_fails(monkeypatch):
    class StallingBody:
        def read(self, _n: int = -1) -> bytes:
            raise TimeoutError("stalled while reading error body")

        def close(self) -> None:
            pass

    class FakeOpener:
        def open(self, req: Any, timeout: float = 2.0) -> Any:
            raise urllib.error.HTTPError(req.full_url, 401, "Unauthorized", {}, StallingBody())

    monkeypatch.setattr(preflight.urllib.request, "build_opener", lambda *_args: FakeOpener())
    with pytest.raises(preflight.ProbeError) as exc_info:
        preflight.probe_http_json("http://127.0.0.1:8070/health", timeout=2.0)
    assert exc_info.value.status == 401
    assert "HTTP 401" in str(exc_info.value)


def test_finite_number_rejects_oversized_json_integers():
    assert preflight.finite_number(10**401) is None
    assert preflight.finite_number(-(10**401)) is None
    assert preflight.finite_number("1" + "0" * 401) is None


def test_vlm_unreachable_is_warn_and_malformed_url_is_fail(monkeypatch):
    _patch_env(monkeypatch, {"VLM_URL": "http://127.0.0.1:8090"})
    monkeypatch.setattr(preflight, "probe_http_json", _fail_probe)
    rep = preflight.Reporter(quiet=True)
    preflight.check_vlm_health(rep, timeout=0.5)
    assert rep.failures == 0
    assert rep.warnings == 1

    _patch_env(monkeypatch, {"VLM_URL": "not-a-url"})
    rep2 = preflight.Reporter(quiet=True)
    preflight.check_vlm_health(rep2, timeout=0.5)
    assert rep2.failures == 1


def test_dobot_url_warns_on_cleartext_http_token_for_non_loopback_only(monkeypatch):
    probed: list[str] = []

    def fake_probe(url: str, **kwargs: Any) -> dict[str, Any]:
        probed.append(url)
        return {"ok": True, "connected": False, "busy": False, "fault": None, "tablet": None}

    monkeypatch.setattr(preflight, "probe_http_json", fake_probe)

    # Non-loopback http:// + token -> non-blocking WARN before probe, probe still succeeds.
    _patch_env(
        monkeypatch,
        {"DOBOT_URL": "http://192.168.1.50:8070", "DOBOT_API_TOKEN": "secret-token"},
    )
    rep = preflight.Reporter(quiet=True)
    status = preflight.check_dobot_connection(rep, None, timeout=2.0)
    assert status.healthy is True
    assert rep.failures == 0
    assert probed == ["http://192.168.1.50:8070/health"]
    warns = [r.message for r in rep.results if r.level == "WARN"]
    assert len(warns) == 1
    assert "cleartext HTTP" in warns[0]
    assert "https://" in warns[0].lower() or "tunnel" in warns[0].lower()

    # Loopback hosts, https://, and unauthenticated http:// must NOT emit the cleartext warning.
    for env in (
        {"DOBOT_URL": "http://127.0.0.1:8070", "DOBOT_API_TOKEN": "secret-token"},
        {"DOBOT_URL": "http://localhost:8070", "DOBOT_API_TOKEN": "secret-token"},
        {"DOBOT_URL": "http://[::1]:8070", "DOBOT_API_TOKEN": "secret-token"},
        {"DOBOT_URL": "https://jetson.local:8070", "DOBOT_API_TOKEN": "secret-token"},
        {"DOBOT_URL": "http://192.168.1.50:8070"},
    ):
        _patch_env(monkeypatch, env)
        rep_ok = preflight.Reporter(quiet=True)
        preflight.check_dobot_connection(rep_ok, None, timeout=2.0)
        assert rep_ok.failures == 0
        assert rep_ok.warnings == 0, f"unexpected warning for {env}: {rep_ok.results}"


def test_probe_http_json_bypasses_ambient_proxy_for_auth_and_loopback(monkeypatch):
    # Credentialed non-loopback probe must attach ProxyHandler({}) and _NoRedirectHandler.
    seen_handlers: list[tuple[Any, ...]] = []

    class FakeReply:
        def __init__(self) -> None:
            self._done = False

        def __enter__(self) -> FakeReply:
            return self

        def __exit__(self, *_args: object) -> bool:
            return False

        def read(self, _n: int = -1) -> bytes:
            if self._done:
                return b""
            self._done = True
            return b'{"ok": true}'

    class FakeOpener:
        def open(self, _req: Any, timeout: float = 2.0) -> FakeReply:
            return FakeReply()

    def fake_build_opener(*handlers: Any) -> FakeOpener:
        seen_handlers.append(handlers)
        return FakeOpener()

    monkeypatch.setattr(preflight.urllib.request, "build_opener", fake_build_opener)
    preflight.probe_http_json(
        "http://192.168.1.50:8070/health",
        headers={"Authorization": "Bearer secret"},
    )
    auth_handlers = seen_handlers[-1]
    assert any(
        isinstance(h, preflight.urllib.request.ProxyHandler) and h.proxies == {}
        for h in auth_handlers
    )
    assert any(isinstance(h, preflight._NoRedirectHandler) for h in auth_handlers)

    # Loopback probe without auth must also bypass ambient proxies end-to-end.
    monkeypatch.undo()
    srv, url, _ = _start_json_server({"/health": (200, {"ok": True})})
    try:
        monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
        monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
        monkeypatch.delenv("NO_PROXY", raising=False)
        monkeypatch.delenv("no_proxy", raising=False)
        payload = preflight.probe_http_json(f"{url}/health", timeout=2.0)
        assert payload == {"ok": True}
    finally:
        srv.shutdown()
        srv.server_close()


def test_dobot_url_health_requires_ok_true(monkeypatch):
    srv, url, _ = _start_json_server({"/health": (200, {"status": "wrong-service"})})
    try:
        _patch_env(monkeypatch, {"DOBOT_URL": url})
        rep = preflight.Reporter(quiet=True)
        status = preflight.check_dobot_connection(rep, None, timeout=2.0)
        assert status.healthy is False
        assert rep.failures == 1
    finally:
        srv.shutdown()
        srv.server_close()


def test_probe_http_json_enforces_total_deadline_on_slow_headers():
    stop_trickle = threading.Event()

    class SlowHeaderHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            try:
                self.wfile.write(b"HTTP/1.1 200 OK\r\n")
                self.wfile.flush()
                for idx in range(40):
                    if stop_trickle.is_set():
                        break
                    self.wfile.write(f"X-Slow-{idx}: padding\r\n".encode("ascii"))
                    self.wfile.flush()
                    time.sleep(0.05)
                self.wfile.write(b"Content-Length: 2\r\n\r\n{}")
                self.wfile.flush()
            except OSError:
                pass

        def log_message(self, *args: object) -> None:
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), SlowHeaderHandler)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        started = time.monotonic()
        with pytest.raises(preflight.ProbeError):
            preflight.probe_http_json(f"http://127.0.0.1:{srv.server_port}/health", timeout=0.25)
        elapsed = time.monotonic() - started
        assert elapsed < 1.0, f"slow headers exceeded total deadline ({elapsed:.2f} s)"
    finally:
        stop_trickle.set()
        srv.shutdown()
        srv.server_close()


def test_probe_http_json_converts_http_framing_errors_to_probe_error(monkeypatch):
    import http.client

    class TruncatedBody:
        def __enter__(self) -> TruncatedBody:
            return self

        def __exit__(self, *_args: object) -> bool:
            return False

        def read1(self, _n: int = -1) -> bytes:
            raise http.client.IncompleteRead(b'{"partial":')

        def read(self, _n: int = -1) -> bytes:
            return self.read1(_n)

        def close(self) -> None:
            pass

    # Truncated 401 error body preserves HTTP 401 status instead of escaping IncompleteRead.
    class Fake401Opener:
        def open(self, req: Any, timeout: float = 2.0) -> Any:
            raise urllib.error.HTTPError(req.full_url, 401, "Unauthorized", {}, TruncatedBody())

    monkeypatch.setattr(preflight.urllib.request, "build_opener", lambda *_args: Fake401Opener())
    with pytest.raises(preflight.ProbeError) as err401:
        preflight.probe_http_json("http://127.0.0.1:8070/health", timeout=2.0)
    assert err401.value.status == 401

    # Truncated 200 body converts IncompleteRead into ProbeError.
    class Fake200Opener:
        def open(self, _req: Any, timeout: float = 2.0) -> TruncatedBody:
            return TruncatedBody()

    monkeypatch.setattr(preflight.urllib.request, "build_opener", lambda *_args: Fake200Opener())
    with pytest.raises(preflight.ProbeError):
        preflight.probe_http_json("http://127.0.0.1:8070/health", timeout=2.0)


def test_probe_http_json_converts_json_decoder_limits_to_probe_error(monkeypatch):
    def _make_raw_server(payload_bytes: bytes):
        class RawHandler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload_bytes)))
                self.end_headers()
                self.wfile.write(payload_bytes)

            def log_message(self, *args: object) -> None:
                pass

        srv = ThreadingHTTPServer(("127.0.0.1", 0), RawHandler)
        srv.daemon_threads = True
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        return srv, f"http://127.0.0.1:{srv.server_port}"

    huge_int_srv, huge_int_url = _make_raw_server(b'{"ok": true, "n": ' + b"9" * 5000 + b"}")
    ok_srv, ok_url = _make_raw_server(b'{"ok": true}')
    try:
        # Optional VLM endpoint returning a 5,000-digit integer must produce WARN, not crash.
        _patch_env(monkeypatch, {"VLM_URL": huge_int_url})
        rep = preflight.Reporter(quiet=True)
        preflight.check_vlm_health(rep, timeout=2.0)
        assert rep.failures == 0
        assert rep.warnings == 1

        # Deterministic RecursionError check across platforms regardless of C stack depth.
        def _raise_recursion(_text: str) -> Any:
            raise RecursionError("maximum recursion depth exceeded while decoding JSON")

        monkeypatch.setattr(preflight.json, "loads", _raise_recursion)
        with pytest.raises(preflight.ProbeError, match="invalid JSON"):
            preflight.probe_http_json(f"{ok_url}/health", timeout=2.0)
    finally:
        for srv in (huge_int_srv, ok_srv):
            srv.shutdown()
            srv.server_close()


def test_live_clients_share_direct_proxy_policy_with_preflight(monkeypatch):
    from benelux_hack.bench_app import AppClient
    from benelux_hack.dobot import DobotError
    from benelux_hack.remote_dobot import RemoteDobotArm

    app_srv, app_url, _ = _start_json_server(
        {"/api/current": (200, {"trial_id": 1, "run_id": "r"})}
    )
    dobot_srv, dobot_url, _ = _start_json_server(
        {"/health": (200, {"ok": True, "connected": False, "busy": False, "fault": None})}
    )
    target_srv, target_url, target_seen = _start_json_server({"/steal": (200, {"ok": True})})

    class RedirectHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            self.send_response(302)
            self.send_header("Location", f"{target_url}/steal")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *args: object) -> None:
            pass

    redir_srv = ThreadingHTTPServer(("127.0.0.1", 0), RedirectHandler)
    redir_srv.daemon_threads = True
    threading.Thread(target=redir_srv.serve_forever, daemon=True).start()
    redir_url = f"http://127.0.0.1:{redir_srv.server_port}"

    try:
        # Broken ambient proxy must NOT break loopback AppClient or RemoteDobotArm calls.
        monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
        monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
        monkeypatch.delenv("NO_PROXY", raising=False)
        monkeypatch.delenv("no_proxy", raising=False)

        assert AppClient(app_url, http_timeout_s=2.0).current()["trial_id"] == 1
        assert RemoteDobotArm(dobot_url, timeout_s=2.0).health()["ok"] is True

        # Credentialed RemoteDobotArm must refuse redirects without forwarding the bearer token.
        with pytest.raises(DobotError, match="redirect"):
            RemoteDobotArm(redir_url, timeout_s=2.0, token="top-secret").health()
        assert target_seen == []

        # Ordinary non-loopback unauthenticated URLs still keep ambient proxy support.
        seen_handlers: list[tuple[Any, ...]] = []
        monkeypatch.setattr(
            preflight.urllib.request,
            "build_opener",
            lambda *handlers: seen_handlers.append(handlers),
        )
        preflight.build_http_opener("http://192.168.1.50:5000/api/current", has_auth=False)
        assert not any(
            isinstance(h, preflight.urllib.request.ProxyHandler) and h.proxies == {}
            for h in seen_handlers[-1]
        )
    finally:
        for srv in (app_srv, dobot_srv, target_srv, redir_srv):
            srv.shutdown()
            srv.server_close()


# -- Morning connect-and-go diagnostics (neural weights, cameras / Jetson, hints) -----------------


def _write_tiny_npz(path: Path, *, seed: int = 1) -> Path:
    pytest.importorskip("numpy")
    from benelux_hack.neural_corrector import NumpyTransformerWeights

    weights = NumpyTransformerWeights.random_init(
        d_model=8, nhead=2, num_layers=1, d_ff=16, context_len=4, seed=seed
    )
    weights.save_npz(path)
    return path


def _messages(rep: preflight.Reporter, level: str) -> list[str]:
    return [r.message for r in rep.results if r.level == level]


def test_neural_weights_valid_npz_reports_step_and_composite(tmp_path, monkeypatch):
    _patch_env(monkeypatch, {})
    weights = _write_tiny_npz(tmp_path / "neural_best.npz")
    (tmp_path / "neural_best_summary.json").write_text(
        json.dumps({"step": 1200, "composite_mean_mm": 0.512}), encoding="utf-8"
    )
    before = weights.read_bytes()

    rep = preflight.Reporter(quiet=True)
    loaded = preflight.check_neural_weights(rep, results_dir=tmp_path)

    assert loaded is not None
    assert loaded.path == weights
    assert (loaded.context_len, loaded.step, loaded.composite_mm) == (4, 1200, 0.512)
    oks = _messages(rep, "OK")
    assert any("neural weights load" in m and "step=1200" in m and "0.512 mm" in m for m in oks)
    assert rep.failures == 0 and rep.warnings == 0
    assert weights.read_bytes() == before  # dry-load never rewrites the checkpoint


def test_neural_weights_env_path_is_repo_relative_and_reads_best_summary(tmp_path, monkeypatch):
    run_dir = tmp_path / "overnight"
    run_dir.mkdir()
    _write_tiny_npz(run_dir / "best.npz")
    (run_dir / "best_summary.json").write_text(json.dumps({"step": 7}), encoding="utf-8")
    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)
    _patch_env(monkeypatch, {"NEURAL_WEIGHTS": "overnight/best.npz"})

    rep = preflight.Reporter(quiet=True)
    loaded = preflight.check_neural_weights(rep)

    assert loaded is not None and loaded.step == 7 and loaded.composite_mm is None
    assert any("NEURAL_WEIGHTS=overnight/best.npz" in m for m in _messages(rep, "OK"))


def test_neural_weights_missing_warns_with_exact_gcloud_fetch_and_never_fails(
    tmp_path, monkeypatch
):
    _patch_env(monkeypatch, {"CLOUDSDK_CORE_PROJECT": "demo-project"})

    rep = preflight.Reporter(quiet=True)
    assert preflight.check_neural_weights(rep, results_dir=tmp_path) is None

    assert rep.failures == 0
    warns = _messages(rep, "WARN")
    assert any("not found" in m and "--corrector affine" in m for m in warns)
    infos = " ".join(_messages(rep, "INFO"))
    assert "gcloud compute scp sim-l4:neural_runs/overnight/best.npz" in infos
    assert "--zone=us-central1-a --project=demo-project" in infos
    assert "neural_best_summary.json" in infos
    assert not (tmp_path / "neural_best.npz").exists()


def _corrupt_garbage(path: Path) -> None:
    path.write_bytes(b"definitely not a zip archive" * 8)


def _corrupt_truncated(path: Path) -> None:
    _write_tiny_npz(path)
    data = path.read_bytes()
    path.write_bytes(data[: len(data) // 2])


def _corrupt_missing_meta(path: Path) -> None:
    import numpy as np

    with path.open("wb") as handle:
        np.savez(handle, weights=np.zeros(3))


def _corrupt_nan_weights(path: Path) -> None:
    import numpy as np

    _write_tiny_npz(path)
    with np.load(path) as data:
        arrays = {k: data[k] for k in data.files}
    key = next(k for k in arrays if not k.startswith("meta_"))
    arrays[key] = np.full_like(arrays[key], np.nan)
    with path.open("wb") as handle:
        np.savez(handle, **arrays)


def _corrupt_meta_type_error(path: Path) -> None:
    import numpy as np

    _write_tiny_npz(path)
    with np.load(path) as data:
        arrays = {k: data[k] for k in data.files}
    arrays["meta_context_len"] = np.array([4, 8])
    with path.open("wb") as handle:
        np.savez(handle, **arrays)


def _corrupt_meta_overflow(path: Path) -> None:
    import numpy as np

    _write_tiny_npz(path)
    with np.load(path) as data:
        arrays = {k: data[k] for k in data.files}
    arrays["meta_context_len"] = np.array(np.inf)
    with path.open("wb") as handle:
        np.savez(handle, **arrays)


@pytest.mark.parametrize(
    "corrupt",
    [
        _corrupt_garbage,
        _corrupt_truncated,
        _corrupt_missing_meta,
        _corrupt_nan_weights,
        _corrupt_meta_type_error,
        _corrupt_meta_overflow,
    ],
    ids=[
        "garbage",
        "truncated",
        "missing-meta",
        "nan-weights",
        "meta-type-error",
        "meta-overflow",
    ],
)
def test_neural_weights_corrupt_npz_warns_cleanly(tmp_path, monkeypatch, corrupt):
    pytest.importorskip("numpy")
    _patch_env(monkeypatch, {})
    path = tmp_path / "neural_best.npz"
    corrupt(path)
    before = path.read_bytes()

    rep = preflight.Reporter(quiet=True)
    assert preflight.check_neural_weights(rep, results_dir=tmp_path) is None

    assert rep.failures == 0
    assert any("failed to load" in m for m in _messages(rep, "WARN"))
    assert any("gcloud compute scp" in m for m in _messages(rep, "INFO"))
    assert path.read_bytes() == before


def test_neural_weights_pt_file_and_bad_summary_warn(tmp_path, monkeypatch):
    _patch_env(monkeypatch, {})
    pt = tmp_path / "best.pt"
    pt.write_bytes(b"torch checkpoint")
    rep = preflight.Reporter(quiet=True)
    assert preflight.check_neural_weights(rep, path=pt) is None
    assert any("not a .npz file" in m for m in _messages(rep, "WARN"))

    weights = _write_tiny_npz(tmp_path / "neural_best.npz")
    (tmp_path / "neural_best_summary.json").write_text("{not json", encoding="utf-8")
    rep_summary = preflight.Reporter(quiet=True)
    loaded = preflight.check_neural_weights(rep_summary, path=weights)
    assert loaded is not None and loaded.step is None
    assert any("neural_best_summary.json" in m for m in _messages(rep_summary, "WARN"))


def _patch_camera_env(
    monkeypatch: pytest.MonkeyPatch,
    env: dict[str, str],
    *,
    listening: set[int] | None = None,
    which: str | None = None,
    modules: bool = True,
    packages: dict[str, str] | None = None,
) -> list[tuple[str, int]]:
    _patch_env(monkeypatch, env)
    seen: list[tuple[str, int]] = []
    open_ports = listening or set()

    def fake_listening(port: int, host: str = "127.0.0.1", timeout: float = 0.3) -> bool:
        seen.append((host, port))
        return port in open_ports

    monkeypatch.setattr(preflight, "port_listening", fake_listening)
    monkeypatch.setattr(preflight.shutil, "which", lambda _cmd: which)
    monkeypatch.setattr(preflight, "module_available", lambda _name: modules)
    _patch_packages(monkeypatch, packages or {})
    return seen


def test_cameras_on_jetson_without_tools_warn_with_fixes_and_never_fail(tmp_path, monkeypatch):
    _patch_camera_env(monkeypatch, {"CAMERAS": "wendy:0,wendy:1"}, modules=False)

    rep = preflight.Reporter(quiet=True)
    preflight.check_cameras_and_jetson(rep, results_dir=tmp_path)

    assert rep.failures == 0
    assert any("CAMERAS=wendy:0,wendy:1 (2 on the Jetson" in m for m in _messages(rep, "OK"))
    warns = " | ".join(_messages(rep, "WARN"))
    assert "pip install opencv-python" in warns
    assert "pip install av" in warns
    assert "wendy CLI not on PATH" in warns
    assert "WENDY_DEVICE is not set" in warns and "wendy device list" in warns
    assert "board.json not found" in warns and "ipad_screen.py board" in warns
    infos = " | ".join(_messages(rep, "INFO"))
    assert "one camera consumer at a time" in infos
    assert "camera_calibrate.py pose --cam wendy:0" in infos


def test_cameras_invalid_spec_and_unset_cameras(tmp_path, monkeypatch):
    _patch_camera_env(monkeypatch, {"CAMERAS": "1,front-cam"})
    rep = preflight.Reporter(quiet=True)
    preflight.check_cameras_and_jetson(rep, results_dir=tmp_path)
    assert any("invalid entries ['front-cam']" in m for m in _messages(rep, "WARN"))
    assert any("CAMERAS=1 (0 on the Jetson, 1 on this laptop)" in m for m in _messages(rep, "OK"))

    _patch_camera_env(monkeypatch, {})
    rep_unset = preflight.Reporter(quiet=True)
    preflight.check_cameras_and_jetson(rep_unset, results_dir=tmp_path)
    assert rep_unset.failures == 0 and rep_unset.warnings == 0
    assert any("CAMERAS not set" in m for m in _messages(rep_unset, "INFO"))


def test_jetson_reachability_uses_agent_port(tmp_path, monkeypatch):
    seen = _patch_camera_env(
        monkeypatch,
        {"WENDY_DEVICE": "jetson.local"},
        which="/usr/bin/wendy",
        packages={"av": "15.0.0"},
    )
    rep = preflight.Reporter(quiet=True)
    preflight.check_cameras_and_jetson(rep, results_dir=tmp_path)
    assert ("jetson.local", preflight.WENDY_AGENT_PORT) in seen
    warn = next(m for m in _messages(rep, "WARN") if "jetson.local" in m)
    assert "USB-C cable" in warn and "wendy device list" in warn

    _patch_camera_env(
        monkeypatch,
        {"WENDY_DEVICE": "jetson.local"},
        listening={preflight.WENDY_AGENT_PORT},
        which="/usr/bin/wendy",
        packages={"av": "15.0.0"},
    )
    rep_ok = preflight.Reporter(quiet=True)
    preflight.check_cameras_and_jetson(rep_ok, results_dir=tmp_path)
    assert any("Jetson agent reachable at jetson.local" in m for m in _messages(rep_ok, "OK"))
    assert rep_ok.warnings == 0


def test_vlm_port_collision_with_camera_viewer(tmp_path, monkeypatch):
    _patch_camera_env(monkeypatch, {}, listening={preflight.VLM_TUNNEL_PORT})
    monkeypatch.setattr(preflight, "probe_http_json", lambda url, **kw: {"ok": True, "fps": 17})
    rep = preflight.Reporter(quiet=True)
    preflight.check_cameras_and_jetson(rep, results_dir=tmp_path)
    collision = next(m for m in _messages(rep, "WARN") if "8090" in m)
    assert "--port 8080" in collision

    _patch_camera_env(
        monkeypatch, {}, listening={preflight.VLM_TUNNEL_PORT, preflight.CAMERA_VIEW_PORT}
    )
    monkeypatch.setattr(
        preflight,
        "probe_http_json",
        lambda url, **kw: {"ok": True, "model": "qwen", "backend": "x"},
    )
    rep_vlm = preflight.Reporter(quiet=True)
    preflight.check_cameras_and_jetson(rep_vlm, results_dir=tmp_path)
    assert rep_vlm.warnings == 0
    infos = " | ".join(_messages(rep_vlm, "INFO"))
    assert "port 8090 is the VLM tunnel" in infos
    assert "port 8080 is in use" in infos


def _board_record(*, fullscreen: bool = True) -> dict[str, Any]:
    return {
        "screen_px": [2360, 1640],
        "mm_per_px": 0.0962,
        "squares": [9, 6],
        "margin_px": 40,
        "marker_ratio": 0.75,
        "fullscreen": fullscreen,
    }


def test_board_json_and_camera_frame_validity(tmp_path, monkeypatch):
    _patch_camera_env(monkeypatch, {})
    (tmp_path / "board.json").write_text(json.dumps(_board_record()), encoding="utf-8")
    (tmp_path / "camera_frame.json").write_text(
        json.dumps({"origin": [0, 0], "saved_at": "2026-12-04T08:50"}), encoding="utf-8"
    )
    rep = preflight.Reporter(quiet=True)
    preflight.check_cameras_and_jetson(rep, results_dir=tmp_path)
    oks = " | ".join(_messages(rep, "OK"))
    assert "board.json: 2360x1640 px" in oks and "full screen" in oks
    assert "camera_frame.json" in oks and "2026-12-04T08:50" in oks

    (tmp_path / "board.json").write_text(
        json.dumps(_board_record(fullscreen=False)), encoding="utf-8"
    )
    (tmp_path / "camera_frame.json").write_text("[1, 2", encoding="utf-8")
    rep_bad = preflight.Reporter(quiet=True)
    preflight.check_cameras_and_jetson(rep_bad, results_dir=tmp_path)
    warns = " | ".join(_messages(rep_bad, "WARN"))
    assert "NOT full screen" in warns
    assert "camera_frame.json is unreadable" in warns
    assert rep_bad.failures == 0

    (tmp_path / "board.json").write_text(json.dumps({"screen_px": "oops"}), encoding="utf-8")
    rep_corrupt = preflight.Reporter(quiet=True)
    preflight.check_cameras_and_jetson(
        rep_corrupt, results_dir=tmp_path, include_camera_frame=False
    )
    assert any("board.json is unreadable" in m for m in _messages(rep_corrupt, "WARN"))
    assert not any("camera_frame" in r.message for r in rep_corrupt.results)

    # Overflowing float (1e309 -> inf) or zero squares must warn instead of raising.
    for bad_board in (
        '{"screen_px": [1e309, 1640], "mm_per_px": 0.0962, "fullscreen": true}',
        json.dumps({**_board_record(), "squares": [0, 6]}),
    ):
        (tmp_path / "board.json").write_text(bad_board, encoding="utf-8")
        rep_overflow = preflight.Reporter(quiet=True)
        preflight.check_cameras_and_jetson(
            rep_overflow, results_dir=tmp_path, include_camera_frame=False
        )
        assert rep_overflow.failures == 0
        assert any("board.json is unreadable" in m for m in _messages(rep_overflow, "WARN"))


def test_serial_port_classification_and_listing():
    assert preflight.classify_serial_port("USB-SERIAL CH340 (COM7)") == "usb-serial"
    assert preflight.classify_serial_port("USB-Enhanced-SERIAL CH9102") == "usb-serial"
    assert preflight.classify_serial_port("Silicon Labs CP210x USB to UART Bridge") == "usb-serial"
    assert preflight.classify_serial_port("Standard Serial over Bluetooth link") == "bluetooth"
    assert preflight.classify_serial_port("USB Serial Device") == "other"
    listing = preflight.format_serial_ports(
        {"FAKE_BT": "Standard Serial over Bluetooth link", "FAKE_USB": "USB-SERIAL CH340"}
    )
    assert listing.index("FAKE_BT") < listing.index("FAKE_USB")
    assert "[Bluetooth, not the arm]" in listing and "[likely Dobot" in listing
    assert preflight.format_serial_ports({}) == "none"


def test_missing_dobot_port_lists_ports_and_prints_exact_env_line(monkeypatch):
    ports = {
        "FAKE_BT": "Standard Serial over Bluetooth link",
        "FAKE_USB": "USB-Enhanced-SERIAL CH9102",
    }
    _patch_env(monkeypatch, {"DOBOT_PORT": "GONE_PORT"})
    rep = preflight.Reporter(quiet=True)
    status = preflight.check_dobot_connection(rep, ports)
    assert not status.healthy
    assert any("DOBOT_PORT=GONE_PORT is not connected" in m for m in _messages(rep, "FAIL"))
    infos = _messages(rep, "INFO")
    assert any("detected serial ports" in m and "Bluetooth, not the arm" in m for m in infos)
    assert "Fix: set this line in .env: DOBOT_PORT=FAKE_USB" in infos

    _patch_env(monkeypatch, {})
    rep_unset = preflight.Reporter(quiet=True)
    preflight.check_dobot_connection(rep_unset, {"FAKE_BT": "Bluetooth link"})
    assert any("no CH340/CH9102/CP210x port found" in m for m in _messages(rep_unset, "INFO"))

    rep_two = preflight.Reporter(quiet=True)
    preflight.check_dobot_connection(
        rep_two, {"FAKE_A": "USB-SERIAL CH340", "FAKE_B": "CP210x UART Bridge"}
    )
    assert any("one of FAKE_A, FAKE_B" in m for m in _messages(rep_two, "INFO"))

    rep_none = preflight.Reporter(quiet=True)
    preflight.check_dobot_connection(rep_none, {})
    assert any("no serial ports detected" in m for m in _messages(rep_none, "INFO"))


def test_tablet_z_missing_or_below_floor_prints_anchor_probe_sequence(monkeypatch):
    _patch_env(monkeypatch, {"DOBOT_PORT": "FAKE_DOBOT_PORT"})
    rep = preflight.Reporter(quiet=True)
    assert preflight.check_dobot_tablet_z(rep) is None
    infos = " | ".join(_messages(rep, "INFO"))
    assert "tablet_probe.py --save-anchor" in infos
    assert "down to -140 mm" in infos and "DOBOT_Z_MIN=-115" not in infos
    assert "tablet_probe.py --anchor-file --max-travel 8 --yes" in infos

    # Surface z=-120 mm needs a floor below -121 mm (not a hardcoded -115 mm).
    _patch_env(monkeypatch, {"DOBOT_PORT": "FAKE_DOBOT_PORT", "DOBOT_TABLET_Z": "-120"})
    rep_low = preflight.Reporter(quiet=True)
    assert preflight.check_dobot_tablet_z(rep_low, require_present=True) is None
    assert rep_low.failures == 1
    infos_low = " | ".join(_messages(rep_low, "INFO"))
    assert "DOBOT_TABLET_Z=-120 mm is below the z floor -80 mm" in infos_low
    assert "DOBOT_Z_MIN=-130" in infos_low and "DOBOT_Z_MIN=-115" not in infos_low

    # Following the computed recommendation makes validation pass.
    _patch_env(
        monkeypatch,
        {"DOBOT_PORT": "FAKE_DOBOT_PORT", "DOBOT_TABLET_Z": "-120", "DOBOT_Z_MIN": "-130"},
    )
    rep_fixed = preflight.Reporter(quiet=True)
    assert preflight.check_dobot_tablet_z(rep_fixed) == -120.0
    assert rep_fixed.failures == 0

    # Surface above floor (-79.5) whose tap depth (-80.5) crosses the floor also gets computed fix.
    _patch_env(monkeypatch, {"DOBOT_PORT": "FAKE_DOBOT_PORT", "DOBOT_TABLET_Z": "-79.5"})
    rep_tap = preflight.Reporter(quiet=True)
    assert preflight.check_dobot_tablet_z(rep_tap) is None
    assert rep_tap.failures == 1
    infos_tap = " | ".join(_messages(rep_tap, "INFO"))
    assert "tap z -80.5 mm" in infos_tap and "DOBOT_Z_MIN=-90" in infos_tap

    # Surface whose tap depth falls below HARD_Z_MIN_RANGE (-140 mm) directs hardware adjustment.
    _patch_env(monkeypatch, {"DOBOT_PORT": "FAKE_DOBOT_PORT", "DOBOT_TABLET_Z": "-139.5"})
    rep_hard = preflight.Reporter(quiet=True)
    assert preflight.check_dobot_tablet_z(rep_hard) is None
    assert rep_hard.failures == 1
    infos_hard = " | ".join(_messages(rep_hard, "INFO"))
    assert "hard limit -140 mm" in infos_hard and "pen holder" in infos_hard
    assert "add DOBOT_Z_MIN=" not in infos_hard


def test_neural_fetch_commands_quote_local_destinations_with_spaces_or_shell_chars(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)
    _patch_env(monkeypatch, {"CLOUDSDK_CORE_PROJECT": "demo-project"})

    spaced = tmp_path / "Friday Models" / "neural_best.npz"
    cmds = preflight.neural_fetch_commands(spaced)
    assert '"Friday Models/neural_best.npz"' in cmds[1]
    assert '"Friday Models/neural_best_summary.json"' in cmds[2]

    dollar = tmp_path / "Friday $Team" / "neural_best.npz"
    cmds_dollar = preflight.neural_fetch_commands(dollar)
    assert "'Friday $Team/neural_best.npz'" in cmds_dollar[1]
    assert "'Friday $Team/neural_best_summary.json'" in cmds_dollar[2]


def test_check_neural_weights_handles_stat_errors_without_aborting(tmp_path, monkeypatch):
    pytest.importorskip("numpy")
    from benelux_hack.neural_corrector import NeuralCorrector

    _patch_env(monkeypatch, {})
    weights = _write_tiny_npz(tmp_path / "neural_best.npz")

    # Vanished checkpoint right after the forward pass warns as unavailable and returns None.
    real_command = NeuralCorrector.command

    def command_then_remove(self: NeuralCorrector, target: tuple[float, float]):
        result = real_command(self, target)
        weights.unlink()
        return result

    monkeypatch.setattr(NeuralCorrector, "command", command_then_remove)
    rep_missing = preflight.Reporter(quiet=True)
    assert preflight.check_neural_weights(rep_missing, path=weights) is None
    assert rep_missing.failures == 0
    assert any("no longer present" in m for m in _messages(rep_missing, "WARN"))
    assert any("gcloud compute scp" in m for m in _messages(rep_missing, "INFO"))

    # Non-FileNotFoundError metadata error after forward pass omits size but still reports OK.
    weights2 = _write_tiny_npz(tmp_path / "neural_best_perm.npz")
    after_forward = {"ready": False}

    def command_then_flag(self: NeuralCorrector, target: tuple[float, float]):
        result = real_command(self, target)
        after_forward["ready"] = True
        return result

    real_stat = Path.stat

    def stat_perm_after_forward(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self == weights2 and after_forward["ready"]:
            raise PermissionError("metadata unavailable")
        return real_stat(self, *args, **kwargs)

    monkeypatch.setattr(NeuralCorrector, "command", command_then_flag)
    monkeypatch.setattr(Path, "stat", stat_perm_after_forward)
    rep_perm = preflight.Reporter(quiet=True)
    loaded = preflight.check_neural_weights(rep_perm, path=weights2)
    assert loaded is not None and rep_perm.failures == 0
    oks = _messages(rep_perm, "OK")
    assert any("neural weights load" in m and "KB" not in m for m in oks)


def test_ipad_hints_name_lan_url_and_one_line_fix(monkeypatch):
    _patch_env(monkeypatch, {"APP_PORT": "5055"})
    assert preflight.ipad_url("10.1.2.3") == "http://10.1.2.3:5055/"
    assert preflight.ipad_url(None) == "http://<LAN-IP>:5055/"

    routes = {
        "/api/current": (200, {"trial_id": 1, "run_id": "r"}),
        "/api/screen": (200, {"mode": "board", "version": 2, "shown": None}),
    }
    app_srv, app_url, _ = _start_json_server(routes)
    try:
        rep = preflight.Reporter(quiet=True)
        preflight.check_app_and_screen(rep, app_url=app_url, level="WARN", lan_ip="10.1.2.3")
        assert rep.failures == 0
        warns = " | ".join(_messages(rep, "WARN"))
        assert "Fix: python scripts/ipad_screen.py app" in warns
        assert "open http://10.1.2.3:5055/ in Safari" in warns
    finally:
        app_srv.shutdown()
        app_srv.server_close()

    stale = {"mode": "app", "display": "browser", "at": "2026-12-04T08:00:00"}
    fresh, reason = preflight.screen_freshness(
        stale, now=datetime(2026, 12, 4, 8, 1), url_hint="http://10.1.2.3:5055/"
    )
    assert not fresh and "stale (60.0 s old" in reason and "Auto-Lock" in reason
    assert "http://10.1.2.3:5055/" in reason


def test_detect_lan_ipv4_skips_loopback_and_link_local(monkeypatch):
    class FakeSocket:
        def __init__(self, address: str) -> None:
            self.address = address

        def __enter__(self) -> FakeSocket:
            return self

        def __exit__(self, *exc: object) -> None:
            pass

        def connect(self, _addr: tuple[str, int]) -> None:
            pass

        def getsockname(self) -> tuple[str, int]:
            return (self.address, 50000)

    monkeypatch.setattr(preflight.socket, "socket", lambda *a: FakeSocket("192.168.88.20"))
    assert preflight.detect_lan_ipv4() == "192.168.88.20"

    monkeypatch.setattr(preflight.socket, "socket", lambda *a: FakeSocket("169.254.7.7"))
    monkeypatch.setattr(
        preflight.socket,
        "gethostbyname_ex",
        lambda _host: ("laptop", [], ["127.0.0.1", "169.254.1.1", "10.57.64.20"]),
    )
    assert preflight.detect_lan_ipv4() == "10.57.64.20"

    def no_network(*_a: object) -> None:
        raise OSError("network unreachable")

    monkeypatch.setattr(preflight.socket, "socket", no_network)
    monkeypatch.setattr(preflight.socket, "gethostbyname_ex", no_network)
    assert preflight.detect_lan_ipv4() is None


def test_non_overwriting_trials_csv_paths(tmp_path):
    now = datetime(2026, 12, 4, 9, 10)
    first = preflight.trials_csv_path("affine", tmp_path, now)
    assert first.name == "trials_affine_20261204_0910.csv"
    first.write_text("taken", encoding="utf-8")
    second = preflight.trials_csv_path("affine", tmp_path, now)
    assert second.name == "trials_affine_20261204_0910_2.csv"
    assert first.read_text(encoding="utf-8") == "taken"


def test_doctor_run_checks_covers_cameras_and_neural_model(tmp_path, monkeypatch):
    doctor = load_doctor()
    _patch_camera_env(monkeypatch, {"DOBOT_PORT": "FAKE_DOBOT_PORT", "DOBOT_TABLET_Z": "-50"})
    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)
    _patch_packages(monkeypatch, {"flask": "3.1.0", "pyserial": "3.5", "pydobot": "1.3.2"})
    monkeypatch.setattr(preflight, "list_serial_ports", lambda: {"FAKE_DOBOT_PORT": "CH340"})
    monkeypatch.setattr(preflight, "probe_http_json", _fail_probe)
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)

    rep = doctor.run_checks(quiet=True)
    messages = " | ".join(r.message for r in rep.results)
    assert rep.failures == 0
    assert "numpy not installed" in messages
    assert "CAMERAS not set" in messages
    assert "neural weights not found" in messages
    assert "tablet app not reachable" in messages and "python app/server.py" in messages
