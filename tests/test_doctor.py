"""Unit tests for scripts/doctor.py and src/benelux_hack/preflight.py."""

from __future__ import annotations

import importlib.util
import json
import sys
import threading
import time
import types
import urllib.error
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
        assert any(lvl == "OK" and "tablet app reachable" in msg for msg, lvl in levels.items())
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
