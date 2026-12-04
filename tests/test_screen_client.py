"""Unit tests for HTTP security, proxy-bypass, and port validation in benelux_hack.screen."""

from __future__ import annotations

import importlib.util
import json
import sys
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from benelux_hack import config, screen

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load_ipad_screen():
    spec = importlib.util.spec_from_file_location("ipad_screen_script", SCRIPTS / "ipad_screen.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["ipad_screen_script"] = module
    spec.loader.exec_module(module)
    return module


def _start_server(handler_cls):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, f"http://127.0.0.1:{server.server_address[1]}"


@pytest.mark.parametrize(
    "bad_url",
    [
        "file:///etc/passwd",
        "ftp://127.0.0.1:5000",
        "http://user:pass@127.0.0.1:5000",
        "http://127.0.0.1:0",
        "http://127.0.0.1:70000",
        "http://127.0.0.1:5000?mode=app",
        "http://127.0.0.1:5000#frag",
    ],
)
def test_screen_client_rejects_unsafe_or_invalid_urls(bad_url):
    with pytest.raises(ValueError):
        screen.get_screen(server=bad_url, timeout=1.0)
    with pytest.raises(ValueError):
        screen.set_screen("app", server=bad_url, wait=0.0, timeout=1.0)


@pytest.mark.parametrize("bad_port", ["abc", "0", "-5", "65536"])
def test_default_url_rejects_invalid_app_port(monkeypatch, tmp_path, bad_port):
    monkeypatch.setattr(config, "ENV_FILE", tmp_path / "missing.env")
    monkeypatch.delenv("APP_URL", raising=False)
    monkeypatch.setenv("APP_PORT", bad_port)
    with pytest.raises(ValueError, match="APP_PORT"):
        screen.default_url()


def test_screen_client_bypasses_ambient_proxy_on_loopback(monkeypatch):
    class OkHandler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            body = json.dumps({"mode": "app", "version": 1, "shown": None}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):  # noqa: A002
            pass

    server, thread, base_url = _start_server(OkHandler)
    try:
        monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
        monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:1")
        monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
        monkeypatch.setenv("https_proxy", "http://127.0.0.1:1")
        monkeypatch.delenv("NO_PROXY", raising=False)
        monkeypatch.delenv("no_proxy", raising=False)
        monkeypatch.setattr(urllib.request, "proxy_bypass", lambda _host: False)

        state = screen.get_screen(server=base_url, timeout=3.0)
        assert state["mode"] == "app"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_screen_client_rejects_oversized_response():
    payload = b'{"mode": "app", "pad": "' + (b"x" * (screen.MAX_RESPONSE_BYTES + 128)) + b'"}'

    class BigHandler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format, *args):  # noqa: A002
            pass

    server, thread, base_url = _start_server(BigHandler)
    try:
        with pytest.raises(screen.ScreenError, match="exceeds"):
            screen.get_screen(server=base_url, timeout=3.0)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_try_set_screen_warns_and_returns_false_on_invalid_url_or_port(
    monkeypatch, tmp_path, capsys
):
    monkeypatch.setattr(config, "ENV_FILE", tmp_path / "missing.env")
    monkeypatch.delenv("APP_URL", raising=False)
    monkeypatch.delenv("APP_PORT", raising=False)

    # Explicit invalid server URL warns and returns False instead of raising ValueError.
    assert screen.try_set_screen("board", server="file:///etc/passwd", wait=0.0) is False
    err = capsys.readouterr().err
    assert "warning:" in err and "board" in err

    # Invalid APP_URL in env warns and returns False.
    monkeypatch.setenv("APP_URL", "http://user:secret@127.0.0.1:5000")
    assert screen.try_set_screen("app", wait=0.0) is False
    err = capsys.readouterr().err
    assert "warning:" in err and "app" in err

    # Invalid APP_PORT in env warns and returns False.
    monkeypatch.delenv("APP_URL", raising=False)
    monkeypatch.setenv("APP_PORT", "99999")
    assert screen.try_set_screen("latency", wait=0.0) is False
    err = capsys.readouterr().err
    assert "warning:" in err and "latency" in err


def test_ipad_screen_cli_exits_1_cleanly_on_invalid_server_or_env(monkeypatch, tmp_path, capsys):
    ipad_screen = _load_ipad_screen()
    monkeypatch.setattr(config, "ENV_FILE", tmp_path / "missing.env")
    monkeypatch.delenv("APP_URL", raising=False)
    monkeypatch.delenv("APP_PORT", raising=False)

    assert ipad_screen.main(["--server", "file:///etc/passwd"]) == 1
    assert "error:" in capsys.readouterr().err

    assert ipad_screen.main(["board", "--server", "http://127.0.0.1:70000", "--wait", "0"]) == 1
    assert "error:" in capsys.readouterr().err

    monkeypatch.setenv("APP_PORT", "notaport")
    assert ipad_screen.main([]) == 1
    assert "error:" in capsys.readouterr().err
