"""Unit tests for HTTP security, proxy-bypass, and port validation in benelux_hack.screen."""

from __future__ import annotations

import json
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from benelux_hack import config, screen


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
