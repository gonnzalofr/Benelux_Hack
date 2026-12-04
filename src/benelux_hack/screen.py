"""Switch what the tablet shows: app, calibration board, latency clock, blank or centre dot.

The tablet opens the app's one URL (http://LAPTOP-IP:5000/) once and goes full screen; the app
server holds a "screen mode" the page polls (app/API.md "Screen mode"). Scripts call:

    from benelux_hack.screen import set_screen
    set_screen("board")      # before showing the board to the cameras
    set_screen("app")        # back to the tap app

Standard library only. The server is APP_URL, else http://127.0.0.1:APP_PORT (default 5000).
"""

from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request

from benelux_hack import config
from benelux_hack.preflight import open_http, validate_http_url

MODES = ("app", "board", "latency", "blank", "centre")
MAX_RESPONSE_BYTES = 1_048_576
_MAX_ERROR_BODY_BYTES = 65_536


def default_url() -> str:
    """APP_URL from env or .env, else the app on this laptop (as bench_app.default_url)."""
    explicit = config.get("APP_URL")
    if explicit:
        return validate_http_url("APP_URL", explicit)
    raw_port = config.get("APP_PORT")
    if raw_port is None:
        return "http://127.0.0.1:5000"
    try:
        port = int(raw_port)
    except ValueError as error:
        raise ValueError(f"APP_PORT={raw_port!r} must be an integer between 1 and 65535") from error
    if not (1 <= port <= 65535):
        raise ValueError(f"APP_PORT={port} must be between 1 and 65535")
    return f"http://127.0.0.1:{port}"


def _base_url(server: str | None) -> str:
    return validate_http_url("APP_URL", server) if server is not None else default_url()


class ScreenError(RuntimeError):
    """The app server could not be reached or refused the mode."""


def _request(url: str, body: dict | None, timeout: float) -> dict:
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(
        url, data=data, method="GET" if body is None else "POST",
        headers={"Content-Type": "application/json"},
    )  # fmt: skip
    try:
        with open_http(req, timeout=timeout) as reply:
            raw = reply.read(MAX_RESPONSE_BYTES + 1)
    except urllib.error.HTTPError as error:
        try:
            detail = error.read(_MAX_ERROR_BODY_BYTES)
        finally:
            error.close()
        try:
            parsed_err = json.loads(detail)
            message = str(parsed_err.get("message", "")) if isinstance(parsed_err, dict) else ""
        except ValueError:
            message = ""
        raise ScreenError(f"{url}: HTTP {error.code} {message}".strip()) from error
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        raise ScreenError(
            f"app server not reachable at {url} ({error}): start `python app/server.py` "
            "or set APP_URL"
        ) from error

    if len(raw) > MAX_RESPONSE_BYTES:
        raise ScreenError(f"{url}: response exceeds limit of {MAX_RESPONSE_BYTES} bytes")
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as error:
        raise ScreenError(f"{url}: invalid JSON response ({error})") from error
    if not isinstance(parsed, dict):
        raise ScreenError(f"{url}: expected JSON object, got {type(parsed).__name__}")
    return parsed


def get_screen(server: str | None = None, timeout: float = 2.0) -> dict:
    """The server's screen state: mode, version, and `shown` (what the page last reported)."""
    return _request(f"{_base_url(server)}/api/screen", None, timeout)


def _wait_confirmed(state: dict, base: str, wait: float, timeout: float) -> dict:
    """Poll GET /api/screen until `shown.version >= state['version']` or `wait` s elapse.

    Confirmation GET failures leave the accepted switch intact with `confirmed=False` and
    record the last error in `confirm_error` instead of raising.
    """
    deadline = time.monotonic() + wait
    state["confirmed"] = False
    while time.monotonic() < deadline:
        left = deadline - time.monotonic()
        try:
            shown = (get_screen(base, min(timeout, max(0.1, left))).get("shown") or {}).get(
                "version"
            )
        except ScreenError as error:
            state["confirm_error"] = str(error)
            left = deadline - time.monotonic()
            if left <= 0:
                break
            time.sleep(min(0.1, left))
            continue
        state.pop("confirm_error", None)
        if shown is not None and shown >= state["version"]:
            state["confirmed"] = True
            break
        left = deadline - time.monotonic()
        if left <= 0:
            break
        time.sleep(min(0.1, left))
    return state


def set_screen(
    mode: str, server: str | None = None, wait: float = 0.0, timeout: float = 2.0
) -> dict:
    """Ask the tablet to show `mode`; returns the server's screen state.

    With `wait` > 0, also wait up to that many seconds for the page to report showing it
    (`shown.version`); the returned state then has "confirmed": True or False.
    Raises ScreenError if the initial POST fails (unreachable or unknown mode). If the POST
    succeeds but confirmation polling fails, the accepted state is returned with confirmed=False.
    """
    if mode not in MODES:
        raise ScreenError(f"unknown screen mode {mode!r}: use one of {', '.join(MODES)}")
    base = _base_url(server)
    state = _request(f"{base}/api/screen", {"mode": mode}, timeout)
    if wait > 0:
        _wait_confirmed(state, base, wait, timeout)
    return state


def try_set_screen(mode: str, wait: float = 2.0, server: str | None = None) -> bool:
    """set_screen for scripts that also work without the app: warn instead of failing."""
    try:
        base = _base_url(server)
        state = set_screen(mode, server=base, wait=0.0)
    except (ScreenError, ValueError) as error:
        print(f"warning: could not switch the tablet to {mode!r}: {error}", file=sys.stderr)
        return False
    if wait > 0:
        try:
            _wait_confirmed(state, base, wait, timeout=2.0)
        except KeyboardInterrupt:
            if mode != "app":
                try_set_screen("app", wait=0, server=base)
            raise
    if wait > 0 and not state.get("confirmed"):
        detail = f" ({state['confirm_error']})" if state.get("confirm_error") else ""
        print(
            f"warning: the tablet page did not confirm {mode!r} within {wait:g} s{detail}: is "
            "http://LAPTOP-IP:<APP_PORT>/ open on the tablet?",
            file=sys.stderr,
        )
    else:
        print(f"tablet screen: {mode}", file=sys.stderr)
    return True
