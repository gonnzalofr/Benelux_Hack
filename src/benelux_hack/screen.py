"""Switch what the tablet shows: the tap app, the calibration board, the latency clock or blank.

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

MODES = ("app", "board", "latency", "blank")


def default_url() -> str:
    """APP_URL from env or .env, else the app on this laptop (as bench_app.default_url)."""
    return config.get("APP_URL") or f"http://127.0.0.1:{config.get('APP_PORT') or 5000}"


class ScreenError(RuntimeError):
    """The app server could not be reached or refused the mode."""


def _request(url: str, body: dict | None, timeout: float) -> dict:
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(
        url, data=data, method="GET" if body is None else "POST",
        headers={"Content-Type": "application/json"},
    )  # fmt: skip
    try:
        with urllib.request.urlopen(req, timeout=timeout) as reply:
            return json.loads(reply.read())
    except urllib.error.HTTPError as error:
        try:
            message = json.loads(error.read()).get("message", "")
        except ValueError:
            message = ""
        raise ScreenError(f"{url}: HTTP {error.code} {message}".strip()) from error
    except (urllib.error.URLError, OSError, ValueError) as error:
        raise ScreenError(
            f"app server not reachable at {url} ({error}): start `python app/server.py` "
            "or set APP_URL"
        ) from error


def get_screen(server: str | None = None, timeout: float = 2.0) -> dict:
    """The server's screen state: mode, version, and `shown` (what the page last reported)."""
    return _request(f"{(server or default_url()).rstrip('/')}/api/screen", None, timeout)


def set_screen(
    mode: str, server: str | None = None, wait: float = 0.0, timeout: float = 2.0
) -> dict:
    """Ask the tablet to show `mode`; returns the server's screen state.

    With `wait` > 0, also wait up to that many seconds for the page to report showing it
    (`shown.version`); the returned state then has "confirmed": True or False.
    Raises ScreenError if the server is not reachable or refuses the mode.
    """
    if mode not in MODES:
        raise ScreenError(f"unknown screen mode {mode!r}: use one of {', '.join(MODES)}")
    base = (server or default_url()).rstrip("/")
    state = _request(f"{base}/api/screen", {"mode": mode}, timeout)
    if wait > 0:
        deadline = time.monotonic() + wait
        state["confirmed"] = False
        while time.monotonic() < deadline:
            shown = (get_screen(base, timeout).get("shown") or {}).get("version")
            if shown is not None and shown >= state["version"]:
                state["confirmed"] = True
                break
            time.sleep(0.1)
    return state


def try_set_screen(mode: str, wait: float = 2.0, server: str | None = None) -> bool:
    """set_screen for scripts that also work without the app: warn instead of failing."""
    try:
        state = set_screen(mode, server=server, wait=wait)
    except ScreenError as error:
        print(f"warning: could not switch the tablet to {mode!r}: {error}", file=sys.stderr)
        return False
    if wait > 0 and not state.get("confirmed"):
        print(
            f"warning: the tablet page did not confirm {mode!r} within {wait:g} s: is "
            "http://LAPTOP-IP:<APP_PORT>/ open on the tablet?",
            file=sys.stderr,
        )
    else:
        print(f"tablet screen: {mode}", file=sys.stderr)
    return True
