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

MODES = ("app", "board", "latency", "blank", "centre")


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
    base = (server or default_url()).rstrip("/")
    state = _request(f"{base}/api/screen", {"mode": mode}, timeout)
    if wait > 0:
        _wait_confirmed(state, base, wait, timeout)
    return state


def try_set_screen(mode: str, wait: float = 2.0, server: str | None = None) -> bool:
    """set_screen for scripts that also work without the app: warn instead of failing."""
    base = (server or default_url()).rstrip("/")
    try:
        state = set_screen(mode, server=base, wait=0.0)
    except ScreenError as error:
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
