"""Switch what the tablet shows: app, calibration board, latency clock, blank, centre dot, probe.

The tablet opens the app's one URL (http://LAPTOP-IP:5000/) once and goes full screen; the app
server holds a "screen mode" the page polls (app/API.md "Screen mode"). Scripts call:

    from benelux_hack.screen import set_screen
    set_screen("board")      # before showing the board to the cameras
    set_screen("app")        # back to the tap app

The height calibration (scripts/tablet_probe.py) uses `show_probe_screen()`: a calm screen that
does not change with every probe pass but still records touches. `show_calibration_step()` then
labels it ("point 2 of 5"), with a target where the arm is about to touch; it never raises.

Standard library only. The server is APP_URL, else http://127.0.0.1:APP_PORT (default 5000).
"""

from __future__ import annotations

import json
import math
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Sequence

from benelux_hack import config
from benelux_hack.preflight import open_http, validate_http_url

MAX_RESPONSE_BYTES = 1_048_576
_MAX_ERROR_BODY_BYTES = 65_536
MODES = ("app", "board", "latency", "blank", "centre", "probe")
MAX_TARGETS = 10  # the most calibration targets the probe screen draws (app/server.py)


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


def show_probe_screen(server: str | None = None, wait: float = 3.0) -> bool:
    """Show the calm "probe" screen for a height calibration; True only if it is really up.

    The probe screen never changes between probe passes (no object picture, no target) but its
    touches are recorded like the app's. It is used only when the tablet page itself confirms
    that it shows it AND sends touches there (`shown.touch`, app/API.md). An older server (no
    "probe" mode), or a page that was not reloaded after the update (it would show a screen that
    drops touches), is put back on "app" and False is returned: the caller carries on with the
    app screen exactly as before. The caller switches back with `try_set_screen("app")`.
    """
    base = (server or default_url()).rstrip("/")
    try:
        state = set_screen("probe", server=base, wait=wait)
    except ScreenError as error:
        print(
            f"note: no calm calibration screen, staying on the app screen ({error}). "
            "Restart `python app/server.py` to get it.",
            file=sys.stderr,
        )
        return False
    try:
        shown = get_screen(base).get("shown") or {}
    except ScreenError:
        shown = {}
    if state.get("confirmed") and shown.get("mode") == "probe" and shown.get("touch") is True:
        print("tablet screen: probe (calm height-calibration screen)", file=sys.stderr)
        return True
    print(
        "note: the tablet page did not confirm the calm calibration screen with touches on "
        "(reload the page on the iPad once, then tap it for full screen). Staying on the app "
        "screen.",
        file=sys.stderr,
    )
    # Wait for the page to confirm it is back on "app": the page polls about once a second, and
    # a caller's page check right after this would otherwise still read the stale "probe".
    try_set_screen("app", wait=3.0, server=base)
    return False


# App URLs that already got a "calibration screen not updated" warning (one per server is enough).
_calib_warned: set[str] = set()


def _normalised(marker: object) -> dict | None:
    """{"x", "y"} for a normalised (x, y) inside the screen, else None (no marker drawn)."""
    try:
        x, y = (float(v) for v in marker)  # type: ignore[union-attr]
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(x) and math.isfinite(y) and 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
        return None
    return {"x": round(x, 5), "y": round(y, 5)}


def show_calibration_step(
    kind: str,
    step: int,
    steps: int,
    marker: tuple[float, float] | None = None,
    *,
    targets: Sequence[tuple[float, float]] | None = None,
    approx: bool = False,
    title: str | None = None,
    label: str | None = None,
    hint: str | None = None,
    server: str | None = None,
    timeout: float = 1.0,
) -> bool:
    """Tell the calm "probe" screen which calibration step comes next (app/API.md).

    `kind` is "height" or "corners"; `step` counts from 1 to `steps`. `targets` is the whole
    plan: the normalised screen spot of every step (at most 10), drawn from the start as white
    calibration targets; `approx` says they are only roughly placed. `marker` is the spot of this
    step when there is no plan (default: targets[step - 1]). Spots off the screen are dropped (a
    plan with one is not sent at all). The page draws each touch as a red dot. `title`, `label`
    and `hint` are short notes kept with the step (the page shows no text).

    Never raises (except Ctrl+C), so the screen can never stop the arm: it returns True if the
    probe screen took the step, False if the tablet is on another screen (nothing changes) or the
    server could not be reached or refused it (one warning per server).
    """
    try:
        base = (server or default_url()).rstrip("/")
    except Exception:  # a broken .env must not stop a calibration either
        base = "the app server"
    try:
        calib: dict = {"kind": kind, "step": step, "steps": steps}
        point = None if marker is None else _normalised(marker)
        if point is not None:
            calib["marker"] = point
        plan = [_normalised(t) for t in targets] if targets is not None else []
        if plan and len(plan) == steps <= MAX_TARGETS and all(plan):
            calib["targets"] = plan
            calib["approx"] = bool(approx)
        for key, text in (("title", title), ("label", label), ("hint", hint)):
            if text:
                calib[key] = text
        state = _request(f"{base}/api/screen", {"calib": calib}, timeout)
    except Exception as error:  # warn-only, like try_set_screen
        if base not in _calib_warned:
            _calib_warned.add(base)
            print(
                f"note: calibration screen not updated ({error}); the calibration goes on.",
                file=sys.stderr,
            )
        return False
    return isinstance(state, dict) and state.get("ok") is True and not state.get("ignored")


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
