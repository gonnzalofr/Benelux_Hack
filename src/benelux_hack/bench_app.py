"""Tap bench <-> tablet app: a small client for app/API.md and the loop that joins them.

The app speaks normalised screen coordinates: (0, 0) is the top-left of the page, (1, 1) the
bottom-right, x right and y down. `TabletFrame` pixels have the same origin and directions (its
`corners_px` start at the top-left; the flip onto the arm's axes lives in its affine map), so
normalised -> pixels is only a scale by `frame.size_px`, then the frame takes pixels to mm.

One trial: POST /api/next gives a target, the corrector turns it into a command, a tapper taps
there, the page (or `SimTapper`, standing in for it) POSTs the touch, and `wait_for_tap` reads it
back from GET /api/taps. Standard library only (urllib + json).
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from benelux_hack import config
from benelux_hack.bench import Corrector, Point, TabletFrame, TrialLog, calibrate, run_trial
from benelux_hack.bench_sim import SimTablet
from benelux_hack.preflight import open_http


def default_url() -> str:
    """APP_URL from env or .env, else the app on this laptop (APP_PORT, default 5000).

    Uses 127.0.0.1 rather than localhost: on Windows, Flask binds IPv4 only so urllib trying
    IPv6 ::1 first adds ~2 s of fallback lag to every HTTP call.
    """
    return config.get("APP_URL") or f"http://127.0.0.1:{config.get('APP_PORT') or 5000}"


# -- coordinates -----------------------------------------------------------------------------


def norm_to_px(p: Point, size_px: tuple[int, int]) -> Point:
    return (p[0] * size_px[0], p[1] * size_px[1])


def px_to_norm(p: Point, size_px: tuple[int, int]) -> Point:
    return (p[0] / size_px[0], p[1] / size_px[1])


def norm_to_mm(frame: TabletFrame, p: Point) -> Point:
    return frame.to_mm(norm_to_px(p, frame.size_px))


def mm_to_norm(frame: TabletFrame, p: Point) -> Point:
    return px_to_norm(frame.to_px(p), frame.size_px)


# -- the app client --------------------------------------------------------------------------


class AppError(RuntimeError):
    """The app could not be reached or answered something unexpected."""


@dataclass(frozen=True)
class Trial:
    trial_id: int
    target: Point  # normalised
    object: str | None = None
    stale: int = 0  # taps already saved under this trial_id (an earlier server run), to skip


class AppClient:
    def __init__(
        self,
        url: str | None = None,
        http_timeout_s: float = 5.0,
        poll_s: float = 0.1,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.url = (url or default_url()).rstrip("/")
        self.http_timeout_s = http_timeout_s
        self.poll_s = poll_s
        self.sleep = sleep
        self.clock = clock

    def _call(self, method: str, path: str, body: dict | None = None) -> Any:
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(self.url + path, data=data, method=method)
        request.add_header("Content-Type", "application/json")
        try:
            with open_http(request, timeout=self.http_timeout_s) as reply:
                return json.loads(reply.read())
        except urllib.error.HTTPError as error:
            raise AppError(f"{method} {path}: HTTP {error.code} {error.read()[:200]!r}") from error
        except (urllib.error.URLError, TimeoutError) as error:
            raise AppError(
                f"cannot reach the tablet app at {self.url} ({error}). "
                "Start it with `python app/server.py`, or set APP_URL."
            ) from error

    def current(self) -> dict:
        return self._call("GET", "/api/current")

    def taps(self, since: int = 0) -> list[dict]:
        """Saved taps of trials after `since` (CSV rows from the server: every value a string)."""
        return self._call("GET", f"/api/taps?since={since}")

    def _taps_of(self, trial_id: int) -> list[dict]:
        return [r for r in self.taps(since=trial_id - 1) if int(r["trial_id"] or 0) == trial_id]

    def next_trial(self, object_name: str | None = None) -> Trial:
        """POST /api/next: the app picks (or is told) an object and shows its grab point."""
        reply = self._call("POST", "/api/next", {"object": object_name} if object_name else {})
        target = reply.get("target")
        if not target:
            raise AppError(f"/api/next returned no target: {reply}")
        trial_id = int(reply["trial_id"])
        # trial_id restarts at 1 when the server restarts but results/taps.csv keeps old rows.
        stale = len(self._taps_of(trial_id))
        return Trial(trial_id, (target["x"], target["y"]), reply.get("object"), stale)

    def wait_for_tap(self, trial_id: int, timeout: float = 30.0, skip: int = 0) -> Point:
        """Poll GET /api/taps until a tap for `trial_id` arrives; returns its normalised touch.

        `skip` ignores that many earlier taps of the same trial_id (see `Trial.stale`). If the
        stylus registers twice, the first touch counts.
        """
        deadline = self.clock() + timeout
        while True:
            rows = self._taps_of(trial_id)
            if len(rows) > skip:
                return (float(rows[skip]["touch_x"]), float(rows[skip]["touch_y"]))
            if self.clock() > deadline:
                raise TimeoutError(
                    f"no tap for trial {trial_id} after {timeout:.0f} s. Is the page open on the "
                    "tablet, with 'finger mode' off, and did the stylus touch the screen?"
                )
            self.sleep(self.poll_s)

    def post_tap(self, trial_id: int, touch: Point, screen_px: tuple[int, int]) -> dict:
        """POST /api/tap exactly as the page does (used by the simulated tapper)."""
        touch_px = norm_to_px(touch, screen_px)
        return self._call(
            "POST",
            "/api/tap",
            {
                "trial_id": trial_id,
                "touch": {"x": touch[0], "y": touch[1]},
                "touch_px": {"x": round(touch_px[0]), "y": round(touch_px[1])},
                "screen_px": {"w": screen_px[0], "h": screen_px[1]},
                "client_time_ms": round(time.time() * 1000),
            },
        )


# -- tappers and the loop --------------------------------------------------------------------


class Tapper(Protocol):
    """Taps the tablet at a point in the arm frame (mm). The touch reaches the app by itself."""

    def tap(self, trial_id: int, command_mm: Point) -> None: ...


class SimTapper:
    """`SimTablet` decides where the stylus lands; the touch is POSTed like the page would."""

    def __init__(self, client: AppClient, tablet: SimTablet) -> None:
        self.client = client
        self.tablet = tablet

    def tap(self, trial_id: int, command_mm: Point) -> None:
        size = self.tablet.frame.size_px
        self.client.post_tap(trial_id, px_to_norm(self.tablet.tap(command_mm), size), size)


def tap_and_read(
    client: AppClient, tapper: Tapper, trial: Trial, command_mm: Point, timeout: float
) -> Point:
    """Tap at `command_mm` and return the touch the app saved, still normalised."""
    tapper.tap(trial.trial_id, command_mm)
    return client.wait_for_tap(trial.trial_id, timeout, skip=trial.stale)


def run_app_trial(
    client: AppClient,
    frame: TabletFrame,
    corrector: Corrector,
    tapper: Tapper,
    log: TrialLog | None = None,
    timeout: float = 30.0,
) -> tuple[Trial, float]:
    """One trial through the app: next target, command, tap, read the touch, learn, log."""
    trial = client.next_trial()

    def tap(command_mm: Point) -> Point:
        return norm_to_mm(frame, tap_and_read(client, tapper, trial, command_mm, timeout))

    error = run_trial(trial.trial_id, norm_to_mm(frame, trial.target), corrector, tap, log)
    return trial, error


def calibrate_via_app(
    client: AppClient,
    tapper: Tapper,
    guess: TabletFrame,
    timeout: float = 30.0,
    inset_px: float = 100.0,
) -> TabletFrame:
    """`calibrate()` with real touches: tap near the 4 guessed corners, one app trial each."""

    def tap_px(command_mm: Point) -> Point:
        trial = client.next_trial()
        return norm_to_px(tap_and_read(client, tapper, trial, command_mm, timeout), guess.size_px)

    return calibrate(tap_px, guess, inset_px)
