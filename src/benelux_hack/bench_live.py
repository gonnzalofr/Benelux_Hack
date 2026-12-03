"""HTTP bridge between the tablet app and the tap bench."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from benelux_hack import config
from benelux_hack.bench import Affine, Point, TabletFrame, calibrate

DEFAULT_APP_URL = "http://127.0.0.1:5000"
DEFAULT_TIMEOUT_S = 30.0
DEFAULT_FRAME = config.REPO_ROOT / "results" / "tablet_frame.json"


class BenchAppClient:
    """Small client for the tablet app's JSON API; no Flask dependency."""

    def __init__(
        self,
        base_url: str | None = None,
        *,
        request_timeout_s: float = 5.0,
        poll_interval_s: float = 0.1,
        opener: Callable[..., Any] = urlopen,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.base_url = (base_url or config.get("APP_URL") or DEFAULT_APP_URL).rstrip("/")
        self.request_timeout_s = request_timeout_s
        self.poll_interval_s = poll_interval_s
        self._opener = opener
        self._clock = clock
        self._sleep = sleep
        self.current_trial: dict[str, Any] | None = None
        self.screen_px: tuple[int, int] | None = None
        self._baseline_counts: dict[int, int] = {}

    def _request(self, method: str, path: str, body: dict[str, Any] | None = None) -> Any:
        data = None if body is None else json.dumps(body).encode("utf-8")
        headers = {"Content-Type": "application/json"} if data is not None else {}
        request = Request(f"{self.base_url}{path}", data=data, headers=headers, method=method)
        with self._opener(request, timeout=self.request_timeout_s) as response:
            return json.loads(response.read().decode("utf-8"))

    def get_current(self) -> dict[str, Any]:
        """Return the currently displayed trial (also useful as a server preflight)."""
        return self._request("GET", "/api/current")

    def next_trial(self, target: dict[str, float] | None = None) -> dict[str, Any]:
        """Start a trial, optionally overriding the normalized target for calibration."""
        body = {"target": target} if target is not None else None
        trial = self._request("POST", "/api/next", body)
        if not isinstance(trial, dict) or "trial_id" not in trial:
            raise ValueError("tablet app returned an invalid trial")
        trial_id = int(trial["trial_id"])
        self.current_trial = trial
        # Trial IDs restart at 1 when the server restarts, while its CSV persists. Record old
        # matching rows so a previous run can never satisfy this trial's wait.
        existing = self._request("GET", f"/api/taps?{urlencode({'since': trial_id - 1})}")
        self._baseline_counts[trial_id] = sum(
            1 for row in existing if int(row.get("trial_id") or 0) == trial_id
        )
        return trial

    def post_touch(
        self, trial_id: int, touch_px: Point, screen_px: tuple[int, int]
    ) -> dict[str, Any]:
        """Submit a simulated tablet touch using the same payload as the web page."""
        width, height = screen_px
        if width <= 0 or height <= 0:
            raise ValueError("screen dimensions must be positive")
        self.screen_px = screen_px
        return self._request(
            "POST",
            "/api/tap",
            {
                "trial_id": trial_id,
                "touch": {"x": touch_px[0] / width, "y": touch_px[1] / height},
                "touch_px": {"x": round(touch_px[0]), "y": round(touch_px[1])},
                "screen_px": {"w": width, "h": height},
            },
        )

    def wait_for_touch(self, trial_id: int, timeout_s: float) -> Point:
        """Poll saved taps and return this trial's touch in tablet pixels."""
        if timeout_s < 0:
            raise ValueError("timeout_s must be non-negative")
        deadline = self._clock() + timeout_s
        baseline = self._baseline_counts.get(trial_id, 0)
        while True:
            rows = self._request("GET", f"/api/taps?{urlencode({'since': trial_id - 1})}")
            matches = [row for row in rows if int(row.get("trial_id") or 0) == trial_id]
            if len(matches) > baseline:
                row = matches[baseline]
                try:
                    x = float(row["touch_x"])
                    y = float(row["touch_y"])
                    width = int(float(row["screen_w"]))
                    height = int(float(row["screen_h"]))
                except (KeyError, TypeError, ValueError) as error:
                    raise ValueError(
                        f"tablet app returned an incomplete touch for trial {trial_id}"
                    ) from error
                if width <= 0 or height <= 0 or not math.isfinite(x + y):
                    raise ValueError(f"tablet app returned invalid touch data for trial {trial_id}")
                self.screen_px = (width, height)
                return (x * width, y * height)

            remaining = deadline - self._clock()
            if remaining <= 0:
                raise TimeoutError(
                    f"no tablet touch received for trial {trial_id} within {timeout_s:g} seconds"
                )
            self._sleep(min(self.poll_interval_s, remaining))


def _touch_for_trial(
    arm: Any,
    app: Any,
    command_mm: Point,
    frame: TabletFrame,
    *,
    simulated: bool,
    timeout_s: float,
) -> Point:
    trial = app.current_trial
    if trial is None:
        raise RuntimeError("start a tablet trial with app.next_trial() before tapping")
    trial_id = int(trial["trial_id"])
    if simulated:
        landing_px = arm.tap(command_mm)
        if landing_px is None:
            raise TypeError("simulated arm must return its tablet touch in pixels")
        app.post_touch(trial_id, landing_px, frame.size_px)
    else:
        arm.tap(*command_mm)
    return app.wait_for_touch(trial_id, timeout_s)


def live_tap(
    arm: Any,
    app: Any,
    frame: TabletFrame,
    *,
    simulated: bool = False,
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> Callable[[Point], Point]:
    """Build the `tap(command_mm) -> touch_mm` callback for `run_trial`."""

    def tap(command_mm: Point) -> Point:
        touch_px = _touch_for_trial(
            arm,
            app,
            command_mm,
            frame,
            simulated=simulated,
            timeout_s=timeout_s,
        )
        screen_px = app.screen_px or frame.size_px
        # Normalize through the observed viewport in case its CSS pixel dimensions changed.
        frame_px = (
            touch_px[0] * frame.size_px[0] / screen_px[0],
            touch_px[1] * frame.size_px[1] / screen_px[1],
        )
        return frame.to_mm(frame_px)

    return tap


def calibrate_live(
    arm: Any,
    app: Any,
    guess: TabletFrame,
    *,
    simulated: bool = False,
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> TabletFrame:
    """Calibrate from four visible corner targets, then use the app's reported screen size."""

    def tap_px(command_mm: Point) -> Point:
        guess_px = guess.to_px(command_mm)
        target = {
            "x": guess_px[0] / guess.size_px[0],
            "y": guess_px[1] / guess.size_px[1],
        }
        app.next_trial(target=target)
        return _touch_for_trial(
            arm,
            app,
            command_mm,
            guess,
            simulated=simulated,
            timeout_s=timeout_s,
        )

    fitted = calibrate(tap_px, guess)
    return TabletFrame(fitted.px_to_mm, app.screen_px or guess.size_px)


def save_frame(frame: TabletFrame, path: Path = DEFAULT_FRAME) -> None:
    """Save a fitted frame in a small, human-readable JSON file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"size_px": list(frame.size_px), "px_to_mm": asdict(frame.px_to_mm)}
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def load_frame(path: Path = DEFAULT_FRAME) -> TabletFrame:
    """Load a frame previously written by `save_frame`."""
    data = json.loads(path.read_text(encoding="utf-8"))
    size = tuple(int(value) for value in data["size_px"])
    if len(size) != 2 or min(size) <= 0:
        raise ValueError(f"invalid tablet size in {path}")
    return TabletFrame(px_to_mm=Affine(**data["px_to_mm"]), size_px=size)
