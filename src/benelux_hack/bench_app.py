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
import math
import random
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlsplit

from benelux_hack import config
from benelux_hack.bench import Corrector, Point, TabletFrame, TrialLog, calibrate, run_trial
from benelux_hack.bench_sim import SimTablet
from benelux_hack.dobot import ArmPositionError, DobotError, WorkspaceError
from benelux_hack.preflight import open_http
from benelux_hack.screen import show_calibration_step
from benelux_hack.vlm_grab import (
    GrabPrediction,
    VLMError,
    VLMGrabClient,
    infer_mime,
    prepare_image_bytes,
)

DEFAULT_RETRY_DELAY_S = 0.5
MAX_IMAGE_FETCH_BYTES = 10_000_000
APP_STATIC_DIR = config.REPO_ROOT / "app" / "static"
# All object SVGs use viewBox="0 0 1600 1000" (16:10), fitted uniformly (object-fit: contain).
# Keep in sync with `app/server.py:PHOTO_ASPECT`.
PHOTO_ASPECT = 1.6


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse HTTP redirects when fetching trial images from the tablet app server."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        if fp is not None:
            fp.close()
        raise VLMError(f"refused HTTP {code} redirect while fetching app image")


_NO_REDIRECT_OPENER = urllib.request.build_opener(_NoRedirectHandler)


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


def rotate_norm_point(
    point: Point,
    angle_deg: float,
    aspect: float | None = None,
    photo_aspect: float = PHOTO_ASPECT,
) -> Point:
    """Map an unrotated photo point `(x, y)` onto the screen after uniform fit and rotation.

    Matches `app/server.py:rotate_point` (`object-fit: contain` of a `photo_aspect` picture on a
    screen of shape `aspect = w / h`, then clockwise rotation by `angle_deg` around `(0.5, 0.5)`).
    """
    x, y = point
    if (
        isinstance(x, bool)
        or isinstance(y, bool)
        or isinstance(angle_deg, bool)
        or not (math.isfinite(x) and math.isfinite(y) and math.isfinite(angle_deg))
    ):
        raise ValueError(f"point and angle_deg must be finite, got {point!r}, {angle_deg!r}")
    if isinstance(aspect, bool) or isinstance(photo_aspect, bool):
        raise ValueError(f"aspect must be finite and > 0, got {aspect!r}")
    if not (math.isfinite(photo_aspect) and photo_aspect > 0.0):
        raise ValueError(f"photo_aspect must be finite and > 0, got {photo_aspect!r}")
    eff_aspect = photo_aspect if aspect is None else float(aspect)
    if not (math.isfinite(eff_aspect) and eff_aspect > 0.0):
        raise ValueError(f"aspect must be finite and > 0, got {aspect!r}")
    rad = math.radians(angle_deg)
    scale = min(eff_aspect / photo_aspect, 1.0)
    px, py = (x - 0.5) * photo_aspect * scale, (y - 0.5) * scale
    rx = px * math.cos(rad) - py * math.sin(rad)
    ry = px * math.sin(rad) + py * math.cos(rad)
    return (round(0.5 + rx / eff_aspect, 5), round(0.5 + ry, 5))


# -- the app client --------------------------------------------------------------------------


class TouchTimeout(TimeoutError):
    """No touch arrived for a trial in time (the tap itself finished): safe to retry."""


class AppError(RuntimeError):
    """The app could not be reached or answered something unexpected."""


@dataclass(frozen=True)
class Trial:
    trial_id: int
    target: Point  # normalised
    object: str | None = None
    stale: int = 0  # taps already saved under this trial_id (an earlier server run), to skip
    image: str | None = None
    angle: float = 0.0
    aspect: float | None = None
    # The app's own target when `target` was replaced by a camera/VLM point (normalised). The arm
    # aims at `target`; the tap is scored and logged against this one (the honest error).
    app_target: Point | None = None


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
        raw_image = reply.get("image")
        image = raw_image if isinstance(raw_image, str) and raw_image.strip() else None
        raw_angle = reply.get("angle")
        angle = (
            float(raw_angle)
            if isinstance(raw_angle, (int, float))
            and not isinstance(raw_angle, bool)
            and math.isfinite(raw_angle)
            else 0.0
        )
        raw_aspect = reply.get("aspect")
        aspect = (
            float(raw_aspect)
            if isinstance(raw_aspect, (int, float))
            and not isinstance(raw_aspect, bool)
            and math.isfinite(raw_aspect)
            and raw_aspect > 0.0
            else None
        )
        return Trial(
            trial_id,
            (float(target["x"]), float(target["y"])),
            reply.get("object"),
            stale,
            image=image,
            angle=angle,
            aspect=aspect,
        )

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
                raise TouchTimeout(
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
    client: AppClient,
    tapper: Tapper,
    trial: Trial,
    command_mm: Point,
    timeout: float,
    timing: dict[str, float] | None = None,
) -> Point:
    """Tap at `command_mm` and return the touch the app saved, still normalised.

    `timing`, if given, gets the seconds spent in the tap (`arm`, plus the arm's own phases when
    the tapper's arm reports them) and waiting for the touch afterwards (`touch`).
    """
    started = time.monotonic()
    tapper.tap(trial.trial_id, command_mm)
    tapped = time.monotonic()
    if timing is not None:
        timing["arm"] = tapped - started
        timing.update(_arm_phases(tapper))
    touch = client.wait_for_tap(trial.trial_id, timeout, skip=trial.stale)
    if timing is not None:
        timing["touch"] = time.monotonic() - tapped
    return touch


def _arm_phases(tapper: object) -> dict[str, float]:
    """The arm's own split of its last tap (`DobotArm.last_tap_timing`), if any; never raises."""
    try:
        phases = getattr(getattr(tapper, "arm", None), "last_tap_timing", None)
        if not isinstance(phases, dict):
            return {}
        return {k: float(v) for k, v in phases.items() if k in ("to_hover", "press", "lift")}
    except Exception:
        return {}


# -- VLM grab-point target resolution --------------------------------------------------------


@dataclass(frozen=True)
class VLMResolution:
    """Outcome of resolving one trial's target through `VLMTargetResolver`."""

    target: Point  # final normalised target (VLM rotated, or trial.target on fallback)
    used_vlm: bool
    cached: bool = False
    prediction: GrabPrediction | None = None
    fallback_reason: str | None = None


class VLMTargetResolver:
    """Resolve trial grab points via `VLMGrabClient` with per-object caching and safe fallback.

    Loads the trial's image from local `app/static/` when available (else fetches it from the app
    server), converts SVGs to PNG when Pillow/cairosvg is installed, rotates the unrotated VLM
    prediction by `trial.angle` / `trial.aspect` using `rotate_norm_point`, and falls back to
    `trial.target` on any error (VLM, network, image, out-of-screen point) so a live demo keeps
    going; the reason is kept in `last_resolution.fallback_reason`. Ctrl+C is not caught.

    With `require_aspect` (the real tablet), a trial whose screen shape the page has not reported
    yet (`aspect` null) also falls back: the picture's fit on the real viewport is unknown, so a
    VLM point could land elsewhere. Without it (headless sim) the 16:10 photo shape is assumed,
    like the app does.
    """

    def __init__(
        self,
        vlm_client: VLMGrabClient,
        *,
        app_url: str | None = None,
        static_dir: Path | None = None,
        cache: bool = True,
        http_timeout_s: float = 5.0,
        require_aspect: bool = False,
    ) -> None:
        self.vlm_client = vlm_client
        self.require_aspect = require_aspect
        self.app_url = app_url.rstrip("/") if app_url else None
        self.static_dir = (static_dir or APP_STATIC_DIR).resolve()
        self.cache = cache
        self.http_timeout_s = http_timeout_s
        self._cache: dict[tuple[str, str], GrabPrediction] = {}
        self.total = 0
        self.vlm_used = 0
        self.queries = 0
        self.cache_hits = 0
        self.fallbacks = 0
        self.latencies_ms: list[float] = []
        self.last_resolution: VLMResolution | None = None

    def _load_image(self, image_ref: str) -> tuple[bytes, str]:
        ref_parts = urlsplit(image_ref)
        if ref_parts.scheme or ref_parts.netloc:
            raise ValueError(f"trial image must be a relative path, got {image_ref!r}")
        ref_path = ref_parts.path
        if ref_path.startswith("/static/"):
            rel = ref_path.removeprefix("/static/")
            candidate = (self.static_dir / rel).resolve()
            if candidate.is_relative_to(self.static_dir) and candidate.is_file():
                size = candidate.stat().st_size
                if size > MAX_IMAGE_FETCH_BYTES:
                    raise VLMError(
                        f"local image {candidate.name} ({size} bytes) exceeds limit "
                        f"of {MAX_IMAGE_FETCH_BYTES} bytes"
                    )
                return candidate.read_bytes(), infer_mime(candidate)

        if self.app_url and image_ref.startswith("/") and not image_ref.startswith("//"):
            parts = urlsplit(self.app_url)
            if parts.scheme in ("http", "https") and parts.hostname:
                url = self.app_url + image_ref
                with _NO_REDIRECT_OPENER.open(url, timeout=self.http_timeout_s) as reply:
                    raw = reply.read(MAX_IMAGE_FETCH_BYTES + 1)
                    header_mime = (reply.headers.get("Content-Type") or "").split(";", 1)[0].strip()
                if len(raw) > MAX_IMAGE_FETCH_BYTES:
                    raise VLMError(
                        f"app image {image_ref} exceeds limit of {MAX_IMAGE_FETCH_BYTES} bytes"
                    )
                mime = header_mime if header_mime.startswith("image/") else infer_mime(ref_path)
                return raw, mime

        raise FileNotFoundError(f"trial image not found: {image_ref}")

    def resolve(self, trial: Trial) -> VLMResolution:
        """Predict and rotate the grab point for `trial`, falling back to `trial.target`."""
        self.total += 1
        if not trial.image:
            res = VLMResolution(
                target=trial.target,
                used_vlm=False,
                fallback_reason="trial has no image",
            )
            self.fallbacks += 1
            self.last_resolution = res
            return res

        cache_key = (trial.object or "", trial.image)
        try:
            if self.require_aspect and trial.aspect is None:
                raise ValueError(
                    "the tablet page has not reported its screen shape yet (aspect unknown)"
                )
            if self.cache and cache_key in self._cache:
                pred = self._cache[cache_key]
                was_cached = True
                self.cache_hits += 1
            else:
                raw_bytes, raw_mime = self._load_image(trial.image)
                img_bytes, img_mime = prepare_image_bytes(raw_bytes, raw_mime)
                was_cached = False
                self.queries += 1  # a request sent, even if it then fails
                pred = self.vlm_client.predict_image_bytes(
                    img_bytes,
                    object_name=trial.object or "object",
                    mime=img_mime,
                )
                self.latencies_ms.append(pred.latency_ms)
                if self.cache:
                    self._cache[cache_key] = pred

            if (
                isinstance(pred.x, bool)
                or isinstance(pred.y, bool)
                or not (0.0 <= pred.x <= 1.0 and 0.0 <= pred.y <= 1.0)
            ):
                raise ValueError(f"VLM target ({pred.x!r}, {pred.y!r}) is outside [0, 1]")
            rotated = rotate_norm_point((pred.x, pred.y), trial.angle, trial.aspect)
            if not (0.0 <= rotated[0] <= 1.0 and 0.0 <= rotated[1] <= 1.0):
                raise ValueError(
                    f"rotated VLM target ({rotated[0]:.3f}, {rotated[1]:.3f}) is outside [0, 1]"
                )
        except Exception as error:  # the demo must go on: the app's own target is always valid
            res = VLMResolution(
                target=trial.target,
                used_vlm=False,
                fallback_reason=f"{type(error).__name__}: {error}",
            )
            self.fallbacks += 1
            self.last_resolution = res
            return res

        self.vlm_used += 1

        res = VLMResolution(
            target=rotated,
            used_vlm=True,
            cached=was_cached,
            prediction=pred,
        )
        self.last_resolution = res
        return res

    def __call__(self, trial: Trial) -> Point:
        return self.resolve(trial).target


def run_app_trial(
    client: AppClient,
    frame: TabletFrame,
    corrector: Corrector,
    tapper: Tapper,
    log: TrialLog | None = None,
    timeout: float = 30.0,
    target_resolver: Callable[[Trial], Point] | None = None,
    *,
    detect_delay_s: float = 0.0,
    detect_jitter_s: float = 0.0,
    sleep: Callable[[float], None] = time.sleep,
    uniform: Callable[[float, float], float] = random.uniform,
) -> tuple[Trial, float]:
    """One trial through the app: next target, command, tap, read the touch, learn, log.

    `detect_delay_s` +- `detect_jitter_s` (demo, uniform, clamped at 0): once the new picture is
    shown, wait that long with the arm still at hover before resolving the target and moving
    (simulated camera detection). The touch timeout starts only after the tap, so it never
    includes this wait. The log row gets where the time went (`bench.TIMING_FIELDS`; the wait
    actually chosen for this trial is `detect`, not part of `next`).
    """
    trial, timing = start_app_trial(
        client,
        target_resolver,
        detect_delay_s=detect_delay_s,
        detect_jitter_s=detect_jitter_s,
        sleep=sleep,
        uniform=uniform,
    )
    return trial, finish_app_trial(client, frame, corrector, tapper, trial, timing, log, timeout)


def start_app_trial(
    client: AppClient,
    target_resolver: Callable[[Trial], Point] | None = None,
    *,
    detect_delay_s: float = 0.0,
    detect_jitter_s: float = 0.0,
    sleep: Callable[[float], None] = time.sleep,
    uniform: Callable[[float, float], float] = random.uniform,
) -> tuple[Trial, dict[str, float]]:
    """Show a new picture (`POST /api/next`), the demo detect wait, then resolve the target.

    No motion. Returns the trial and its timing so far (`next`, and `detect` when waiting).
    """
    started = time.monotonic()
    trial = client.next_trial()
    detecting = detect_delay_s > 0.0 or detect_jitter_s > 0.0
    wait_s = 0.0
    elapsed = 0.0
    if detecting:
        jitter = uniform(-detect_jitter_s, detect_jitter_s) if detect_jitter_s > 0.0 else 0.0
        wait_s = max(0.0, detect_delay_s + jitter)
        if wait_s > 0.0:
            waited = time.monotonic()
            sleep(wait_s)
            elapsed = time.monotonic() - waited
    if target_resolver is not None:
        resolved = target_resolver(trial)
        if resolved != trial.target:
            # Camera targets score against the app's own target (`score_against_app`); the VLM
            # mode keeps logging the point it aimed at.
            truth = trial.target if getattr(target_resolver, "score_against_app", False) else None
            trial = replace(trial, target=resolved, app_target=truth)
    timing: dict[str, float] = {"next": max(0.0, time.monotonic() - started - elapsed)}
    if detecting:
        timing["detect"] = wait_s
    return trial, timing


def registered_touch(client: AppClient, trial: Trial) -> Point | None:
    """The touch the app already saved for `trial` (normalised), or None (GET /api/taps)."""
    rows = client._taps_of(trial.trial_id)
    if len(rows) > trial.stale:
        return (float(rows[trial.stale]["touch_x"]), float(rows[trial.stale]["touch_y"]))
    return None


def finish_app_trial(
    client: AppClient,
    frame: TabletFrame,
    corrector: Corrector,
    tapper: Tapper,
    trial: Trial,
    timing: dict[str, float],
    log: TrialLog | None = None,
    timeout: float = 30.0,
    *,
    retap: bool = False,
) -> float:
    """Tap the trial already shown, read the touch, learn, log; returns the error in mm.

    `retap` (a retry of the same trial): first look for a touch the app already has for it (a
    late touch after a timeout, or one from a tap that then failed) and score that one instead of
    tapping again; else check the tablet still shows this trial (`GET /api/current`) and tap.
    """

    def tap(command_mm: Point) -> Point:
        if retap:
            late = registered_touch(client, trial)
            if late is not None:
                return norm_to_mm(frame, late)
            shown = client.current().get("trial_id")
            if shown != trial.trial_id:
                raise AppError(
                    f"the tablet shows trial {shown}, not trial {trial.trial_id} being retried: "
                    "is 'finger mode' on, or another client calling /api/next?"
                )
        touch = tap_and_read(client, tapper, trial, command_mm, timeout, timing)
        return norm_to_mm(frame, touch)

    target_mm = norm_to_mm(frame, trial.target)
    truth_mm = norm_to_mm(frame, trial.app_target) if trial.app_target is not None else None
    return run_trial(trial.trial_id, target_mm, corrector, tap, log, timing=timing, truth=truth_mm)


class DobotRetryGate:
    """At most one DobotError retry until a trial succeeds again (shared by a whole run).

    Two arm failures in a row without a good tap in between are not transient: stop instead.
    """

    def __init__(self) -> None:
        self.open = True

    def take(self) -> bool:
        """Use the one retry; False if it is already used since the last good trial."""
        allowed, self.open = self.open, False
        return allowed

    def reset(self) -> None:
        self.open = True


def run_app_trial_with_retries(
    client: AppClient,
    frame: TabletFrame,
    corrector: Corrector,
    tapper: Tapper,
    log: TrialLog | None = None,
    timeout: float = 30.0,
    *,
    max_retries: int = 0,
    retry_delay_s: float = DEFAULT_RETRY_DELAY_S,
    target_resolver: Callable[[Trial], Point] | None = None,
    recover: Callable[[], object] | None = None,
    on_retry: Callable[[int, int, Exception], None] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    dobot_retry_gate: DobotRetryGate | None = None,
    detect_delay_s: float = 0.0,
    detect_jitter_s: float = 0.0,
    uniform: Callable[[float, float], float] = random.uniform,
    before_retry: Callable[[], object] | None = None,
) -> tuple[Trial, float, int]:
    """Run one app trial, retrying transient failures by re-tapping the SAME trial.

    The picture on the tablet only changes after it was tapped: a retry never calls
    `/api/next`; it keeps the trial id and target, and first scores a touch the app already has
    for the trial (a late one) instead of tapping again (`finish_app_trial(retap=True)`). If the
    retries run out, the error ends the run with the picture still shown. `before_retry()` runs
    after any recovery motion and the retry delay, just before the re-tap (e.g. a pause check).

    `detect_delay_s` +- `detect_jitter_s`: the demo's wait after the new picture (not before a
    re-tap), see `run_app_trial`; `uniform` draws the jitter.

    A `TouchTimeout` (no touch arrived; the tap itself finished and lifted) is retried; any other
    `TimeoutError` (e.g. writing the log) ends the run, so a finished tap is never repeated. A
    `DobotError` (e.g. a move that timed out) is retried only when `recover` is given: it must
    leave the arm at rest at hover height, and if it raises, that error ends the run. Safety
    violations (`WorkspaceError`), a lost position model (`ArmPositionError`: blocked arm, lost
    steps, a move that never arrived) and `KeyboardInterrupt` are never retried. A DobotError is
    retried at most once until a trial succeeds again (`dobot_retry_gate`, shared by a run).
    Returns `(trial, error_mm, retries_used)`.
    """
    if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
        raise ValueError(f"max_retries must be a non-negative integer, got {max_retries!r}")
    if isinstance(retry_delay_s, bool) or not math.isfinite(retry_delay_s) or retry_delay_s < 0.0:
        raise ValueError(f"retry_delay_s must be a finite number >= 0, got {retry_delay_s!r}")
    for name, value in (("detect_delay_s", detect_delay_s), ("detect_jitter_s", detect_jitter_s)):
        if isinstance(value, bool) or not math.isfinite(value) or value < 0.0:
            raise ValueError(f"{name} must be a finite number >= 0, got {value!r}")

    gate = DobotRetryGate() if dobot_retry_gate is None else dobot_retry_gate
    trial, timing = start_app_trial(
        client,
        target_resolver,
        detect_delay_s=detect_delay_s,
        detect_jitter_s=detect_jitter_s,
        sleep=sleep,
        uniform=uniform,
    )
    attempt = 0
    while True:
        try:
            error = finish_app_trial(
                client, frame, corrector, tapper, trial, timing, log, timeout, retap=attempt > 0
            )
            gate.reset()
            return trial, error, attempt
        except (WorkspaceError, ArmPositionError):
            raise
        except (TouchTimeout, DobotError) as error:
            if attempt >= max_retries or (
                isinstance(error, DobotError) and (recover is None or not gate.take())
            ):
                raise
            attempt += 1
            if on_retry is not None:
                on_retry(attempt, max_retries, error)
            if isinstance(error, DobotError):
                recover()
            if retry_delay_s > 0.0:
                sleep(retry_delay_s)
            if before_retry is not None:
                before_retry()


def calibrate_via_app(
    client: AppClient,
    tapper: Tapper,
    guess: TabletFrame,
    timeout: float = 30.0,
    inset_px: float = 100.0,
) -> TabletFrame:
    """`calibrate()` with real touches: tap near the 4 guessed corners, one app trial each.

    With a real tapper, before each tap the calm calibration screen (if the tablet shows it) says
    "corner k of 4", with the 4 corners where the guess puts them drawn as numbered targets. The
    screen can never stop the calibration. The simulator (`SimTapper`) leaves the screen alone.
    """
    corners = guess.corners_px(inset_px)  # the order calibrate() taps them in
    server = None if isinstance(tapper, SimTapper) else getattr(client, "url", None)
    taps = 0

    def tap_px(command_mm: Point) -> Point:
        nonlocal taps
        taps += 1
        _show_corner(server, taps, corners, guess.size_px)
        trial = client.next_trial()
        return norm_to_px(tap_and_read(client, tapper, trial, command_mm, timeout), guess.size_px)

    return calibrate(tap_px, guess, inset_px)


def _show_corner(server: object, k: int, corners: list[Point], size_px: tuple[int, int]) -> None:
    """Show "corner k of 4" on the calibration screen, with all 4 corners drawn as targets
    from the first one on; warn-only, never stops the arm."""
    if not isinstance(server, str) or not 1 <= k <= len(corners):
        return
    try:
        plan = [px_to_norm(c, size_px) for c in corners]
        show_calibration_step("corners", k, len(corners), targets=plan, server=server)
    except Exception as error:  # the screen is only a picture: the taps must go on
        print(f"note: calibration screen not updated ({error})", file=sys.stderr)
