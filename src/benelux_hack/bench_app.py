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

import http.client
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
from urllib.parse import urlencode, urlsplit

from benelux_hack import config
from benelux_hack.bench import Corrector, Point, TabletFrame, TrialLog, run_trial
from benelux_hack.bench_sim import SimTablet
from benelux_hack.dobot import ArmPositionError, DobotError, WorkspaceError
from benelux_hack.preflight import build_http_opener, open_http, validate_http_url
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
MAX_RESPONSE_BYTES = 4_194_304
_MAX_ERROR_BODY_BYTES = 4096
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


def default_url() -> str:
    """APP_URL from env or .env, else the app on this laptop (APP_PORT, default 5000).

    Uses 127.0.0.1 rather than localhost: on Windows, Flask binds IPv4 only so urllib trying
    IPv6 ::1 first adds ~2 s of fallback lag to every HTTP call.
    """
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


def _parse_positive_num(value: Any) -> float | None:
    if value is None or value == "" or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) and num > 0.0 else None


def _screen_px_from_dict(raw: Any) -> tuple[float, float] | None:
    if not isinstance(raw, dict):
        return None
    w = _parse_positive_num(raw.get("w"))
    h = _parse_positive_num(raw.get("h"))
    return None if (w is None or h is None) else (w, h)


def _screen_px_from_row(row: dict) -> tuple[float, float] | None:
    w = _parse_positive_num(row.get("screen_w"))
    h = _parse_positive_num(row.get("screen_h"))
    return None if (w is None or h is None) else (w, h)


def _screen_px_matches(a: tuple[float, float], b: tuple[float, float]) -> bool:
    return math.isclose(a[0], b[0], rel_tol=0.0, abs_tol=1e-6) and math.isclose(
        a[1], b[1], rel_tol=0.0, abs_tol=1e-6
    )


def _format_screen_px(size: tuple[float, float] | None) -> str:
    return "unknown" if size is None else f"{size[0]:g}x{size[1]:g}"


def _check_viewport(
    row: dict, trial_id: int, expected_screen_px: tuple[float, float] | None
) -> None:
    """Raise AppError if a tap row's viewport differs from the calibrated one (when known)."""
    if expected_screen_px is None:
        return
    actual = _screen_px_from_row(row)
    if actual is None or not _screen_px_matches(actual, expected_screen_px):
        raise AppError(
            f"viewport changed since calibration (trial {trial_id}: expected "
            f"{_format_screen_px(expected_screen_px)}, got "
            f"{_format_screen_px(actual)}): keep the tablet full screen and "
            "recalibrate."
        )


@dataclass(frozen=True)
class Trial:
    trial_id: int
    target: Point  # normalised
    object: str | None = None
    stale: int = 0  # taps already saved under this trial_id (an earlier server run), to skip
    image: str | None = None
    angle: float = 0.0
    aspect: float | None = None
    calibration: bool = False
    corner: int | None = None
    calibration_id: str | None = None
    # The app's own target when `target` was replaced by a camera/VLM point (normalised). The arm
    # aims at `target`; the tap is scored and logged against this one (the honest error).
    app_target: Point | None = None


@dataclass(frozen=True)
class CalibrationResult:
    """Fitted tablet frame and session metadata from one 4-corner calibration."""

    frame: TabletFrame
    calibration_id: str
    screen_px: tuple[float, float] | None = None


class AppClient:
    def __init__(
        self,
        url: str | None = None,
        http_timeout_s: float = 5.0,
        poll_s: float = 0.1,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if (
            isinstance(http_timeout_s, bool)
            or not isinstance(http_timeout_s, (int, float))
            or not math.isfinite(http_timeout_s)
            or http_timeout_s <= 0.0
        ):
            raise ValueError(
                f"http_timeout_s must be a positive finite number, got {http_timeout_s!r}"
            )
        if (
            isinstance(poll_s, bool)
            or not isinstance(poll_s, (int, float))
            or not math.isfinite(poll_s)
            or poll_s < 0.0
        ):
            raise ValueError(f"poll_s must be a non-negative finite number, got {poll_s!r}")
        self.url = validate_http_url("APP_URL", url) if url is not None else default_url()
        self.http_timeout_s = float(http_timeout_s)
        self.poll_s = float(poll_s)
        self.sleep = sleep
        self.clock = clock

    def _call(self, method: str, path: str, body: dict | None = None) -> Any:
        data = None if body is None else json.dumps(body).encode("utf-8")
        request = urllib.request.Request(self.url + path, data=data, method=method)
        request.add_header("Content-Type", "application/json")
        try:
            with open_http(request, timeout=self.http_timeout_s) as reply:
                raw = reply.read(MAX_RESPONSE_BYTES + 1)
        except urllib.error.HTTPError as error:
            try:
                detail = error.read(_MAX_ERROR_BODY_BYTES)
            except (OSError, TimeoutError, http.client.HTTPException, ValueError) as read_err:
                raise AppError(
                    f"{method} {path}: HTTP {error.code} (error body unreadable: {read_err})"
                ) from error
            finally:
                error.close()
            raise AppError(f"{method} {path}: HTTP {error.code} {detail[:200]!r}") from error
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as error:
            raise AppError(
                f"cannot reach the tablet app at {self.url} ({error}). "
                "Start it with `python app/server.py`, or set APP_URL."
            ) from error
        if len(raw) > MAX_RESPONSE_BYTES:
            raise AppError(f"{method} {path}: response exceeds limit of {MAX_RESPONSE_BYTES} bytes")
        try:
            return json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as error:
            raise AppError(f"{method} {path}: invalid JSON response ({error})") from error

    def _call_object(self, method: str, path: str, body: dict | None = None) -> dict:
        reply = self._call(method, path, body)
        if not isinstance(reply, dict):
            raise AppError(f"{method} {path}: expected JSON object, got {type(reply).__name__}")
        return reply

    def current(self) -> dict:
        return self._call_object("GET", "/api/current")

    def taps(self, since: int = 0) -> list[dict]:
        """Saved taps of trials after `since` (CSV rows from the server: every value a string)."""
        reply = self._call("GET", f"/api/taps?since={since}")
        if not isinstance(reply, list):
            raise AppError(
                f"GET /api/taps?since={since}: expected JSON list, got {type(reply).__name__}"
            )
        return reply

    def _taps_of(self, trial_id: int) -> list[dict]:
        return [r for r in self.taps(since=trial_id - 1) if int(r["trial_id"] or 0) == trial_id]

    def next_trial(self, object_name: str | None = None) -> Trial:
        """POST /api/next: the app picks (or is told) an object and shows its grab point.

        Naming an object asks for the objects style too: the default plain style has no objects
        (the server refuses an object there).
        """
        body = {"object": object_name, "style": "objects"} if object_name else {}
        reply = self._call_object("POST", "/api/next", body)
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

    def calibration(self, calibration_id: str = "latest") -> dict:
        """GET /api/calibration?id=<id>: corner taps of one 4-corner calibration."""
        return self._call_object("GET", f"/api/calibration?{urlencode({'id': calibration_id})}")

    def next_calibration_corner(
        self,
        corner: int,
        inset: Point | None = None,
        calibration_id: str | None = None,
    ) -> Trial:
        """POST /api/next in calibration mode for corner 0..3 (optional normalised inset)."""
        body: dict[str, Any] = {"calibration": True, "corner": corner}
        if inset is not None:
            body["inset"] = {"x": inset[0], "y": inset[1]}
        if calibration_id is not None:
            body["calibration_id"] = calibration_id
        reply = self._call_object("POST", "/api/next", body)
        target = reply.get("target")
        cal_id = reply.get("calibration_id")
        if (
            not target
            or reply.get("calibration") is not True
            or reply.get("corner") != corner
            or not isinstance(cal_id, str)
            or not cal_id
        ):
            raise AppError(
                f"/api/next calibration corner {corner} returned unexpected reply: {reply}"
            )
        return Trial(
            int(reply["trial_id"]),
            (float(target["x"]), float(target["y"])),
            None,
            0,
            calibration=True,
            corner=corner,
            calibration_id=cal_id,
        )

    def wait_for_calibration_tap(
        self,
        calibration_id: str,
        trial_id: int,
        corner: int,
        timeout: float = 30.0,
    ) -> tuple[Point, tuple[float, float] | None]:
        """Poll GET /api/calibration?id=<calibration_id> until `trial_id`'s corner tap arrives."""
        deadline = self.clock() + timeout
        while True:
            data = self.calibration(calibration_id)
            for tap in data.get("taps", []):
                if int(tap["trial_id"]) == trial_id and int(tap["corner"]) == corner:
                    touch = tap["touch"]
                    return (
                        (float(touch["x"]), float(touch["y"])),
                        _screen_px_from_dict(tap.get("screen_px")),
                    )
            if self.clock() > deadline:
                raise TouchTimeout(
                    f"no calibration tap for corner {corner + 1} (trial {trial_id}) after "
                    f"{timeout:.0f} s. Is the page open on the tablet, with 'finger mode' off, "
                    "and did the stylus touch the screen?"
                )
            self.sleep(self.poll_s)

    def wait_for_tap(
        self,
        trial_id: int,
        timeout: float = 30.0,
        skip: int = 0,
        *,
        expected_screen_px: tuple[float, float] | None = None,
    ) -> Point:
        """Poll GET /api/taps until a tap for `trial_id` arrives; returns its normalised touch.

        `skip` ignores that many earlier taps of the same trial_id (see `Trial.stale`). If the
        stylus registers twice, the first touch counts. When `expected_screen_px` is given (from
        calibration), raises `AppError` if the tap's reported viewport size differs.
        """
        deadline = self.clock() + timeout
        while True:
            rows = self._taps_of(trial_id)
            if len(rows) > skip:
                row = rows[skip]
                _check_viewport(row, trial_id, expected_screen_px)
                return (float(row["touch_x"]), float(row["touch_y"]))
            if self.clock() > deadline:
                raise TouchTimeout(
                    f"no tap for trial {trial_id} after {timeout:.0f} s. Is the page open on the "
                    "tablet, with 'finger mode' off, and did the stylus touch the screen?"
                )
            self.sleep(self.poll_s)

    def post_tap(self, trial_id: int, touch: Point, screen_px: tuple[int, int]) -> dict:
        """POST /api/tap exactly as the page does (used by the simulated tapper)."""
        touch_px = norm_to_px(touch, screen_px)
        return self._call_object(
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
        px = self.tablet.tap(command_mm)
        w, h = size
        eps = 1e-6
        if not (-eps <= px[0] <= w + eps and -eps <= px[1] <= h + eps):
            return  # missed the glass: no touch registers on the tablet (like tap_in_bounds)
        clamped_px = (min(max(px[0], 0.0), float(w)), min(max(px[1], 0.0), float(h)))
        self.client.post_tap(trial_id, px_to_norm(clamped_px, size), size)


def tap_and_read(
    client: AppClient,
    tapper: Tapper,
    trial: Trial,
    command_mm: Point,
    timeout: float,
    timing: dict[str, float] | None = None,
    *,
    expected_screen_px: tuple[float, float] | None = None,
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
    touch = client.wait_for_tap(
        trial.trial_id, timeout, skip=trial.stale, expected_screen_px=expected_screen_px
    )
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
        if (
            isinstance(http_timeout_s, bool)
            or not isinstance(http_timeout_s, (int, float))
            or not math.isfinite(http_timeout_s)
            or http_timeout_s <= 0.0
        ):
            raise ValueError(
                f"http_timeout_s must be a positive finite number, got {http_timeout_s!r}"
            )
        self.vlm_client = vlm_client
        self.require_aspect = require_aspect
        self.app_url = validate_http_url("app_url", app_url) if app_url else None
        self.static_dir = (static_dir or APP_STATIC_DIR).resolve()
        self.cache = cache
        self.http_timeout_s = float(http_timeout_s)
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
            url = self.app_url + image_ref
            req = urllib.request.Request(url, method="GET")
            opener = build_http_opener(url, extra_handlers=(_NoRedirectHandler(),))
            try:
                with opener.open(req, timeout=self.http_timeout_s) as reply:
                    raw = reply.read(MAX_IMAGE_FETCH_BYTES + 1)
                    header_mime = (reply.headers.get("Content-Type") or "").split(";", 1)[0].strip()
            except urllib.error.HTTPError as error:
                try:
                    detail = error.read(_MAX_ERROR_BODY_BYTES)
                except (OSError, TimeoutError, http.client.HTTPException, ValueError) as read_err:
                    raise VLMError(
                        f"GET {image_ref}: HTTP {error.code} (error body unreadable: {read_err})"
                    ) from error
                finally:
                    error.close()
                raise VLMError(f"GET {image_ref}: HTTP {error.code} {detail[:200]!r}") from error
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
    expected_screen_px: tuple[float, float] | None = None,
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
    error = finish_app_trial(
        client,
        frame,
        corrector,
        tapper,
        trial,
        timing,
        log,
        timeout,
        expected_screen_px=expected_screen_px,
    )
    return trial, error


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


def registered_touch(
    client: AppClient,
    trial: Trial,
    *,
    expected_screen_px: tuple[float, float] | None = None,
) -> Point | None:
    """The touch the app already saved for `trial` (normalised), or None (GET /api/taps).

    With `expected_screen_px`, a touch from another viewport raises AppError, as in
    `AppClient.wait_for_tap`: a late touch is scored only if the calibration still holds.
    """
    rows = client._taps_of(trial.trial_id)
    if len(rows) > trial.stale:
        row = rows[trial.stale]
        _check_viewport(row, trial.trial_id, expected_screen_px)
        return (float(row["touch_x"]), float(row["touch_y"]))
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
    expected_screen_px: tuple[float, float] | None = None,
) -> float:
    """Tap the trial already shown, read the touch, learn, log; returns the error in mm.

    `retap` (a retry of the same trial): first look for a touch the app already has for it (a
    late touch after a timeout, or one from a tap that then failed) and score that one instead of
    tapping again; else check the tablet still shows this trial (`GET /api/current`) and tap.
    """

    def tap(command_mm: Point) -> Point:
        if retap:
            late = registered_touch(client, trial, expected_screen_px=expected_screen_px)
            if late is not None:
                return norm_to_mm(frame, late)
            shown = client.current().get("trial_id")
            if shown != trial.trial_id:
                raise AppError(
                    f"the tablet shows trial {shown}, not trial {trial.trial_id} being retried: "
                    "is 'finger mode' on, or another client calling /api/next?"
                )
        touch = tap_and_read(
            client,
            tapper,
            trial,
            command_mm,
            timeout,
            timing,
            expected_screen_px=expected_screen_px,
        )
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
    expected_screen_px: tuple[float, float] | None = None,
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
    violations (`WorkspaceError`), viewport changes (`AppError`), a lost position model
    (`ArmPositionError`: blocked arm, lost steps, a move that never arrived) and
    `KeyboardInterrupt` are never retried. A DobotError is retried at most once until a
    trial succeeds again (`dobot_retry_gate`, shared by a run).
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
                client,
                frame,
                corrector,
                tapper,
                trial,
                timing,
                log,
                timeout,
                retap=attempt > 0,
                expected_screen_px=expected_screen_px,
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


def run_calibration_via_app(
    client: AppClient,
    tapper: Tapper,
    guess: TabletFrame,
    timeout: float = 30.0,
    inset_px: float = 100.0,
) -> CalibrationResult:
    """Run the app's 4-corner calibration mode and return the fitted frame and metadata.

    For corner k = 0..3: requests POST /api/next {"calibration": true, "corner": k}, commands
    `norm_to_mm(guess, target)` so the arm aims at the displayed crosshair, polls
    GET /api/calibration?id=<calibration_id>, checks that `screen_px` stays constant across the
    4 corners, and fits `TabletFrame.from_taps`. Always makes a fresh calibration.

    With a real tapper, before each corner the calm calibration screen (if the tablet shows the
    "probe" screen) says "corner k of 4", with the 4 corners drawn as numbered targets in the
    app's corner order (= `guess.corners_px`). The screen can never stop the calibration. The
    simulator (`SimTapper`) leaves the screen alone.
    """
    corners = guess.corners_px(inset_px)  # validates inset_px before moving; the app's order
    server = None if isinstance(tapper, SimTapper) else getattr(client, "url", None)
    w, h = guess.size_px
    inset = (inset_px / w, inset_px / h)

    cal_id: str | None = None
    cal_screen_px: tuple[float, float] | None = None
    saw_screen_px = False
    touches_px: list[Point] = []
    commands_mm: list[Point] = []

    for corner in range(4):
        _show_corner(server, corner + 1, corners, guess.size_px)
        trial = client.next_calibration_corner(
            corner, inset=inset, calibration_id=None if corner == 0 else cal_id
        )
        if corner == 0:
            cal_id = trial.calibration_id
        elif trial.calibration_id != cal_id:
            raise AppError(
                f"calibration interrupted on corner {corner + 1} "
                f"(expected id {cal_id!r}, got {trial.calibration_id!r})"
            )
        assert cal_id is not None
        command_mm = norm_to_mm(guess, trial.target)
        tapper.tap(trial.trial_id, command_mm)
        touch_norm, screen_px = client.wait_for_calibration_tap(
            cal_id, trial.trial_id, corner, timeout=timeout
        )
        if corner == 0:
            cal_screen_px = screen_px
            saw_screen_px = screen_px is not None
        elif saw_screen_px or screen_px is not None:
            if (
                cal_screen_px is None
                or screen_px is None
                or not _screen_px_matches(screen_px, cal_screen_px)
            ):
                raise AppError(
                    f"viewport changed during calibration on corner {corner + 1} "
                    f"(expected {_format_screen_px(cal_screen_px)}, got "
                    f"{_format_screen_px(screen_px)}): keep the tablet full screen and "
                    "recalibrate."
                )
        touches_px.append(norm_to_px(touch_norm, guess.size_px))
        commands_mm.append(command_mm)

    assert cal_id is not None
    frame = TabletFrame.from_taps(touches_px, commands_mm, guess.size_px)
    return CalibrationResult(frame=frame, calibration_id=cal_id, screen_px=cal_screen_px)


def calibrate_via_app(
    client: AppClient,
    tapper: Tapper,
    guess: TabletFrame,
    timeout: float = 30.0,
    inset_px: float = 100.0,
) -> TabletFrame:
    """4-corner calibration through the app's calibration mode; returns the fitted frame."""
    return run_calibration_via_app(client, tapper, guess, timeout, inset_px).frame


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
