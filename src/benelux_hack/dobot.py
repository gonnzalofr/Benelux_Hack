"""Dobot Magician backend for the tap bench: `tap(x_mm, y_mm)` with a stylus in the pen holder.

    with DobotArm.from_config() as arm:   # port and tablet height from .env, see docs/DOBOT.md
        arm.tap(220.0, 10.0)

Coordinates are the Dobot's own Cartesian frame in millimetres (x forward from the base, y to the
left, z up). Safety (REVIEW.md rule 3): slow by default, every target is checked against a
workspace box and a z floor before it is sent, the arm only moves from a pose inside that box, and
leaving the `with` block (normally, on error or on Ctrl+C) halts the queue, waits for the move in
progress to finish, lifts the stylus straight up to hover height and closes the port. A session
that sent no motion command (e.g. reading the pose while measuring the tablet) never lifts.

pydobot is imported only when a real arm is opened, so the rest of the package works without it.
"""

from __future__ import annotations

import json
import math
import struct
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple, Protocol

from benelux_hack import config

# Speeds are real tool speeds in mm/s, accelerations in mm/s^2. pydobot's speed(v, a) sends one
# number as both the Cartesian velocity and the PTP ratio (%), so the arm really moved at
# v * v / 100 (its "25" was about 6 mm/s). `PydobotDevice` now keeps the ratio fixed at
# PTP_RATIO_PERCENT and scales the Cartesian value, so a speed here is what the arm does.
# The Dobot has one xyz velocity, not one per axis: the driver sets it before each move, by the
# kind of move. Sideways travel is the fastest, vertical moves are slower, and going down is
# limited by the height left above the tablet (`descent_speed`), ending at the approach speed.
DEFAULT_TRAVEL_SPEED = 50.0  # sideways (x-y) moves in free air
DEFAULT_Z_SPEED = 30.0  # vertical moves in free air: lifts, and descents far above the glass
DEFAULT_APPROACH_SPEED = 8.0  # onto the glass (the old default 25 was 6.25 mm/s)
DEFAULT_ACCELERATION = 60.0
# Mostly-sideways moves (hops between taps, high above the glass) get their own acceleration: a
# 40 mm hop never reaches the travel speed at 60 mm/s^2, so this is what makes x-y fast. Moves
# that are mostly vertical, the press above all, keep DEFAULT_ACCELERATION.
DEFAULT_TRAVEL_ACCELERATION = 100.0
# Faster than this is opt-in (`fast=True` / DOBOT_FAST=1).
SAFE_MAX_SPEED = 60.0
HARD_MAX_SPEED = 100.0
SAFE_MAX_ACCELERATION = 100.0  # mm/s^2; above it needs fast=True as well
HARD_MAX_ACCELERATION = 300.0
PTP_RATIO_PERCENT = 25.0  # as the old default sent it, so homing and joint moves are unchanged
JOINT_SPEED = 25.0  # deg/s and deg/s^2 before the ratio, for joint moves (the driver sends none)
# Going down, the speed limit at height h above the estimated glass is the approach speed for
# h <= margin and grows as approach * exp((h - margin) / decay) above it, up to the z speed. The
# margin is for an estimate that is wrong (stylus slipped, tablet tilted or re-taped). For the
# arm's moves the decay is TAP_APPROACH_DECAY_MM, 2.5 mm: the limit doubles every ~1.7 mm above
# the margin (it was 5 mm, every ~3.5 mm). Tunable in .env: DOBOT_APPROACH_MARGIN_MM and
# DOBOT_APPROACH_DECAY_MM. The height probe (tablet_probe.py) keeps its own default, 5 mm.
DEFAULT_APPROACH_MARGIN_MM = 3.0
DEFAULT_APPROACH_DECAY_MM = 5.0  # the height probe's default (tablet_probe.py imports it)
TAP_APPROACH_DECAY_MM = 2.5  # DobotArm, descent_speed and plan_descent
# A small constant (mm/s) added to the whole descent limit, the slow zone and the press
# included: the press goes at approach + boost. DobotArm's default; descent_speed's own default
# is 0, which the height probe keeps (DOBOT_APPROACH_BOOST, at most MAX_APPROACH_BOOST).
DEFAULT_APPROACH_BOOST = 2.0
MAX_APPROACH_BOOST = 4.0
# What one more segment of a split descent costs (two serial commands and a pose poll, 0.2 s each
# in pydobot). A descent is split only where the faster upper part saves more than this.
SEGMENT_OVERHEAD_S = 0.6

# Without a measured tablet height the stylus never goes below this z (mm). On a standard pen
# holder z = 0 is several centimetres above the table; check that on your arm (docs/DOBOT.md).
UNCALIBRATED_Z_FLOOR = 0.0
MAX_PRESS_MM = 5.0
MIN_HOVER_MM = 5.0
MAX_HOVER_MM = 60.0
# Default workspace / tablet z floor (mm). Tall pen holders can sit lower than -80 mm; set
# DOBOT_Z_MIN in .env to lower the floor within HARD_Z_MIN_RANGE without breaking defaults.
DEFAULT_Z_MIN = -80.0
DEFAULT_Z_MAX = 150.0
HARD_Z_MIN_RANGE = (-140.0, -20.0)
# A tablet lying on the table sits below z = 0 on the pen holder. A DOBOT_TABLET_Z outside this
# range is a typo (a lost minus sign, cm instead of mm), not a measurement.
TABLET_Z_RANGE = (DEFAULT_Z_MIN, 0.0)
# Safety cap for tilted-plane compensation: a tablet tilted steeper than this should be shimmed.
MAX_TILT_DEG = 5.0
_LEVEL_CENTRE_Z_TOL_MM = 0.5
# Nominal tablet centre (matches bench.TABLET_CENTRE_MM); kept here so dobot.py stays
# self-contained for jetson/dobot_service/sync_driver.py (which does not vendor bench.py).
_DEFAULT_TABLET_CENTRE_MM: tuple[float, float] = (220.0, 0.0)
APPROACH_GAP_MM = 3.0  # the test tap stops this far above the surface for a visual check

# Dobot protocol ids that pydobot has no method for; dobot.py sends these packets itself.
HOME_CMD_ID = 31  # SetHOMECmd
ALARMS_CMD_ID = 20  # read = GetAlarmsState, write = ClearAllAlarmsState
RESEND_AFTER_S = 2.0  # a move that has not started after this long is sent once more
# A reported pose this far (mm) from the straight line of the move in progress means the arm is
# not where the driver thinks (blocked, lost steps): stop, never retry (ArmPositionError).
OFF_PATH_MM = 3.0
PTP_CMD_ID = 84  # SetPTPCmd: one point-to-point move
PTP_MOVL_XYZ = 2  # its mode: a straight line to (x, y, z, r), as pydobot's move_to uses
PTP_COORDINATE_PARAMS_ID = 81  # SetPTPCoordinateParams: Cartesian velocity and acceleration
FORCE_STOP_CMD_ID = 242  # SetQueuedCmdForceStopExec: stops the move in progress, not just the queue
QUEUE_INDEX_CMD_ID = 246  # GetQueuedCmdCurrentIndex
# Our own serial transport (`FastSerial`), on unless DOBOT_FAST_SERIAL=0. pydobot's _send_command
# sleeps 0.1 s before writing and 0.1 s before reading, so every pose, move and speed costs a
# fixed 0.2 s; the arm itself answers in a few milliseconds.
SERIAL_REPLY_TIMEOUT_S = 0.3  # a reply that has not come by then is lost
SERIAL_READ_POLL_S = 0.005  # the port's read timeout while waiting for a reply
# pydobot's wait=True (wait until a queued command is the current one) gives up after this long.
# Longer than any move here (300 mm at the slowest speed is under a minute).
QUEUE_WAIT_TIMEOUT_S = 120.0
MAX_REPLY_LEN = 80  # a Dobot reply's len byte (id + ctrl + params); larger means garbage
RECONNECT_TIMEOUT_S = 10.0  # how long a dropped USB link may take to come back
RECONNECT_POLL_S = 0.5


class DobotError(RuntimeError):
    """The arm did not do what was asked (timeout, no reply, unsafe start pose)."""


class LinkLost(DobotError):
    """The serial port died under us (USB unplugged or re-enumerated): `recover()` reopens it.

    A DobotError, so run_tap_bench.py --tap-retries retries the trial after `recover()`.
    """


REHOME_ADVICE = (
    "the arm was blocked or lost steps: re-home it (python scripts/dobot_check.py --home) and "
    "re-probe the height (tablet_probe.py --auto) before tapping again"
)
# While the position is suspect, a "straight lift" may read back this far below the pose (noise).
SUSPECT_DESCENT_SLACK_MM = 0.1


class ArmPositionError(DobotError):
    """Where the arm is no longer matches what it was told (blocked, lost steps, a move that
    never arrived, a pose off its path). Never retried: its position model may be wrong, so a
    retry could press into the glass. Only a straight lift is allowed until it is re-homed."""


class WorkspaceError(ValueError):
    """A target is outside the allowed workspace; nothing was sent to the arm."""


class Pose(NamedTuple):
    x: float
    y: float
    z: float
    r: float


def validate_z_min(value: float, source: str = "z_min") -> float:
    """Validate a workspace / tablet z floor (mm) against HARD_Z_MIN_RANGE."""
    if not math.isfinite(value):
        raise ValueError(f"{source} {value} is not a finite number (mm)")
    low, high = HARD_Z_MIN_RANGE
    if not low <= value <= high:
        raise ValueError(f"{source} {value:g} mm is outside [{low:g}, {high:g}]")
    return value


def dobot_z_min() -> float:
    """Workspace / tablet z floor (mm) from DOBOT_Z_MIN, defaulting to DEFAULT_Z_MIN (-80).

    Evaluated on demand (never at import time) so unit tests stay isolated from .env.
    """
    value = _env_float("DOBOT_Z_MIN")
    if value is None:
        return DEFAULT_Z_MIN
    return validate_z_min(value, source="DOBOT_Z_MIN")


@dataclass(frozen=True)
class Workspace:
    """Box (mm) the stylus tip must stay in, plus a reach limit from the base axis.

    The box and the disc are both convex, so a straight (MOVL) move between two checked points
    stays inside them. x >= 150 keeps the tool away from the base.
    """

    x: tuple[float, float] = (150.0, 300.0)
    y: tuple[float, float] = (-150.0, 150.0)
    z: tuple[float, float] = (DEFAULT_Z_MIN, DEFAULT_Z_MAX)
    max_reach: float = 310.0

    @classmethod
    def from_env(cls) -> Workspace:
        """Default workspace with its z floor from DOBOT_Z_MIN (default -80 mm)."""
        return cls(z=(dobot_z_min(), DEFAULT_Z_MAX))

    def check(self, x: float, y: float, z: float, z_floor: float) -> None:
        """Raise WorkspaceError unless (x, y, z) is inside the box, above `z_floor` and in reach."""
        if not math.isfinite(z_floor):
            raise WorkspaceError(f"z_floor={z_floor} mm is not a finite number")
        z_range = (max(self.z[0], z_floor), self.z[1])
        for axis, value, (low, high) in (("x", x, self.x), ("y", y, self.y), ("z", z, z_range)):
            if not low <= value <= high:
                raise WorkspaceError(f"{axis}={value:.1f} mm is outside [{low:g}, {high:g}]")
        reach = math.hypot(x, y)
        if reach > self.max_reach:
            raise WorkspaceError(f"reach {reach:.1f} mm is beyond {self.max_reach:g} mm")


@dataclass(frozen=True)
class TabletSetup:
    """Tablet height, measured by hand or probed (`tablet_level.json`, docs/DOBOT.md).

    Taps press `press_mm` below the surface. When `plane = (a, b, c)` is provided, the glass
    height varies linearly across the workspace as ``z = a + b * x + c * y`` (mm), clamped to
    `MAX_TILT_DEG` and validated against ``[z_min, 0]`` at every queried `(x, y)`.
    """

    surface_z: float
    press_mm: float = 1.0
    hover_mm: float = 15.0
    z_min: float = DEFAULT_Z_MIN
    plane: tuple[float, float, float] | None = None
    centre_mm: tuple[float, float] | None = None
    # Largest |residual| of the levelling's contacts from its plane (mm): how far the real glass
    # may sit above the estimate. It widens the slow zone of a descent (`descent_speed`).
    residual_mm: float = 0.0

    def __post_init__(self) -> None:
        if isinstance(self.residual_mm, bool) or not 0.0 <= self.residual_mm <= MAX_PRESS_MM:
            raise ValueError(f"plane residual {self.residual_mm} mm is outside [0, {MAX_PRESS_MM}]")
        floor = validate_z_min(self.z_min, source="z_min")
        if isinstance(self.surface_z, bool) or not math.isfinite(self.surface_z):
            raise ValueError(f"tablet height {self.surface_z} is not a finite number (mm)")
        low, high = floor, TABLET_Z_RANGE[1]
        if not low <= self.surface_z <= high:
            raise ValueError(
                f"tablet surface z {self.surface_z} mm is outside [{low:g}, {high:g}]: "
                "re-measure DOBOT_TABLET_Z (or set DOBOT_Z_MIN, docs/DOBOT.md)"
            )
        if isinstance(self.press_mm, bool) or not 0.0 <= self.press_mm <= MAX_PRESS_MM:
            raise ValueError(f"press depth {self.press_mm} mm is outside [0, {MAX_PRESS_MM}]")
        if isinstance(self.hover_mm, bool) or not MIN_HOVER_MM <= self.hover_mm <= MAX_HOVER_MM:
            raise ValueError(
                f"hover height {self.hover_mm} mm is outside [{MIN_HOVER_MM}, {MAX_HOVER_MM}]"
            )
        if self.plane is not None:
            if not isinstance(self.plane, tuple) or len(self.plane) != 3:
                raise ValueError(f"tablet plane must be a 3-tuple (a, b, c), got {self.plane!r}")
            a, b, c = (_finite_float(v, f"plane[{i}]") for i, v in enumerate(self.plane))
            tilt = math.degrees(math.atan(math.hypot(b, c)))
            if tilt > MAX_TILT_DEG:
                raise ValueError(
                    f"tablet plane tilt {tilt:.2f} deg exceeds safety limit {MAX_TILT_DEG:g} deg "
                    "(shim the tablet flat and re-probe)"
                )
            object.__setattr__(self, "plane", (a, b, c))
        if self.centre_mm is not None:
            if not isinstance(self.centre_mm, tuple) or len(self.centre_mm) != 2:
                raise ValueError(
                    f"tablet centre_mm must be a 2-tuple (x, y), got {self.centre_mm!r}"
                )
            cx = _finite_float(self.centre_mm[0], "centre_mm[0]")
            cy = _finite_float(self.centre_mm[1], "centre_mm[1]")
            object.__setattr__(self, "centre_mm", (cx, cy))
            if self.plane is not None:
                a, b, c = self.plane
                centre_z = a + b * cx + c * cy
                if not (math.isfinite(centre_z) and low <= centre_z <= high):
                    raise ValueError(
                        f"tablet plane z={centre_z:.2f} mm at centre ({cx:.1f}, {cy:.1f}) is "
                        f"outside [{low:g}, {high:g}]"
                    )
                if abs(self.surface_z - centre_z) > _LEVEL_CENTRE_Z_TOL_MM:
                    raise ValueError(
                        f"tablet surface_z={self.surface_z:.2f} mm disagrees with plane "
                        f"z={centre_z:.2f} mm at centre ({cx:.1f}, {cy:.1f})"
                    )

    @property
    def tap_z(self) -> float:
        return self.surface_z - self.press_mm

    @property
    def hover_z(self) -> float:
        return self.surface_z + self.hover_mm

    @property
    def tilt_deg(self) -> float:
        if self.plane is None:
            return 0.0
        _, b, c = self.plane
        return math.degrees(math.atan(math.hypot(b, c)))

    @property
    def slope_factor(self) -> float:
        """Max depth below the plane per mm of distance from a point on it: sqrt(1 + b^2 + c^2)."""
        if self.plane is None:
            return 1.0
        _, b, c = self.plane
        return math.sqrt(1.0 + b * b + c * c)

    def surface_z_at(self, x: float, y: float, slack_mm: float = 0.0) -> float:
        """Tablet surface z (mm) at `(x, y)`, validating against `[self.z_min, 0]`.

        Commanded targets use `slack_mm = 0`. For a pose the arm *reported* (within the arrival
        tolerance `slack_mm` of a valid target) the range widens by the height the plane can
        change over that distance, `slack_mm * hypot(b, c)` (<= 0.09 mm per mm at 5 deg), so a
        lift or the next move from an accepted arrival is not refused.
        """
        if (
            isinstance(x, bool)
            or isinstance(y, bool)
            or not (math.isfinite(x) and math.isfinite(y))
        ):
            raise WorkspaceError(f"tablet target ({x!r}, {y!r}) must be finite numbers (mm)")
        if isinstance(slack_mm, bool) or not math.isfinite(slack_mm) or slack_mm < 0.0:
            raise ValueError(f"slack_mm must be a finite number >= 0, got {slack_mm!r}")
        if self.plane is None:
            return self.surface_z
        a, b, c = self.plane
        z = a + b * x + c * y
        low, high = self.z_min, TABLET_Z_RANGE[1]
        margin = slack_mm * math.hypot(b, c)
        if not (math.isfinite(z) and low - margin <= z <= high + margin):
            raise WorkspaceError(
                f"tablet plane surface z={z:.2f} mm at ({x:.1f}, {y:.1f}) is outside "
                f"[{low:g}, {high:g}]"
            )
        return z

    def tap_z_at(self, x: float, y: float, slack_mm: float = 0.0) -> float:
        """Press height (mm) at `(x, y)` (`slack_mm`: see `surface_z_at`)."""
        return self.surface_z_at(x, y, slack_mm) - self.press_mm

    def hover_z_at(self, x: float, y: float, slack_mm: float = 0.0) -> float:
        """Hover height (mm) at `(x, y)` (`slack_mm`: see `surface_z_at`)."""
        return self.surface_z_at(x, y, slack_mm) + self.hover_mm

    @classmethod
    def from_env(cls, *, z_min: float | None = None) -> TabletSetup | None:
        """Read DOBOT_TABLET_Z (required for taps), DOBOT_PRESS_MM, DOBOT_HOVER_MM, DOBOT_Z_MIN."""
        surface = _env_float("DOBOT_TABLET_Z")
        if surface is None:
            return None
        floor = dobot_z_min() if z_min is None else validate_z_min(z_min)
        defaults = cls(surface_z=surface, z_min=floor)
        press = _env_float("DOBOT_PRESS_MM")
        hover = _env_float("DOBOT_HOVER_MM")
        return cls(
            surface_z=surface,
            press_mm=defaults.press_mm if press is None else press,
            hover_mm=defaults.hover_mm if hover is None else hover,
            z_min=floor,
        )

    @classmethod
    def from_level_file(
        cls,
        path: Path | str,
        *,
        press_mm: float | None = None,
        hover_mm: float | None = None,
        z_min: float | None = None,
    ) -> TabletSetup:
        """Load a fitted tilted plane and probed centre from `tablet_level.json`.

        Precedence for press depth: explicit ``press_mm`` > ``DOBOT_PRESS_MM`` env >
        ``recommended.DOBOT_PRESS_MM`` in the level file > default (1.0 mm).
        Precedence for hover height: explicit ``hover_mm`` > ``DOBOT_HOVER_MM`` env > default.
        The z floor comes from explicit ``z_min`` > ``DOBOT_Z_MIN`` env > default (-80 mm).
        """
        level_path = Path(path)
        try:
            data = json.loads(level_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise ValueError(f"invalid JSON in level file {level_path}: {error}") from error
        if not isinstance(data, dict):
            raise ValueError(f"level file {level_path} must contain a JSON object")

        raw_plane = data.get("plane")
        if not isinstance(raw_plane, dict):
            raise ValueError(f"level file {level_path} is missing a 'plane' object {{a, b, c}}")
        missing = [k for k in ("a", "b", "c") if k not in raw_plane]
        if missing:
            raise ValueError(
                f"level file {level_path} plane is missing key(s): {', '.join(missing)}"
            )
        a = _finite_float(raw_plane["a"], "plane.a")
        b = _finite_float(raw_plane["b"], "plane.b")
        c = _finite_float(raw_plane["c"], "plane.c")
        plane = (a, b, c)

        centre_mm: tuple[float, float] | None = None
        raw_centre = data.get("centre")
        if raw_centre is not None:
            if not isinstance(raw_centre, dict) or "x" not in raw_centre or "y" not in raw_centre:
                raise ValueError(
                    f"level file {level_path} 'centre' must be an object with 'x' and 'y'"
                )
            cx = _finite_float(raw_centre["x"], "centre.x")
            cy = _finite_float(raw_centre["y"], "centre.y")
            centre_mm = (cx, cy)
            surface_z = a + b * cx + c * cy
            if "z" in raw_centre and raw_centre["z"] is not None:
                recorded_z = _finite_float(raw_centre["z"], "centre.z")
                if abs(recorded_z - surface_z) > _LEVEL_CENTRE_Z_TOL_MM:
                    raise ValueError(
                        f"level file {level_path} centre.z={recorded_z:.2f} disagrees with "
                        f"plane({cx:.1f}, {cy:.1f})={surface_z:.2f}"
                    )
        else:
            cx, cy = _DEFAULT_TABLET_CENTRE_MM
            surface_z = a + b * cx + c * cy

        rec_press: float | None = None
        raw_rec = data.get("recommended")
        if raw_rec is not None:
            if not isinstance(raw_rec, dict):
                raise ValueError(f"level file {level_path} 'recommended' must be a JSON object")
            if raw_rec.get("DOBOT_TABLET_Z") is not None:
                recorded_z = _finite_float(raw_rec["DOBOT_TABLET_Z"], "recommended.DOBOT_TABLET_Z")
                if abs(recorded_z - surface_z) > _LEVEL_CENTRE_Z_TOL_MM:
                    ref_x, ref_y = centre_mm if centre_mm is not None else _DEFAULT_TABLET_CENTRE_MM
                    raise ValueError(
                        f"level file {level_path} recommended.DOBOT_TABLET_Z={recorded_z:.2f} "
                        f"disagrees with plane({ref_x:.1f}, {ref_y:.1f})={surface_z:.2f}"
                    )
            if raw_rec.get("DOBOT_PRESS_MM") is not None:
                rec_press = _finite_float(raw_rec["DOBOT_PRESS_MM"], "recommended.DOBOT_PRESS_MM")

        resolved_press = (
            press_mm
            if press_mm is not None
            else (
                env_press
                if (env_press := _env_float("DOBOT_PRESS_MM")) is not None
                else (rec_press if rec_press is not None else 1.0)
            )
        )
        resolved_hover = (
            hover_mm
            if hover_mm is not None
            else (env_hover if (env_hover := _env_float("DOBOT_HOVER_MM")) is not None else 15.0)
        )
        floor = dobot_z_min() if z_min is None else validate_z_min(z_min)
        return cls(
            surface_z=surface_z,
            press_mm=resolved_press,
            hover_mm=resolved_hover,
            z_min=floor,
            plane=plane,
            centre_mm=centre_mm,
            residual_mm=min(_worst_residual(data.get("points")), MAX_PRESS_MM),
        )


def _worst_residual(points: Any) -> float:
    """Largest |residual| (mm) among a level file's points; 0 when there is none to read."""
    worst = 0.0
    for point in points if isinstance(points, list) else []:
        residual = point.get("residual") if isinstance(point, dict) else None
        if isinstance(residual, (int, float)) and not isinstance(residual, bool):
            if math.isfinite(residual):
                worst = max(worst, abs(float(residual)))
    return worst


def tap_waypoints(x: float, y: float, tablet: TabletSetup) -> list[tuple[float, float, float]]:
    """The three moves of one tap: hover above the point, press, lift back to hover."""
    hover_z = tablet.hover_z_at(x, y)
    tap_z = tablet.tap_z_at(x, y)
    return [(x, y, hover_z), (x, y, tap_z), (x, y, hover_z)]


def descent_speed(
    height_mm: float,
    approach: float = DEFAULT_APPROACH_SPEED,
    cruise: float = DEFAULT_Z_SPEED,
    margin_mm: float = DEFAULT_APPROACH_MARGIN_MM,
    decay_mm: float = TAP_APPROACH_DECAY_MM,
    boost: float = 0.0,
) -> float:
    """Speed limit (mm/s) for going down at `height_mm` above the estimated glass.

    `approach + boost` within `margin_mm` of the estimate (and below it), then growing
    exponentially with the height, `approach * exp((height - margin) / decay) + boost`, up to
    `cruise`. `boost` is a small constant added to the whole curve (0 by default: the height
    probe). Never above `cruise`, never below `approach + boost` unless `cruise` is lower.
    """
    if not (math.isfinite(height_mm) and decay_mm > 0.0) or height_mm <= margin_mm:
        return min(approach + boost, cruise)
    # The exponent is capped so a move from far above cannot overflow.
    grown = approach * math.exp(min((height_mm - margin_mm) / decay_mm, 50.0))
    return min(cruise, grown + boost)


def move_time(distance_mm: float, speed: float, acceleration: float) -> float:
    """Seconds one straight move takes from rest to rest (trapezoid, or triangle when short)."""
    if distance_mm <= 0.0:
        return 0.0
    if distance_mm < speed * speed / acceleration:
        return 2.0 * math.sqrt(distance_mm / acceleration)
    return distance_mm / speed + speed / acceleration


def plan_descent(
    top: float,
    bottom: float,
    glass_z: float,
    acceleration: float = DEFAULT_ACCELERATION,
    **limits: float,
) -> list[tuple[float, float]]:
    """Split a vertical move down from `top` to `bottom` (mm) into `(target z, speed)` segments.

    The Dobot takes one speed per move, so each segment runs at the `descent_speed` limit of its
    own lower end: no part of the way is faster than the limit at that height above `glass_z`.
    Break points are the heights where the limit has doubled (and where it reaches the cruise
    speed). `limits` are `descent_speed`'s keyword arguments. Of those break points only the ones
    that save time are kept: every extra segment costs a stop and `SEGMENT_OVERHEAD_S`, which a
    short fast part does not win back. The times are estimates and only choose between plans
    that all respect the limit.
    """

    def limit(z: float) -> float:
        return descent_speed(z - glass_z, **limits)

    slow, cruise = limit(bottom), limit(top)
    breaks = []
    level = slow * 2.0
    while level < cruise:
        breaks.append(level)
        level *= 2.0
    if cruise > slow:
        breaks.append(cruise)
    margin = limits.get("margin_mm", DEFAULT_APPROACH_MARGIN_MM)
    decay = limits.get("decay_mm", TAP_APPROACH_DECAY_MM)
    approach = limits.get("approach", DEFAULT_APPROACH_SPEED)
    boost = limits.get("boost", 0.0)
    # The height where the limit equals each level, highest first, strictly inside the move.
    # Rounded up to the micrometre, so the limit there is the level itself, not a hair below it.
    heights = sorted(
        {
            math.ceil((glass_z + margin + decay * math.log((level - boost) / approach)) * 1000.0)
            / 1000.0
            for level in breaks
            if level - boost > approach
        },
        reverse=True,
    )
    heights = [z for z in heights if bottom + 0.5 < z < top - 0.5][:4]
    best: tuple[float, list[tuple[float, float]]] | None = None
    for mask in range(1 << len(heights)):
        stops = [z for i, z in enumerate(heights) if mask >> i & 1] + [bottom]
        plan = [(z, limit(z)) for z in stops]
        seconds = SEGMENT_OVERHEAD_S * (len(plan) - 1)
        above = top
        for z, speed in plan:
            seconds += move_time(above - z, speed, acceleration)
            above = z
        if best is None or seconds < best[0] - 1e-9:
            best = (seconds, plan)
    assert best is not None  # mask 0 (one segment) always exists
    return best[1]


class Device(Protocol):
    """The calls DobotArm makes. `PydobotDevice` drives the real arm; tests pass a fake."""

    def pose(self) -> tuple[float, ...]: ...  # x, y, z, r, j1, j2, j3, j4
    def move_to(self, x: float, y: float, z: float, r: float) -> None: ...  # queued, no wait
    # Queued like a move, so it applies to the moves sent after it. Real mm/s and mm/s^2.
    def speed(self, velocity: float, acceleration: float) -> None: ...
    def home(self) -> int: ...  # queues the homing routine, returns its queue index
    def queue_index(self) -> int: ...
    def halt(self) -> None: ...  # stop executing and clear the command queue
    def close(self) -> None: ...


@dataclass
class DobotArm:
    """Context manager around one Dobot Magician. Nothing moves until you call a motion method."""

    per_move_speed = True  # `move_to` takes `speed=` (the arm behind DOBOT_URL does not)

    port: str | None = None
    tablet: TabletSetup | None = None
    workspace: Workspace = field(default_factory=Workspace)
    # Real speeds in mm/s (see the comment at DEFAULT_TRAVEL_SPEED) and acceleration in mm/s^2.
    travel_speed: float = DEFAULT_TRAVEL_SPEED  # sideways moves
    z_speed: float = DEFAULT_Z_SPEED  # vertical part of a move, in free air
    approach_speed: float = DEFAULT_APPROACH_SPEED  # going down near the glass, or to no known one
    acceleration: float = DEFAULT_ACCELERATION
    travel_acceleration: float = DEFAULT_TRAVEL_ACCELERATION  # mostly-sideways moves only
    fast: bool = False  # must be True to use a speed or acceleration above SAFE_MAX_SPEED
    approach_margin_mm: float = DEFAULT_APPROACH_MARGIN_MM  # slow zone above the estimated glass
    approach_decay_mm: float = TAP_APPROACH_DECAY_MM  # how fast the limit grows above it
    approach_boost: float = DEFAULT_APPROACH_BOOST  # mm/s added to the descent limit and press
    tolerance_mm: float = 1.0  # a move has arrived when the pose is this close to the target
    move_timeout_s: float = 30.0
    home_timeout_s: float = 90.0
    press_s: float = 0.2  # dwell at the bottom of a tap so the touchscreen registers it
    settle_s: float = 0.5  # the arm is at rest once the pose has not changed for this long
    open_device: Callable[[str], Device] | None = None
    sleep: Callable[[float], None] = time.sleep
    clock: Callable[[], float] = time.monotonic

    def __post_init__(self) -> None:
        for name in ("travel_speed", "z_speed", "approach_speed", "acceleration"):
            self._check_speed(getattr(self, name), name)
        self._check_acceleration(self.travel_acceleration, "travel_acceleration")
        if self.travel_acceleration < self.acceleration:
            raise ValueError(
                f"travel_acceleration {self.travel_acceleration} must not be below acceleration "
                f"{self.acceleration}"
            )
        if self.approach_speed > min(self.z_speed, self.travel_speed):
            raise ValueError(
                f"approach_speed {self.approach_speed} must not be above z_speed {self.z_speed} "
                f"or travel_speed {self.travel_speed}"
            )
        if not 0.0 <= self.approach_margin_mm <= MAX_HOVER_MM:
            raise ValueError(f"approach margin {self.approach_margin_mm} mm is not in [0, 60]")
        if not 0.5 <= self.approach_decay_mm <= MAX_HOVER_MM:
            raise ValueError(f"approach decay {self.approach_decay_mm} mm is not in [0.5, 60]")
        boost = self.approach_boost
        if isinstance(boost, bool) or not 0.0 <= boost <= MAX_APPROACH_BOOST:  # NaN fails too
            raise ValueError(
                f"approach boost {boost} mm/s is not in [0, {MAX_APPROACH_BOOST:g}]: it must stay "
                "a small constant on top of the approach speed (DOBOT_APPROACH_BOOST)"
            )
        if self.approach_speed + boost > min(self.z_speed, self.travel_speed):
            raise ValueError(
                f"approach_speed + approach_boost {self.approach_speed + boost:g} must not be "
                f"above z_speed {self.z_speed} or travel_speed {self.travel_speed}"
            )
        self._check_speed(self.approach_speed + boost, "approach_speed + approach_boost")
        # The (speed, acceleration) the arm was last told; None = unknown.
        self._speed_now: tuple[float, float] | None = None
        if self.tablet is not None:
            if self.tablet.tap_z < self.workspace.z[0]:
                raise ValueError(f"tap z {self.tablet.tap_z} is below the workspace floor")
            if self.tablet.hover_z > self.workspace.z[1]:
                raise ValueError(f"hover z {self.tablet.hover_z} is above the workspace top")
        self._device: Device | None = None
        self._r = 0.0
        self._sent_motion = False  # the stop path lifts only if this session moved the arm
        self.last_stop_error: str | None = None
        # Set by an ArmPositionError: from then on only straight lifts, until home().
        self.position_suspect = False
        # Seconds per phase of the last tap (to_hover, press, lift), for the trial log.
        self.last_tap_timing: dict[str, float] = {}

    @classmethod
    def from_config(cls, **overrides: Any) -> DobotArm:
        """Port from DOBOT_PORT, z floor from DOBOT_Z_MIN, tablet from DOBOT_TABLET_Z etc."""
        if "port" not in overrides:
            overrides["port"] = _require_port()
        if "workspace" not in overrides:
            overrides["workspace"] = Workspace.from_env()
        if "tablet" not in overrides:
            overrides["tablet"] = TabletSetup.from_env()
        if "fast" not in overrides and (config.get("DOBOT_FAST") or "").lower() in ("1", "true"):
            overrides["fast"] = True
        # Speeds are checked by _check_speed, the descent shape by __post_init__'s ranges.
        for name, key in (*_SPEED_ENV.items(), *_DESCENT_ENV.items()):
            value = _env_float(key)
            if name not in overrides and value is not None:
                overrides[name] = value
        return cls(**overrides)

    # -- connection -------------------------------------------------------------------------

    def __enter__(self) -> DobotArm:
        port = self.port or _require_port()
        opener = self.open_device or PydobotDevice
        device = opener(port)
        try:
            # The slowest speed first; every move then sets its own (`_set_speed`).
            device.speed(self.approach_speed, self.acceleration)
            self._speed_now = (self.approach_speed, self.acceleration)
            self._r = _to_pose(device.pose()).r  # keep the tool rotation as found
        except BaseException:
            device.close()
            raise
        self._device = device
        self._sent_motion = False
        self.last_stop_error = None
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        try:
            self.stop(halt=exc_type is not None)
        except Exception as stop_error:
            if exc_type is None:
                raise
            print(f"dobot: stop path failed ({stop_error!r})", file=sys.stderr)
        return False

    def stop(self, *, halt: bool = True) -> None:
        """Halt queued motion, lift the stylus to hover height, close the port. Safe to repeat.

        Halting clears the queue but lets the move in progress finish, so the lift is decided
        only once the arm is at rest. Nothing is lifted if this session sent no motion command:
        then the stylus is where someone put it by hand (e.g. on the glass to measure z).
        """
        self.last_stop_error = None
        if self._device is None:
            return
        try:
            try:
                self._restore_link(self._device)
            except DobotError as error:  # the port is gone: nothing can lift the stylus
                self.last_stop_error = f"not lifting to hover: {error}"
                print(f"dobot: {self.last_stop_error}", file=sys.stderr)
                return  # (the finally still closes the dead port)
            if halt:
                self._device.halt()
                self._speed_now = None  # the halt may have dropped a queued speed change
            if self._sent_motion:
                try:
                    if halt:
                        self._wait_until_still(
                            self.move_timeout_s, "arm did not come to rest", self.settle_s
                        )
                    self._lift_to_hover()
                except (DobotError, WorkspaceError) as error:
                    self.last_stop_error = f"not lifting to hover: {error}"
                    print(f"dobot: {self.last_stop_error}", file=sys.stderr)
                    # A lift that was queued but timed out must not run after we close the port
                    # (e.g. once someone clears an alarm in DobotStudio): clear the queue.
                    try:
                        self._device.halt()
                    except Exception as halt_error:
                        self.last_stop_error = (
                            f"{self.last_stop_error}; clearing the queue failed: {halt_error!r}"
                        )
                        print(f"dobot: clearing the queue failed: {halt_error!r}", file=sys.stderr)
        except Exception as error:
            self.last_stop_error = f"stop failed: {error}"
            raise
        finally:
            device, self._device = self._device, None
            try:
                device.close()
            except Exception as close_error:
                if self.last_stop_error is None:
                    self.last_stop_error = f"close failed: {close_error}"
                raise

    # -- reading ----------------------------------------------------------------------------

    def pose(self) -> Pose:
        """Current tool pose: x, y, z in mm and r in degrees."""
        return _to_pose(self._connected().pose())

    @property
    def z_floor(self) -> float:
        return self.tablet.tap_z if self.tablet else UNCALIBRATED_Z_FLOOR

    def z_floor_at(self, x: float, y: float, slack_mm: float = 0.0) -> float:
        """Lowest allowed z (mm) at `(x, y)` (follows the tilted tablet plane when configured).

        `slack_mm` > 0 only for (x, y) the arm reported, never for a commanded target.
        """
        return self.tablet.tap_z_at(x, y, slack_mm) if self.tablet else UNCALIBRATED_Z_FLOOR

    def check(self, x: float, y: float, z: float) -> None:
        """Raise WorkspaceError if (x, y, z) mm is not an allowed target."""
        self.workspace.check(x, y, z, self.z_floor_at(x, y))

    # -- motion -----------------------------------------------------------------------------

    def move_to(self, x: float, y: float, z: float, speed: float | None = None) -> Pose:
        """Straight-line move to (x, y, z) mm, keeping r fixed. Waits until it arrives.

        The speed follows the kind of move (`_plan_move`): sideways at `travel_speed`, up at
        `z_speed`, down no faster than `descent_speed` allows above the tablet, which can split a
        long way straight down into a fast part and a slow one. `speed` (mm/s) overrides that for
        a caller with its own estimate of the glass height, such as the height probe.
        """
        self.check(x, y, z)
        if speed is not None:
            self._check_speed(speed, "speed")
        pose = self._start_pose()
        if self.position_suspect and math.hypot(x - pose.x, y - pose.y) > self.tolerance_mm:
            raise ArmPositionError(f"refusing a sideways move: {REHOME_ADVICE}")
        if self.position_suspect and z < pose.z - SUSPECT_DESCENT_SLACK_MM:
            # A wrong position model could put the glass anywhere below: only lift until homed.
            raise ArmPositionError(f"refusing a descent: {REHOME_ADVICE}")
        for target_z, segment_speed in self._plan_move(pose, x, y, z, speed):
            self.check(x, y, target_z)
            self._check_descent_speed(pose, (x, y, target_z), segment_speed, speed is not None)
            # Mostly sideways (a hop between taps): the travel acceleration. Anything steeper,
            # the press and every descent onto the glass included, keeps the gentle one.
            sideways = math.hypot(x - pose.x, y - pose.y)
            steep = sideways <= abs(pose.z - target_z)
            self._set_speed(segment_speed, self.acceleration if steep else self.travel_acceleration)
            self._send_move(x, y, target_z)
            # The pose read before sending is the path's start: a sample taken after dispatch
            # could already be off the line and would then redefine it.
            pose = self._wait_until_at((x, y, target_z), self.move_timeout_s, start=pose)
        return pose

    def tap(self, x: float, y: float) -> None:
        """Hover above (x, y) mm, press the stylus onto the tablet, lift back to hover."""
        if self.tablet is None:
            raise DobotError("no tablet height: measure it and set DOBOT_TABLET_Z (docs/DOBOT.md)")
        waypoints = tap_waypoints(x, y, self.tablet)
        for point in waypoints:
            self.check(*point)  # all of them before anything moves
        self.last_tap_timing = {}
        started = self.clock()
        self._lift_to_hover()
        hover, press, lift = waypoints
        self.move_to(*hover)
        at_hover = self.clock()
        bottom = self.move_to(*press)
        arrived = self.clock()
        # "Arrived" means within tolerance_mm of the bottom, so the arm may still be finishing
        # the press: the dwell starts when it has had time to stop (at most sqrt(2 d / a)). With
        # fast serial the pose is read every few tens of ms, and without this the press_s dwell
        # could be spent mostly still moving down.
        still_moving_s = math.sqrt(
            2.0 * _distance(bottom, Pose(*press, bottom.r)) / self.acceleration
        )
        # The lift's speed is queued inside the dwell, so its serial round trip is not extra
        # time on the glass (a long press selects text).
        self._set_speed(self.z_speed)
        self.sleep(max(0.0, self.press_s + still_moving_s - (self.clock() - arrived)))
        pressed = self.clock()
        self.move_to(*lift)
        self.last_tap_timing = {
            "to_hover": at_hover - started,
            "press": pressed - at_hover,
            "lift": self.clock() - pressed,
        }

    def recover(self) -> Pose:
        """After a failed move: clear queued motion, wait until the arm is at rest, lift to hover.

        The port stays open, so a caller may try again (`run_tap_bench.py --tap-retries`). Raises
        DobotError if the arm does not settle, cannot lift, or rests outside the workspace: then
        stop, do not retry.
        """
        if self.tablet is None:
            raise DobotError("no tablet height: measure it and set DOBOT_TABLET_Z (docs/DOBOT.md)")
        device = self._connected()
        self._restore_link(device)  # a dropped USB link: reopen it first (raises if it can't)
        # An alarm (red LED, e.g. a target past a joint limit) blocks every later move, the lift
        # included, until it is cleared: before the halt, and again after it in case the stopped
        # move raised it once more. Test fakes have no alarms, hence the getattr.
        clear_alarms = getattr(device, "clear_alarms", None)
        if clear_alarms is not None:
            clear_alarms()
        device.halt()
        self._speed_now = None  # the halt may have dropped a queued speed change
        if clear_alarms is not None:
            clear_alarms()
        self._wait_until_still(self.move_timeout_s, "arm did not come to rest", self.settle_s)
        try:
            self._lift_to_hover()
        except DobotError:
            try:
                device.halt()  # clear a timed-out recovery lift so it cannot run later
            except Exception:
                pass
            raise
        return self._start_pose()

    def approach(self, x: float, y: float, gap_mm: float = APPROACH_GAP_MM) -> Pose:
        """Stop `gap_mm` above the measured surface at (x, y), so a person can check DOBOT_TABLET_Z.

        A wrong tablet height is the one mistake the workspace check cannot catch. Look before the
        first tap after (re-)measuring: the stylus should hang just above the glass, not touch it.
        """
        if self.tablet is None:
            raise DobotError("no tablet height: measure it and set DOBOT_TABLET_Z (docs/DOBOT.md)")
        if not 0.0 < gap_mm < self.tablet.hover_mm:
            raise ValueError(f"gap {gap_mm} mm must be in (0, {self.tablet.hover_mm})")
        surface_z = self.tablet.surface_z_at(x, y)
        hover_z = self.tablet.hover_z_at(x, y)
        above = (x, y, surface_z + gap_mm)
        for point in ((x, y, hover_z), above):
            self.check(*point)
        self._lift_to_hover()
        self.move_to(x, y, hover_z)
        return self.move_to(*above)

    def home(self) -> Pose:
        """Run the Magician's homing routine (big, firmware-planned motion; not box-checked)."""
        device = self._connected()
        self._sent_motion = True
        expected = device.home() & 0xFFFFFFFF
        deadline = self.clock() + self.home_timeout_s
        while (device.queue_index() & 0xFFFFFFFF) < expected:
            self._wait_or_fail(deadline, "homing did not finish")
        rest = self._wait_until_still(deadline - self.clock(), "homing did not settle", 1.0)
        self._r = rest.r
        self.position_suspect = False  # homed: the position model is right again
        return rest

    # -- internals --------------------------------------------------------------------------

    def _connected(self) -> Device:
        if self._device is None:
            raise DobotError("not connected: use `with DobotArm(...) as arm:`")
        return self._device

    def _start_pose(self) -> Pose:
        """The current pose, if it is inside the workspace (else a move could cut through it).

        The box is strict. Only the z floor allows the arrival tolerance: a tap presses to exactly
        the floor, and the arm may report a hair below it before the lift. On a tilted plane a pose
        within `tolerance_mm` of the press point can sit up to `tolerance_mm * slope_factor` below
        the floor at its own (x, y), so the allowance scales with the slope (at most +0.4 %).
        """
        start = self.pose()
        try:
            floor = self.z_floor_at(start.x, start.y, self.tolerance_mm)
            slope = self.tablet.slope_factor if self.tablet else 1.0
            self.workspace.check(start.x, start.y, start.z, floor - self.tolerance_mm * slope)
        except WorkspaceError as error:
            self.position_suspect = True
            raise ArmPositionError(
                f"start pose {_fmt(start)} is outside the workspace ({error}). Home the arm "
                "(scripts/dobot_check.py --home) or move it by hand into the box first."
            ) from error
        return start

    def _lift_to_hover(self) -> None:
        """If the stylus is below hover height, lift it straight up (x and y unchanged).

        Only the lift's target is checked, not the current z: if the stylus is pressed in deeper
        than it should be, going straight up is exactly what is needed. x and y must be inside the
        box, so the vertical line between the two points is too.
        """
        if self.tablet is None:
            return
        now = self.pose()
        # (now.x, now.y) is a reported pose, so the plane gets the arrival tolerance as slack.
        hover_z = self.tablet.hover_z_at(now.x, now.y, self.tolerance_mm)
        if now.z >= hover_z - self.tolerance_mm:
            return
        floor = self.z_floor_at(now.x, now.y, self.tolerance_mm)
        self.workspace.check(now.x, now.y, hover_z, floor)
        self._set_speed(self.z_speed)
        self._send_move(now.x, now.y, hover_z)
        self._wait_until_at((now.x, now.y, hover_z), self.move_timeout_s, start=now)

    def _check_descent_speed(
        self, start: Pose, end: tuple[float, float, float], speed: float, by_caller: bool
    ) -> None:
        """Refuse a segment going down faster than `descent_speed` allows at its end height.

        Independent of the planner: within the slow zone (approach margin + the level file's
        worst residual above the estimated glass) and below it, the vertical part of the speed
        is never above `approach_speed + approach_boost`. A faster caller `speed=` is a
        ValueError (the height probe's own speeds are slower); the planner breaking it is a
        DobotError (a bug).
        With no tablet height there is no glass to measure from: the planner then goes down at
        `approach_speed`, and a caller's `speed=` is its own estimate (the height probe's).
        """
        x, y, z = end
        drop = start.z - z
        if self.tablet is None or drop <= 0.01:
            return
        path = math.dist((start.x, start.y, start.z), end)
        vertical = speed * drop / path
        height = z - self.tablet.surface_z_at(x, y)
        limit = descent_speed(height, **self._descent_limits())
        if vertical > limit + 1e-6:
            message = (
                f"refusing to go down at {vertical:.2f} mm/s ending {height:.2f} mm above the "
                f"glass: the limit there is {limit:.2f} mm/s "
                f"(approach_speed {self.approach_speed:g})"
            )
            raise ValueError(message) if by_caller else DobotError(message)

    def _restore_link(self, device: Device) -> None:
        """Reopen the port if the device reports its USB link dropped (`LinkLost`). No motion."""
        reconnect = getattr(device, "reconnect", None)
        if reconnect is None or not getattr(device, "link_lost", False):
            return
        self._speed_now = None  # the reopened arm has the slow start speed, not ours
        reconnect()

    def _check_speed(self, value: float, name: str) -> None:
        if isinstance(value, bool) or not (math.isfinite(value) and 0 < value <= HARD_MAX_SPEED):
            raise ValueError(f"{name} {value} must be in (0, {HARD_MAX_SPEED:g}]")
        if value > SAFE_MAX_SPEED and not self.fast:
            raise ValueError(f"{name} {value} > {SAFE_MAX_SPEED:g} needs fast=True (opt-in)")

    def _descent_limits(self) -> dict[str, float]:
        """`descent_speed`'s arguments for this arm and tablet."""
        residual = self.tablet.residual_mm if self.tablet else 0.0
        return {
            "approach": self.approach_speed,
            "cruise": self.z_speed,
            "margin_mm": self.approach_margin_mm + residual,
            "decay_mm": self.approach_decay_mm,
            "boost": self.approach_boost,
        }

    def _plan_move(
        self, start: Pose, x: float, y: float, z: float, speed: float | None
    ) -> list[tuple[float, float]]:
        """The `(target z, speed)` segments of a move from `start` to (x, y, z).

        The Dobot has one speed for the whole straight line, so it is chosen such that the
        sideways part is no faster than `travel_speed` and the vertical part no faster than its
        limit: `z_speed` going up, and going down the `descent_speed` at the end height above the
        tablet at (x, y). With no tablet height the limit for going down is `approach_speed` all
        the way. Only a move straight down is split (`plan_descent`).
        """
        if speed is not None:
            return [(z, speed)]
        sideways = math.hypot(x - start.x, y - start.y)
        drop = start.z - z
        if abs(drop) <= 0.01:
            return [(z, self.travel_speed)]
        if drop < 0.0:
            z_limit = self.z_speed
        elif self.tablet is None:
            z_limit = self.approach_speed
        else:
            glass_z = self.tablet.surface_z_at(x, y)
            limits = self._descent_limits()
            if sideways <= self.tolerance_mm:
                return plan_descent(start.z, z, glass_z, self.acceleration, **limits)
            z_limit = descent_speed(z - glass_z, **limits)
        along = math.hypot(sideways, drop) / abs(drop)  # path length per mm of height
        return [(z, min(self.travel_speed, z_limit * along))]

    def _check_acceleration(self, value: float, name: str) -> None:
        if isinstance(value, bool) or not (
            math.isfinite(value) and 0 < value <= HARD_MAX_ACCELERATION
        ):
            raise ValueError(f"{name} {value} must be in (0, {HARD_MAX_ACCELERATION:g}]")
        if value > SAFE_MAX_ACCELERATION and not self.fast:
            raise ValueError(f"{name} {value} > {SAFE_MAX_ACCELERATION:g} needs fast=True (opt-in)")

    def _set_speed(self, speed: float, acceleration: float | None = None) -> None:
        """Tell the arm the speed (and acceleration) for the moves sent next, unless it has it."""
        accel = self.acceleration if acceleration is None else acceleration
        now = self._speed_now
        if now is None or abs(speed - now[0]) > 1e-6 or abs(accel - now[1]) > 1e-6:
            self._speed_now = None  # unknown until the device has taken it
            self._connected().speed(speed, accel)
            self._speed_now = (speed, accel)

    def _send_move(self, x: float, y: float, z: float) -> None:
        self._sent_motion = True  # before sending: Ctrl+C mid-send may still have queued it
        self._connected().move_to(x, y, z, self._r)

    def _wait_until_still(self, timeout_s: float, message: str, still_s: float) -> Pose:
        """Wait until the pose stays within 0.1 mm of one spot for `still_s`; return it."""
        deadline = self.clock() + timeout_s
        now = anchor = self.pose()
        still_since = self.clock()
        while self.clock() - still_since < still_s:
            self._wait_or_fail(deadline, message)
            now = self.pose()
            if _distance(now, anchor) > 0.1:
                anchor, still_since = now, self.clock()
        return now

    def _wait_until_at(
        self, target: tuple[float, float, float], timeout_s: float, start: Pose | None = None
    ) -> Pose:
        """Wait until the arm is at `target`, which `_send_move` has just been sent.

        `start` is the pose read before sending: the off-path check measures against the line
        from there. Without it the first pose read here stands in (after dispatch, less strict).
        "Nothing has moved" (for the resend) is judged from the first pose read here instead: the
        previous move may still have settled a little between that read and the dispatch.

        Now and then the arm never executes a move (about 2 in 100 probe steps on the bench: no
        alarm, the pose sits exactly where it was). So if nothing has moved `RESEND_AFTER_S` after
        sending, the same target is sent once more. It is an absolute position, so a first command
        that was only late does no harm.
        """
        sent_at = self.clock()
        deadline = sent_at + timeout_s
        settled = self.pose()  # where the arm sat once the move was sent
        if start is None:
            start = settled
        resent = False
        while True:
            now = self.pose()
            if _distance(now, Pose(*target, now.r)) <= self.tolerance_mm:
                return now
            off = _off_segment(now, start, target)
            if off > OFF_PATH_MM:
                self.position_suspect = True
                raise ArmPositionError(
                    f"the arm is at {_fmt(now)}, {off:.1f} mm off its path from {_fmt(start)} to "
                    f"{target}: {REHOME_ADVICE}"
                )
            if (
                not resent
                and self.clock() - sent_at > RESEND_AFTER_S
                and _distance(now, settled) <= 0.1
            ):
                resent = True
                print(f"dobot: no motion {RESEND_AFTER_S:g} s after a move: sending it again")
                self._send_move(*target)
            if self.clock() > deadline:
                self.position_suspect = True
                raise ArmPositionError(
                    f"arm did not reach {target} (at {_fmt(now)}): alarm, unreachable target, "
                    f"dropped packet or {REHOME_ADVICE}. Check the LED; clear alarms in "
                    "DobotStudio."
                )
            self.sleep(0.05)

    def _wait_or_fail(self, deadline: float, message: str) -> None:
        if self.clock() > deadline:
            raise DobotError(message)
        self.sleep(0.05)


def _guard_link(method: Callable[..., Any]) -> Callable[..., Any]:
    """Turn the OSError of a dead port (pyserial's SerialException is one) into LinkLost."""

    def guarded(self: PydobotDevice, *args: Any) -> Any:
        try:
            return method(self, *args)
        except OSError as error:
            self.link_lost = True
            stamp = time.strftime("%Y-%m-%d %H:%M:%S")
            print(f"dobot: {stamp} USB link to the Dobot dropped ({error!r})", file=sys.stderr)
            raise LinkLost(f"USB link to the Dobot dropped ({error})") from error

    guarded.__name__ = method.__name__
    guarded.__doc__ = method.__doc__
    return guarded


class PydobotDevice:
    """`Device` on top of pydobot 1.3.2 (`pip install --no-deps pydobot`, keep pyserial 3.5).

    A port that dies under us (USB dropped: OSError / SerialException) raises LinkLost and sets
    `link_lost`; `reconnect()` then reopens the same port the same way.
    """

    def __init__(self, port: str, fast_serial: bool | None = None) -> None:
        """Open the arm on `port`. `fast_serial` None: DOBOT_FAST_SERIAL decides (default on)."""
        self.port = port
        self.fast_serial = fast_serial_enabled() if fast_serial is None else fast_serial
        self.link_lost = False
        self._dobot = self._open()

    def _open(self) -> Any:
        try:
            import serial
            from pydobot import Dobot
        except ImportError as error:
            raise ImportError(
                "pydobot is missing: pip install --no-deps pydobot (see docs/DOBOT.md)"
            ) from error
        # Not Dobot(port): its __init__ starts the queue before clearing it (so commands left in
        # the arm's queue could run) and queues fast speeds. Same fields, safer order instead.
        dobot = Dobot.__new__(Dobot)
        dobot._on, dobot.verbose, dobot.lock = True, False, threading.Lock()
        # 8N1, as pydobot opens it. pydobot never blocks on a read (it sleeps, then takes what is
        # there), so the short read timeout only matters to FastSerial.
        timeout = SERIAL_READ_POLL_S if self.fast_serial else None
        dobot.ser = serial.Serial(self.port, baudrate=115200, timeout=timeout)
        if self.fast_serial:  # every command, pydobot's own included, now goes through FastSerial
            dobot._send_command = FastSerial(dobot.ser, dobot.lock).send_command
        try:
            start_quietly(dobot, DEFAULT_APPROACH_SPEED, DEFAULT_ACCELERATION)
        except BaseException:
            dobot.ser.close()
            raise
        return dobot

    def reconnect(
        self,
        timeout_s: float = RECONNECT_TIMEOUT_S,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Close the dead port, wait for it to come back, reopen it (queue cleared, slow speed).

        Nothing moves. Raises DobotError if the port is not back within `timeout_s`.
        """
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        print(f"dobot: {stamp} reopening {self.port} (up to {timeout_s:g} s)", file=sys.stderr)
        try:
            self._close_port()
        except Exception:
            pass  # the handle is dead: closing it may fail too
        deadline = clock() + timeout_s
        while True:
            try:
                self._dobot = self._open()
                break
            except (OSError, DobotError) as error:  # not back yet, or not answering yet
                if clock() > deadline:
                    raise DobotError(
                        f"USB link to the Dobot dropped; check the cable/hub ({self.port} did not "
                        f"come back in {timeout_s:g} s: {error})"
                    ) from error
            sleep(RECONNECT_POLL_S)
        self.link_lost = False
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        print(f"dobot: {stamp} {self.port} reopened", file=sys.stderr)

    @_guard_link
    def pose(self) -> tuple[float, ...]:
        return self._dobot.pose()

    @_guard_link
    def move_to(self, x: float, y: float, z: float, r: float) -> None:
        # Not pydobot's `move_to`: its checksum is wrong for about 2 targets in 256, and the arm
        # drops such a move without a word (seen on the bench: the same target failed every time,
        # e.g. z = -32.5 at the tablet centre). `send_raw` sets the right one. Queued, no wait:
        # DobotArm polls the pose instead.
        params = struct.pack("<Bffff", PTP_MOVL_XYZ, x, y, z, r)
        send_raw(self._dobot, PTP_CMD_ID, ctrl=0x03, params=params)

    @_guard_link
    def speed(self, velocity: float, acceleration: float) -> None:
        """Queue the Cartesian speed (real mm/s, mm/s^2) for the moves sent after this.

        Not pydobot's `speed()`: that also sets the ratio, to the same number. The arm must
        answer with a queue index. A speed change that got lost would leave the last, maybe
        faster, speed in force for a move down, so that is an error and nothing more is sent.
        """
        _set_coordinate_speed(self._dobot, velocity, acceleration)

    @_guard_link
    def home(self) -> int:
        params = struct.pack("<I", 0)  # reserved
        return _queue_index(send_raw(self._dobot, HOME_CMD_ID, ctrl=0x03, params=params))

    @_guard_link
    def queue_index(self) -> int:
        return self._dobot._get_queued_cmd_current_index()

    @_guard_link
    def halt(self) -> None:
        # Ctrl+C inside pydobot's _send_command leaves its lock held (it has no try/finally) and
        # a half-read reply in the buffer. Only this thread uses the lock, so free it and flush.
        if self._dobot.lock.locked():
            self._dobot.lock.release()
        self._dobot.ser.reset_input_buffer()
        send_raw(self._dobot, FORCE_STOP_CMD_ID, ctrl=0x01)  # stops the move in progress too
        self._dobot._set_queued_cmd_clear()
        self._dobot._set_queued_cmd_start_exec()  # so the lift-to-hover move can still run

    @_guard_link
    def clear_alarms(self) -> None:
        """Clear the arm's alarms (red LED), as DobotStudio's button does. Nothing moves."""
        send_raw(self._dobot, ALARMS_CMD_ID, ctrl=0x01)  # write = ClearAllAlarmsState

    def close(self) -> None:
        try:
            self._close_port()
        except OSError:
            if not self.link_lost:  # a dead port cannot be closed cleanly: nothing to report
                raise

    def _close_port(self) -> None:
        if self._dobot.lock.locked():
            self._dobot.lock.release()
        self._dobot.close()


def start_quietly(dobot: Any, velocity: float, acceleration: float) -> None:
    """Bring a freshly opened pydobot `Dobot` up without running anything left in its queue.

    Stop the queue, clear it, queue slow speeds (pydobot's setters are queued commands), and only
    then start it, so the first thing the arm executes is the slow speed. `velocity` and
    `acceleration` are real mm/s and mm/s^2 (`coordinate_params`); the ratio is set once, here.
    """
    dobot._set_queued_cmd_stop_exec()
    dobot._set_queued_cmd_clear()
    j = JOINT_SPEED
    dobot._set_ptp_joint_params(j, j, j, j, j, j, j, j)
    dobot._set_ptp_common_params(PTP_RATIO_PERCENT, PTP_RATIO_PERCENT)
    _set_coordinate_speed(dobot, velocity, acceleration)
    dobot._set_queued_cmd_start_exec()
    dobot._get_pose()  # proves the arm answers


def coordinate_params(velocity: float, acceleration: float) -> bytes:
    """SetPTPCoordinateParams payload for a real tool speed (mm/s) and acceleration (mm/s^2).

    The arm multiplies these values by the PTP ratio, which stays at PTP_RATIO_PERCENT, so they
    are divided by it here. The four floats are xyz velocity, r velocity, xyz and r acceleration.
    """
    scale = 100.0 / PTP_RATIO_PERCENT
    v, a = velocity * scale, acceleration * scale
    return struct.pack("<4f", v, v, a, a)


def _set_coordinate_speed(dobot: Any, velocity: float, acceleration: float) -> None:
    """Queue the speed and insist on the arm's answer; ask once more if none came (same value)."""
    params = coordinate_params(velocity, acceleration)
    for _ in range(2):
        reply = send_raw(dobot, PTP_COORDINATE_PARAMS_ID, ctrl=0x03, params=params)
        if reply is not None and reply.id == PTP_COORDINATE_PARAMS_ID and len(reply.params) >= 8:
            return
    raise DobotError(
        f"the Dobot did not confirm the speed {velocity:g} mm/s, so the last one may still be "
        "in force. Not moving on."
    )


def send_raw(dobot: Any, cmd_id: int, ctrl: int, params: bytes = b"") -> Any:
    """Send one Dobot protocol packet through pydobot (ctrl 0x01 = write, 0x03 = write + queued).

    The checksum is set here. pydobot's own (`% 255`) is wrong when the payload bytes sum to 0 or
    1 modulo 256, and the Dobot drops such a packet without a word: with a fixed payload, like a
    speed, that would be every time.
    """
    from pydobot.message import Message

    msg = Message()
    msg.id = cmd_id
    msg.ctrl = ctrl
    msg.params = bytearray(params)
    msg.len = 2 + len(params)
    msg.checksum = -(cmd_id + ctrl + sum(params)) % 256
    return dobot._send_command(msg)


def fast_serial_enabled() -> bool:
    """DOBOT_FAST_SERIAL: our transport unless it is 0/false/no/off (then pydobot's own)."""
    raw = (config.get("DOBOT_FAST_SERIAL") or "").strip().lower()
    return raw not in ("0", "false", "no", "off")


def encode_packet(cmd_id: int, ctrl: int, params: bytes = b"") -> bytes:
    """One Dobot protocol packet: AA AA, len (= 2 + params), id, ctrl, params, checksum."""
    params = bytes(params)
    checksum = -(cmd_id + ctrl + sum(params)) % 256
    return bytes([0xAA, 0xAA, 2 + len(params), cmd_id, ctrl]) + params + bytes([checksum])


@dataclass(frozen=True)
class Reply:
    """A checked reply packet: the fields of pydobot's Message that its callers and ours read."""

    id: int
    ctrl: int
    params: bytes


def take_reply(buffer: bytearray, cmd_id: int) -> Reply | None:
    """Remove and return the first well-formed reply to `cmd_id` from `buffer`, or None.

    Bytes before a header are dropped, and so are frames with a bad checksum or another id (a
    late reply to an earlier command). An incomplete frame stays in `buffer` for the next read.
    """
    while True:
        start = buffer.find(b"\xaa\xaa")
        if start < 0:
            keep = 1 if buffer[-1:] == b"\xaa" else 0  # half of a header
            del buffer[: len(buffer) - keep]
            return None
        del buffer[:start]
        if len(buffer) < 3:
            return None
        length = buffer[2]
        if not 2 <= length <= MAX_REPLY_LEN:
            del buffer[:1]  # not a real header: look further on
            continue
        end = 3 + length + 1
        if len(buffer) < end:
            return None
        frame = bytes(buffer[:end])
        if sum(frame[3:]) % 256 != 0:  # id + ctrl + params + checksum
            del buffer[:1]
            continue
        del buffer[:end]
        if frame[3] == cmd_id:
            return Reply(frame[3], frame[4], frame[5:-1])


class FastSerial:
    """Request/reply over the Dobot's serial port, standing in for pydobot's `_send_command`.

    Flush stale input, write the packet, read until a framed reply with a good checksum and the
    same id arrives, or `timeout_s` passes. No fixed sleeps. A read (ctrl bit 0 clear: pose,
    queue index, alarms) is asked once more, then raises DobotError. A write gets one try and
    returns None without a reply, as pydobot could, so nothing is ever queued twice here: its
    caller decides (a speed change is asked once more, then stops the run, as before).
    """

    def __init__(
        self,
        ser: Any,
        lock: Any,
        timeout_s: float = SERIAL_REPLY_TIMEOUT_S,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.ser = ser
        self.lock = lock  # pydobot's lock: PydobotDevice.halt and close see the same one
        self.timeout_s = timeout_s
        self.clock = clock
        self.sleep = sleep

    def send_command(self, msg: Any, wait: bool = False) -> Reply | None:
        cmd_id, ctrl = _plain_int(msg.id), _plain_int(msg.ctrl)
        packet = encode_packet(cmd_id, ctrl, bytes(msg.params))
        is_read = not ctrl & 0x01
        reply = None
        for _ in range(2 if is_read else 1):
            with self.lock:  # released on Ctrl+C too
                self.ser.reset_input_buffer()
                self.ser.write(packet)
                reply = self._read_reply(cmd_id)
            if reply is not None:
                break
        if reply is None:
            if is_read:
                raise DobotError(
                    f"no reply from the Dobot to command {cmd_id} (is it powered on and on this "
                    "port? DOBOT_FAST_SERIAL=0 in .env goes back to pydobot's transport)"
                )
            return None
        if wait and len(reply.params) >= 4:  # pydobot's wait=True: until it is the current one
            expected = struct.unpack_from("<I", reply.params, 0)[0]
            deadline = self.clock() + QUEUE_WAIT_TIMEOUT_S
            while self._current_index() != expected:
                if self.clock() > deadline:
                    raise DobotError(
                        f"the Dobot did not reach queued command {expected} within "
                        f"{QUEUE_WAIT_TIMEOUT_S:g} s (alarm, or the queue is stopped)"
                    )
                self.sleep(0.05)
        return reply

    def _current_index(self) -> int:
        reply = self.send_command(_Packet(QUEUE_INDEX_CMD_ID, 0x00, b""))
        assert reply is not None  # a read raises instead
        return struct.unpack_from("<I", reply.params, 0)[0]

    def _read_reply(self, cmd_id: int) -> Reply | None:
        deadline = self.clock() + self.timeout_s
        buffer = bytearray()
        while True:
            chunk = self.ser.read(self.ser.in_waiting or 1)  # waits SERIAL_READ_POLL_S at most
            if chunk:
                buffer += chunk
                reply = take_reply(buffer, cmd_id)
                if reply is not None:
                    return reply
            if self.clock() > deadline:
                return None


class _Packet(NamedTuple):
    id: int
    ctrl: int
    params: bytes


def _plain_int(value: Any) -> int:
    """pydobot's ids and ctrl values are enums in its own commands, ints in ours."""
    return int(getattr(value, "value", value))


def _queue_index(response: Any) -> int:
    if response is None or len(response.params) < 8:
        raise DobotError("no reply from the Dobot (is it powered on and on this port?)")
    return struct.unpack_from("<Q", response.params, 0)[0]


# DobotArm fields a laptop may tune in .env (docs/DOBOT.md). Above SAFE_MAX_SPEED: DOBOT_FAST=1.
_SPEED_ENV = {
    "travel_speed": "DOBOT_TRAVEL_SPEED",
    "z_speed": "DOBOT_Z_SPEED",
    "approach_speed": "DOBOT_APPROACH_SPEED",
    "acceleration": "DOBOT_ACCELERATION",
    "travel_acceleration": "DOBOT_TRAVEL_ACCELERATION",
}
# The shape of the slow-down above the glass (`descent_speed`): mm, and the boost in mm/s.
_DESCENT_ENV = {
    "approach_margin_mm": "DOBOT_APPROACH_MARGIN_MM",
    "approach_decay_mm": "DOBOT_APPROACH_DECAY_MM",
    "approach_boost": "DOBOT_APPROACH_BOOST",
}


def _require_port() -> str:
    return config.require("DOBOT_PORT", "(the Dobot's COM port, see docs/DOBOT.md)")


def _finite_float(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a number, got {value!r}")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"{label} must be finite, got {value!r}")
    return num


def speed_limits_from_env() -> tuple[float, float]:
    """(z_speed, approach_speed) that `DobotArm.from_config` uses: from .env, else the defaults."""
    z_speed = _env_float("DOBOT_Z_SPEED")
    approach = _env_float("DOBOT_APPROACH_SPEED")
    return (
        DEFAULT_Z_SPEED if z_speed is None else z_speed,
        DEFAULT_APPROACH_SPEED if approach is None else approach,
    )


def _env_float(name: str) -> float | None:
    raw = config.get(name)
    if raw is None:
        return None
    try:
        return float(raw)
    except ValueError as error:
        raise ValueError(f"{name}={raw!r} is not a number (mm)") from error


def _to_pose(raw: tuple[float, ...]) -> Pose:
    return Pose(*(float(v) for v in raw[:4]))


def _distance(a: Pose, b: Pose) -> float:
    return math.dist((a.x, a.y, a.z), (b.x, b.y, b.z))


def _off_segment(p: Pose, start: Pose, end: tuple[float, float, float]) -> float:
    """Distance (mm) from `p` to the straight segment from `start` to `end`."""
    a = (start.x, start.y, start.z)
    d = tuple(e - s for e, s in zip(end, a, strict=True))
    length2 = sum(v * v for v in d)
    q = (p.x, p.y, p.z)
    if length2 <= 1e-12:
        return math.dist(q, a)
    t = max(
        0.0, min(1.0, sum((qi - ai) * di for qi, ai, di in zip(q, a, d, strict=True)) / length2)
    )
    return math.dist(q, tuple(ai + t * di for ai, di in zip(a, d, strict=True)))


def _fmt(p: Pose) -> str:
    return f"({p.x:.1f}, {p.y:.1f}, {p.z:.1f})"
