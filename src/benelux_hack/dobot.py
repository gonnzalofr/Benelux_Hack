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

# pydobot's speed(velocity, acceleration) sets both the PTP ratio (%) and the Cartesian
# velocity/acceleration (mm/s, mm/s^2) to the same number. Faster than SAFE_MAX_SPEED is opt-in.
DEFAULT_SPEED = 25.0
DEFAULT_ACCELERATION = 25.0
SAFE_MAX_SPEED = 50.0
HARD_MAX_SPEED = 100.0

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
FORCE_STOP_CMD_ID = 242  # SetQueuedCmdForceStopExec: stops the move in progress, not just the queue


class DobotError(RuntimeError):
    """The arm did not do what was asked (timeout, no reply, unsafe start pose)."""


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

    def __post_init__(self) -> None:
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
        )


def tap_waypoints(x: float, y: float, tablet: TabletSetup) -> list[tuple[float, float, float]]:
    """The three moves of one tap: hover above the point, press, lift back to hover."""
    hover_z = tablet.hover_z_at(x, y)
    tap_z = tablet.tap_z_at(x, y)
    return [(x, y, hover_z), (x, y, tap_z), (x, y, hover_z)]


class Device(Protocol):
    """The calls DobotArm makes. `PydobotDevice` drives the real arm; tests pass a fake."""

    def pose(self) -> tuple[float, ...]: ...  # x, y, z, r, j1, j2, j3, j4
    def move_to(self, x: float, y: float, z: float, r: float) -> None: ...  # queued, no wait
    def speed(self, velocity: float, acceleration: float) -> None: ...
    def home(self) -> int: ...  # queues the homing routine, returns its queue index
    def queue_index(self) -> int: ...
    def halt(self) -> None: ...  # stop executing and clear the command queue
    def close(self) -> None: ...


@dataclass
class DobotArm:
    """Context manager around one Dobot Magician. Nothing moves until you call a motion method."""

    port: str | None = None
    tablet: TabletSetup | None = None
    workspace: Workspace = field(default_factory=Workspace)
    speed: float = DEFAULT_SPEED
    acceleration: float = DEFAULT_ACCELERATION
    fast: bool = False  # must be True to use speed/acceleration above SAFE_MAX_SPEED
    tolerance_mm: float = 1.0  # a move has arrived when the pose is this close to the target
    move_timeout_s: float = 30.0
    home_timeout_s: float = 90.0
    press_s: float = 0.2  # dwell at the bottom of a tap so the touchscreen registers it
    settle_s: float = 0.5  # the arm is at rest once the pose has not changed for this long
    open_device: Callable[[str], Device] | None = None
    sleep: Callable[[float], None] = time.sleep
    clock: Callable[[], float] = time.monotonic

    def __post_init__(self) -> None:
        for name, value in (("speed", self.speed), ("acceleration", self.acceleration)):
            if not 0 < value <= HARD_MAX_SPEED:
                raise ValueError(f"{name} {value} must be in (0, {HARD_MAX_SPEED}]")
            if value > SAFE_MAX_SPEED and not self.fast:
                raise ValueError(f"{name} {value} > {SAFE_MAX_SPEED} needs fast=True (opt-in)")
        if self.tablet is not None:
            if self.tablet.tap_z < self.workspace.z[0]:
                raise ValueError(f"tap z {self.tablet.tap_z} is below the workspace floor")
            if self.tablet.hover_z > self.workspace.z[1]:
                raise ValueError(f"hover z {self.tablet.hover_z} is above the workspace top")
        self._device: Device | None = None
        self._r = 0.0
        self._sent_motion = False  # the stop path lifts only if this session moved the arm
        self.last_stop_error: str | None = None

    @classmethod
    def from_config(cls, **overrides: Any) -> DobotArm:
        """Port from DOBOT_PORT, z floor from DOBOT_Z_MIN, tablet from DOBOT_TABLET_Z etc."""
        if "port" not in overrides:
            overrides["port"] = _require_port()
        if "workspace" not in overrides:
            overrides["workspace"] = Workspace.from_env()
        if "tablet" not in overrides:
            overrides["tablet"] = TabletSetup.from_env()
        return cls(**overrides)

    # -- connection -------------------------------------------------------------------------

    def __enter__(self) -> DobotArm:
        port = self.port or _require_port()
        opener = self.open_device or PydobotDevice
        device = opener(port)
        try:
            device.speed(self.speed, self.acceleration)  # pydobot opens at 100 %: slow it first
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
            if halt:
                self._device.halt()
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

    def move_to(self, x: float, y: float, z: float) -> Pose:
        """Straight-line move to (x, y, z) mm, keeping r fixed. Waits until it arrives."""
        self.check(x, y, z)
        self._start_pose()
        self._send_move(x, y, z)
        return self._wait_until_at((x, y, z), self.move_timeout_s)

    def tap(self, x: float, y: float) -> None:
        """Hover above (x, y) mm, press the stylus onto the tablet, lift back to hover."""
        if self.tablet is None:
            raise DobotError("no tablet height: measure it and set DOBOT_TABLET_Z (docs/DOBOT.md)")
        waypoints = tap_waypoints(x, y, self.tablet)
        for point in waypoints:
            self.check(*point)  # all of them before anything moves
        self._lift_to_hover()
        hover, press, lift = waypoints
        self.move_to(*hover)
        self.move_to(*press)
        self.sleep(self.press_s)
        self.move_to(*lift)

    def recover(self) -> Pose:
        """After a failed move: clear queued motion, wait until the arm is at rest, lift to hover.

        The port stays open, so a caller may try again (`run_tap_bench.py --tap-retries`). Raises
        DobotError if the arm does not settle, cannot lift, or rests outside the workspace: then
        stop, do not retry.
        """
        if self.tablet is None:
            raise DobotError("no tablet height: measure it and set DOBOT_TABLET_Z (docs/DOBOT.md)")
        device = self._connected()
        device.halt()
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
            raise DobotError(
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
        self._send_move(now.x, now.y, hover_z)
        self._wait_until_at((now.x, now.y, hover_z), self.move_timeout_s)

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

    def _wait_until_at(self, target: tuple[float, float, float], timeout_s: float) -> Pose:
        deadline = self.clock() + timeout_s
        while True:
            now = self.pose()
            if _distance(now, Pose(*target, now.r)) <= self.tolerance_mm:
                return now
            self._wait_or_fail(
                deadline,
                f"arm did not reach {target} (at {_fmt(now)}): alarm, unreachable target or "
                "dropped packet. Check the LED; clear alarms in DobotStudio.",
            )

    def _wait_or_fail(self, deadline: float, message: str) -> None:
        if self.clock() > deadline:
            raise DobotError(message)
        self.sleep(0.05)


class PydobotDevice:
    """`Device` on top of pydobot 1.3.2 (`pip install --no-deps pydobot`, keep pyserial 3.5)."""

    def __init__(self, port: str) -> None:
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
        dobot.ser = serial.Serial(port, baudrate=115200)  # 8N1, as pydobot opens it
        try:
            start_quietly(dobot, DEFAULT_SPEED, DEFAULT_ACCELERATION)
        except BaseException:
            dobot.ser.close()
            raise
        self._dobot = dobot

    def pose(self) -> tuple[float, ...]:
        return self._dobot.pose()

    def move_to(self, x: float, y: float, z: float, r: float) -> None:
        # wait=False: pydobot's own wait has no timeout, DobotArm polls the pose instead.
        self._dobot.move_to(x, y, z, r, wait=False)

    def speed(self, velocity: float, acceleration: float) -> None:
        self._dobot.speed(velocity, acceleration)

    def home(self) -> int:
        params = struct.pack("<I", 0)  # reserved
        return _queue_index(send_raw(self._dobot, HOME_CMD_ID, ctrl=0x03, params=params))

    def queue_index(self) -> int:
        return self._dobot._get_queued_cmd_current_index()

    def halt(self) -> None:
        # Ctrl+C inside pydobot's _send_command leaves its lock held (it has no try/finally) and
        # a half-read reply in the buffer. Only this thread uses the lock, so free it and flush.
        if self._dobot.lock.locked():
            self._dobot.lock.release()
        self._dobot.ser.reset_input_buffer()
        send_raw(self._dobot, FORCE_STOP_CMD_ID, ctrl=0x01)  # stops the move in progress too
        self._dobot._set_queued_cmd_clear()
        self._dobot._set_queued_cmd_start_exec()  # so the lift-to-hover move can still run

    def close(self) -> None:
        if self._dobot.lock.locked():
            self._dobot.lock.release()
        self._dobot.close()


def start_quietly(dobot: Any, velocity: float, acceleration: float) -> None:
    """Bring a freshly opened pydobot `Dobot` up without running anything left in its queue.

    Stop the queue, clear it, queue slow speeds (pydobot's setters are queued commands), and only
    then start it, so the first thing the arm executes is the slow speed.
    """
    dobot._set_queued_cmd_stop_exec()
    dobot._set_queued_cmd_clear()
    v, a = velocity, acceleration
    dobot._set_ptp_joint_params(v, v, v, v, a, a, a, a)
    dobot.speed(velocity, acceleration)
    dobot._set_queued_cmd_start_exec()
    dobot._get_pose()  # proves the arm answers


def send_raw(dobot: Any, cmd_id: int, ctrl: int, params: bytes = b"") -> Any:
    """Send one Dobot protocol packet through pydobot (ctrl 0x01 = write, 0x03 = write + queued)."""
    from pydobot.message import Message

    msg = Message()
    msg.id = cmd_id
    msg.ctrl = ctrl
    msg.params = bytearray(params)
    return dobot._send_command(msg)


def _queue_index(response: Any) -> int:
    if response is None or len(response.params) < 8:
        raise DobotError("no reply from the Dobot (is it powered on and on this port?)")
    return struct.unpack_from("<Q", response.params, 0)[0]


def _require_port() -> str:
    return config.require("DOBOT_PORT", "(the Dobot's COM port, see docs/DOBOT.md)")


def _finite_float(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a number, got {value!r}")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"{label} must be finite, got {value!r}")
    return num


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


def _fmt(p: Pose) -> str:
    return f"({p.x:.1f}, {p.y:.1f}, {p.z:.1f})"
