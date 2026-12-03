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

import math
import struct
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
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

HOME_CMD_ID = 31  # Dobot protocol SetHOMECmd; pydobot has the id but no method for it


class DobotError(RuntimeError):
    """The arm did not do what was asked (timeout, no reply, unsafe start pose)."""


class WorkspaceError(ValueError):
    """A target is outside the allowed workspace; nothing was sent to the arm."""


class Pose(NamedTuple):
    x: float
    y: float
    z: float
    r: float


@dataclass(frozen=True)
class Workspace:
    """Box (mm) the stylus tip must stay in, plus a reach limit from the base axis.

    The box and the disc are both convex, so a straight (MOVL) move between two checked points
    stays inside them. x >= 150 keeps the tool away from the base.
    """

    x: tuple[float, float] = (150.0, 300.0)
    y: tuple[float, float] = (-150.0, 150.0)
    z: tuple[float, float] = (-80.0, 150.0)
    max_reach: float = 310.0

    def check(self, x: float, y: float, z: float, z_floor: float, slack: float = 0.0) -> None:
        """Raise WorkspaceError unless (x, y, z) is inside, with every bound widened by `slack`."""
        z_range = (max(self.z[0], z_floor), self.z[1])
        for axis, value, (low, high) in (("x", x, self.x), ("y", y, self.y), ("z", z, z_range)):
            if not low - slack <= value <= high + slack:
                raise WorkspaceError(
                    f"{axis}={value:.1f} mm is outside [{low - slack:g}, {high + slack:g}]"
                )
        reach = math.hypot(x, y)
        if reach > self.max_reach + slack:
            raise WorkspaceError(f"reach {reach:.1f} mm is beyond {self.max_reach + slack:g} mm")


@dataclass(frozen=True)
class TabletSetup:
    """Tablet height, measured by hand (docs/DOBOT.md). Taps press `press_mm` below the surface."""

    surface_z: float
    press_mm: float = 1.0
    hover_mm: float = 15.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.surface_z):  # nan would pass every comparison below
            raise ValueError(f"tablet height {self.surface_z} is not a finite number (mm)")
        if not 0.0 <= self.press_mm <= MAX_PRESS_MM:
            raise ValueError(f"press depth {self.press_mm} mm is outside [0, {MAX_PRESS_MM}]")
        if not MIN_HOVER_MM <= self.hover_mm <= MAX_HOVER_MM:
            raise ValueError(
                f"hover height {self.hover_mm} mm is outside [{MIN_HOVER_MM}, {MAX_HOVER_MM}]"
            )

    @property
    def tap_z(self) -> float:
        return self.surface_z - self.press_mm

    @property
    def hover_z(self) -> float:
        return self.surface_z + self.hover_mm

    @classmethod
    def from_env(cls) -> TabletSetup | None:
        """Read DOBOT_TABLET_Z (required for taps), DOBOT_PRESS_MM and DOBOT_HOVER_MM."""
        surface = _env_float("DOBOT_TABLET_Z")
        if surface is None:
            return None
        defaults = cls(surface_z=surface)
        press = _env_float("DOBOT_PRESS_MM")
        hover = _env_float("DOBOT_HOVER_MM")
        return cls(
            surface_z=surface,
            press_mm=defaults.press_mm if press is None else press,
            hover_mm=defaults.hover_mm if hover is None else hover,
        )


def tap_waypoints(x: float, y: float, tablet: TabletSetup) -> list[tuple[float, float, float]]:
    """The three moves of one tap: hover above the point, press, lift back to hover."""
    return [(x, y, tablet.hover_z), (x, y, tablet.tap_z), (x, y, tablet.hover_z)]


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

    @classmethod
    def from_config(cls, **overrides: Any) -> DobotArm:
        """Port from DOBOT_PORT and tablet height from DOBOT_TABLET_Z etc. (.env or env vars)."""
        if "port" not in overrides:
            overrides["port"] = _require_port()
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
                    print(f"dobot: not lifting to hover: {error}", file=sys.stderr)
                    # A lift that was queued but timed out must not run after we close the port
                    # (e.g. once someone clears an alarm in DobotStudio): clear the queue.
                    try:
                        self._device.halt()
                    except Exception as halt_error:
                        print(f"dobot: clearing the queue failed: {halt_error!r}", file=sys.stderr)
        finally:
            device, self._device = self._device, None
            device.close()

    # -- reading ----------------------------------------------------------------------------

    def pose(self) -> Pose:
        """Current tool pose: x, y, z in mm and r in degrees."""
        return _to_pose(self._connected().pose())

    @property
    def z_floor(self) -> float:
        return self.tablet.tap_z if self.tablet else UNCALIBRATED_Z_FLOOR

    def check(self, x: float, y: float, z: float) -> None:
        """Raise WorkspaceError if (x, y, z) mm is not an allowed target."""
        self.workspace.check(x, y, z, self.z_floor)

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
        """The current pose, if it is inside the workspace (else a move could cut through it)."""
        start = self.pose()
        try:
            self.workspace.check(start.x, start.y, start.z, self.z_floor, self.tolerance_mm)
        except WorkspaceError as error:
            raise DobotError(
                f"start pose {_fmt(start)} is outside the workspace ({error}). Home the arm "
                "(scripts/dobot_check.py --home) or move it by hand into the box first."
            ) from error
        return start

    def _lift_to_hover(self) -> None:
        """If the stylus is below hover height, lift it straight up (x and y unchanged)."""
        if self.tablet is None or self.pose().z >= self.tablet.hover_z - self.tolerance_mm:
            return
        now = self._start_pose()  # also checks the lift itself: same x, y, z up to hover
        self._send_move(now.x, now.y, self.tablet.hover_z)
        self._wait_until_at((now.x, now.y, self.tablet.hover_z), self.move_timeout_s)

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
            from pydobot import Dobot
        except ImportError as error:
            raise ImportError(
                "pydobot is missing: pip install --no-deps pydobot (see docs/DOBOT.md)"
            ) from error
        # Opens the port, starts and clears the queue, sets pydobot's own (fast) speed defaults
        # and reads the pose. It sends no motion command.
        self._dobot = Dobot(port=port)

    def pose(self) -> tuple[float, ...]:
        return self._dobot.pose()

    def move_to(self, x: float, y: float, z: float, r: float) -> None:
        # wait=False: pydobot's own wait has no timeout, DobotArm polls the pose instead.
        self._dobot.move_to(x, y, z, r, wait=False)

    def speed(self, velocity: float, acceleration: float) -> None:
        self._dobot.speed(velocity, acceleration)

    def home(self) -> int:
        from pydobot.message import Message

        msg = Message()
        msg.id = HOME_CMD_ID
        msg.ctrl = 0x03  # write + queued
        msg.params = bytearray(struct.pack("<I", 0))  # reserved
        return _queue_index(self._dobot._send_command(msg))

    def queue_index(self) -> int:
        return self._dobot._get_queued_cmd_current_index()

    def halt(self) -> None:
        # Ctrl+C inside pydobot's _send_command leaves its lock held (it has no try/finally) and
        # a half-read reply in the buffer. Only this thread uses the lock, so free it and flush.
        if self._dobot.lock.locked():
            self._dobot.lock.release()
        self._dobot.ser.reset_input_buffer()
        self._dobot._set_queued_cmd_stop_exec()
        self._dobot._set_queued_cmd_clear()
        self._dobot._set_queued_cmd_start_exec()  # so the lift-to-hover move can still run

    def close(self) -> None:
        if self._dobot.lock.locked():
            self._dobot.lock.release()
        self._dobot.close()


def _queue_index(response: Any) -> int:
    if response is None or len(response.params) < 8:
        raise DobotError("no reply from the Dobot (is it powered on and on this port?)")
    return struct.unpack_from("<Q", response.params, 0)[0]


def _require_port() -> str:
    return config.require("DOBOT_PORT", "(the Dobot's COM port, see docs/DOBOT.md)")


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
