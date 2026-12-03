"""Find the tablet's glass height with the arm itself, like a 3D printer's bed-levelling probe.

At each probe point the stylus starts a safe height above the glass and steps down slowly. The
tablet app is the contact sensor: a touch for the probe trial (POST /api/next, then the page's
POST /api/tap, app/API.md) means the stylus reached the glass, and the arm lifts at once. A fine
pass from 1 mm above that height gives the contact z. A plane through the contact points gives the
tilt and the glass height for DOBOT_TABLET_Z (docs/DOBOT.md, "Level the tablet (probe)").

Safety (REVIEW.md rule 3), because the stylus is pushed towards someone's iPad:
- every target is checked against the workspace box and the probe floor before anything moves;
  the floor is `start_z - max_travel` (and never below a global floor), so the stylus never
  goes more than `max_travel` below the start height, touch or no touch;
- the whole run aborts (lift, then the arm's stop path) on no touch within the travel, a touch on
  any other trial, a touch far from the probe point, a touch already at the start height, or any
  arm or app error. Ctrl+C is left to the arm's context manager, which halts and lifts.

Standard library only; the arm and the touch sensor are small protocols, so tests use fakes.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol

from benelux_hack.bench import Point
from benelux_hack.dobot import TABLET_Z_RANGE, Pose, Workspace, WorkspaceError

DEFAULT_MAX_TRAVEL_MM = 8.0
MAX_TRAVEL_CAP_MM = 15.0  # no flag can make the probe travel further than this below the start
DEFAULT_STEP_MM = 0.5
DEFAULT_FINE_STEP_MM = 0.1
REFINE_FROM_MM = 1.0  # the fine pass starts this far above the coarse contact
REFINE_SLACK_MM = 0.3  # and may go this far below it before the run aborts (not repeatable)
DEFAULT_DWELL_S = 0.3  # wait after each step for a touch to reach the app
DEFAULT_CLEARANCE_MM = 10.0  # sideways moves happen this far above the start height
GLOBAL_FLOOR_Z = TABLET_Z_RANGE[0]  # the probe never goes below this, whatever the flags say
DEFAULT_PLACE_TOLERANCE_MM = 15.0
DEFAULT_INSET_MM = 25.0
START_GAP_MM = 5.0  # start height above the highest contact when reusing a saved levelling
DEFAULT_PRESS_MM = 0.5  # recommended DOBOT_PRESS_MM once the contact height is probed
TILT_WARN_DEG = 1.0
RESIDUAL_WARN_MM = 0.3
_EPS = 1e-6


class ProbeAbort(RuntimeError):
    """The probe stopped on purpose (no touch, a wrong touch, a refused target)."""


class ProbeArm(Protocol):
    """What the probe needs from an arm: `DobotArm` and `RemoteDobotArm` both have it."""

    def pose(self) -> Pose: ...
    def move_to(self, x: float, y: float, z: float) -> Pose: ...


@dataclass(frozen=True)
class Touch:
    trial_id: int
    point: Point  # normalised screen coordinates, as the app saves them
    run_id: str = ""


class TouchSource(Protocol):
    """The contact sensor: the tablet app, or a fake in tests."""

    def begin(self) -> tuple[int, str]:
        """Start a probe trial; return its (trial_id, run_id). Earlier touches are ignored."""
        ...

    def poll(self) -> list[Touch]:
        """Touches saved since the last `begin()` or `poll()`, of any trial."""
        ...


@dataclass(frozen=True)
class ProbeSettings:
    start_z: float  # mm, a few mm above the glass at every probe point
    max_travel_mm: float = DEFAULT_MAX_TRAVEL_MM
    step_mm: float = DEFAULT_STEP_MM
    fine_step_mm: float = DEFAULT_FINE_STEP_MM
    refine: bool = True
    dwell_s: float = DEFAULT_DWELL_S
    clearance_mm: float = DEFAULT_CLEARANCE_MM
    global_floor_z: float = GLOBAL_FLOOR_Z
    place_tolerance_mm: float = DEFAULT_PLACE_TOLERANCE_MM
    workspace: Workspace = field(default_factory=Workspace)

    def __post_init__(self) -> None:
        if not math.isfinite(self.start_z):
            raise ValueError(f"start z {self.start_z} is not a finite number (mm)")
        if not 0.0 < self.max_travel_mm <= MAX_TRAVEL_CAP_MM:
            raise ValueError(
                f"max travel {self.max_travel_mm} mm must be in (0, {MAX_TRAVEL_CAP_MM}]"
            )
        if not 0.0 < self.step_mm <= 1.0:
            raise ValueError(f"step {self.step_mm} mm must be in (0, 1]")
        if not 0.0 < self.fine_step_mm <= self.step_mm:
            raise ValueError(f"fine step {self.fine_step_mm} mm must be in (0, step]")
        if not 0.05 <= self.dwell_s <= 5.0:
            raise ValueError(f"dwell {self.dwell_s} s must be in [0.05, 5]")
        if not 5.0 <= self.clearance_mm <= 40.0:
            raise ValueError(f"clearance {self.clearance_mm} mm must be in [5, 40]")
        if not (math.isfinite(self.place_tolerance_mm) and self.place_tolerance_mm > 0):
            raise ValueError("place tolerance must be a positive finite number")
        if not math.isfinite(self.global_floor_z):
            raise ValueError(f"floor z {self.global_floor_z} is not a finite number (mm)")
        if self.global_floor_z < GLOBAL_FLOOR_Z:
            raise ValueError(
                f"floor z {self.global_floor_z} mm cannot be below {GLOBAL_FLOOR_Z:g} mm"
            )
        if self.start_z <= self.global_floor_z:
            raise ValueError(
                f"start z {self.start_z} is at or below the floor {self.global_floor_z}"
            )

    @property
    def floor_z(self) -> float:
        """Lowest z the stylus may ever be sent to."""
        return max(self.start_z - self.max_travel_mm, self.global_floor_z)

    @property
    def travel_z(self) -> float:
        """Height of every sideways move."""
        return self.start_z + self.clearance_mm


@dataclass(frozen=True)
class Contact:
    index: int
    x: float
    y: float
    z: float  # commanded z of the first step that registered (fine pass, else coarse)
    coarse_z: float
    reported_z: float  # the arm's own pose at that step
    touch: Point  # normalised, from the app (or (nan, nan) for a manual "t")
    touch_mm: Point | None = None  # the touch through the frame, when one is known


def check_points(points: Sequence[Point], settings: ProbeSettings) -> None:
    """Raise WorkspaceError unless every probe point is reachable at every height the probe uses."""
    if not points:
        raise WorkspaceError("no probe points")
    for x, y in points:
        for z in (settings.travel_z, settings.start_z, settings.floor_z):
            try:
                settings.workspace.check(x, y, z, settings.floor_z)
            except WorkspaceError as error:
                raise WorkspaceError(
                    f"probe point ({x:.1f}, {y:.1f}) at z={z:.1f}: {error}"
                ) from None


def descent_heights(top: float, bottom: float, step: float) -> list[float]:
    """top, top - step, ... down to `bottom` (included, as the last, possibly shorter, step)."""
    if not (math.isfinite(top) and math.isfinite(bottom)) or top < bottom:
        raise ValueError(f"descent range [{bottom}, {top}] is invalid")
    if not (math.isfinite(step) and step > 0):
        raise ValueError(f"descent step {step} must be a positive finite number")
    heights = [top]
    k = 1
    while top - k * step > bottom + _EPS:
        # Never let 4-decimal rounding push a target below `bottom` (and thus below the floor).
        heights.append(max(round(top - k * step, 4), bottom))
        k += 1
    if heights[-1] > bottom + _EPS:
        heights.append(bottom)
    return heights


class TabletProber:
    """Probes points one by one. Use inside the arm's `with` block (its stop path lifts on Ctrl+C).

    `ask` makes it manual (the paper test): before each step down the human answers Enter (step),
    "f" (fine step), "t" (touching now) or "q" (abort). `touches` may then be None (eyes only).
    `to_mm` (normalised touch -> arm mm) turns on the check that the touch is near the probe point.
    """

    def __init__(
        self,
        arm: ProbeArm,
        touches: TouchSource | None,
        settings: ProbeSettings,
        to_mm: Callable[[Point], Point] | None = None,
        ask: Callable[[str], str] | None = None,
        log: Callable[[str], None] = print,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if touches is None and ask is None:
            raise ValueError("the automatic probe needs the tablet app as its touch sensor")
        self.arm = arm
        self.touches = touches
        self.s = settings
        self.to_mm = to_mm
        self.ask = ask
        self.log = log
        self.sleep = sleep
        self._trial: tuple[int, str] | None = None
        self.lifted_after_abort: bool | None = None

    # -- the run ----------------------------------------------------------------------------

    def probe_all(self, points: Sequence[Point]) -> list[Contact]:
        """Probe every point; lift to the travel height between points and at the end."""
        check_points(points, self.s)
        contacts = []
        try:
            for index, (x, y) in enumerate(points, start=1):
                contacts.append(self.probe_point(index, x, y))
        except Exception:
            # Not KeyboardInterrupt: Ctrl+C may land inside the serial driver, so the arm's own
            # stop path (halt, then lift) handles it when the `with` block exits.
            self._lift_after_abort()
            raise
        self.lift()
        return contacts

    def probe_point(self, index: int, x: float, y: float) -> Contact:
        s = self.s
        self.log(f"P{index} ({x:.1f}, {y:.1f}): over the point at z={s.travel_z:.2f}")
        self.lift()
        self._move(x, y, s.travel_z)
        coarse, touch, reported = self._descend(
            index, x, y, s.start_z, s.floor_z, s.step_mm, "coarse"
        )
        self._move(x, y, s.start_z)  # lift straight away
        contact_z = coarse
        if s.refine and self.ask is None:
            top = min(coarse + REFINE_FROM_MM, s.start_z)
            bottom = max(coarse - REFINE_SLACK_MM, s.floor_z)
            contact_z, touch, reported = self._descend(
                index, x, y, top, bottom, s.fine_step_mm, "fine"
            )
            self._move(x, y, s.start_z)
        touch_mm = self._touch_mm(touch)
        self.log(f"P{index} contact at z={contact_z:.2f} (coarse {coarse:.2f})")
        return Contact(index, x, y, contact_z, coarse, reported, touch, touch_mm)

    def lift(self) -> None:
        """If the stylus is below the travel height, go straight up to it."""
        now = self.arm.pose()
        if now.z < self.s.travel_z - 0.5:
            self._move(now.x, now.y, self.s.travel_z)

    # -- one descent ------------------------------------------------------------------------

    def _descend(
        self, index: int, x: float, y: float, top: float, bottom: float, step: float, phase: str
    ) -> tuple[float, Point, float]:
        """Step down from `top` to `bottom` until contact; return (z, touch, reported z)."""
        self._begin_trial(index)
        heights = descent_heights(top, bottom, step)
        z = heights[0]
        k = 0  # index into `heights` (automatic mode)
        while True:
            reported = self._move(x, y, z).z
            self.sleep(self.s.dwell_s)
            below = self.s.start_z - z
            touch = self._poll_touch(index, x, y)
            if touch is not None:
                self.log(f"P{index} {phase} z={z:.2f} ({below:.2f} below start): TOUCH")
                if z >= top - _EPS:
                    raise ProbeAbort(
                        f"P{index}: touch already at the first height z={z:.2f} of the {phase} "
                        "pass, so the glass is higher than expected here. Lift the stylus and "
                        "measure --start-z again, higher."
                    )
                return z, touch.point, reported
            if self.ask is None:
                self.log(f"P{index} {phase} z={z:.2f} ({below:.2f} below start): no touch")
                k += 1
                next_z = heights[k] if k < len(heights) else -math.inf
            else:
                # Re-prompt on typos so a mistyped answer (e.g. "touch" or "x") never steps down.
                while True:
                    try:
                        answer = (
                            self.ask(
                                f"P{index} z={z:.2f} ({below:.2f} mm below start, floor "
                                f"{bottom:.2f}). Enter = step down, f = fine step, "
                                "t = touching now, q = abort: "
                            )
                            .strip()
                            .lower()
                        )
                    except EOFError:
                        raise ProbeAbort(f"P{index}: input closed at z={z:.2f}") from None
                    if answer in ("", "f", "t", "q"):
                        break
                    self.log(
                        f"Unrecognised answer {answer!r}: press Enter to step down, "
                        "'f' for a fine step, 't' if touching, or 'q' to abort."
                    )
                if answer == "t":
                    self.log(f"P{index} manual z={z:.2f}: touch confirmed by hand")
                    return z, (math.nan, math.nan), reported
                if answer == "q":
                    raise ProbeAbort(f"P{index}: aborted by hand at z={z:.2f}")
                next_z = z - (self.s.fine_step_mm if answer == "f" else self.s.step_mm)
            if next_z < bottom - _EPS:
                if z <= bottom + _EPS:
                    raise ProbeAbort(
                        f"P{index}: no touch down to z={bottom:.2f} ({self.s.start_z - bottom:.2f} "
                        f"mm below start) in the {phase} pass. Not going lower. Check the page is "
                        "open, full screen, finger mode off, the stylus is grounded, and that "
                        "--start-z is at most a few mm above the glass."
                    )
                next_z = bottom  # one last, shorter step onto the floor
            z = bottom if next_z <= bottom + _EPS else max(round(next_z, 4), bottom)

    def _begin_trial(self, index: int) -> None:
        if self.touches is None:
            return
        self._trial = self.touches.begin()
        # A touch arriving right after /api/next already used this trial's single server tap slot
        # (or means the stylus is already touching): abort instead of swallowing it and descending.
        early = self.touches.poll()
        if early:
            raise ProbeAbort(
                f"P{index}: a touch already arrived before the descent started "
                f"(trial {early[0].trial_id}): someone touched the screen or the stylus is "
                "already on the glass. Aborting."
            )

    def _poll_touch(self, index: int, x: float, y: float) -> Touch | None:
        if self.touches is None:
            return None
        found = None
        for touch in self.touches.poll():
            trial_id, run_id = self._trial or (0, "")
            if touch.trial_id != trial_id or (run_id and touch.run_id and touch.run_id != run_id):
                raise ProbeAbort(
                    f"P{index}: a touch for trial {touch.trial_id} (run {touch.run_id or '?'}) "
                    f"arrived while probing trial {trial_id}: someone else is using the app or "
                    "touching the screen. Aborting."
                )
            if found is None:
                found = touch
        if found is not None and self.to_mm is not None:
            if not all(math.isfinite(v) for v in found.point):
                raise ProbeAbort(
                    f"P{index}: app reported non-finite touch coordinates {found.point!r}. "
                    "Aborting."
                )
            tx, ty = self.to_mm(found.point)
            off = math.hypot(tx - x, ty - y)
            if not math.isfinite(off) or off > self.s.place_tolerance_mm:
                raise ProbeAbort(
                    f"P{index}: touch at ({tx:.1f}, {ty:.1f}) mm, {off:.0f} mm from the probe "
                    f"point ({x:.1f}, {y:.1f}): not the stylus, or the tablet is not where the "
                    "frame puts it (moved, rotated). Aborting."
                )
        return found

    def _touch_mm(self, touch: Point) -> Point | None:
        if self.to_mm is None or not all(math.isfinite(v) for v in touch):
            return None
        return self.to_mm(touch)

    # -- moves ------------------------------------------------------------------------------

    def _move(self, x: float, y: float, z: float) -> Pose:
        if z < self.s.floor_z - _EPS:
            raise ProbeAbort(f"refusing z={z:.2f}: below the probe floor {self.s.floor_z:.2f}")
        self.s.workspace.check(x, y, z, self.s.floor_z)
        return self.arm.move_to(x, y, z)

    def _lift_after_abort(self) -> None:
        try:
            self.lift()
        except Exception as error:  # the arm's stop path still tries to lift to its hover height
            self.lifted_after_abort = False
            self.log(f"probe: lift after abort failed ({error!r}); the arm's stop path lifts next")
        else:
            self.lifted_after_abort = True


# -- the tablet app as the touch sensor ----------------------------------------------------------


class AppTouches:
    """`TouchSource` on the tablet app (app/API.md) through `bench_app.AppClient`.

    begin() is POST /api/next (the page shows a target and accepts one touch for that trial).
    poll() reads GET /api/taps?since=<trial before this one>, so a late touch for the previous
    trial shows up too (and aborts the probe), and returns only rows it has not seen before.
    """

    def __init__(self, client: Any) -> None:
        self.client = client
        self._since = 0
        self._seen: set[tuple[tuple[str, str], ...]] = set()

    def begin(self) -> tuple[int, str]:
        # Snapshot existing rows BEFORE POST /api/next so a touch arriving right after the trial
        # opens is never absorbed into `_seen` (the server only accepts one tap per trial).
        prev_id = int(self.client.current().get("trial_id") or 0)
        pre_since = max(prev_id - 1, 0)
        seen = {_row_key(r) for r in self.client.taps(since=pre_since)}
        trial = self.client.next_trial()
        run_id = str(self.client.current().get("run_id") or "")
        self._since = max(trial.trial_id - 2, 0)
        if self._since < pre_since:
            # Server restarted (trial_id reset): baseline older rows without swallowing any tap
            # already saved for the newly opened (trial_id, run_id).
            for row in self.client.taps(since=self._since):
                if int(row.get("trial_id") or 0) == trial.trial_id and (
                    not run_id or str(row.get("run_id") or "") == run_id
                ):
                    continue
                seen.add(_row_key(row))
        self._seen = seen
        return trial.trial_id, run_id

    def poll(self) -> list[Touch]:
        new = []
        for row in self.client.taps(since=self._since):
            key = _row_key(row)
            if key in self._seen:
                continue
            self._seen.add(key)
            new.append(
                Touch(
                    int(row.get("trial_id") or 0),
                    (_opt_float(row.get("touch_x")), _opt_float(row.get("touch_y"))),
                    str(row.get("run_id") or ""),
                )
            )
        return new


def _opt_float(value: Any) -> float:
    """Convert a CSV/JSON coordinate to float, keeping 0.0 intact and mapping empty/None to nan."""
    if value is None or value == "":
        return math.nan
    return float(value)


def _row_key(row: dict[str, Any]) -> tuple[tuple[str, str], ...]:
    return tuple(sorted((str(k), str(v)) for k, v in row.items()))


# -- the plane ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class Plane:
    """z = a + b*x + c*y (mm)."""

    a: float
    b: float
    c: float

    def z(self, x: float, y: float) -> float:
        return self.a + self.b * x + self.c * y

    @property
    def tilt_deg(self) -> float:
        return math.degrees(math.atan(math.hypot(self.b, self.c)))


def fit_plane(points: Sequence[tuple[float, float, float]]) -> Plane:
    """Least-squares plane through (x, y, z) points: at least 3, not all on one line."""
    if len(points) < 3:
        raise ValueError("a plane needs at least 3 contact points")
    # Centre x and y so the normal equations are well conditioned.
    mx = sum(p[0] for p in points) / len(points)
    my = sum(p[1] for p in points) / len(points)
    rows = [(1.0, x - mx, y - my, z) for x, y, z in points]
    m = [[sum(r[i] * r[j] for r in rows) for j in range(3)] for i in range(3)]
    v = [sum(r[i] * r[3] for r in rows) for i in range(3)]
    a0, b, c = _solve(m, v)
    return Plane(a0 - b * mx - c * my, b, c)


def _solve(m: list[list[float]], v: list[float]) -> list[float]:
    """Gaussian elimination with partial pivoting for a 3x3 system."""
    n = len(v)
    aug = [row[:] + [v[i]] for i, row in enumerate(m)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-9:
            raise ValueError("probe points are on one line: no plane through them")
        aug[col], aug[pivot] = aug[pivot], aug[col]
        for r in range(n):
            if r != col:
                f = aug[r][col] / aug[col][col]
                aug[r] = [a - f * b for a, b in zip(aug[r], aug[col], strict=True)]
    return [aug[i][n] / aug[i][i] for i in range(n)]


@dataclass(frozen=True)
class Levelling:
    plane: Plane
    centre: Point
    centre_z: float
    residuals: list[float]
    warnings: list[str]

    @property
    def tablet_z(self) -> float:
        return round(self.centre_z, 2)


def level(contacts: Sequence[Contact], centre: Point | None = None) -> Levelling:
    """Fit the plane, the glass height at the centre (default: the points' centroid), warnings."""
    pts = [(c.x, c.y, c.z) for c in contacts]
    plane = fit_plane(pts)
    if centre is None:
        centre = (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts))
    residuals = [z - plane.z(x, y) for x, y, z in pts]
    centre_z = plane.z(*centre)
    warnings = []
    if plane.tilt_deg > TILT_WARN_DEG:
        warnings.append(
            f"tilt {plane.tilt_deg:.2f} deg is above {TILT_WARN_DEG} deg: the tablet is not level. "
            "Shim it flat (or the arm base) and probe again."
        )
    worst = max(abs(r) for r in residuals)
    if worst > RESIDUAL_WARN_MM:
        warnings.append(
            f"residual {worst:.2f} mm is above {RESIDUAL_WARN_MM} mm: the glass is not flat "
            "under the probe (tablet rocking, case or cable under it, a bad contact). "
            "Fix it and probe again."
        )
    low, high = TABLET_Z_RANGE
    if not low <= centre_z <= high:
        warnings.append(
            f"glass height {centre_z:.2f} mm is outside the range the driver accepts for "
            f"DOBOT_TABLET_Z [{low:g}, {high:g}]: check the pen holder and end-effector settings."
        )
    return Levelling(plane, centre, centre_z, residuals, warnings)


def env_lines(result: Levelling, press_mm: float = DEFAULT_PRESS_MM) -> list[str]:
    return [f"DOBOT_TABLET_Z={result.tablet_z:.2f}", f"DOBOT_PRESS_MM={press_mm:g}"]


def save(
    path: Path,
    contacts: Sequence[Contact],
    result: Levelling,
    settings: ProbeSettings,
    mode: str,
    stylus: str,
    press_mm: float = DEFAULT_PRESS_MM,
) -> dict[str, Any]:
    """Write the levelling to `path` (JSON) and return what was written."""
    record = {
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "mode": mode,
        "stylus": stylus,
        "settings": {
            "start_z": settings.start_z,
            "max_travel_mm": settings.max_travel_mm,
            "step_mm": settings.step_mm,
            "fine_step_mm": settings.fine_step_mm,
            "floor_z": settings.floor_z,
        },
        "points": [
            _json_safe(_contact_row(c, r)) for c, r in zip(contacts, result.residuals, strict=True)
        ],
        "plane": {"a": result.plane.a, "b": result.plane.b, "c": result.plane.c},
        "tilt_deg": result.plane.tilt_deg,
        "centre": {"x": result.centre[0], "y": result.centre[1], "z": result.centre_z},
        "recommended": {"DOBOT_TABLET_Z": result.tablet_z, "DOBOT_PRESS_MM": press_mm},
        "warnings": result.warnings,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    # allow_nan=False enforces strict RFC 8259 JSON (no non-standard NaN/Infinity literals).
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return record


def _json_safe(value: Any) -> Any:
    """Replace non-finite floats (including inside lists/dicts) with None for strict JSON."""
    if isinstance(value, float):
        return None if not math.isfinite(value) else value
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    return value


def _contact_row(contact: Contact, residual: float) -> dict[str, Any]:
    row = asdict(contact)
    row["touch"] = list(contact.touch) if all(math.isfinite(v) for v in contact.touch) else None
    row["touch_mm"] = (
        list(contact.touch_mm)
        if contact.touch_mm is not None and all(math.isfinite(v) for v in contact.touch_mm)
        else None
    )
    row["residual"] = residual
    return row


def start_z_from_saved(path: Path) -> float | None:
    """A start height from an earlier levelling: the highest contact plus START_GAP_MM."""
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        zs = [float(p["z"]) for p in record["points"]]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if not zs or not all(math.isfinite(z) for z in zs):
        return None
    return max(zs) + START_GAP_MM
