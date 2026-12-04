"""Tap bench core: tablet frame, correctors and the trial log. Hardware-free, pure Python.

The loop (docs/TAP_BENCH.md): pick a target on the tablet (px), convert it to mm with the
`TabletFrame`, ask a corrector for the command to send, tap, convert the touch back to mm, log the
error and tell the corrector where the tap landed. `run_trial` is that loop for one tap; the
simulator and the real arm only differ in the `tap` function passed in.

All points are (x, y) tuples in millimetres in the arm frame, except where named `_px`.
"""

from __future__ import annotations

import csv
import json
import math
import os
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, TextIO

from benelux_hack import config

Point = tuple[float, float]

DEFAULT_LOG = config.REPO_ROOT / "results" / "trials.csv"
DEFAULT_FRAME = config.REPO_ROOT / "results" / "tablet_frame.json"  # last real 4-corner fit
LOG_COLUMNS = (
    "trial_id",
    "target_x_mm",
    "target_y_mm",
    "command_x_mm",
    "command_y_mm",
    "touch_x_mm",
    "touch_y_mm",
    "error_mm",
    "time",
)
# Where the time of one trial went (seconds, time.monotonic), as trailing columns after
# BASE_LOG_COLUMNS so readers that go by header name are unaffected; empty when not measured.
# next: POST /api/next (+ VLM target); arm: the whole tap call, split into to_hover (lift and hop
# above the target), press (down to the glass and the dwell) and lift (back to hover, as far as
# tap() waited for it); touch: waiting for the app to report the touch after tap() returned;
# cycle: since the previous row was written (the full period, logging and pauses included);
# detect: the demo's simulated camera-detection wait after the target is shown (--detect-delay;
# not part of `next`, part of `cycle`), appended last so older column positions are unchanged.
TIMING_FIELDS = ("next", "arm", "to_hover", "press", "lift", "touch", "cycle", "detect")
TIMING_COLUMNS = tuple(f"t_{name}_s" for name in TIMING_FIELDS)
BASE_LOG_COLUMNS = LOG_COLUMNS
# target_source (last): where the aimed-at target came from with --camera-targets: "camera" or
# "app_fallback" (camera miss, app target tapped); empty in the other modes.
LOG_COLUMNS = BASE_LOG_COLUMNS + TIMING_COLUMNS + ("target_source",)


def distance(p: Point, q: Point) -> float:
    return math.hypot(p[0] - q[0], p[1] - q[1])


def _sub(p: Point, q: Point) -> Point:
    return (p[0] - q[0], p[1] - q[1])


def _dot(u: Sequence[float], v: Sequence[float]) -> float:
    return sum(a * b for a, b in zip(u, v, strict=True))


# Safety limits shared by the learning correctors (MeanOffset, Affine, Map, Neural).
DEFAULT_MAX_CORRECTION_MM = 15.0
DEFAULT_MAX_OUTLIER_MM = 25.0
HARD_RAW_OUTLIER_MM = 60.0
STEP_CONSISTENCY_MM = 4.0


def _finite_real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    try:
        val = float(value)
    except OverflowError as error:
        raise ValueError(f"{name} must be a finite number, got {value!r}") from error
    if not math.isfinite(val):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return val


def _validate_guard_limits(max_correction_mm: float | None, max_outlier_mm: float | None) -> None:
    for name, value in (
        ("max_correction_mm", max_correction_mm),
        ("max_outlier_mm", max_outlier_mm),
    ):
        if value is not None:
            val = _finite_real(value, name)
            if val <= 0:
                raise ValueError(f"{name} must be finite and > 0 (or None), got {value!r}")


def _clamp_correction(target: Point, command: Point, max_mm: float | None) -> Point:
    """Cap |command - target| to `max_mm` (preserving direction) to prevent runaway jumps."""
    if max_mm is None:
        return command
    dx, dy = command[0] - target[0], command[1] - target[1]
    length = math.hypot(dx, dy)
    if not math.isfinite(length):
        return target
    if length <= max_mm:
        return command
    scale = max_mm / length
    return (target[0] + dx * scale, target[1] + dy * scale)


@dataclass(frozen=True)
class GateDecision:
    """Result of evaluating one tap against `OutlierGate`."""

    accepted: bool
    debounced_step: bool = False


@dataclass
class OutlierGate:
    """Innovation-based outlier gate with 2-tap vector debounce for large bumps.

    Rejects non-finite measurements and touches farther than `hard_raw_outlier_mm` from the
    command immediately (without updating pending state). Normal taps within `max_outlier_mm` of
    `predicted` are accepted immediately and clear any pending candidate. When innovation exceeds
    `max_outlier_mm` (with raw distance <= `hard_raw_outlier_mm`), the tap is treated as a
    candidate large step: the first tap stores its 2D offset vector `touch - command` and is
    rejected; a subsequent tap whose 2D offset vector agrees within `step_consistency_mm` confirms
    the large step, clears pending state, and requests a covariance reset.
    """

    hard_raw_outlier_mm: float = HARD_RAW_OUTLIER_MM
    step_consistency_mm: float = STEP_CONSISTENCY_MM
    pending_offset: Point | None = None

    def reset(self) -> None:
        self.pending_offset = None

    def evaluate(
        self,
        command: Point,
        touch: Point,
        predicted: Point,
        *,
        max_outlier_mm: float | None = DEFAULT_MAX_OUTLIER_MM,
    ) -> GateDecision:
        raw = distance(command, touch)
        innov = distance(predicted, touch)
        if not (math.isfinite(raw) and math.isfinite(innov)) or raw > self.hard_raw_outlier_mm:
            return GateDecision(accepted=False, debounced_step=False)
        if max_outlier_mm is None or innov <= max_outlier_mm:
            self.pending_offset = None
            return GateDecision(accepted=True, debounced_step=False)
        off = _sub(touch, command)
        if (
            self.pending_offset is not None
            and distance(off, self.pending_offset) <= self.step_consistency_mm
        ):
            self.pending_offset = None
            return GateDecision(accepted=True, debounced_step=True)
        self.pending_offset = off
        return GateDecision(accepted=False, debounced_step=False)


def _solve3(m: list[list[float]], r: list[float]) -> list[float]:
    """Solve the 3x3 system m @ x = r (Cramer's rule)."""

    def det(a: list[list[float]]) -> float:
        return (
            a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
            - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
            + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
        )

    d = det(m)
    if abs(d) <= 1e-12 * max(abs(v) for row in m for v in row) ** 3:
        raise ValueError("points are collinear: need at least 3 that span the plane")
    cols = []
    for k in range(3):
        mk = [[r[i] if j == k else m[i][j] for j in range(3)] for i in range(3)]
        cols.append(det(mk) / d)
    return cols


@dataclass(frozen=True)
class Affine:
    """x' = a x + b y + c,  y' = d x + e y + f."""

    a: float
    b: float
    c: float
    d: float
    e: float
    f: float

    def __call__(self, p: Point) -> Point:
        x, y = p
        return (self.a * x + self.b * y + self.c, self.d * x + self.e * y + self.f)

    def inverse(self) -> Affine:
        det = self.a * self.e - self.b * self.d
        if not math.isfinite(det) or abs(det) <= 1e-12:
            raise ValueError(f"affine transform is singular or non-finite (det={det!r})")
        a, b, d, e = self.e / det, -self.b / det, -self.d / det, self.a / det
        c, f = -(a * self.c + b * self.f), -(d * self.c + e * self.f)
        if not all(math.isfinite(v) for v in (a, b, c, d, e, f)):
            raise ValueError("affine inverse is non-finite")
        return Affine(a, b, c, d, e, f)

    @classmethod
    def fit(cls, src: Sequence[Point], dst: Sequence[Point]) -> Affine:
        """Least-squares affine map taking `src` points to `dst` points (at least 3 pairs)."""
        if len(src) != len(dst) or len(src) < 3:
            raise ValueError("need at least 3 matching point pairs")
        # Centre the source points so the normal equations stay well conditioned for pixels.
        cx = sum(p[0] for p in src) / len(src)
        cy = sum(p[1] for p in src) / len(src)
        cols = ([x - cx for x, _ in src], [y - cy for _, y in src], [1.0] * len(src))
        normal = [[_dot(ci, cj) for cj in cols] for ci in cols]
        a, b, c = _solve3(normal, [_dot(ci, [q[0] for q in dst]) for ci in cols])
        d, e, f = _solve3(normal, [_dot(ci, [q[1] for q in dst]) for ci in cols])
        return cls(a, b, c - a * cx - b * cy, d, e, f - d * cx - e * cy)


@dataclass(frozen=True)
class TabletFrame:
    """Tablet pixels <-> arm millimetres.

    Affine is enough: the screen and the arm's tapping plane are both flat, so the true map is a
    rotation, a translation, a per-axis scale (pixel pitch) and the axis flip between screen and arm
    coordinates. A homography would only add perspective, which a flat tablet does not have.
    """

    px_to_mm: Affine
    size_px: tuple[int, int]

    @classmethod
    def from_taps(
        cls, touches_px: Sequence[Point], commands_mm: Sequence[Point], size_px: tuple[int, int]
    ) -> TabletFrame:
        """Fit from calibration taps: where the arm was sent (mm), where the screen saw it (px)."""
        return cls(Affine.fit(touches_px, commands_mm), size_px)

    def to_mm(self, p_px: Point) -> Point:
        return self.px_to_mm(p_px)

    def to_px(self, p_mm: Point) -> Point:
        return self.px_to_mm.inverse()(p_mm)

    def corners_px(self, inset_px: float = 0.0) -> list[Point]:
        w, h = self.size_px
        if not (math.isfinite(inset_px) and 0.0 <= inset_px < min(w, h) / 2):
            raise ValueError(f"calibration inset {inset_px} px must be in [0, {min(w, h) / 2:g})")
        i = inset_px
        return [(i, i), (w - i, i), (w - i, h - i), (i, h - i)]

    def to_dict(self) -> dict:
        m = self.px_to_mm
        return {
            "px_to_mm": {"a": m.a, "b": m.b, "c": m.c, "d": m.d, "e": m.e, "f": m.f},
            "size_px": list(self.size_px),
            "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }

    @classmethod
    def from_dict(cls, d: dict) -> TabletFrame:
        if not isinstance(d, dict):
            raise ValueError("tablet frame record must be a JSON object")
        m = d["px_to_mm"]
        if not isinstance(m, dict):
            raise ValueError("px_to_mm must be an object")
        affine = Affine(*(_finite_real(m[k], f"px_to_mm.{k}") for k in "abcdef"))
        raw_size = d["size_px"]
        if not isinstance(raw_size, (list, tuple)) or len(raw_size) != 2:
            raise ValueError(f"size_px must be a 2-element list, got {raw_size!r}")
        w, h = raw_size
        if (
            isinstance(w, bool)
            or isinstance(h, bool)
            or not isinstance(w, int)
            or not isinstance(h, int)
        ):
            raise ValueError(f"size_px entries must be integers, got {raw_size!r}")
        if w <= 0 or h <= 0:
            raise ValueError(f"size_px must be positive, got {raw_size!r}")
        return cls(affine, (w, h))

    def save(self, path: str | Path = DEFAULT_FRAME) -> Path:
        """Save the frame atomically (e.g. after 4-corner calibration) so cameras can use it."""
        path = Path(path)
        payload = json.dumps(self.to_dict(), indent=2, allow_nan=False)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                "w",
                encoding="utf-8",
                dir=path.parent,
                prefix=f".{path.name}.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                tmp_path = Path(handle.name)
                handle.write(payload)
                handle.flush()
            for attempt in range(5):
                try:
                    os.replace(tmp_path, path)
                    break
                except PermissionError:  # Windows: a reader briefly holds the file open
                    if attempt == 4:
                        raise
                    time.sleep(0.01)
        except BaseException:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
            raise
        return path

    @classmethod
    def load(cls, path: str | Path = DEFAULT_FRAME) -> TabletFrame:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def bounds_mm(self) -> tuple[Point, Point]:
        """The screen's bounding box in the arm frame: (min x, min y), (max x, max y)."""
        corners = [self.to_mm(p) for p in self.corners_px()]
        xs, ys = [p[0] for p in corners], [p[1] for p in corners]
        return (min(xs), min(ys)), (max(xs), max(ys))


# Where the tablet sits: flat, landscape, centred this far in front of the arm base (x forward,
# y left, mm), screen top away from the arm.
TABLET_CENTRE_MM: Point = (220.0, 0.0)
# Calibration taps this far in from each screen edge. On the iPad the near edge is at x = 141 mm,
# inside the Dobot's x >= 150 limit, so the corners must be inset (tests/test_bench.py checks the
# box and reach). 30 mm, not 19: on the bench the arm could not get down to the glass at the near
# corners 19 mm in (x ~ 164 mm, the holder meets the near rim first), while x ~ 174 mm worked.
CALIBRATION_INSET_MM = 30.0


@dataclass(frozen=True)
class TabletGeometry:
    """A screen's pixel grid and pixel pitch, enough to guess its `TabletFrame`.

    The app reports normalised touches, so `size_px` is only a unit shared with the frame; the
    millimetre size (`size_px * mm_per_px`) is what must be right, for the guess and for the
    calibration corners to stay inside the arm's reach.
    """

    size_px: tuple[int, int]
    mm_per_px: float

    def __post_init__(self) -> None:
        w, h = self.size_px
        if w <= 0 or h <= 0:
            raise ValueError(f"screen size {self.size_px} px must be positive")
        if not (math.isfinite(self.mm_per_px) and self.mm_per_px > 0):
            raise ValueError(f"pixel pitch {self.mm_per_px} mm/px must be a positive number")

    @classmethod
    def from_ppi(cls, size_px: tuple[int, int], ppi: float) -> TabletGeometry:
        if not (math.isfinite(ppi) and ppi > 0):
            raise ValueError(f"pixel density {ppi} ppi must be a positive number")
        return cls(size_px, 25.4 / ppi)

    @property
    def size_mm(self) -> Point:
        return (self.size_px[0] * self.mm_per_px, self.size_px[1] * self.mm_per_px)

    def px(self, mm: float) -> float:
        """A length on the screen, mm -> px."""
        return mm / self.mm_per_px

    def frame(self, centre_mm: Point = TABLET_CENTRE_MM) -> TabletFrame:
        """The guess for this screen centred at `centre_mm`: screen right is arm -y, down is -x."""
        cx, cy = self.size_px[0] / 2, self.size_px[1] / 2
        p = self.mm_per_px
        px_to_mm = Affine(0.0, -p, centre_mm[0] + p * cy, -p, 0.0, centre_mm[1] + p * cx)
        return TabletFrame(px_to_mm, self.size_px)


# The demo tablet: iPad (A16) 11-inch, 2360 x 1640 px at 264 ppi, a 227.1 x 157.8 mm screen.
IPAD_11 = TabletGeometry.from_ppi((2360, 1640), 264.0)


def real_tablet() -> TabletGeometry:
    """The tablet on the real bench: `IPAD_11`, with its pixel density from TABLET_PPI if set."""
    raw = config.get("TABLET_PPI")
    if raw is None:
        return IPAD_11
    try:
        ppi = float(raw)
    except ValueError as error:
        raise ValueError(f"TABLET_PPI={raw!r} is not a number (pixels per inch)") from error
    return TabletGeometry.from_ppi(IPAD_11.size_px, ppi)


def calibrate(
    tap_px: Callable[[Point], Point], guess: TabletFrame, inset_px: float = 100.0
) -> TabletFrame:
    """Tap near the 4 corners of where the tablet is believed to be and fit the real frame.

    `tap_px` sends the arm to a point (mm) and returns the touch (px). The fitted frame maps each
    touch to the command that produced it, so it also absorbs the arm's error at this moment.
    """
    commands = [guess.to_mm(p) for p in guess.corners_px(inset_px)]
    return TabletFrame.from_taps([tap_px(c) for c in commands], commands, guess.size_px)


class Corrector(Protocol):
    """Turns a target into the command to send, and learns from where each tap landed."""

    def command(self, target: Point) -> Point: ...

    def update(self, command: Point, touch: Point) -> None: ...


class NoCorrection:
    """Baseline: send the target as is."""

    def command(self, target: Point) -> Point:
        return target

    def update(self, command: Point, touch: Point) -> None:
        pass


class MeanOffsetCorrector:
    """Learns one constant offset (touch - command) as an exponential moving average."""

    def __init__(
        self,
        alpha: float = 0.3,
        max_correction_mm: float | None = DEFAULT_MAX_CORRECTION_MM,
        max_outlier_mm: float | None = DEFAULT_MAX_OUTLIER_MM,
    ) -> None:
        alpha_val = _finite_real(alpha, "alpha")
        if not (0.0 < alpha_val <= 1.0):
            raise ValueError(f"alpha must be in (0, 1], got {alpha!r}")
        _validate_guard_limits(max_correction_mm, max_outlier_mm)
        self.alpha = alpha_val
        self.max_correction_mm = max_correction_mm
        self.max_outlier_mm = max_outlier_mm
        self.offset: Point = (0.0, 0.0)
        self.skipped_outliers = 0

    def command(self, target: Point) -> Point:
        cmd = _sub(target, self.offset)
        if not (math.isfinite(cmd[0]) and math.isfinite(cmd[1])):
            return target
        return _clamp_correction(target, cmd, self.max_correction_mm)

    def update(self, command: Point, touch: Point) -> None:
        err = distance(command, touch)
        if not math.isfinite(err) or (
            self.max_outlier_mm is not None and err > self.max_outlier_mm
        ):
            self.skipped_outliers += 1
            return
        (ox, oy), (mx, my) = self.offset, _sub(touch, command)
        self.offset = (ox + self.alpha * (mx - ox), oy + self.alpha * (my - oy))


class AffineCorrector:
    """Online affine model of where taps land, fitted by recursive least squares.

    Model: touch = command + G (command - centre) / scale + h, i.e. an affine error that covers a
    constant offset (h) and rotation and scale about `centre` (the 2x2 G). It starts at zero error
    (same as `NoCorrection`). Each tap updates both axes with RLS; `forgetting` < 1 weights old
    taps down so the model follows slow drift (0.95 is a memory of about 20 taps). A tap that misses
    the prediction by more than `jump_mm` means the setup moved (a bump): the covariance is reset
    so the next few taps re-learn quickly instead of being averaged against stale ones.
    The command is the inverse of the model: the point that lands on the target. Corrections are
    clamped to `max_correction_mm` (falling back to the target if the model is near-singular), and
    stray touches are filtered by `OutlierGate` using prediction innovation with 2-tap debounce for
    genuine large steps (capped at `HARD_RAW_OUTLIER_MM`).
    """

    def __init__(
        self,
        centre: Point,
        scale_mm: float = 100.0,
        forgetting: float = 0.95,
        jump_mm: float = 2.0,
        prior: float = 100.0,  # initial RLS covariance: how far the first taps move the model
        max_correction_mm: float | None = DEFAULT_MAX_CORRECTION_MM,
        max_outlier_mm: float | None = DEFAULT_MAX_OUTLIER_MM,
    ) -> None:
        if not isinstance(centre, (tuple, list)) or len(centre) != 2:
            raise ValueError(f"centre must be a (x, y) pair, got {centre!r}")
        cx = _finite_real(centre[0], "centre[0]")
        cy = _finite_real(centre[1], "centre[1]")
        scale_val = _finite_real(scale_mm, "scale_mm")
        if scale_val <= 0.0:
            raise ValueError(f"scale_mm must be > 0, got {scale_mm!r}")
        forgetting_val = _finite_real(forgetting, "forgetting")
        if not (0.0 < forgetting_val <= 1.0):
            raise ValueError(f"forgetting must be in (0, 1], got {forgetting!r}")
        jump_val = _finite_real(jump_mm, "jump_mm")
        if jump_val <= 0.0:
            raise ValueError(f"jump_mm must be finite and > 0, got {jump_mm!r}")
        prior_val = _finite_real(prior, "prior")
        if prior_val <= 0.0:
            raise ValueError(f"prior must be > 0, got {prior!r}")
        _validate_guard_limits(max_correction_mm, max_outlier_mm)
        self.centre: Point = (cx, cy)
        self.scale = scale_val
        self.forgetting = forgetting_val
        self.jump_mm = jump_val
        self.prior = prior_val
        self.max_correction_mm = max_correction_mm
        self.max_outlier_mm = max_outlier_mm
        self.theta_x = [0.0, 0.0, 0.0]  # error_x = theta_x . (u, v, 1)
        self.theta_y = [0.0, 0.0, 0.0]
        self.cov = self._prior_cov()
        self.taps_since_reset = 0  # 0 = just started or just bumped; the model is still settling
        self.skipped_outliers = 0
        self._outlier_gate = OutlierGate()

    def _prior_cov(self) -> list[list[float]]:
        return [[self.prior if i == j else 0.0 for j in range(3)] for i in range(3)]

    def _features(self, p: Point) -> list[float]:
        return [(p[0] - self.centre[0]) / self.scale, (p[1] - self.centre[1]) / self.scale, 1.0]

    def predict(self, command: Point) -> Point:
        """Where a tap sent to `command` is expected to land."""
        phi = self._features(command)
        return (command[0] + _dot(self.theta_x, phi), command[1] + _dot(self.theta_y, phi))

    def command(self, target: Point) -> Point:
        # Solve (I + G / scale) d = target - centre - h for d = command - centre.
        gx, gy, s = self.theta_x, self.theta_y, self.scale
        m11, m12 = 1 + gx[0] / s, gx[1] / s
        m21, m22 = gy[0] / s, 1 + gy[1] / s
        det = m11 * m22 - m12 * m21
        if not math.isfinite(det) or abs(det) < 1e-6:
            return target
        rx = target[0] - self.centre[0] - gx[2]
        ry = target[1] - self.centre[1] - gy[2]
        dx = (m22 * rx - m12 * ry) / det
        dy = (m11 * ry - m21 * rx) / det
        cmd = (self.centre[0] + dx, self.centre[1] + dy)
        if not (math.isfinite(cmd[0]) and math.isfinite(cmd[1])):
            return target
        return _clamp_correction(target, cmd, self.max_correction_mm)

    def _apply_update(self, command: Point, touch: Point, *, force_reset: bool = False) -> None:
        if force_reset or distance(self.predict(command), touch) > self.jump_mm:
            self.cov = self._prior_cov()
            self.taps_since_reset = 0
        self.taps_since_reset += 1
        phi = self._features(command)
        p_phi = [_dot(row, phi) for row in self.cov]
        gain_den = self.forgetting + _dot(phi, p_phi)
        gain = [pf / gain_den for pf in p_phi]
        for theta, measured in zip((self.theta_x, self.theta_y), _sub(touch, command), strict=True):
            residual = measured - _dot(theta, phi)
            for i in range(3):
                theta[i] += gain[i] * residual
        self.cov = [
            [(self.cov[i][j] - gain[i] * p_phi[j]) / self.forgetting for j in range(3)]
            for i in range(3)
        ]

    def update(self, command: Point, touch: Point) -> None:
        if not (
            math.isfinite(command[0])
            and math.isfinite(command[1])
            and math.isfinite(touch[0])
            and math.isfinite(touch[1])
        ):
            self.skipped_outliers += 1
            return
        decision = self._outlier_gate.evaluate(
            command,
            touch,
            self.predict(command),
            max_outlier_mm=self.max_outlier_mm,
        )
        if not decision.accepted:
            self.skipped_outliers += 1
            return
        self._apply_update(command, touch, force_reset=decision.debounced_step)


class ResidualMap:
    """A coarse grid of the leftover error (mm, x and y) over a rectangle of the arm plane.

    The rectangle `lo`..`hi` is split into `cells` (nx, ny) cells; each cell centre holds an error
    vector and the map is bilinear between centres. Outside the centres it holds the edge value
    (no extrapolation), so a tap off the grid gets the nearest learned error, never a runaway one.
    `update` fits the map to one measured residual: each of the (up to) 4 surrounding centres moves
    by its bilinear weight over the weight it has seen so far, a running mean per centre. Once a
    centre has seen `memory` taps' worth of weight it starts forgetting the oldest ones, so the map
    still follows slow changes (temperature, wear) but is not moved much by any single tap.
    """

    def __init__(
        self, lo: Point, hi: Point, cells: tuple[int, int] = (5, 8), memory: float = 100.0
    ) -> None:
        if hi[0] <= lo[0] or hi[1] <= lo[1]:
            raise ValueError("need lo < hi on both axes")
        # memory >= 1: one tap adds at most 1 to a cell's weight, so the step `w / weight` in
        # update() stays <= 1 and never overshoots the measured residual.
        if cells[0] < 1 or cells[1] < 1 or memory < 1:
            raise ValueError("need at least one cell per axis and memory >= 1 (taps)")
        self.lo, self.hi, self.cells, self.memory = lo, hi, cells, memory
        n = cells[0] * cells[1]
        self.values: list[list[float]] = [[0.0, 0.0] for _ in range(n)]
        self.weights = [0.0] * n

    @staticmethod
    def _axis(t: float, lo: float, hi: float, n: int) -> tuple[int, int, float]:
        """Cell centres on either side of `t` along one axis, and the weight of the upper one."""
        pos = (t - lo) / (hi - lo) * n - 0.5  # in cell units: centre i sits at pos == i
        if pos <= 0:
            return 0, 0, 0.0
        if pos >= n - 1:
            return n - 1, n - 1, 0.0
        i = int(pos)
        return i, i + 1, pos - i

    def _stencil(self, p: Point) -> dict[int, float]:
        """Cell index -> bilinear weight for point `p` (weights sum to 1)."""
        i0, i1, fx = self._axis(p[0], self.lo[0], self.hi[0], self.cells[0])
        j0, j1, fy = self._axis(p[1], self.lo[1], self.hi[1], self.cells[1])
        ny = self.cells[1]
        stencil: dict[int, float] = {}
        for i, wx in ((i0, 1 - fx), (i1, fx)):
            for j, wy in ((j0, 1 - fy), (j1, fy)):
                if wx * wy > 0:
                    k = i * ny + j
                    stencil[k] = stencil.get(k, 0.0) + wx * wy
        return stencil

    def value(self, p: Point) -> Point:
        """The learned error at `p` (mm)."""
        ex = ey = 0.0
        for k, w in self._stencil(p).items():
            ex += w * self.values[k][0]
            ey += w * self.values[k][1]
        return (ex, ey)

    def update(self, p: Point, residual: Point) -> None:
        """Move the map at `p` towards the measured `residual`."""
        miss = _sub(residual, self.value(p))
        for k, w in self._stencil(p).items():
            self.weights[k] = min(self.weights[k] + w, self.memory)
            gain = w / self.weights[k]
            self.values[k][0] += gain * miss[0]
            self.values[k][1] += gain * miss[1]


class MapCorrector:
    """Fast + slow correction: an `AffineCorrector` for the pose, a `ResidualMap` for the rest.

    The affine part (offset, rotation, scale) changes when the tablet is bumped and re-learns in a
    few taps. What it cannot express, the arm's position-dependent error (link lengths, gear
    eccentricity), is stable, so the map averages it over hundreds of taps. The map is indexed by
    the command, i.e. in arm coordinates, because that error belongs to the arm: a bump moves the
    tablet, not the arm, so the map stays valid and is kept when the affine part resets.

    Learning splits the error between the two: the affine part learns from the touch with the map's
    error taken out, and the map learns the leftover of the affine prediction. The map only learns
    once the affine part has settled (`settle_taps` after a start or a bump), so the large errors
    of a bump are never written into it. The command inverts both: a few fixed-point steps of
    `command = affine_inverse(target - map(command))`, which converge because the map is smooth.
    """

    def __init__(
        self,
        base: AffineCorrector,
        residual_map: ResidualMap,
        settle_taps: int = 10,
        iterations: int = 3,
    ) -> None:
        self.base = base
        self.map = residual_map
        self.settle_taps = settle_taps
        self.iterations = iterations
        self.skipped_outliers = 0
        self._outlier_gate = OutlierGate()

    def predict(self, command: Point) -> Point:
        (bx, by), (mx, my) = self.base.predict(command), self.map.value(command)
        return (bx + mx, by + my)

    def command(self, target: Point) -> Point:
        command = self.base.command(target)
        for _ in range(self.iterations):
            shifted = _sub(target, self.map.value(command))
            if not (math.isfinite(shifted[0]) and math.isfinite(shifted[1])):
                return target
            command = _clamp_correction(
                target,
                self.base.command(shifted),
                self.base.max_correction_mm,
            )
        return _clamp_correction(target, command, self.base.max_correction_mm)

    def update(self, command: Point, touch: Point) -> None:
        if not (
            math.isfinite(command[0])
            and math.isfinite(command[1])
            and math.isfinite(touch[0])
            and math.isfinite(touch[1])
        ):
            self.skipped_outliers += 1
            return
        decision = self._outlier_gate.evaluate(
            command,
            touch,
            self.predict(command),
            max_outlier_mm=self.base.max_outlier_mm,
        )
        if not decision.accepted:
            self.skipped_outliers += 1
            return
        adjusted = _sub(touch, self.map.value(command))
        leftover = _sub(touch, self.base.predict(command))  # before the affine part learns
        if not all(math.isfinite(v) for v in (*adjusted, *leftover)):
            self.skipped_outliers += 1
            return
        self.base._apply_update(command, adjusted, force_reset=decision.debounced_step)
        if self.base.taps_since_reset > self.settle_taps:
            self.map.update(command, leftover)


class TrialLog:
    """Writes `results/trials.csv` (columns in LOG_COLUMNS), one flushed row per tap.

    Reruns of the default log (`DEFAULT_LOG`) overwrite as before. Non-default paths are opened
    with exclusive mode `'x'` so an existing trial CSV is never truncated and cannot diverge from
    printed `live_chart.py --csv` / `bench_fit` commands; a collision raises `FileExistsError`
    before anything is written.
    """

    def __init__(self, path: Path = DEFAULT_LOG, *, overwrite: bool | None = None) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        allow_overwrite = (
            (target.resolve() == DEFAULT_LOG.resolve()) if overwrite is None else overwrite
        )
        self.path = target
        if allow_overwrite:
            self._file: TextIO = target.open("w", newline="", encoding="utf-8")
        else:
            try:
                self._file = target.open("x", newline="", encoding="utf-8")
            except FileExistsError:
                raise FileExistsError(
                    f"trial CSV already exists and will not be overwritten: {target} "
                    "(re-run morning_setup.py --plan-data-run or pass a fresh --out path)"
                ) from None
        self._writer = csv.writer(self._file)
        self._writer.writerow(LOG_COLUMNS)
        self._last_row_at: float | None = None  # time.monotonic() of the last row written
        self.last_timing: dict[str, float] = {}  # TIMING_FIELDS of the last row, those measured
        # The target_source cell: a string, or a callable read when each row is written.
        self.target_source: str | Callable[[], str] = ""

    def write(
        self,
        trial_id: int,
        target: Point,
        command: Point,
        touch: Point,
        at: float | None = None,
        timing: Mapping[str, float] | None = None,
    ) -> float:
        """Log one tap and return its error in mm. `timing`: seconds per TIMING_FIELDS name."""
        error = distance(touch, target)
        values = (*target, *command, *touch, error)
        stamp = time.time() if at is None else at
        now = time.monotonic()
        measured = _clean_timing(timing)
        if self._last_row_at is not None:
            measured["cycle"] = now - self._last_row_at
        self._last_row_at = now
        self.last_timing = measured
        cells = [f"{measured[name]:.3f}" if name in measured else "" for name in TIMING_FIELDS]
        try:
            source = self.target_source() if callable(self.target_source) else self.target_source
        except Exception:  # a label must never stop a run
            source = ""
        self._writer.writerow(
            [trial_id, *(f"{v:.3f}" for v in values), f"{stamp:.3f}", *cells, source or ""]
        )
        self._file.flush()
        return error

    def close(self) -> None:
        self._file.close()

    def __enter__(self) -> TrialLog:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def _clean_timing(timing: object) -> dict[str, float]:
    """The finite, non-negative TIMING_FIELDS values of `timing`; never raises."""
    clean: dict[str, float] = {}
    if not isinstance(timing, Mapping):
        return clean
    for name in TIMING_FIELDS:
        try:
            value = float(timing[name])
        except Exception:
            continue
        if math.isfinite(value) and value >= 0.0:
            clean[name] = value
    return clean


def timing_summary(timings: Sequence[Mapping[str, float]]) -> str:
    """One line with the mean seconds per phase over `timings` (TrialLog.last_timing rows)."""
    try:
        parts = []
        for name in TIMING_FIELDS:
            values = [t[name] for t in timings if name in t]
            if values:
                parts.append(f"{name} {sum(values) / len(values):.2f}")
        return f"timing over {len(timings)} trials (mean s): " + (", ".join(parts) or "none")
    except Exception as error:  # a summary must never stop a run
        return f"timing summary unavailable ({error!r})"


def run_trial(
    trial_id: int,
    target: Point,
    corrector: Corrector,
    tap: Callable[[Point], Point],
    log: TrialLog | None = None,
    timing: Mapping[str, float] | None = None,
    truth: Point | None = None,
) -> float:
    """One tap: command, tap, learn, log. `tap` sends the arm and returns the touch in mm.

    `timing` (TIMING_FIELDS -> seconds) is read when the row is written, so `tap` may fill it.
    `truth` (camera/VLM targets): the arm aims at `target`, but the tap is logged and scored
    against `truth`, the app's own target, so the error includes the perception error. The
    corrector learns from command -> touch only, so it is unaffected.
    """
    command = corrector.command(target)
    touch = tap(command)
    corrector.update(command, touch)
    scored = target if truth is None else truth
    if not log:
        return distance(touch, scored)
    if timing is None:
        return log.write(trial_id, scored, command, touch)
    return log.write(trial_id, scored, command, touch, None, timing)
