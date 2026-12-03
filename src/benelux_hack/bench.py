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
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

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


def distance(p: Point, q: Point) -> float:
    return math.hypot(p[0] - q[0], p[1] - q[1])


def _sub(p: Point, q: Point) -> Point:
    return (p[0] - q[0], p[1] - q[1])


def _dot(u: Sequence[float], v: Sequence[float]) -> float:
    return sum(a * b for a, b in zip(u, v, strict=True))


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
        a, b, d, e = self.e / det, -self.b / det, -self.d / det, self.a / det
        return Affine(a, b, -(a * self.c + b * self.f), d, e, -(d * self.c + e * self.f))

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
        m = d["px_to_mm"]
        affine = Affine(*(float(m[k]) for k in "abcdef"))
        return cls(affine, (int(d["size_px"][0]), int(d["size_px"][1])))

    def save(self, path: str | Path = DEFAULT_FRAME) -> Path:
        """Save the frame (e.g. after the 4-corner calibration) so the cameras can use it."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2))
        return path

    @classmethod
    def load(cls, path: str | Path = DEFAULT_FRAME) -> TabletFrame:
        return cls.from_dict(json.loads(Path(path).read_text()))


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

    def __init__(self, alpha: float = 0.3) -> None:
        self.alpha = alpha
        self.offset: Point = (0.0, 0.0)

    def command(self, target: Point) -> Point:
        return _sub(target, self.offset)

    def update(self, command: Point, touch: Point) -> None:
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
    The command is the inverse of the model: the point that lands on the target.
    """

    def __init__(
        self,
        centre: Point,
        scale_mm: float = 100.0,
        forgetting: float = 0.95,
        jump_mm: float = 2.0,
        prior: float = 100.0,  # initial RLS covariance: how far the first taps move the model
    ) -> None:
        self.centre = centre
        self.scale = scale_mm
        self.forgetting = forgetting
        self.jump_mm = jump_mm
        self.prior = prior
        self.theta_x = [0.0, 0.0, 0.0]  # error_x = theta_x . (u, v, 1)
        self.theta_y = [0.0, 0.0, 0.0]
        self.cov = self._prior_cov()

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
        rx = target[0] - self.centre[0] - gx[2]
        ry = target[1] - self.centre[1] - gy[2]
        det = m11 * m22 - m12 * m21
        dx = (m22 * rx - m12 * ry) / det
        dy = (m11 * ry - m21 * rx) / det
        return (self.centre[0] + dx, self.centre[1] + dy)

    def update(self, command: Point, touch: Point) -> None:
        if distance(self.predict(command), touch) > self.jump_mm:
            self.cov = self._prior_cov()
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


class TrialLog:
    """Writes `results/trials.csv` (columns in LOG_COLUMNS), one flushed row per tap."""

    def __init__(self, path: Path = DEFAULT_LOG) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file = path.open("w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        self._writer.writerow(LOG_COLUMNS)

    def write(
        self, trial_id: int, target: Point, command: Point, touch: Point, at: float | None = None
    ) -> float:
        """Log one tap and return its error in mm."""
        error = distance(touch, target)
        values = (*target, *command, *touch, error)
        stamp = time.time() if at is None else at
        self._writer.writerow([trial_id, *(f"{v:.3f}" for v in values), f"{stamp:.3f}"])
        self._file.flush()
        return error

    def close(self) -> None:
        self._file.close()

    def __enter__(self) -> TrialLog:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def run_trial(
    trial_id: int,
    target: Point,
    corrector: Corrector,
    tap: Callable[[Point], Point],
    log: TrialLog | None = None,
) -> float:
    """One tap: command, tap, learn, log. `tap` sends the arm and returns the touch in mm."""
    command = corrector.command(target)
    touch = tap(command)
    corrector.update(command, touch)
    return log.write(trial_id, target, command, touch) if log else distance(touch, target)
