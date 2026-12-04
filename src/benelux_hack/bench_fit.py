"""Real-to-sim calibration: fit `SimTablet` from logged trials and enforce tap bounds.

Reads `(command, touch)` pairs from `results/trials.csv` (`LOG_COLUMNS`), fits an empirical
`SimConfig` (offset, rotation, scale and per-axis noise) using `Affine.fit`, and returns a
`SimTablet` parameterized from the real setup so offline simulation and training match hardware.

Also provides `tap_in_bounds` to model real off-glass misses and Dobot workspace limits without
touching any hardware. Pure Python, zero external dependencies.

Read-only CLI (prints the fit, including the recommended bump threshold `recommended_jump_mm`):

    python -m benelux_hack.bench_fit results/trials_affine_20261204_0915.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from benelux_hack.bench import DEFAULT_LOG, LOG_COLUMNS, Affine, Point
from benelux_hack.bench_sim import CENTRE_MM, SimTablet
from benelux_hack.dobot import Workspace

DEFAULT_WORKSPACE = Workspace()
REQUIRED_COLUMNS = ("command_x_mm", "command_y_mm", "touch_x_mm", "touch_y_mm")


@dataclass(frozen=True)
class SimConfig:
    """Empirical `SimTablet` parameters fitted from logged `(command, touch)` pairs.

    The pose (offset, rotation, scale) is the one after the last bump found in the log, i.e. where
    the tablet is now. `noise_mm` pools the scatter within each stretch between bumps, so a bump
    does not inflate it. `bumps` are the indices of the pairs where a new pose started.
    """

    offset_mm: Point
    rotation_deg: float
    scale: float
    noise_mm: float
    residual_rms_mm: float
    n_trials: int
    pose_trials: int = 0  # pairs after the last bump, which the pose is fitted on
    bumps: tuple[int, ...] = ()

    def to_tablet(self, seed: int = 0, nonlinearity_mm: float = 0.0) -> SimTablet:
        """Build a `SimTablet` matching this empirical fit."""
        return SimTablet(
            seed=seed,
            offset_mm=self.offset_mm,
            rotation_deg=self.rotation_deg,
            scale=self.scale,
            nonlinearity_mm=nonlinearity_mm,
            noise_mm=self.noise_mm,
        )

    def to_dict(self) -> dict[str, Any]:
        """Plain JSON-serializable view of the fitted parameters."""
        return {
            "offset_mm": [self.offset_mm[0], self.offset_mm[1]],
            "rotation_deg": self.rotation_deg,
            "scale": self.scale,
            "noise_mm": self.noise_mm,
            "residual_rms_mm": self.residual_rms_mm,
            "n_trials": self.n_trials,
            "pose_trials": self.pose_trials,
            "bumps": list(self.bumps),
            "recommended_jump_mm": recommend_jump_mm(self.noise_mm),
        }


def recommend_jump_mm(noise_mm: float) -> float:
    """Suggested `AffineCorrector(jump_mm=...)` bump threshold for a given per-axis noise (mm)."""
    if not math.isfinite(noise_mm) or noise_mm < 0.0:
        raise ValueError(f"noise_mm must be finite and non-negative, got {noise_mm!r}")
    return max(2.0, round(6.5 * noise_mm, 1))


def load_trial_pairs(csv_path: Path | str = DEFAULT_LOG) -> list[tuple[Point, Point]]:
    """Read `(command_mm, touch_mm)` pairs from a `trials.csv` log (`LOG_COLUMNS`)."""
    path = Path(csv_path)
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or ())
        missing = [col for col in REQUIRED_COLUMNS if col not in fields]
        if missing:
            raise ValueError(
                f"{path} is missing required columns {missing}; expected {LOG_COLUMNS}"
            )
        pairs: list[tuple[Point, Point]] = []
        for row_num, row in enumerate(reader, start=2):
            raw = [row.get(col) for col in REQUIRED_COLUMNS]
            if any(value is None or not value.strip() for value in raw):
                continue
            try:
                cx, cy, tx, ty = (float(value) for value in raw)  # type: ignore[arg-type]
            except ValueError as error:
                raise ValueError(f"{path}:{row_num}: invalid numeric value") from error
            if not all(math.isfinite(v) for v in (cx, cy, tx, ty)):
                raise ValueError(f"{path}:{row_num}: non-finite coordinate")
            pairs.append(((cx, cy), (tx, ty)))
    return pairs


@dataclass(frozen=True)
class _Pose:
    """touch = centre + s * R(theta) * (command - centre) + offset, as `SimTablet` models it."""

    sc: float  # s * cos(theta)
    ss: float  # s * sin(theta)
    offset: Point

    def predict(self, command: Point) -> Point:
        cx, cy = CENTRE_MM
        dx, dy = command[0] - cx, command[1] - cy
        return (
            cx + self.sc * dx - self.ss * dy + self.offset[0],
            cy + self.ss * dx + self.sc * dy + self.offset[1],
        )

    def sq_error(self, pairs: Sequence[tuple[Point, Point]]) -> float:
        total = 0.0
        for command, touch in pairs:
            px, py = self.predict(command)
            total += (touch[0] - px) ** 2 + (touch[1] - py) ** 2
        return total


def _fit_pose(pairs: Sequence[tuple[Point, Point]]) -> _Pose:
    """Least-squares similarity map about `CENTRE_MM` (the centre `SimTablet` rotates about)."""
    commands = [c for c, _ in pairs]
    touches = [t for _, t in pairs]
    affine = Affine.fit(commands, touches)
    det = affine.a * affine.e - affine.b * affine.d
    # Closest similarity matrix s * R(theta) to [[a, b], [d, e]] in Frobenius norm.
    sc = 0.5 * (affine.a + affine.e)
    ss = 0.5 * (affine.d - affine.b)
    if det <= 0.0 or math.hypot(sc, ss) <= 1e-9:
        raise ValueError("fitted command->touch map is degenerate or reflected")
    n = len(pairs)
    cx, cy = CENTRE_MM
    mdx = sum(c[0] for c in commands) / n - cx
    mdy = sum(c[1] for c in commands) / n - cy
    ox = sum(t[0] for t in touches) / n - cx - (sc * mdx - ss * mdy)
    oy = sum(t[1] for t in touches) / n - cy - (ss * mdx + sc * mdy)
    return _Pose(sc, ss, (ox, oy))


MIN_SEGMENT = 5  # pairs needed before a stretch's pose is trusted to spot the next bump


def find_bumps(pairs: Sequence[tuple[Point, Point]], jump_mm: float = 2.0) -> list[int]:
    """Indices where the setup moved: two taps in a row miss the current pose by > `jump_mm`.

    Same idea and default as `AffineCorrector(jump_mm=2.0)`. Two misses in a row are needed so
    that one noisy tap does not split the log.
    """
    bumps: list[int] = []
    start = 0
    i = MIN_SEGMENT
    while i < len(pairs) - 1:
        if i - start < MIN_SEGMENT:
            i += 1
            continue
        pose = _fit_pose(pairs[start:i])

        def misses(k: int, pose: _Pose = pose) -> bool:
            px, py = pose.predict(pairs[k][0])
            return math.hypot(pairs[k][1][0] - px, pairs[k][1][1] - py) > jump_mm

        if misses(i) and misses(i + 1):
            bumps.append(i)
            start = i
        i += 1
    return bumps


def fit_sim_config(pairs: Sequence[tuple[Point, Point]], jump_mm: float = 2.0) -> SimConfig:
    """Fit a `SimConfig` from `(command, touch)` pairs in mm, splitting the log at bumps."""
    if len(pairs) < 3:
        raise ValueError(
            f"need at least 3 (command, touch) pairs to fit SimConfig, got {len(pairs)}"
        )
    for cmd, touch in pairs:
        if not all(math.isfinite(v) for v in (*cmd, *touch)):
            raise ValueError("all command and touch coordinates must be finite")

    bumps = find_bumps(pairs, jump_mm)
    starts = [0, *bumps]
    segments = [pairs[a:b] for a, b in zip(starts, [*bumps, len(pairs)], strict=True)]
    current = segments[-1]
    if len(current) < 3:  # a bump in the last couple of taps: not enough to fit the new pose
        raise ValueError(f"only {len(current)} taps after the last bump: log a few more")
    pose = _fit_pose(current)
    # Noise from the scatter within each stretch long enough to fit (4 parameters per stretch).
    sq_sum, dof = 0.0, 0
    for segment in segments:
        if len(segment) >= 3:
            sq_sum += _fit_pose(segment).sq_error(segment)
            dof += 2 * len(segment) - 4
    noise_mm = math.sqrt(sq_sum / dof) if dof > 0 else 0.0
    return SimConfig(
        offset_mm=pose.offset,
        rotation_deg=math.degrees(math.atan2(pose.ss, pose.sc)),
        scale=math.hypot(pose.sc, pose.ss),
        noise_mm=noise_mm,
        residual_rms_mm=math.sqrt(pose.sq_error(current) / len(current)),
        n_trials=len(pairs),
        pose_trials=len(current),
        bumps=tuple(bumps),
    )


def fit_sim_tablet(
    csv_path: Path | str = DEFAULT_LOG, seed: int = 0
) -> tuple[SimConfig, SimTablet]:
    """Read a real tap log CSV, fit `SimConfig`, and return `(config, SimTablet)`."""
    pairs = load_trial_pairs(csv_path)
    cfg = fit_sim_config(pairs)
    return cfg, cfg.to_tablet(seed=seed)


def in_workspace(command_mm: Point, workspace: Workspace = DEFAULT_WORKSPACE) -> bool:
    """Return True if `(x, y)` mm lies inside the Dobot horizontal workspace box and reach."""
    x, y = command_mm
    if not (math.isfinite(x) and math.isfinite(y)):
        return False
    return (
        workspace.x[0] <= x <= workspace.x[1]
        and workspace.y[0] <= y <= workspace.y[1]
        and math.hypot(x, y) <= workspace.max_reach
    )


def tap_in_bounds(
    tablet: SimTablet,
    command_mm: Point,
    *,
    workspace: Workspace = DEFAULT_WORKSPACE,
) -> Point | None:
    """Tap `tablet` at `command_mm`; return touch pixels or `None` on workspace/off-glass miss."""
    if not in_workspace(command_mm, workspace):
        return None
    px = tablet.tap(command_mm)
    w, h = tablet.frame.size_px
    if not (0.0 <= px[0] <= w and 0.0 <= px[1] <= h):
        return None
    return px


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fit noise, pose and the bump threshold from a trials CSV (read-only)."
    )
    parser.add_argument("csv", type=Path, nargs="?", default=DEFAULT_LOG, help="trials CSV")
    parser.add_argument(
        "--jump-mm", type=float, default=2.0, help="bump detection threshold, mm (default 2)"
    )
    args = parser.parse_args(argv)
    if not math.isfinite(args.jump_mm) or args.jump_mm <= 0:
        parser.error("--jump-mm must be a finite number > 0")
    try:
        fit = fit_sim_config(load_trial_pairs(args.csv), jump_mm=args.jump_mm)
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(json.dumps(fit.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
