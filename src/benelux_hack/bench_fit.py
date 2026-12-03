"""Real-to-sim calibration: fit `SimTablet` from logged trials and enforce tap bounds.

Reads `(command, touch)` pairs from `results/trials.csv` (`LOG_COLUMNS`), fits an empirical
`SimConfig` (offset, rotation, scale and per-axis noise) using `Affine.fit`, and returns a
`SimTablet` parameterized from the real setup so offline simulation and training match hardware.

Also provides `tap_in_bounds` to model real off-glass misses and Dobot workspace limits without
touching any hardware. Pure Python, zero external dependencies.
"""

from __future__ import annotations

import csv
import math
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
    """Empirical `SimTablet` parameters fitted from logged `(command, touch)` pairs."""

    offset_mm: Point
    rotation_deg: float
    scale: float
    noise_mm: float
    residual_rms_mm: float
    n_trials: int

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


def fit_sim_config(pairs: Sequence[tuple[Point, Point]], *, centre: Point = CENTRE_MM) -> SimConfig:
    """Fit a `SimConfig` (offset, rotation, scale, noise) from `(command, touch)` pairs in mm."""
    if len(pairs) < 3:
        raise ValueError(
            f"need at least 3 (command, touch) pairs to fit SimConfig, got {len(pairs)}"
        )
    commands: list[Point] = []
    touches: list[Point] = []
    for cmd, touch in pairs:
        if not all(math.isfinite(v) for v in (*cmd, *touch)):
            raise ValueError("all command and touch coordinates must be finite")
        commands.append(cmd)
        touches.append(touch)

    affine = Affine.fit(commands, touches)
    det = affine.a * affine.e - affine.b * affine.d
    # Closest similarity matrix s * R(theta) to [[a, b], [d, e]] in Frobenius norm.
    sc = 0.5 * (affine.a + affine.e)
    ss = 0.5 * (affine.d - affine.b)
    scale = math.hypot(sc, ss)
    if det <= 0.0 or scale <= 1e-9:
        raise ValueError("fitted command->touch map is degenerate or reflected")

    rotation_rad = math.atan2(ss, sc)
    rotation_deg = math.degrees(rotation_rad)

    n = len(pairs)
    cx, cy = centre
    mean_cmd_x = sum(p[0] for p in commands) / n
    mean_cmd_y = sum(p[1] for p in commands) / n
    mean_touch_x = sum(p[0] for p in touches) / n
    mean_touch_y = sum(p[1] for p in touches) / n
    mdx, mdy = mean_cmd_x - cx, mean_cmd_y - cy
    ox = mean_touch_x - cx - (sc * mdx - ss * mdy)
    oy = mean_touch_y - cy - (ss * mdx + sc * mdy)
    offset_mm: Point = (ox, oy)

    sq_sum = 0.0
    for (cmd_x, cmd_y), (touch_x, touch_y) in pairs:
        dx, dy = cmd_x - cx, cmd_y - cy
        pred_x = cx + (sc * dx - ss * dy) + ox
        pred_y = cy + (ss * dx + sc * dy) + oy
        sq_sum += (touch_x - pred_x) ** 2 + (touch_y - pred_y) ** 2

    residual_rms_mm = math.sqrt(sq_sum / n)
    dof = 2 * n - 4  # 4 similarity parameters: offset (2), rotation (1), scale (1)
    noise_mm = math.sqrt(sq_sum / dof) if dof > 0 else 0.0
    return SimConfig(
        offset_mm=offset_mm,
        rotation_deg=rotation_deg,
        scale=scale,
        noise_mm=noise_mm,
        residual_rms_mm=residual_rms_mm,
        n_trials=n,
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
