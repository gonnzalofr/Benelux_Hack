"""In-context neural corrector and domain-randomized tap-bench simulator.

Provides:
- `EpisodeConfig`, `BumpEvent`, `TapStep`, and `RandomizedBench`: pure-Python simulator covering
  random tablet mounting, nonlinear arm error fields, directional backlash/hysteresis, per-axis
  tap noise, mid-episode bumps, stray outlier touches, and empirical `from_csv` augmentation.
- `InContextCorrectorNet` (lazy-imported PyTorch `nn.Module`): compact Pre-LN Transformer that
  adapts online from the last `K` taps without memorizing any single tablet placement.
- `NumpyTransformerWeights` & `NeuralCorrector`: exact pure-NumPy inference (< 1 ms on CPU)
  implementing `bench.Corrector` with safety bounds (`max_correction_mm`, `max_outlier_mm`).

Top-level imports use only the Python standard library and internal `benelux_hack` modules so CI
and lightweight environments without NumPy or PyTorch stay import-safe.
"""

from __future__ import annotations

import argparse
import math
import os
import platform
import random
import statistics
import tempfile
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from benelux_hack.bench import (
    DEFAULT_MAX_CORRECTION_MM,
    DEFAULT_MAX_OUTLIER_MM,
    OutlierGate,
    Point,
    _clamp_correction,
    _validate_guard_limits,
    distance,
)
from benelux_hack.bench_fit import SimConfig, fit_sim_config, load_trial_pairs
from benelux_hack.bench_sim import BASE_HARMONIC, CENTRE_MM, RADIAL_PERIOD_MM

if TYPE_CHECKING:
    import numpy as np

__all__ = [
    "DEFAULT_CONTEXT_LEN",
    "DEFAULT_D_FF",
    "DEFAULT_D_MODEL",
    "DEFAULT_NHEAD",
    "DEFAULT_NUM_LAYERS",
    "ERR_SCALE_MM",
    "HISTORY_RAW_DIM",
    "NPZ_FORMAT_VERSION",
    "POS_SCALE_MM",
    "QUERY_RAW_DIM",
    "SCREEN_HALF_MM",
    "BumpEvent",
    "EpisodeConfig",
    "NeuralCorrector",
    "NumpyTransformerWeights",
    "RandomizedBench",
    "TapStep",
    "benchmark_numpy_latency",
    "build_history_rows",
    "build_query_row",
    "export_weights_npz",
    "load_empirical_config",
    "load_weights_npz",
    "to_numpy_weights",
]

# Input / output scaling constants shared by PyTorch training and NumPy inference.
POS_SCALE_MM = 100.0
ERR_SCALE_MM = 10.0
UNIT_DIR_EPS = 1e-6
LAYER_NORM_EPS = 1e-5
GELU_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)
GELU_TANH_COEF = 0.044715

# Default architecture dimensions (~410k params, < 1 ms CPU inference).
DEFAULT_CONTEXT_LEN = 16
DEFAULT_D_MODEL = 128
DEFAULT_NHEAD = 4
DEFAULT_NUM_LAYERS = 3
DEFAULT_D_FF = 256

HISTORY_RAW_DIM = 7
QUERY_RAW_DIM = 2
HISTORY_AUG_DIM = 12
QUERY_AUG_DIM = 6
NPZ_FORMAT_VERSION = 1

# Safe target half-extents (mm) around CENTRE_MM: inside both SIM_TABLET (218x136) and IPAD_11
# (227x158) with edge margin, and inside the Dobot workspace box + 310 mm reach.
SCREEN_HALF_MM: Point = (60.0, 96.0)

_USE_CURRENT_PREV: Any = object()
_TORCH_MODEL_CLASS: type[Any] | None = None


def _require_numpy() -> Any:
    try:
        import numpy as np
    except ImportError as error:
        raise ImportError(
            "NumPy is required for NumpyTransformerWeights / .npz inference. "
            "Install numpy in your environment."
        ) from error
    return np


def _require_torch() -> Any:
    try:
        import torch
    except ImportError as error:
        raise ImportError(
            "PyTorch is required for InContextCorrectorNet training or .pt checkpoints. "
            "Install torch, or use NeuralCorrector.from_npz(...) for NumPy-only inference."
        ) from error
    return torch


def _sigmoid(x: float) -> float:
    if not math.isfinite(x):
        return 0.0
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


# -- Domain-randomized simulator (pure Python) ------------------------------------------------


@dataclass(frozen=True)
class BumpEvent:
    """Mid-episode mechanical bump applied right before tap `step`."""

    step: int
    shift_mm: Point
    rotation_deg: float = 0.0

    def __post_init__(self) -> None:
        if self.step < 0:
            raise ValueError(f"bump step must be >= 0, got {self.step}")
        if not all(math.isfinite(v) for v in (*self.shift_mm, self.rotation_deg)):
            raise ValueError("bump shift_mm and rotation_deg must be finite")


@dataclass(frozen=True)
class EpisodeConfig:
    """Parameters defining one domain-randomized simulated tapping episode."""

    offset_mm: Point = (0.0, 0.0)
    rotation_deg: float = 0.0
    scale: float = 1.0
    nonlinearity_mm: float = 0.8
    phases: tuple[float, float, float] = (0.0, 0.0, 0.0)
    radial_period_mm: float = RADIAL_PERIOD_MM
    base_harmonic: float = float(BASE_HARMONIC)
    backlash_mm: float = 0.0
    noise_mm: Point = (0.3, 0.3)
    bumps: tuple[BumpEvent, ...] = ()
    outlier_prob: float = 0.0
    outlier_range_mm: tuple[float, float] = (30.0, 70.0)
    centre_mm: Point = CENTRE_MM
    screen_half_mm: Point = SCREEN_HALF_MM

    def __post_init__(self) -> None:
        scalars = (
            *self.offset_mm,
            self.rotation_deg,
            self.scale,
            self.nonlinearity_mm,
            *self.phases,
            self.radial_period_mm,
            self.base_harmonic,
            self.backlash_mm,
            *self.noise_mm,
            self.outlier_prob,
            *self.outlier_range_mm,
            *self.centre_mm,
            *self.screen_half_mm,
        )
        if not all(math.isfinite(v) for v in scalars):
            raise ValueError("all EpisodeConfig numeric parameters must be finite")
        if self.scale <= 0.0:
            raise ValueError(f"scale must be > 0, got {self.scale}")
        if self.nonlinearity_mm < 0.0:
            raise ValueError(f"nonlinearity_mm must be >= 0, got {self.nonlinearity_mm}")
        if self.radial_period_mm <= 0.0:
            raise ValueError(f"radial_period_mm must be > 0, got {self.radial_period_mm}")
        if self.backlash_mm < 0.0:
            raise ValueError(f"backlash_mm must be >= 0, got {self.backlash_mm}")
        if self.noise_mm[0] < 0.0 or self.noise_mm[1] < 0.0:
            raise ValueError(f"noise_mm must be >= 0 on both axes, got {self.noise_mm}")
        if not (0.0 <= self.outlier_prob < 1.0):
            raise ValueError(f"outlier_prob must be in [0, 1), got {self.outlier_prob}")
        if self.outlier_range_mm[0] < 0.0 or self.outlier_range_mm[1] < self.outlier_range_mm[0]:
            raise ValueError(f"invalid outlier_range_mm={self.outlier_range_mm}")
        if self.screen_half_mm[0] <= 0.0 or self.screen_half_mm[1] <= 0.0:
            raise ValueError(f"screen_half_mm must be > 0, got {self.screen_half_mm}")

    @classmethod
    def sample(
        cls,
        rng: random.Random,
        *,
        n_steps: int = 80,
        empirical: SimConfig | None = None,
        empirical_mix: float = 0.5,
        centre_mm: Point = CENTRE_MM,
        screen_half_mm: Point = SCREEN_HALF_MM,
    ) -> EpisodeConfig:
        """Draw a randomized episode config covering realistic Dobot + tablet variations."""
        use_empirical = empirical is not None and rng.random() < empirical_mix
        if use_empirical and empirical is not None:
            offset_mm = (
                _clamp(empirical.offset_mm[0] + rng.uniform(-4.0, 4.0), -10.0, 10.0),
                _clamp(empirical.offset_mm[1] + rng.uniform(-4.0, 4.0), -10.0, 10.0),
            )
            rotation_deg = _clamp(empirical.rotation_deg + rng.uniform(-2.5, 2.5), -5.0, 5.0)
            scale = _clamp(empirical.scale + rng.uniform(-0.02, 0.02), 0.96, 1.04)
            base_noise = _clamp(empirical.noise_mm, 0.1, 0.7)
            noise_mm = (
                _clamp(base_noise * rng.uniform(0.7, 1.3), 0.1, 0.7),
                _clamp(base_noise * rng.uniform(0.7, 1.3), 0.1, 0.7),
            )
        else:
            offset_mm = (rng.uniform(-10.0, 10.0), rng.uniform(-10.0, 10.0))
            rotation_deg = rng.uniform(-5.0, 5.0)
            scale = rng.uniform(0.96, 1.04)
            noise_mm = (rng.uniform(0.1, 0.7), rng.uniform(0.1, 0.7))

        bumps: list[BumpEvent] = []
        if n_steps >= 20:
            n_bumps = rng.randint(1, 3)
            # Partition the interior [8, n_steps - 6] so consecutive bumps have room to settle.
            lo_step = 8
            hi_step = n_steps - 6
            span = max(1, (hi_step - lo_step) // n_bumps)
            for idx in range(n_bumps):
                seg_lo = lo_step + idx * span
                seg_hi = min(hi_step, seg_lo + max(1, span - 4))
                step = rng.randint(seg_lo, max(seg_lo, seg_hi))
                mag = rng.uniform(3.0, 10.0)
                ang = rng.uniform(0.0, 2.0 * math.pi)
                bumps.append(
                    BumpEvent(
                        step=step,
                        shift_mm=(mag * math.cos(ang), mag * math.sin(ang)),
                        rotation_deg=rng.uniform(-4.0, 4.0),
                    )
                )

        return cls(
            offset_mm=offset_mm,
            rotation_deg=rotation_deg,
            scale=scale,
            nonlinearity_mm=rng.uniform(0.0, 2.0),
            phases=(
                rng.uniform(0.0, 2.0 * math.pi),
                rng.uniform(0.0, 2.0 * math.pi),
                rng.uniform(0.0, 2.0 * math.pi),
            ),
            radial_period_mm=rng.uniform(100.0, 150.0),
            base_harmonic=rng.uniform(4.5, 7.5),
            backlash_mm=rng.uniform(0.0, 0.8),
            noise_mm=noise_mm,
            bumps=tuple(bumps),
            outlier_prob=rng.uniform(0.0, 0.03),
            outlier_range_mm=(30.0, 70.0),
            centre_mm=centre_mm,
            screen_half_mm=screen_half_mm,
        )

    @classmethod
    def from_csv(
        cls,
        csv_path: Path | str,
        rng: random.Random,
        *,
        n_steps: int = 80,
        empirical_mix: float = 0.7,
        jump_mm: float = 2.0,
    ) -> EpisodeConfig:
        """Fit empirical parameters from a `trials.csv` log and sample an augmented episode."""
        empirical = load_empirical_config(csv_path, jump_mm=jump_mm)
        return cls.sample(rng, n_steps=n_steps, empirical=empirical, empirical_mix=empirical_mix)


def load_empirical_config(csv_path: Path | str, *, jump_mm: float = 2.0) -> SimConfig:
    """Read `trials.csv` via `bench_fit` and return its fitted `SimConfig`."""
    pairs = load_trial_pairs(csv_path)
    return fit_sim_config(pairs, jump_mm=jump_mm)


@dataclass(frozen=True)
class TapStep:
    """One simulated tap produced by `RandomizedBench.rollout`."""

    step: int
    target: Point
    command: Point
    touch: Point
    true_landing: Point
    stylus_touch: Point
    optimal_command: Point
    bumped: bool
    is_outlier: bool

    @property
    def error_mm(self) -> float:
        """Distance from the physical stylus landing (with tap noise, sans stray palm glitch)."""
        return distance(self.stylus_touch, self.target)

    @property
    def raw_error_mm(self) -> float:
        """Distance from the reported touch (including any stray outlier) to the target."""
        return distance(self.touch, self.target)


class RandomizedBench:
    """Domain-randomized Dobot + tablet simulator in arm millimetres (pure Python).

    Generalizes `bench_sim.SimTablet` with directional backlash along `command - prev_command`,
    per-axis Gaussian tap noise, multiple scheduled bumps, and stray outlier touches.
    """

    def __init__(self, config: EpisodeConfig, seed: int = 0) -> None:
        self.config = config
        self.rng = random.Random(seed)
        self.offset: Point = config.offset_mm
        self.rotation: float = math.radians(config.rotation_deg)
        self.prev_command: Point | None = None
        self.step_index: int = 0
        self._bump_by_step: dict[int, BumpEvent] = {}
        for bump in config.bumps:
            if bump.step in self._bump_by_step:
                prev = self._bump_by_step[bump.step]
                self._bump_by_step[bump.step] = BumpEvent(
                    step=bump.step,
                    shift_mm=(
                        prev.shift_mm[0] + bump.shift_mm[0],
                        prev.shift_mm[1] + bump.shift_mm[1],
                    ),
                    rotation_deg=prev.rotation_deg + bump.rotation_deg,
                )
            else:
                self._bump_by_step[bump.step] = bump
        self._applied_bumps: set[int] = set()

    @classmethod
    def from_csv(
        cls,
        csv_path: Path | str,
        seed: int = 0,
        *,
        n_steps: int = 80,
        empirical_mix: float = 0.7,
        jump_mm: float = 2.0,
    ) -> RandomizedBench:
        """Build a `RandomizedBench` anchored to empirical noise/pose from `trials.csv`."""
        cfg = EpisodeConfig.from_csv(
            csv_path,
            random.Random(seed),
            n_steps=n_steps,
            empirical_mix=empirical_mix,
            jump_mm=jump_mm,
        )
        return cls(cfg, seed=seed + 1)

    def arm_error_mm(self, command: Point) -> Point:
        """Smooth position-dependent arm error in arm coordinates (invariant to tablet bumps)."""
        amp = self.config.nonlinearity_mm
        if amp == 0.0:
            return (0.0, 0.0)
        r = math.hypot(command[0], command[1])
        theta = math.atan2(command[1], command[0])
        p0, p1, p2 = self.config.phases
        wave = 2.0 * math.pi * r / self.config.radial_period_mm
        radial = amp * (0.7 * math.sin(wave + p0) + 0.5 * math.cos(3.0 * theta + p2))
        sideways = amp * math.sin(self.config.base_harmonic * theta + p1)
        c, s = math.cos(theta), math.sin(theta)
        return (radial * c - sideways * s, radial * s + sideways * c)

    def backlash_error_mm(self, command: Point, prev_command: Point | None) -> Point:
        """Directional hysteresis lag along unit(`command - prev_command`)."""
        mag = self.config.backlash_mm
        if mag == 0.0 or prev_command is None:
            return (0.0, 0.0)
        dx = command[0] - prev_command[0]
        dy = command[1] - prev_command[1]
        step_len = math.hypot(dx, dy)
        if step_len <= 1e-9:
            return (0.0, 0.0)
        scale = -mag / step_len
        return (dx * scale, dy * scale)

    def landing_mm(self, command: Point, prev_command: Any = _USE_CURRENT_PREV) -> Point:
        """Noiseless stylus landing position (mm) for `command`."""
        prev = self.prev_command if prev_command is _USE_CURRENT_PREV else prev_command
        ex, ey = self.arm_error_mm(command)
        bx, by = self.backlash_error_mm(command, prev)
        cx, cy = self.config.centre_mm
        dx = command[0] + ex + bx - cx
        dy = command[1] + ey + by - cy
        c, s = math.cos(self.rotation), math.sin(self.rotation)
        x = cx + self.config.scale * (c * dx - s * dy) + self.offset[0]
        y = cy + self.config.scale * (s * dx + c * dy) + self.offset[1]
        return (x, y)

    def optimal_command(
        self,
        target: Point,
        prev_command: Any = _USE_CURRENT_PREV,
        *,
        iterations: int = 6,
        tol_mm: float = 0.05,
    ) -> Point:
        """Fixed-point inverse `c*` such that `landing_mm(c*, prev_command) == target`.

        Raises `ValueError` if the fixed-point iterate does not converge within `tol_mm`.
        """
        if iterations < 1:
            raise ValueError(f"iterations must be >= 1, got {iterations}")
        if not (math.isfinite(tol_mm) and tol_mm > 0.0):
            raise ValueError(f"tol_mm must be finite and > 0, got {tol_mm}")
        prev = self.prev_command if prev_command is _USE_CURRENT_PREV else prev_command
        cmd = target
        for _ in range(iterations):
            lx, ly = self.landing_mm(cmd, prev)
            cmd = (cmd[0] + target[0] - lx, cmd[1] + target[1] - ly)
        residual = distance(self.landing_mm(cmd, prev), target)
        if not math.isfinite(residual) or residual > tol_mm:
            raise ValueError(
                f"optimal_command did not converge after {iterations} iterations "
                f"(residual={residual:.4g} mm > tol_mm={tol_mm:g} mm)"
            )
        return cmd

    def apply_pending_bump(self) -> bool:
        """Apply the bump scheduled at `self.step_index`, if any (idempotent per step)."""
        step = self.step_index
        if step in self._bump_by_step and step not in self._applied_bumps:
            bump = self._bump_by_step[step]
            self.offset = (
                self.offset[0] + bump.shift_mm[0],
                self.offset[1] + bump.shift_mm[1],
            )
            self.rotation += math.radians(bump.rotation_deg)
            self._applied_bumps.add(step)
            return True
        return False

    def tap_mm(self, command: Point) -> tuple[Point, Point, Point, bool, bool]:
        """Execute one tap and advance `step_index`.

        Returns `(reported_touch, stylus_touch, true_landing, bumped, is_outlier)`.
        """
        bumped = self.apply_pending_bump()
        true_landing = self.landing_mm(command, self.prev_command)
        sx, sy = self.config.noise_mm
        stylus_touch = (
            true_landing[0] + (self.rng.gauss(0.0, sx) if sx > 0.0 else 0.0),
            true_landing[1] + (self.rng.gauss(0.0, sy) if sy > 0.0 else 0.0),
        )
        is_outlier = self.config.outlier_prob > 0.0 and self.rng.random() < self.config.outlier_prob
        if is_outlier:
            lo, hi = self.config.outlier_range_mm
            mag = self.rng.uniform(lo, hi)
            ang = self.rng.uniform(0.0, 2.0 * math.pi)
            reported_touch = (
                stylus_touch[0] + mag * math.cos(ang),
                stylus_touch[1] + mag * math.sin(ang),
            )
        else:
            reported_touch = stylus_touch

        self.prev_command = command
        self.step_index += 1
        return reported_touch, stylus_touch, true_landing, bumped, is_outlier

    def sample_target(self, rng: random.Random | None = None) -> Point:
        """Sample a uniformly distributed target inside `centre_mm +/- screen_half_mm`."""
        gen = self.rng if rng is None else rng
        cx, cy = self.config.centre_mm
        hx, hy = self.config.screen_half_mm
        return (gen.uniform(cx - hx, cx + hx), gen.uniform(cy - hy, cy + hy))

    def rollout(
        self,
        n_steps: int = 80,
        corrector: Any | None = None,
        *,
        target_seed: int | None = None,
    ) -> list[TapStep]:
        """Run an episode of `n_steps` taps, optionally closed-loop with `corrector`."""
        target_rng = random.Random(target_seed) if target_seed is not None else self.rng
        steps: list[TapStep] = []
        for _ in range(n_steps):
            step_idx = self.step_index
            target = self.sample_target(target_rng)
            bumped = self.apply_pending_bump()
            prev_cmd = self.prev_command
            opt_cmd = self.optimal_command(target, prev_cmd)
            command = corrector.command(target) if corrector is not None else target
            reported_touch, stylus_touch, true_landing, _, is_outlier = self.tap_mm(command)
            if corrector is not None:
                corrector.update(command, reported_touch)
            steps.append(
                TapStep(
                    step=step_idx,
                    target=target,
                    command=command,
                    touch=reported_touch,
                    true_landing=true_landing,
                    stylus_touch=stylus_touch,
                    optimal_command=opt_cmd,
                    bumped=bumped,
                    is_outlier=is_outlier,
                )
            )
        return steps


# -- Token feature formatting -----------------------------------------------------------------


def build_history_rows(
    history: Sequence[tuple[Point, Point, Point]],
    centre: Point = CENTRE_MM,
    context_len: int = DEFAULT_CONTEXT_LEN,
) -> list[list[float]]:
    """Format up to `context_len` `(command, touch, dcmd)` tuples into right-aligned 7D tokens.

    Each valid row is:
        [cmd_x_norm, cmd_y_norm, err_x_norm, err_y_norm, dcmd_x_norm, dcmd_y_norm, 1.0]
    where positions and delta-commands are scaled by `POS_SCALE_MM` (100 mm) and measured errors
    `touch - command` are scaled by `ERR_SCALE_MM` (10 mm). Left slots are zero-padded.
    """
    if context_len < 1:
        raise ValueError(f"context_len must be >= 1, got {context_len}")
    recent = list(history)[-context_len:]
    pad = context_len - len(recent)
    rows: list[list[float]] = [[0.0] * HISTORY_RAW_DIM for _ in range(pad)]
    cx, cy = centre
    inv_pos = 1.0 / POS_SCALE_MM
    inv_err = 1.0 / ERR_SCALE_MM
    for cmd, touch, dcmd in recent:
        rows.append(
            [
                (cmd[0] - cx) * inv_pos,
                (cmd[1] - cy) * inv_pos,
                (touch[0] - cmd[0]) * inv_err,
                (touch[1] - cmd[1]) * inv_err,
                dcmd[0] * inv_pos,
                dcmd[1] * inv_pos,
                1.0,
            ]
        )
    return rows


def build_query_row(target: Point, centre: Point = CENTRE_MM) -> list[float]:
    """Format `target` (mm) into a normalized 2D query token `[target_x_norm, target_y_norm]`."""
    return [(target[0] - centre[0]) / POS_SCALE_MM, (target[1] - centre[1]) / POS_SCALE_MM]


# -- Pure-NumPy Transformer weights and exact forward pass ------------------------------------


def _expected_weight_shapes(
    *, d_model: int, num_layers: int, d_ff: int, context_len: int
) -> dict[str, tuple[int, ...]]:
    shapes: dict[str, tuple[int, ...]] = {
        "history_proj.weight": (d_model, HISTORY_AUG_DIM),
        "history_proj.bias": (d_model,),
        "query_proj.weight": (d_model, QUERY_AUG_DIM),
        "query_proj.bias": (d_model,),
        "pos_emb": (context_len + 1, d_model),
        "final_ln.weight": (d_model,),
        "final_ln.bias": (d_model,),
        "correction_head.0.weight": (d_model // 2, d_model),
        "correction_head.0.bias": (d_model // 2,),
        "correction_head.2.weight": (2, d_model // 2),
        "correction_head.2.bias": (2,),
        "bump_head.weight": (1, d_model),
        "bump_head.bias": (1,),
    }
    for i in range(num_layers):
        p = f"blocks.{i}"
        shapes.update(
            {
                f"{p}.ln1.weight": (d_model,),
                f"{p}.ln1.bias": (d_model,),
                f"{p}.qkv_proj.weight": (3 * d_model, d_model),
                f"{p}.qkv_proj.bias": (3 * d_model,),
                f"{p}.out_proj.weight": (d_model, d_model),
                f"{p}.out_proj.bias": (d_model,),
                f"{p}.ln2.weight": (d_model,),
                f"{p}.ln2.bias": (d_model,),
                f"{p}.ff1.weight": (d_ff, d_model),
                f"{p}.ff1.bias": (d_ff,),
                f"{p}.ff2.weight": (d_model, d_ff),
                f"{p}.ff2.bias": (d_model,),
            }
        )
    return shapes


def _validate_model_dims(
    *, d_model: int, nhead: int, num_layers: int, d_ff: int, context_len: int
) -> None:
    if d_model < 4 or d_model % 2 != 0:
        raise ValueError(f"d_model must be even and >= 4, got {d_model}")
    if nhead < 1 or d_model % nhead != 0:
        raise ValueError(f"d_model ({d_model}) must be divisible by nhead ({nhead})")
    if num_layers < 1:
        raise ValueError(f"num_layers must be >= 1, got {num_layers}")
    if d_ff < 1:
        raise ValueError(f"d_ff must be >= 1, got {d_ff}")
    if context_len < 1:
        raise ValueError(f"context_len must be >= 1, got {context_len}")


def _np_layer_norm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    np = _require_numpy()
    mean = x.mean(axis=-1, keepdims=True)
    diff = x - mean
    var = np.mean(diff * diff, axis=-1, keepdims=True)
    return (diff / np.sqrt(var + LAYER_NORM_EPS)) * weight + bias


def _np_gelu_tanh(x: np.ndarray) -> np.ndarray:
    np = _require_numpy()
    return 0.5 * x * (1.0 + np.tanh(GELU_SQRT_2_OVER_PI * (x + GELU_TANH_COEF * x * x * x)))


class NumpyTransformerWeights:
    """Self-contained pure-NumPy inference container matching `InContextCorrectorNet`."""

    def __init__(
        self,
        params: Mapping[str, Any],
        *,
        d_model: int,
        nhead: int,
        num_layers: int,
        d_ff: int,
        context_len: int,
        centre_mm: Point = CENTRE_MM,
    ) -> None:
        np = _require_numpy()
        _validate_model_dims(
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            d_ff=d_ff,
            context_len=context_len,
        )
        if not all(math.isfinite(v) for v in centre_mm):
            raise ValueError(f"centre_mm must be finite, got {centre_mm}")
        expected = _expected_weight_shapes(
            d_model=d_model, num_layers=num_layers, d_ff=d_ff, context_len=context_len
        )
        cleaned: dict[str, Any] = {}
        for key, shape in expected.items():
            if key not in params:
                raise ValueError(f"missing weight key {key!r}")
            arr = np.asarray(params[key], dtype=np.float32)
            if tuple(arr.shape) != shape:
                raise ValueError(f"weight {key!r} has shape {arr.shape}, expected {shape}")
            if not bool(np.all(np.isfinite(arr))):
                raise ValueError(f"weight {key!r} contains non-finite values")
            # Own an independent C-contiguous copy so external mutations cannot alias weights.
            cleaned[key] = np.array(arr, dtype=np.float32, copy=True, order="C")

        self.d_model = int(d_model)
        self.nhead = int(nhead)
        self.num_layers = int(num_layers)
        self.d_ff = int(d_ff)
        self.context_len = int(context_len)
        self.centre_mm = (float(centre_mm[0]), float(centre_mm[1]))
        self.params = cleaned
        # Pre-transpose 2D linear weights for fast single-tap BLAS calls.
        self._wt: dict[str, Any] = {
            k: np.ascontiguousarray(v.T) for k, v in cleaned.items() if v.ndim == 2
        }

    @classmethod
    def random_init(
        cls,
        *,
        d_model: int = DEFAULT_D_MODEL,
        nhead: int = DEFAULT_NHEAD,
        num_layers: int = DEFAULT_NUM_LAYERS,
        d_ff: int = DEFAULT_D_FF,
        context_len: int = DEFAULT_CONTEXT_LEN,
        centre_mm: Point = CENTRE_MM,
        seed: int = 0,
    ) -> NumpyTransformerWeights:
        """Create synthetic random float32 weights (useful for hardware- and torch-free tests)."""
        np = _require_numpy()
        _validate_model_dims(
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            d_ff=d_ff,
            context_len=context_len,
        )
        rng = np.random.default_rng(seed)
        shapes = _expected_weight_shapes(
            d_model=d_model, num_layers=num_layers, d_ff=d_ff, context_len=context_len
        )
        params: dict[str, Any] = {}
        for key, shape in shapes.items():
            if key.endswith(".weight") and len(shape) == 1:
                params[key] = np.ones(shape, dtype=np.float32)
            elif key.endswith(".bias"):
                params[key] = np.zeros(shape, dtype=np.float32)
            else:
                std = 0.02 if key == "pos_emb" else 1.0 / math.sqrt(shape[-1])
                params[key] = rng.normal(0.0, std, size=shape).astype(np.float32)
        return cls(
            params,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            d_ff=d_ff,
            context_len=context_len,
            centre_mm=centre_mm,
        )

    def save_npz(self, path: Path | str) -> None:
        """Write self-describing weights and architecture metadata to a `.npz` archive."""
        np = _require_numpy()
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "meta_format_version": np.array(NPZ_FORMAT_VERSION, dtype=np.int32),
            "meta_d_model": np.array(self.d_model, dtype=np.int32),
            "meta_nhead": np.array(self.nhead, dtype=np.int32),
            "meta_num_layers": np.array(self.num_layers, dtype=np.int32),
            "meta_d_ff": np.array(self.d_ff, dtype=np.int32),
            "meta_context_len": np.array(self.context_len, dtype=np.int32),
            "meta_centre_mm": np.array(self.centre_mm, dtype=np.float32),
            **self.params,
        }
        # Write through a unique temp file in the destination dir, close it, then replace.
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=target.parent, prefix=f".{target.name}.", suffix=".tmp", delete=False
            ) as handle:
                tmp_path = Path(handle.name)
                np.savez(handle, **payload)
                handle.flush()
            os.replace(tmp_path, target)
        except BaseException:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
            raise

    @classmethod
    def load_npz(cls, path: Path | str) -> NumpyTransformerWeights:
        """Load weights from a `.npz` archive created by `save_npz` or `export_weights_npz`."""
        np = _require_numpy()
        with np.load(Path(path), allow_pickle=False) as data:
            if "meta_format_version" not in data:
                raise ValueError(f"{path} is missing meta_format_version")
            version = int(data["meta_format_version"])
            if version != NPZ_FORMAT_VERSION:
                raise ValueError(
                    f"unsupported npz format version {version}, expected {NPZ_FORMAT_VERSION}"
                )
            d_model = int(data["meta_d_model"])
            nhead = int(data["meta_nhead"])
            num_layers = int(data["meta_num_layers"])
            d_ff = int(data["meta_d_ff"])
            context_len = int(data["meta_context_len"])
            centre_arr = np.asarray(data["meta_centre_mm"], dtype=np.float64)
            if centre_arr.shape != (2,):
                raise ValueError(
                    f"{path} meta_centre_mm must have shape (2,), got {centre_arr.shape}"
                )
            centre_mm = (float(centre_arr[0]), float(centre_arr[1]))
            params = {k: data[k] for k in data.files if not k.startswith("meta_")}
        return cls(
            params,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            d_ff=d_ff,
            context_len=context_len,
            centre_mm=centre_mm,
        )

    def forward(self, history: Any, query: Any) -> tuple[Any, Any]:
        """Run exact Transformer forward pass on `(B, K, 7)` + `(B, 2)` or `(K, 7)` + `(2,)`.

        Returns `(correction_mm, bump_logit)` with shapes `(B, 2), (B,)` (or `(2,), ()` unbatched).
        """
        np = _require_numpy()
        h = np.asarray(history, dtype=np.float32)
        q = np.asarray(query, dtype=np.float32)
        unbatched = h.ndim == 2
        if unbatched:
            h = h[None, :, :]
            q = q[None, :]
        if h.ndim != 3 or h.shape[1] != self.context_len or h.shape[2] != HISTORY_RAW_DIM:
            raise ValueError(
                f"history must have shape (B, {self.context_len}, {HISTORY_RAW_DIM}), got {h.shape}"
            )
        if q.ndim != 2 or q.shape[0] != h.shape[0] or q.shape[1] != QUERY_RAW_DIM:
            raise ValueError(
                f"query must have shape ({h.shape[0]}, {QUERY_RAW_DIM}), got {q.shape}"
            )

        batch = h.shape[0]
        seq_len = self.context_len + 1
        head_dim = self.d_model // self.nhead
        inv_sqrt_hd = np.float32(head_dim**-0.5)
        p = self.params
        wt = self._wt

        valid = h[:, :, 6:7]
        h_clean = h * valid
        h_dcmd = h_clean[:, :, 4:6]
        h_unit = (
            h_dcmd / np.sqrt(np.sum(h_dcmd * h_dcmd, axis=-1, keepdims=True) + UNIT_DIR_EPS) * valid
        )
        rel = (h_clean[:, :, 0:2] - q[:, None, :]) * valid
        rel_dist = np.sqrt(np.sum(rel * rel, axis=-1, keepdims=True) + UNIT_DIR_EPS) * valid
        h_in = np.concatenate([h_clean, h_unit, rel, rel_dist], axis=-1)

        last_cmd = h_clean[:, -1, 0:2]
        last_valid = valid[:, -1, :]
        q_dcmd = (q - last_cmd) * last_valid
        q_unit = (
            q_dcmd
            / np.sqrt(np.sum(q_dcmd * q_dcmd, axis=-1, keepdims=True) + UNIT_DIR_EPS)
            * last_valid
        )
        q_in = np.concatenate([q, q_dcmd, q_unit], axis=-1)

        h_tok = (h_in @ wt["history_proj.weight"] + p["history_proj.bias"]) * valid
        q_tok = (q_in @ wt["query_proj.weight"] + p["query_proj.bias"])[:, None, :]
        tok_valid = np.concatenate([valid, np.ones((batch, 1, 1), dtype=np.float32)], axis=1)
        x = (np.concatenate([h_tok, q_tok], axis=1) + p["pos_emb"][None, :, :]) * tok_valid
        key_pad = tok_valid[:, :, 0] < 0.5  # (B, S)

        for i in range(self.num_layers):
            pre = f"blocks.{i}"
            h_norm = _np_layer_norm(x, p[f"{pre}.ln1.weight"], p[f"{pre}.ln1.bias"])
            qkv = h_norm @ wt[f"{pre}.qkv_proj.weight"] + p[f"{pre}.qkv_proj.bias"]
            qkv = qkv.reshape(batch, seq_len, 3, self.nhead, head_dim)
            q_mat = qkv[:, :, 0].transpose(0, 2, 1, 3)  # (B, H, S, Dh)
            k_mat = qkv[:, :, 1].transpose(0, 2, 1, 3)
            v_mat = qkv[:, :, 2].transpose(0, 2, 1, 3)

            scores = (q_mat @ k_mat.swapaxes(-2, -1)) * inv_sqrt_hd
            scores = np.where(key_pad[:, None, None, :], np.float32(-1e9), scores)
            scores = scores - np.max(scores, axis=-1, keepdims=True)
            exp_scores = np.exp(scores)
            attn = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)
            ctx = (attn @ v_mat).transpose(0, 2, 1, 3).reshape(batch, seq_len, self.d_model)
            attn_out = ctx @ wt[f"{pre}.out_proj.weight"] + p[f"{pre}.out_proj.bias"]
            x = (x + attn_out) * tok_valid

            h_norm2 = _np_layer_norm(x, p[f"{pre}.ln2.weight"], p[f"{pre}.ln2.bias"])
            ff = _np_gelu_tanh(h_norm2 @ wt[f"{pre}.ff1.weight"] + p[f"{pre}.ff1.bias"])
            ff_out = ff @ wt[f"{pre}.ff2.weight"] + p[f"{pre}.ff2.bias"]
            x = (x + ff_out) * tok_valid

        h_q = _np_layer_norm(x[:, -1, :], p["final_ln.weight"], p["final_ln.bias"])
        corr_h = _np_gelu_tanh(h_q @ wt["correction_head.0.weight"] + p["correction_head.0.bias"])
        corr_mm = (
            corr_h @ wt["correction_head.2.weight"] + p["correction_head.2.bias"]
        ) * np.float32(ERR_SCALE_MM)
        bump_logit = (h_q @ wt["bump_head.weight"] + p["bump_head.bias"]).squeeze(-1)

        if unbatched:
            return corr_mm[0], bump_logit[0]
        return corr_mm, bump_logit


def load_weights_npz(path: Path | str) -> NumpyTransformerWeights:
    """Convenience loader for `.npz` Transformer weights."""
    return NumpyTransformerWeights.load_npz(path)


# -- Lazy-imported PyTorch Transformer model --------------------------------------------------


def _get_torch_model_class() -> type[Any]:
    global _TORCH_MODEL_CLASS
    if _TORCH_MODEL_CLASS is not None:
        return _TORCH_MODEL_CLASS

    torch = _require_torch()
    nn = torch.nn
    functional = torch.nn.functional

    class _PreLNTransformerBlock(nn.Module):
        def __init__(self, d_model: int, nhead: int, d_ff: int) -> None:
            super().__init__()
            self.d_model = d_model
            self.nhead = nhead
            self.head_dim = d_model // nhead
            self.ln1 = nn.LayerNorm(d_model, eps=LAYER_NORM_EPS)
            self.qkv_proj = nn.Linear(d_model, 3 * d_model)
            self.out_proj = nn.Linear(d_model, d_model)
            self.ln2 = nn.LayerNorm(d_model, eps=LAYER_NORM_EPS)
            self.ff1 = nn.Linear(d_model, d_ff)
            self.ff2 = nn.Linear(d_ff, d_model)

        def forward(self, x: Any, key_pad: Any, tok_valid: Any) -> Any:
            batch, seq_len, _ = x.shape
            h = self.ln1(x)
            qkv = self.qkv_proj(h).view(batch, seq_len, 3, self.nhead, self.head_dim)
            q = qkv[:, :, 0].transpose(1, 2)
            k = qkv[:, :, 1].transpose(1, 2)
            v = qkv[:, :, 2].transpose(1, 2)

            scores = torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim**-0.5)
            scores = scores.masked_fill(key_pad[:, None, None, :], -1e9)
            attn = torch.softmax(scores, dim=-1)
            ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(batch, seq_len, -1)
            x = (x + self.out_proj(ctx)) * tok_valid

            h2 = self.ln2(x)
            ff = self.ff2(functional.gelu(self.ff1(h2), approximate="tanh"))
            return (x + ff) * tok_valid

    class InContextCorrectorNet(nn.Module):
        """Pre-LN In-Context Adaptation Transformer predicting `(dx, dy)` mm + `bump_logit`.

        Inputs:
            history: `(B, K, 7)` right-aligned history tokens `[cmd_x, cmd_y, err_x, err_y,
                     dcmd_x, dcmd_y, valid_flag]`.
            query:   `(B, 2)` normalized query target `[target_x, target_y]`.

        Outputs:
            `(correction_mm, bump_logit)` where `command = target + correction_mm` and
            `bump_logit` predicts whether a bump occurred on the most recent history tap.
        """

        def __init__(
            self,
            *,
            d_model: int = DEFAULT_D_MODEL,
            nhead: int = DEFAULT_NHEAD,
            num_layers: int = DEFAULT_NUM_LAYERS,
            d_ff: int = DEFAULT_D_FF,
            context_len: int = DEFAULT_CONTEXT_LEN,
        ) -> None:
            super().__init__()
            _validate_model_dims(
                d_model=d_model,
                nhead=nhead,
                num_layers=num_layers,
                d_ff=d_ff,
                context_len=context_len,
            )
            self.d_model = d_model
            self.nhead = nhead
            self.num_layers = num_layers
            self.d_ff = d_ff
            self.context_len = context_len

            self.history_proj = nn.Linear(HISTORY_AUG_DIM, d_model)
            self.query_proj = nn.Linear(QUERY_AUG_DIM, d_model)
            self.pos_emb = nn.Parameter(torch.empty(context_len + 1, d_model))
            nn.init.normal_(self.pos_emb, mean=0.0, std=0.02)

            self.blocks = nn.ModuleList(
                [_PreLNTransformerBlock(d_model, nhead, d_ff) for _ in range(num_layers)]
            )
            self.final_ln = nn.LayerNorm(d_model, eps=LAYER_NORM_EPS)
            self.correction_head = nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.GELU(approximate="tanh"),
                nn.Linear(d_model // 2, 2),
            )
            # Start near zero correction so early training stays calm and close to NoCorrection.
            nn.init.normal_(self.correction_head[2].weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.correction_head[2].bias)
            self.bump_head = nn.Linear(d_model, 1)

        def model_config(self) -> dict[str, int]:
            return {
                "d_model": self.d_model,
                "nhead": self.nhead,
                "num_layers": self.num_layers,
                "d_ff": self.d_ff,
                "context_len": self.context_len,
            }

        def forward(self, history: Any, query: Any) -> tuple[Any, Any]:
            batch = history.shape[0]
            valid = history[:, :, 6:7]
            h_clean = history * valid
            h_dcmd = h_clean[:, :, 4:6]
            h_unit = (
                h_dcmd / torch.sqrt(torch.sum(h_dcmd * h_dcmd, dim=-1, keepdim=True) + UNIT_DIR_EPS)
            ) * valid
            rel = (h_clean[:, :, 0:2] - query[:, None, :]) * valid
            rel_dist = torch.sqrt(torch.sum(rel * rel, dim=-1, keepdim=True) + UNIT_DIR_EPS) * valid
            h_in = torch.cat([h_clean, h_unit, rel, rel_dist], dim=-1)

            last_cmd = h_clean[:, -1, 0:2]
            last_valid = valid[:, -1, :]
            q_dcmd = (query - last_cmd) * last_valid
            q_unit = (
                q_dcmd / torch.sqrt(torch.sum(q_dcmd * q_dcmd, dim=-1, keepdim=True) + UNIT_DIR_EPS)
            ) * last_valid
            q_in = torch.cat([query, q_dcmd, q_unit], dim=-1)

            h_tok = self.history_proj(h_in) * valid
            q_tok = self.query_proj(q_in).unsqueeze(1)
            ones = torch.ones((batch, 1, 1), dtype=history.dtype, device=history.device)
            tok_valid = torch.cat([valid, ones], dim=1)
            x = (torch.cat([h_tok, q_tok], dim=1) + self.pos_emb.unsqueeze(0)) * tok_valid
            key_pad = tok_valid[:, :, 0] < 0.5

            for block in self.blocks:
                x = block(x, key_pad, tok_valid)

            h_q = self.final_ln(x[:, -1, :])
            correction_mm = self.correction_head(h_q) * ERR_SCALE_MM
            bump_logit = self.bump_head(h_q).squeeze(-1)
            return correction_mm, bump_logit

    InContextCorrectorNet.__module__ = __name__
    _TORCH_MODEL_CLASS = InContextCorrectorNet
    return InContextCorrectorNet


def to_numpy_weights(model: Any, *, centre_mm: Point = CENTRE_MM) -> NumpyTransformerWeights:
    """Convert a PyTorch `InContextCorrectorNet` into an independent NumPy snapshot."""
    # Explicit .copy() detaches storage from CPU PyTorch tensors so later optimizer steps
    # cannot mutate this snapshot.
    state = {k: v.detach().cpu().float().numpy().copy() for k, v in model.state_dict().items()}
    return NumpyTransformerWeights(
        state,
        d_model=model.d_model,
        nhead=model.nhead,
        num_layers=model.num_layers,
        d_ff=model.d_ff,
        context_len=model.context_len,
        centre_mm=centre_mm,
    )


def export_weights_npz(
    model: Any, path: Path | str, *, centre_mm: Point = CENTRE_MM
) -> NumpyTransformerWeights:
    """Export a PyTorch `InContextCorrectorNet` to a portable pure-NumPy `.npz` file."""
    weights = to_numpy_weights(model, centre_mm=centre_mm)
    weights.save_npz(path)
    return weights


def __getattr__(name: str) -> Any:
    if name == "InContextCorrectorNet":
        return _get_torch_model_class()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# -- bench.Corrector wrapper ------------------------------------------------------------------


class NeuralCorrector:
    """Online `bench.Corrector` backed by the In-Context Adaptation Transformer.

    Maintains a rolling window of the last `context_len` valid `(command, touch, dcmd)` taps,
    enforces the same safety bounds as `AffineCorrector` and `MapCorrector`
    (`max_correction_mm` clamp on output, `max_outlier_mm` filter skipping stray touches), and
    supports both pure-NumPy (`.from_npz`) and PyTorch (`.from_pt`) inference backends.
    """

    def __init__(
        self,
        predictor: Callable[[list[list[float]], list[float]], tuple[Point, float]],
        *,
        centre: Point = CENTRE_MM,
        context_len: int = DEFAULT_CONTEXT_LEN,
        max_correction_mm: float | None = DEFAULT_MAX_CORRECTION_MM,
        max_outlier_mm: float | None = DEFAULT_MAX_OUTLIER_MM,
    ) -> None:
        _validate_guard_limits(max_correction_mm, max_outlier_mm)
        if context_len < 1:
            raise ValueError(f"context_len must be >= 1, got {context_len}")
        if not all(math.isfinite(v) for v in centre):
            raise ValueError(f"centre must be finite, got {centre}")
        self._predictor = predictor
        self.centre = (float(centre[0]), float(centre[1]))
        self.context_len = int(context_len)
        self.max_correction_mm = max_correction_mm
        self.max_outlier_mm = max_outlier_mm
        self._history: deque[tuple[Point, Point, Point]] = deque(maxlen=self.context_len)
        self._last_command: Point | None = None
        self._last_delta: Point | None = None
        self._outlier_gate = OutlierGate()
        self.skipped_outliers: int = 0
        self.last_bump_prob: float = 0.0

    @classmethod
    def from_numpy_weights(
        cls,
        weights: NumpyTransformerWeights,
        *,
        centre: Point | None = None,
        max_correction_mm: float | None = DEFAULT_MAX_CORRECTION_MM,
        max_outlier_mm: float | None = DEFAULT_MAX_OUTLIER_MM,
    ) -> NeuralCorrector:
        """Build a `NeuralCorrector` running pure-NumPy inference (< 1 ms on CPU)."""
        np = _require_numpy()

        def predict(history_rows: list[list[float]], query_row: list[float]) -> tuple[Point, float]:
            h_arr = np.asarray(history_rows, dtype=np.float32)
            q_arr = np.asarray(query_row, dtype=np.float32)
            corr, bump_logit = weights.forward(h_arr, q_arr)
            return (float(corr[0]), float(corr[1])), float(bump_logit)

        return cls(
            predict,
            centre=weights.centre_mm if centre is None else centre,
            context_len=weights.context_len,
            max_correction_mm=max_correction_mm,
            max_outlier_mm=max_outlier_mm,
        )

    @classmethod
    def from_npz(
        cls,
        path: Path | str,
        *,
        centre: Point | None = None,
        max_correction_mm: float | None = DEFAULT_MAX_CORRECTION_MM,
        max_outlier_mm: float | None = DEFAULT_MAX_OUTLIER_MM,
    ) -> NeuralCorrector:
        """Load a portable `.npz` weight archive into a pure-NumPy `NeuralCorrector`."""
        return cls.from_numpy_weights(
            load_weights_npz(path),
            centre=centre,
            max_correction_mm=max_correction_mm,
            max_outlier_mm=max_outlier_mm,
        )

    @classmethod
    def from_torch_model(
        cls,
        model: Any,
        *,
        centre: Point = CENTRE_MM,
        device: str = "cpu",
        max_correction_mm: float | None = DEFAULT_MAX_CORRECTION_MM,
        max_outlier_mm: float | None = DEFAULT_MAX_OUTLIER_MM,
    ) -> NeuralCorrector:
        """Build a `NeuralCorrector` backed directly by a PyTorch `InContextCorrectorNet`."""
        torch = _require_torch()
        model = model.to(device)
        model.eval()

        def predict(history_rows: list[list[float]], query_row: list[float]) -> tuple[Point, float]:
            with torch.inference_mode():
                h_t = torch.tensor(history_rows, dtype=torch.float32, device=device).unsqueeze(0)
                q_t = torch.tensor(query_row, dtype=torch.float32, device=device).unsqueeze(0)
                corr, bump_logit = model(h_t, q_t)
            return (float(corr[0, 0].item()), float(corr[0, 1].item())), float(bump_logit[0].item())

        return cls(
            predict,
            centre=centre,
            context_len=model.context_len,
            max_correction_mm=max_correction_mm,
            max_outlier_mm=max_outlier_mm,
        )

    @classmethod
    def from_pt(
        cls,
        path: Path | str,
        *,
        centre: Point | None = None,
        device: str = "cpu",
        max_correction_mm: float | None = DEFAULT_MAX_CORRECTION_MM,
        max_outlier_mm: float | None = DEFAULT_MAX_OUTLIER_MM,
    ) -> NeuralCorrector:
        """Load a PyTorch `.pt` checkpoint saved by `scripts/train_neural_corrector.py`."""
        torch = _require_torch()
        payload = torch.load(Path(path), map_location=device, weights_only=True)
        if not isinstance(payload, Mapping):
            raise ValueError(f"checkpoint {path} did not contain a mapping")
        cfg = payload["model_config"]
        model_cls = _get_torch_model_class()
        model = model_cls(
            d_model=int(cfg["d_model"]),
            nhead=int(cfg["nhead"]),
            num_layers=int(cfg["num_layers"]),
            d_ff=int(cfg["d_ff"]),
            context_len=int(cfg["context_len"]),
        )
        model.load_state_dict(payload["model_state_dict"])
        for name, param in model.named_parameters():
            if not bool(torch.isfinite(param).all()):
                raise ValueError(f"checkpoint {path} weight {name!r} contains non-finite values")
        saved_centre = tuple(float(v) for v in payload.get("centre_mm", CENTRE_MM))
        if len(saved_centre) != 2:
            raise ValueError(
                f"checkpoint {path} centre_mm must have 2 values, got {saved_centre!r}"
            )
        return cls.from_torch_model(
            model,
            centre=(saved_centre[0], saved_centre[1]) if centre is None else centre,
            device=device,
            max_correction_mm=max_correction_mm,
            max_outlier_mm=max_outlier_mm,
        )

    def reset(self) -> None:
        """Clear rolling context and counters for a fresh episode."""
        self._history.clear()
        self._last_command = None
        self._last_delta = None
        self._outlier_gate.reset()
        self.skipped_outliers = 0
        self.last_bump_prob = 0.0

    @property
    def history_len(self) -> int:
        return len(self._history)

    def command(self, target: Point) -> Point:
        """Return the corrected command (mm) for `target`, clamped to `max_correction_mm`."""
        self._last_delta = None
        if not (math.isfinite(target[0]) and math.isfinite(target[1])):
            return target
        history_rows = build_history_rows(self._history, self.centre, self.context_len)
        query_row = build_query_row(target, self.centre)
        delta, bump_logit = self._predictor(history_rows, query_row)
        self.last_bump_prob = _sigmoid(bump_logit)
        if not (math.isfinite(delta[0]) and math.isfinite(delta[1])):
            return target
        cmd = (target[0] + delta[0], target[1] + delta[1])
        if not (math.isfinite(cmd[0]) and math.isfinite(cmd[1])):
            return target
        if self._history:
            self._last_delta = (float(delta[0]), float(delta[1]))
        return _clamp_correction(target, cmd, self.max_correction_mm)

    def update(self, command: Point, touch: Point) -> None:
        """Record a measured `(command, touch)` pair in mm, skipping non-finite or stray touches."""
        last_delta = self._last_delta
        self._last_delta = None
        if not (math.isfinite(command[0]) and math.isfinite(command[1])):
            self.skipped_outliers += 1
            return
        dcmd = (
            (0.0, 0.0)
            if self._last_command is None
            else (command[0] - self._last_command[0], command[1] - self._last_command[1])
        )
        self._last_command = command
        predicted = (
            (command[0] - last_delta[0], command[1] - last_delta[1])
            if last_delta is not None
            else command
        )
        decision = self._outlier_gate.evaluate(
            command,
            touch,
            predicted,
            max_outlier_mm=self.max_outlier_mm,
        )
        if not decision.accepted:
            self.skipped_outliers += 1
            return
        self._history.append((command, touch, dcmd))


# -- Standalone pure-NumPy latency benchmark --------------------------------------------------


def benchmark_numpy_latency(
    *,
    runs: int = 200,
    warmup: int = 20,
    npz_path: Path | str | None = None,
) -> dict[str, Any]:
    """Measure single-tap CPU inference latency for pure-NumPy `NeuralCorrector`.

    Intended to be run outside pytest on a dedicated machine with explicit BLAS thread
    configuration (for example `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`).
    """
    if runs < 1 or warmup < 0:
        raise ValueError(f"runs must be >= 1 and warmup >= 0, got runs={runs}, warmup={warmup}")
    np = _require_numpy()
    weights = (
        load_weights_npz(npz_path)
        if npz_path is not None
        else NumpyTransformerWeights.random_init(
            d_model=DEFAULT_D_MODEL,
            nhead=DEFAULT_NHEAD,
            num_layers=DEFAULT_NUM_LAYERS,
            d_ff=DEFAULT_D_FF,
            context_len=DEFAULT_CONTEXT_LEN,
            seed=0,
        )
    )
    corrector = NeuralCorrector.from_numpy_weights(weights)
    bench = RandomizedBench(
        EpisodeConfig(offset_mm=(3.0, -2.0), backlash_mm=0.4, noise_mm=(0.2, 0.2)), seed=0
    )
    for _ in range(weights.context_len):
        target = bench.sample_target()
        cmd = corrector.command(target)
        touch, _, _, _, _ = bench.tap_mm(cmd)
        corrector.update(cmd, touch)

    for _ in range(warmup):
        corrector.command((235.0, -25.0))

    times_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        corrector.command((235.0, -25.0))
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    times_ms.sort()
    p95_idx = min(len(times_ms) - 1, int(0.95 * len(times_ms)))
    return {
        "runs": runs,
        "median_ms": statistics.median(times_ms),
        "p95_ms": times_ms[p95_idx],
        "python": platform.python_version(),
        "numpy": str(getattr(np, "__version__", "unknown")),
        "machine": platform.machine(),
        "platform": platform.platform(),
        "thread_env": {
            var: os.environ.get(var, "<unset>")
            for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
        },
    }


def _benchmark_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark pure-NumPy NeuralCorrector single-tap CPU latency."
    )
    parser.add_argument("--npz", type=Path, default=None, help="optional .npz weights file")
    parser.add_argument("--runs", type=int, default=200, help="timed calls")
    parser.add_argument("--warmup", type=int, default=20, help="untimed warmup calls")
    parser.add_argument(
        "--max-median-ms",
        type=float,
        default=None,
        help="optional median latency budget in ms (exits non-zero if exceeded)",
    )
    args = parser.parse_args(argv)
    if args.max_median_ms is not None and (
        not math.isfinite(args.max_median_ms) or args.max_median_ms <= 0.0
    ):
        parser.error(f"--max-median-ms must be finite and > 0, got {args.max_median_ms!r}")
    stats = benchmark_numpy_latency(runs=args.runs, warmup=args.warmup, npz_path=args.npz)
    env_str = " ".join(f"{k}={v}" for k, v in stats["thread_env"].items())
    print(
        f"Pure-NumPy NeuralCorrector latency ({stats['runs']} runs): "
        f"median={stats['median_ms']:.3f} ms, p95={stats['p95_ms']:.3f} ms "
        f"[Python {stats['python']}, NumPy {stats['numpy']}, {stats['platform']}, {env_str}]"
    )
    if args.max_median_ms is not None and stats["median_ms"] > args.max_median_ms:
        print(
            f"FAIL: median {stats['median_ms']:.3f} ms exceeds budget {args.max_median_ms:.3f} ms"
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(_benchmark_main())
