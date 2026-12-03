"""All-night GPU/CPU training and held-out benchmark for the In-Context Neural Corrector.

Examples:
    # Quick 10-step CPU smoke test
    python scripts/train_neural_corrector.py --max-steps 10 --batch-size 16 --eval-every 10 \\
        --eval-episodes 4 --out results/neural_smoke

    # Unattended all-night NVIDIA L4 training alongside overnight_sim.py
    python scripts/train_neural_corrector.py --hours 14.0 --batch-size 128 --threads 4 \\
        --out results/neural_corrector

    # Resume an interrupted run and optionally anchor part of training to real trials.csv
    python scripts/train_neural_corrector.py --hours 14.0 --resume --trials-csv results/trials.csv

Trains `InContextCorrectorNet` on vectorized domain-randomized episodes (random mounts, nonlinear
arm error fields, directional backlash, multi-bump episodes, and stray outlier touches), and
evaluates every checkpoint head-to-head against `NoCorrection`, `MeanOffsetCorrector`,
`AffineCorrector`, and `MapCorrector` on 3 fixed held-out suites (`seed = 10_000..10_049`).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import random
import shlex
import shutil
import statistics
import sys
import tempfile
import time
import uuid
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from benelux_hack.bench import (  # noqa: E402
    DEFAULT_MAX_CORRECTION_MM,
    DEFAULT_MAX_OUTLIER_MM,
    AffineCorrector,
    Corrector,
    MapCorrector,
    MeanOffsetCorrector,
    NoCorrection,
    Point,
    ResidualMap,
    _clamp_correction,
    distance,
)
from benelux_hack.bench_fit import SimConfig  # noqa: E402
from benelux_hack.bench_sim import CENTRE_MM, SimTablet, nominal_frame  # noqa: E402
from benelux_hack.neural_corrector import (  # noqa: E402
    DEFAULT_CONTEXT_LEN,
    DEFAULT_D_MODEL,
    DEFAULT_NHEAD,
    DEFAULT_NUM_LAYERS,
    ERR_SCALE_MM,
    POS_SCALE_MM,
    SCREEN_HALF_MM,
    BumpEvent,
    EpisodeConfig,
    InContextCorrectorNet,
    RandomizedBench,
    build_history_rows,
    build_query_row,
    export_weights_npz,
    load_empirical_config,
    load_weights_npz,
)

# Held-out evaluation constants (disjoint from training RNG streams).
EVAL_SEED_START = 10_000
EVAL_TAPS = 80
EVAL_TARGET_MARGIN_PX = 100
RECOVERED_MM = 1.0
RECOVERY_WINDOW = 5
SUITES = ("standard_sim", "nonlinear_backlash", "outlier_stress")
BASELINES = ("none", "offset", "affine", "map")

EVAL_LOG_COLUMNS = (
    "step",
    "elapsed_s",
    "train_loss",
    "lr",
    "composite_mean_mm",
    "standard_sim_mean_mm",
    "standard_sim_final_mm",
    "standard_sim_taps_to_1mm",
    "nonlinear_backlash_mean_mm",
    "nonlinear_backlash_final_mm",
    "nonlinear_backlash_taps_to_1mm",
    "outlier_stress_mean_mm",
    "outlier_stress_final_mm",
    "outlier_stress_taps_to_1mm",
    "is_best",
)


# -- Vectorized episode simulator (PyTorch GPU/CPU) -------------------------------------------


def _vectorized_landing(
    cmd: torch.Tensor,
    prev_cmd: torch.Tensor,
    has_prev: torch.Tensor,
    offset: torch.Tensor,
    rotation: torch.Tensor,
    scale: torch.Tensor,
    nonlinearity_mm: torch.Tensor,
    phases: torch.Tensor,
    radial_period_mm: torch.Tensor,
    base_harmonic: torch.Tensor,
    backlash_mm: torch.Tensor,
    centre: torch.Tensor,
) -> torch.Tensor:
    """Exact vectorized match to `RandomizedBench.landing_mm` over `(B, T, 2)` commands."""
    r = torch.linalg.vector_norm(cmd, dim=-1)
    theta = torch.atan2(cmd[..., 1], cmd[..., 0])
    wave = (2.0 * math.pi) * r / radial_period_mm
    p0 = phases[..., 0]
    p1 = phases[..., 1]
    p2 = phases[..., 2]
    radial = nonlinearity_mm * (0.7 * torch.sin(wave + p0) + 0.5 * torch.cos(3.0 * theta + p2))
    sideways = nonlinearity_mm * torch.sin(base_harmonic * theta + p1)
    ct, st = torch.cos(theta), torch.sin(theta)
    arm_err = torch.stack((radial * ct - sideways * st, radial * st + sideways * ct), dim=-1)

    step = cmd - prev_cmd
    step_len = torch.linalg.vector_norm(step, dim=-1, keepdim=True)
    valid_step = (has_prev.unsqueeze(-1) > 0.5) & (step_len > 1e-6)
    safe_len = torch.where(valid_step, step_len, torch.ones_like(step_len))
    backlash_err = torch.where(
        valid_step, -backlash_mm.unsqueeze(-1) * (step / safe_len), torch.zeros_like(step)
    )

    rel = cmd + arm_err + backlash_err - centre
    cr, sr = torch.cos(rotation), torch.sin(rotation)
    rx = cr * rel[..., 0] - sr * rel[..., 1]
    ry = sr * rel[..., 0] + cr * rel[..., 1]
    rot_rel = torch.stack((rx, ry), dim=-1)
    return centre + scale.unsqueeze(-1) * rot_rel + offset


@torch.no_grad()
def sample_training_batch(
    batch_size: int,
    episode_steps: int,
    context_len: int,
    device: torch.device,
    *,
    generator: torch.Generator | None = None,
    empirical: SimConfig | None = None,
    empirical_mix: float = 0.25,
    centre_mm: Point = CENTRE_MM,
    screen_half_mm: Point = SCREEN_HALF_MM,
) -> dict[str, torch.Tensor]:
    """Generate `batch_size * episode_steps` in-context training samples in parallel."""
    b, t = batch_size, episode_steps

    def rand(shape: tuple[int, ...]) -> torch.Tensor:
        return torch.rand(shape, device=device, generator=generator, dtype=torch.float32)

    def randn(shape: tuple[int, ...]) -> torch.Tensor:
        return torch.randn(shape, device=device, generator=generator, dtype=torch.float32)

    def uniform(shape: tuple[int, ...], lo: float, hi: float) -> torch.Tensor:
        return lo + (hi - lo) * rand(shape)

    centre = torch.tensor(centre_mm, device=device, dtype=torch.float32)
    half = torch.tensor(screen_half_mm, device=device, dtype=torch.float32)

    # Episode-level domain randomization.
    offset0 = uniform((b, 2), -10.0, 10.0)
    rot0_deg = uniform((b,), -5.0, 5.0)
    scale = uniform((b, 1), 0.96, 1.04)
    noise_std = uniform((b, 1, 2), 0.1, 0.7)

    if empirical is not None and empirical_mix > 0.0:
        use_emp = rand((b,)) < empirical_mix
        emp_off = torch.tensor(empirical.offset_mm, device=device, dtype=torch.float32)
        emp_off_j = torch.clamp(emp_off + uniform((b, 2), -4.0, 4.0), -10.0, 10.0)
        offset0 = torch.where(use_emp.unsqueeze(-1), emp_off_j, offset0)

        emp_rot = torch.clamp(
            torch.full((b,), empirical.rotation_deg, device=device) + uniform((b,), -2.5, 2.5),
            -5.0,
            5.0,
        )
        rot0_deg = torch.where(use_emp, emp_rot, rot0_deg)

        emp_scale = torch.clamp(
            torch.full((b, 1), empirical.scale, device=device) + uniform((b, 1), -0.02, 0.02),
            0.96,
            1.04,
        )
        scale = torch.where(use_emp.unsqueeze(-1), emp_scale, scale)

        base_noise = max(0.1, min(0.7, empirical.noise_mm))
        emp_noise = torch.clamp(base_noise * uniform((b, 1, 2), 0.7, 1.3), 0.1, 0.7)
        noise_std = torch.where(use_emp[:, None, None], emp_noise, noise_std)

    nonlinearity_mm = uniform((b, 1), 0.0, 2.0)
    phases = uniform((b, 1, 3), 0.0, 2.0 * math.pi)
    radial_period_mm = uniform((b, 1), 100.0, 150.0)
    base_harmonic = uniform((b, 1), 4.5, 7.5)
    backlash_mm = uniform((b, 1), 0.0, 0.8)
    backlash_mm = torch.where(rand((b, 1)) < 0.25, torch.zeros_like(backlash_mm), backlash_mm)

    # Schedule 1..3 distinct bumps per episode (fewer if episode_steps is short).
    offset_t = offset0.unsqueeze(1).expand(b, t, 2).clone()
    rot_t = torch.deg2rad(rot0_deg).unsqueeze(1).expand(b, t).clone()
    bump_at_step = torch.zeros((b, t), device=device, dtype=torch.bool)
    t_idx = torch.arange(t, device=device).unsqueeze(0)  # (1, T)

    if t >= 24:
        max_bumps = 3
        n_bumps = torch.randint(1, max_bumps + 1, (b,), device=device, generator=generator)
        lo_step, hi_step = 6, t - 4
        span = max(1, (hi_step - lo_step) // max_bumps)
        for slot in range(max_bumps):
            seg_lo = lo_step + slot * span
            seg_hi = min(hi_step, seg_lo + max(1, span - 3))
            b_step = torch.randint(
                seg_lo, max(seg_lo + 1, seg_hi + 1), (b, 1), device=device, generator=generator
            )
            active = (slot < n_bumps).unsqueeze(1)  # (B, 1)
            mag = uniform((b, 1), 3.0, 10.0)
            ang = uniform((b, 1), 0.0, 2.0 * math.pi)
            shift = torch.stack((mag * torch.cos(ang), mag * torch.sin(ang)), dim=-1)  # (B, 1, 2)
            drot = torch.deg2rad(uniform((b, 1), -4.0, 4.0))  # (B, 1)

            after = (t_idx >= b_step) & active  # (B, T)
            offset_t = offset_t + after.unsqueeze(-1).to(torch.float32) * shift
            rot_t = rot_t + after.to(torch.float32) * drot
            bump_at_step = bump_at_step | ((t_idx == b_step) & active)
    elif t >= 8:
        b_step = torch.randint(3, t - 2, (b, 1), device=device, generator=generator)
        mag = uniform((b, 1), 3.0, 10.0)
        ang = uniform((b, 1), 0.0, 2.0 * math.pi)
        shift = torch.stack((mag * torch.cos(ang), mag * torch.sin(ang)), dim=-1)
        drot = torch.deg2rad(uniform((b, 1), -4.0, 4.0))
        after = t_idx >= b_step
        offset_t = offset_t + after.unsqueeze(-1).to(torch.float32) * shift
        rot_t = rot_t + after.to(torch.float32) * drot
        bump_at_step = t_idx == b_step

    # Sample targets and realistic executed commands (mix open-loop & near-closed-loop regimes).
    targets = centre + (2.0 * rand((b, t, 2)) - 1.0) * half
    approx_corr = -offset_t
    corr_norm = torch.linalg.vector_norm(approx_corr, dim=-1, keepdim=True).clamp(min=1e-6)
    approx_corr = approx_corr * torch.clamp(15.0 / corr_norm, max=1.0)
    closed_mask = (rand((b, 1, 1)) < 0.5).to(torch.float32)
    cmd_exec = targets + closed_mask * approx_corr + randn((b, t, 2)) * 1.2

    prev_cmd = torch.zeros_like(cmd_exec)
    prev_cmd[:, 1:, :] = cmd_exec[:, :-1, :]
    has_prev = torch.zeros((b, t), device=device, dtype=torch.float32)
    has_prev[:, 1:] = 1.0
    dcmd_exec = (cmd_exec - prev_cmd) * has_prev.unsqueeze(-1)

    # Simulate physical touches + tap noise + stray outliers.
    landing_exec = _vectorized_landing(
        cmd_exec,
        prev_cmd,
        has_prev,
        offset_t,
        rot_t,
        scale,
        nonlinearity_mm,
        phases,
        radial_period_mm,
        base_harmonic,
        backlash_mm,
        centre,
    )
    touch_obs = landing_exec + randn((b, t, 2)) * noise_std

    # Hard outliers (30..70 mm, 0..3% rate) match RandomizedBench & trigger max_outlier_mm drop.
    outlier_prob = uniform((b, 1), 0.0, 0.03)
    hard_mask = rand((b, t)) < outlier_prob
    hard_mag = uniform((b, t), 30.0, 70.0)
    hard_ang = uniform((b, t), 0.0, 2.0 * math.pi)
    hard_delta = torch.stack(
        (hard_mag * torch.cos(hard_ang), hard_mag * torch.sin(hard_ang)), dim=-1
    )
    touch_obs = touch_obs + hard_mask.unsqueeze(-1).to(torch.float32) * hard_delta

    # Moderate sub-threshold glitches (8..20 mm, ~1.5% rate) stay in history so the Transformer
    # learns bump-vs-outlier discrimination even when a glitch slips below max_outlier_mm.
    mod_mask = (~hard_mask) & (~bump_at_step) & (rand((b, t)) < 0.015)
    mod_mag = uniform((b, t), 8.0, 18.0)
    mod_ang = uniform((b, t), 0.0, 2.0 * math.pi)
    mod_delta = torch.stack((mod_mag * torch.cos(mod_ang), mod_mag * torch.sin(mod_ang)), dim=-1)
    candidate_mod = touch_obs + mod_delta
    mod_err = torch.linalg.vector_norm(candidate_mod - cmd_exec, dim=-1)
    mod_apply = mod_mask & (mod_err < DEFAULT_MAX_OUTLIER_MM - 1.0)
    touch_obs = torch.where(mod_apply.unsqueeze(-1), candidate_mod, touch_obs)

    # Exact fixed-point inverse target c* where landing(c*, prev_cmd) == target.
    c_star = targets.clone()
    for _ in range(5):
        land_c = _vectorized_landing(
            c_star,
            prev_cmd,
            has_prev,
            offset_t,
            rot_t,
            scale,
            nonlinearity_mm,
            phases,
            radial_period_mm,
            base_harmonic,
            backlash_mm,
            centre,
        )
        c_star = c_star + (targets - land_c)
    target_corr_mm = c_star - targets  # (B, T, 2)

    # Build right-aligned K-step history skipping dropped > max_outlier_mm touches (exact match
    # to NeuralCorrector.update).
    raw_err = torch.linalg.vector_norm(touch_obs - cmd_exec, dim=-1)
    dropped = raw_err > DEFAULT_MAX_OUTLIER_MM  # (B, T)
    kept = ~dropped

    step_ids = torch.arange(t, device=device)  # (T,)
    strictly_before = step_ids.unsqueeze(0) < step_ids.unsqueeze(1)  # (T, T): [t, s] is s < t
    eligible = strictly_before.unsqueeze(0) & kept.unsqueeze(1)  # (B, T, T)
    scores = torch.where(
        eligible,
        step_ids.view(1, 1, t).expand(b, t, t),
        torch.tensor(-1, device=device, dtype=step_ids.dtype),
    )
    k_eff = min(context_len, t)
    top_idx, _ = torch.topk(scores, k=k_eff, dim=-1)  # descending
    hist_idx = top_idx.flip(-1)  # ascending (oldest -> newest), -1 on left
    if k_eff < context_len:
        left_pad = torch.full((b, t, context_len - k_eff), -1, device=device, dtype=hist_idx.dtype)
        hist_idx = torch.cat((left_pad, hist_idx), dim=-1)

    valid_mask = (hist_idx >= 0).to(torch.float32)  # (B, T, K)
    safe_idx = hist_idx.clamp(min=0)  # (B, T, K)

    # Construct raw 7D history tokens matching build_history_rows().
    step_features = torch.cat(
        (
            (cmd_exec - centre) / POS_SCALE_MM,
            (touch_obs - cmd_exec) / ERR_SCALE_MM,
            dcmd_exec / POS_SCALE_MM,
            torch.ones((b, t, 1), device=device, dtype=torch.float32),
        ),
        dim=-1,
    )  # (B, T, 7)
    flat_idx = safe_idx.view(b, t * context_len).unsqueeze(-1).expand(-1, -1, 7)
    gathered = torch.gather(step_features, dim=1, index=flat_idx).view(b, t, context_len, 7)
    history = gathered * valid_mask.unsqueeze(-1)  # (B, T, K, 7)
    query = (targets - centre) / POS_SCALE_MM  # (B, T, 2)

    # Loss masks & weights:
    # - Skip unobservable bump instant `bump_at_step[b, t]` from correction loss.
    # - Upweight post-bump recovery steps (1..4 taps after a bump) to sharpen fast recovery.
    corr_weight = (~bump_at_step).to(torch.float32)
    recovery_mask = torch.zeros((b, t), device=device, dtype=torch.bool)
    for lag in range(1, 5):
        if lag < t:
            recovery_mask[:, lag:] |= bump_at_step[:, :-lag]
    corr_weight = corr_weight * torch.where(
        recovery_mask & (~bump_at_step),
        torch.full_like(corr_weight, 2.0),
        torch.ones_like(corr_weight),
    )

    # Auxiliary bump label: did the most recent kept history tap experience a bump?
    last_hist_idx = hist_idx[:, :, -1]  # (B, T)
    has_two_hist = hist_idx[:, :, -2] >= 0 if context_len >= 2 else torch.zeros_like(bump_at_step)
    bump_valid = (last_hist_idx >= 0) & has_two_hist
    last_safe = last_hist_idx.clamp(min=0)
    bump_label = torch.gather(bump_at_step.to(torch.float32), dim=1, index=last_safe)
    bump_label = bump_label * bump_valid.to(torch.float32)

    return {
        "history": history.reshape(b * t, context_len, 7),
        "query": query.reshape(b * t, 2),
        "target_corr_mm": target_corr_mm.reshape(b * t, 2),
        "corr_weight": corr_weight.reshape(b * t),
        "bump_label": bump_label.reshape(b * t),
        "bump_valid": bump_valid.reshape(b * t),
    }


# -- Held-out evaluation suites ---------------------------------------------------------------


@dataclass(frozen=True)
class SuiteSummary:
    mean_mm: float
    start: float
    pre_bump: float
    post_bump_peak: float
    taps_to_1mm: float | None
    recovered_frac: float
    final: float

    def to_dict(self) -> dict[str, float | None]:
        return {
            "mean_mm": round(self.mean_mm, 4),
            "start": round(self.start, 4),
            "pre_bump": round(self.pre_bump, 4),
            "post_bump_peak": round(self.post_bump_peak, 4),
            "taps_to_1mm": None if self.taps_to_1mm is None else round(self.taps_to_1mm, 2),
            "recovered_frac": round(self.recovered_frac, 4),
            "final": round(self.final, 4),
        }


def _episode_metrics(errors: list[float], bump_at: int) -> dict[str, float | int | None]:
    before = errors[:bump_at]
    after = errors[bump_at:]
    recover = next(
        (
            k
            for k in range(len(after) - RECOVERY_WINDOW + 1)
            if statistics.fmean(after[k : k + RECOVERY_WINDOW]) < RECOVERED_MM
        ),
        None,
    )
    return {
        "mean_mm": statistics.fmean(errors),
        "start": statistics.fmean(errors[:10]),
        "pre_bump": statistics.fmean(before[-20:]),
        "post_bump_peak": max(after[:RECOVERY_WINDOW]),
        "taps_to_1mm": recover,
        "final": statistics.fmean(errors[-20:]),
    }


def _aggregate_metrics(rows: list[dict[str, float | int | None]]) -> SuiteSummary:
    rec = [float(r["taps_to_1mm"]) for r in rows if r["taps_to_1mm"] is not None]
    return SuiteSummary(
        mean_mm=statistics.fmean(float(r["mean_mm"]) for r in rows),  # type: ignore[arg-type]
        start=statistics.fmean(float(r["start"]) for r in rows),  # type: ignore[arg-type]
        pre_bump=statistics.fmean(float(r["pre_bump"]) for r in rows),  # type: ignore[arg-type]
        post_bump_peak=statistics.fmean(float(r["post_bump_peak"]) for r in rows),  # type: ignore[arg-type]
        taps_to_1mm=statistics.fmean(rec) if rec else None,
        recovered_frac=len(rec) / len(rows) if rows else 0.0,
        final=statistics.fmean(float(r["final"]) for r in rows),  # type: ignore[arg-type]
    )


def _make_baseline(name: str) -> Corrector:
    frame = nominal_frame()
    if name == "map":
        return MapCorrector(AffineCorrector(centre=CENTRE_MM), ResidualMap(*frame.bounds_mm()))
    if name == "affine":
        return AffineCorrector(centre=CENTRE_MM)
    if name == "offset":
        return MeanOffsetCorrector()
    return NoCorrection()


@dataclass
class _EvalEpisode:
    bump_at: int
    targets: list[Point]
    step_fn: Callable[[int, Point], tuple[Point, float]]


def _build_standard_sim_episode(seed: int) -> _EvalEpisode:
    """Held-out suite 1: exact `bench_sim.SimTablet` with bump at tap 40."""
    tablet = SimTablet(seed=seed)
    frame = nominal_frame()
    w, h = frame.size_px
    target_rng = random.Random(seed + 100_000)
    targets = [
        frame.to_mm(
            (
                target_rng.uniform(EVAL_TARGET_MARGIN_PX, w - EVAL_TARGET_MARGIN_PX),
                target_rng.uniform(EVAL_TARGET_MARGIN_PX, h - EVAL_TARGET_MARGIN_PX),
            )
        )
        for _ in range(EVAL_TAPS)
    ]
    bump_at = 40

    def step_fn(trial: int, command: Point) -> tuple[Point, float]:
        if trial == bump_at:
            tablet.bump()
        touch = frame.to_mm(tablet.tap(command))
        return touch, distance(touch, targets[trial])

    return _EvalEpisode(bump_at=bump_at, targets=targets, step_fn=step_fn)


def _build_nonlinear_backlash_episode(seed: int) -> _EvalEpisode:
    """Held-out suite 2: hard nonlinear arm field + 0.5 mm backlash + 2 bumps (taps 30 & 55)."""
    cfg_rng = random.Random(f"nonlinear-backlash-{seed}")
    b1_ang = cfg_rng.uniform(0.0, 2.0 * math.pi)
    b2_ang = cfg_rng.uniform(0.0, 2.0 * math.pi)
    cfg = EpisodeConfig(
        offset_mm=(cfg_rng.uniform(-8.0, 8.0), cfg_rng.uniform(-8.0, 8.0)),
        rotation_deg=cfg_rng.uniform(-4.0, 4.0),
        scale=cfg_rng.uniform(0.97, 1.03),
        nonlinearity_mm=1.4,
        phases=(
            cfg_rng.uniform(0.0, 2.0 * math.pi),
            cfg_rng.uniform(0.0, 2.0 * math.pi),
            cfg_rng.uniform(0.0, 2.0 * math.pi),
        ),
        backlash_mm=0.5,
        noise_mm=(0.25, 0.25),
        bumps=(
            BumpEvent(
                step=30,
                shift_mm=(5.0 * math.cos(b1_ang), 5.0 * math.sin(b1_ang)),
                rotation_deg=cfg_rng.choice((-2.5, 2.5)),
            ),
            BumpEvent(
                step=55,
                shift_mm=(5.0 * math.cos(b2_ang), 5.0 * math.sin(b2_ang)),
                rotation_deg=cfg_rng.choice((-2.5, 2.5)),
            ),
        ),
        outlier_prob=0.0,
    )
    bench = RandomizedBench(cfg, seed=seed + 200_000)
    target_rng = random.Random(seed + 300_000)
    targets = [bench.sample_target(target_rng) for _ in range(EVAL_TAPS)]

    def step_fn(trial: int, command: Point) -> tuple[Point, float]:
        reported, stylus, _, _, _ = bench.tap_mm(command)
        return reported, distance(stylus, targets[trial])

    return _EvalEpisode(bump_at=30, targets=targets, step_fn=step_fn)


def _build_outlier_stress_episode(seed: int) -> _EvalEpisode:
    """Held-out suite 3: standard pose/nonlinearity + bump at tap 40 + 3% stray 50 mm touches.

    The corrupted 50 mm palm touch is passed to `corrector.update(command, touch)`, while error is
    measured at the physical stylus landing so outlier rejection quality is scored cleanly.
    """
    cfg_rng = random.Random(f"outlier-stress-{seed}")
    b_ang = cfg_rng.uniform(0.0, 2.0 * math.pi)
    cfg = EpisodeConfig(
        offset_mm=(3.0, -2.0),
        rotation_deg=1.5,
        scale=1.01,
        nonlinearity_mm=0.8,
        phases=(
            cfg_rng.uniform(0.0, 2.0 * math.pi),
            cfg_rng.uniform(0.0, 2.0 * math.pi),
            cfg_rng.uniform(0.0, 2.0 * math.pi),
        ),
        backlash_mm=0.0,
        noise_mm=(0.3, 0.3),
        bumps=(
            BumpEvent(
                step=40,
                shift_mm=(4.5 * math.cos(b_ang), 4.5 * math.sin(b_ang)),
                rotation_deg=cfg_rng.choice((-1.5, 1.5)),
            ),
        ),
        outlier_prob=0.03,
        outlier_range_mm=(40.0, 60.0),
    )
    bench = RandomizedBench(cfg, seed=seed + 400_000)
    target_rng = random.Random(seed + 500_000)
    targets = [bench.sample_target(target_rng) for _ in range(EVAL_TAPS)]

    def step_fn(trial: int, command: Point) -> tuple[Point, float]:
        reported, stylus, _, _, _ = bench.tap_mm(command)
        return reported, distance(stylus, targets[trial])

    return _EvalEpisode(bump_at=40, targets=targets, step_fn=step_fn)


_SUITE_BUILDERS: dict[str, Callable[[int], _EvalEpisode]] = {
    "standard_sim": _build_standard_sim_episode,
    "nonlinear_backlash": _build_nonlinear_backlash_episode,
    "outlier_stress": _build_outlier_stress_episode,
}


def evaluate_corrector_factory(factory: Any, seeds: Sequence[int]) -> dict[str, SuiteSummary]:
    """Evaluate a fresh corrector from `factory()` across all 3 held-out suites."""
    results: dict[str, SuiteSummary] = {}
    for suite_name in SUITES:
        builder = _SUITE_BUILDERS[suite_name]
        rows: list[dict[str, float | int | None]] = []
        for seed in seeds:
            ep = builder(seed)
            corrector = factory()
            errors: list[float] = []
            for trial, target in enumerate(ep.targets):
                cmd = corrector.command(target)
                touch, err = ep.step_fn(trial, cmd)
                corrector.update(cmd, touch)
                errors.append(err)
            rows.append(_episode_metrics(errors, bump_at=ep.bump_at))
        results[suite_name] = _aggregate_metrics(rows)
    return results


@torch.inference_mode()
def evaluate_neural_batched(
    model: InContextCorrectorNet,
    seeds: Sequence[int],
    device: torch.device,
    *,
    centre: Point = CENTRE_MM,
    max_correction_mm: float | None = DEFAULT_MAX_CORRECTION_MM,
    max_outlier_mm: float | None = DEFAULT_MAX_OUTLIER_MM,
) -> dict[str, SuiteSummary]:
    """Fast batched GPU/CPU eval matching serial `NeuralCorrector` step-for-step."""
    was_training = model.training
    model.eval()
    k = model.context_len
    results: dict[str, SuiteSummary] = {}
    try:
        for suite_name in SUITES:
            builder = _SUITE_BUILDERS[suite_name]
            episodes = [builder(seed) for seed in seeds]
            n = len(episodes)
            histories: list[deque[tuple[Point, Point, Point]]] = [deque(maxlen=k) for _ in range(n)]
            last_cmds: list[Point | None] = [None] * n
            all_errors: list[list[float]] = [[] for _ in range(n)]

            for trial in range(EVAL_TAPS):
                h_batch = [build_history_rows(hist, centre, k) for hist in histories]
                q_batch = [build_query_row(ep.targets[trial], centre) for ep in episodes]
                h_t = torch.tensor(h_batch, dtype=torch.float32, device=device)
                q_t = torch.tensor(q_batch, dtype=torch.float32, device=device)
                deltas, _ = model(h_t, q_t)
                deltas_cpu = deltas.cpu().tolist()

                for i, ep in enumerate(episodes):
                    target = ep.targets[trial]
                    dx, dy = float(deltas_cpu[i][0]), float(deltas_cpu[i][1])
                    if math.isfinite(dx) and math.isfinite(dy):
                        raw_cmd = (target[0] + dx, target[1] + dy)
                        cmd = _clamp_correction(target, raw_cmd, max_correction_mm)
                    else:
                        cmd = target
                    touch, err = ep.step_fn(trial, cmd)
                    all_errors[i].append(err)

                    prev = last_cmds[i]
                    dcmd = (0.0, 0.0) if prev is None else (cmd[0] - prev[0], cmd[1] - prev[1])
                    last_cmds[i] = cmd
                    meas_err = distance(cmd, touch)
                    if math.isfinite(meas_err) and (
                        max_outlier_mm is None or meas_err <= max_outlier_mm
                    ):
                        histories[i].append((cmd, touch, dcmd))

            rows = [_episode_metrics(all_errors[i], bump_at=episodes[i].bump_at) for i in range(n)]
            results[suite_name] = _aggregate_metrics(rows)
    finally:
        if was_training:
            model.train()
    return results


def evaluate_baselines(seeds: Sequence[int]) -> dict[str, dict[str, SuiteSummary]]:
    """Run all 4 classical baselines once on the fixed held-out seeds."""
    return {
        name: evaluate_corrector_factory(lambda n=name: _make_baseline(n), seeds)
        for name in BASELINES
    }


def composite_score(suite_results: dict[str, SuiteSummary]) -> float:
    return statistics.fmean(suite_results[name].mean_mm for name in SUITES)


def _format_cell(val: float | None) -> str:
    return "never" if val is None else f"{val:.2f}"


def format_comparison_table(
    baseline_results: dict[str, dict[str, SuiteSummary]],
    neural_results: dict[str, SuiteSummary],
) -> str:
    lines: list[str] = []
    all_models = {**baseline_results, "neural": neural_results}
    for suite in SUITES:
        lines.append(f"  [{suite}]")
        lines.append(
            f"    {'corrector':<10} {'mean':>7} {'start':>7} {'pre':>7}"
            f" {'peak':>7} {'<1mm':>7} {'final':>7}"
        )
        for name, res in all_models.items():
            s = res[suite]
            lines.append(
                f"    {name:<10} {s.mean_mm:>7.2f} {s.start:>7.2f} {s.pre_bump:>7.2f}"
                f" {s.post_bump_peak:>7.2f} {_format_cell(s.taps_to_1mm):>7} {s.final:>7.2f}"
            )
    return "\n".join(lines)


# -- Checkpointing & optional Hugging Face upload ---------------------------------------------


BEST_POINTER_FILENAME = "best_pointer.json"
BEST_POINTER_VERSION = 1
REQUIRED_BEST_FILES = ("best.pt", "best.npz", "best_summary.json")


@dataclass(frozen=True)
class BestGeneration:
    """Verified best-checkpoint generation resolved from `best_pointer.json`."""

    step: int
    best_score: float
    run_id: str | None
    generation_dir: Path
    pt_path: Path
    npz_path: Path
    summary_path: Path
    sha256: dict[str, str]


def _pointer_references_dir(pointer_path: Path, gen_rel: str) -> bool:
    """Return False only if we can confirm `pointer_path` does NOT reference `gen_rel`."""
    if not pointer_path.is_file():
        return False
    try:
        data = json.loads(pointer_path.read_text(encoding="utf-8"))
    except Exception:
        # Outcome uncertain (unreadable/corrupt pointer): keep the staged directory.
        return True
    if not isinstance(data, dict):
        return True
    return data.get("generation_dir") == gen_rel


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write bytes to a unique temp file in `path.parent`, close it, then atomically replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(data)
            handle.flush()
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def _atomic_copy_file(src: Path, dst: Path) -> None:
    """Copy `src` into `dst` via a unique temp file in `dst.parent` and atomic os.replace."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=dst.parent, prefix=f".{dst.name}.", suffix=".tmp", delete=False
        ) as handle:
            tmp_path = Path(handle.name)
            with src.open("rb") as reader:
                shutil.copyfileobj(reader, handle)
            handle.flush()
        os.replace(tmp_path, dst)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def _build_checkpoint_payload(
    *,
    model: InContextCorrectorNet,
    optimizer: torch.optim.Optimizer,
    step: int,
    elapsed_s: float,
    best_score: float,
    best_step: int | None = None,
    last_eval_step: int | None = None,
    eval_pending: bool = False,
    pending_eval_loss: float | None = None,
    last_lr: float | None = None,
    run_id: str | None = None,
    centre_mm: Point = CENTRE_MM,
) -> dict[str, Any]:
    return {
        "model_config": model.model_config(),
        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "optimizer_state_dict": optimizer.state_dict(),
        "step": int(step),
        "elapsed_s": float(elapsed_s),
        "best_score": float(best_score),
        "best_step": None if best_step is None else int(best_step),
        "last_eval_step": int(step if last_eval_step is None else last_eval_step),
        "eval_pending": bool(eval_pending),
        "pending_eval_loss": None if pending_eval_loss is None else float(pending_eval_loss),
        "last_lr": None if last_lr is None else float(last_lr),
        "run_id": run_id,
        "centre_mm": [float(centre_mm[0]), float(centre_mm[1])],
    }


def save_checkpoint(
    path: Path,
    *,
    model: InContextCorrectorNet,
    optimizer: torch.optim.Optimizer,
    step: int,
    elapsed_s: float,
    best_score: float,
    best_step: int | None = None,
    last_eval_step: int | None = None,
    eval_pending: bool = False,
    pending_eval_loss: float | None = None,
    last_lr: float | None = None,
    run_id: str | None = None,
    centre_mm: Point = CENTRE_MM,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _build_checkpoint_payload(
        model=model,
        optimizer=optimizer,
        step=step,
        elapsed_s=elapsed_s,
        best_score=best_score,
        best_step=best_step,
        last_eval_step=last_eval_step,
        eval_pending=eval_pending,
        pending_eval_loss=pending_eval_loss,
        last_lr=last_lr,
        run_id=run_id,
        centre_mm=centre_mm,
    )
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
        ) as handle:
            tmp_path = Path(handle.name)
            torch.save(payload, handle)
            handle.flush()
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def _sync_top_level_best(out_dir: Path, gen: BestGeneration) -> None:
    """Refresh top-level convenience copies from the committed generation directory."""
    for name, src in (
        ("best.pt", gen.pt_path),
        ("best.npz", gen.npz_path),
        ("best_summary.json", gen.summary_path),
    ):
        dst = out_dir / name
        if not dst.is_file() or _sha256_file(dst) != gen.sha256[name]:
            _atomic_copy_file(src, dst)


def _stage_and_commit_best_generation(
    *,
    out_dir: Path,
    model: InContextCorrectorNet,
    optimizer: torch.optim.Optimizer,
    step: int,
    elapsed_s: float,
    score: float,
    summary: dict[str, Any],
    run_id: str | None = None,
    centre_mm: Point = CENTRE_MM,
) -> tuple[BestGeneration, dict[str, Any]]:
    """Stage best.pt, best.npz, and best_summary.json in a unique directory and commit one pointer.

    The single `os.replace` onto `best_pointer.json` is the atomic commit boundary: any failure
    before the pointer references `gen_dir` removes the staged directory; if the replacement
    outcome is uncertain (e.g. Ctrl+C after `os.replace` swapped the pointer), `gen_dir` is
    retained so `best_pointer.json` never dangles.
    """
    gen_dir = out_dir / "generations" / f"step_{step:06d}_{uuid.uuid4().hex[:8]}"
    gen_dir.mkdir(parents=True, exist_ok=False)
    gen_rel = gen_dir.relative_to(out_dir).as_posix()
    pointer_path = out_dir / BEST_POINTER_FILENAME
    try:
        gen_pt = gen_dir / "best.pt"
        gen_npz = gen_dir / "best.npz"
        gen_summary = gen_dir / "best_summary.json"

        save_checkpoint(
            gen_pt,
            model=model,
            optimizer=optimizer,
            step=step,
            elapsed_s=elapsed_s,
            best_score=score,
            best_step=step,
            last_eval_step=step,
            run_id=run_id,
            centre_mm=centre_mm,
        )
        export_weights_npz(model, gen_npz, centre_mm=centre_mm)
        pt_sha = _sha256_file(gen_pt)
        npz_sha = _sha256_file(gen_npz)

        summary_with_digests = {
            **summary,
            "artifacts_sha256": {"best.pt": pt_sha, "best.npz": npz_sha},
        }
        _atomic_write_bytes(
            gen_summary, (json.dumps(summary_with_digests, indent=2) + "\n").encode("utf-8")
        )
        summary_sha = _sha256_file(gen_summary)

        digests = {
            "best.pt": pt_sha,
            "best.npz": npz_sha,
            "best_summary.json": summary_sha,
        }
        pointer_payload = {
            "version": BEST_POINTER_VERSION,
            "step": int(step),
            "composite_mean_mm": float(score),
            "run_id": run_id,
            "generation_dir": gen_rel,
            "sha256": digests,
        }
    except BaseException:
        # Staging failed before attempting the pointer swap, so best_pointer.json cannot name it.
        shutil.rmtree(gen_dir, ignore_errors=True)
        raise

    try:
        # Single atomic commit boundary for the entire generation.
        _atomic_write_bytes(
            pointer_path, (json.dumps(pointer_payload, indent=2) + "\n").encode("utf-8")
        )
    except BaseException:
        # Only remove gen_dir if we can positively confirm best_pointer.json does not reference it.
        if not _pointer_references_dir(pointer_path, gen_rel):
            shutil.rmtree(gen_dir, ignore_errors=True)
        raise

    generation = BestGeneration(
        step=int(step),
        best_score=float(score),
        run_id=run_id,
        generation_dir=gen_dir,
        pt_path=gen_pt,
        npz_path=gen_npz,
        summary_path=gen_summary,
        sha256=digests,
    )
    return generation, summary_with_digests


def resolve_best_generation(out_dir: Path, *, expected_step: int | None = None) -> BestGeneration:
    """Resolve `best_pointer.json` once and verify steps, readability, and SHA-256 digests."""
    pointer_path = out_dir / BEST_POINTER_FILENAME
    if not pointer_path.is_file():
        raise FileNotFoundError(f"missing {BEST_POINTER_FILENAME} in {out_dir}")

    try:
        pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
    except Exception as error:
        raise ValueError(f"corrupted {pointer_path}: {error}") from error
    if not isinstance(pointer, dict) or pointer.get("version") != BEST_POINTER_VERSION:
        raise ValueError(f"unsupported or malformed {pointer_path}")

    raw_step = pointer.get("step")
    if isinstance(raw_step, bool) or not isinstance(raw_step, int):
        raise ValueError(f"invalid step in {pointer_path}: {raw_step!r}")
    gen_rel = pointer.get("generation_dir")
    if not isinstance(gen_rel, str) or not gen_rel:
        raise ValueError(f"invalid generation_dir in {pointer_path}: {gen_rel!r}")
    digests = pointer.get("sha256")
    if not isinstance(digests, dict) or not all(
        isinstance(digests.get(name), str) and digests[name] for name in REQUIRED_BEST_FILES
    ):
        raise ValueError(f"missing artifact SHA-256 digests in {pointer_path}")

    root = out_dir.resolve()
    gen_dir = (out_dir / gen_rel).resolve()
    if gen_dir == root or not gen_dir.is_relative_to(root):
        raise ValueError(f"generation_dir {gen_rel!r} escapes output directory {out_dir}")

    missing = [name for name in REQUIRED_BEST_FILES if not (gen_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"missing generation artifact(s) {missing} in {gen_dir}")

    for name in REQUIRED_BEST_FILES:
        actual = _sha256_file(gen_dir / name)
        if actual != digests[name]:
            raise ValueError(
                f"digest mismatch for {name} in {gen_dir}: expected {digests[name]}, got {actual}"
            )

    try:
        summary = json.loads((gen_dir / "best_summary.json").read_text(encoding="utf-8"))
    except Exception as error:
        raise ValueError(f"corrupted best_summary.json in {gen_dir}: {error}") from error
    summary_step = summary.get("step") if isinstance(summary, dict) else None
    if (
        isinstance(summary_step, bool)
        or not isinstance(summary_step, int)
        or summary_step != raw_step
    ):
        raise ValueError(
            f"best_summary.json step ({summary_step!r}) disagrees with pointer step ({raw_step})"
        )
    summary_digests = summary.get("artifacts_sha256")
    if (
        not isinstance(summary_digests, dict)
        or summary_digests.get("best.pt") != digests["best.pt"]
        or summary_digests.get("best.npz") != digests["best.npz"]
    ):
        raise ValueError(f"best_summary.json artifact digests disagree with {pointer_path}")

    pt_ckpt = torch.load(gen_dir / "best.pt", map_location="cpu", weights_only=True)
    pt_step = pt_ckpt.get("step") if isinstance(pt_ckpt, dict) else None
    if isinstance(pt_step, bool) or not isinstance(pt_step, int) or pt_step != raw_step:
        raise ValueError(f"best.pt step ({pt_step!r}) disagrees with pointer step ({raw_step})")
    pt_score = float(pt_ckpt.get("best_score", float("nan")))
    if not math.isfinite(pt_score):
        raise ValueError(f"best.pt has non-finite best_score ({pt_score!r})")
    ptr_run_id = pointer.get("run_id")
    pt_run_id = pt_ckpt.get("run_id")
    if ptr_run_id is not None and pt_run_id is not None and ptr_run_id != pt_run_id:
        raise ValueError(
            f"best.pt run_id ({pt_run_id!r}) disagrees with pointer run_id ({ptr_run_id!r})"
        )
    if expected_step is not None and raw_step != expected_step:
        raise ValueError(
            f"active best generation is at step {raw_step}, expected step {expected_step}"
        )

    load_weights_npz(gen_dir / "best.npz")
    resolved_run_id = (
        ptr_run_id
        if isinstance(ptr_run_id, str)
        else (pt_run_id if isinstance(pt_run_id, str) else None)
    )
    return BestGeneration(
        step=raw_step,
        best_score=pt_score,
        run_id=resolved_run_id,
        generation_dir=gen_dir,
        pt_path=gen_dir / "best.pt",
        npz_path=gen_dir / "best.npz",
        summary_path=gen_dir / "best_summary.json",
        sha256={name: str(digests[name]) for name in REQUIRED_BEST_FILES},
    )


def _validate_best_generation(out_dir: Path, expected_best_step: int | None) -> bool:
    """Return True if `best_pointer.json` resolves to a complete, digest-verified generation."""
    try:
        resolve_best_generation(out_dir, expected_step=expected_best_step)
    except Exception:
        return False
    return True


def _select_best_generation_for_checkpoint(
    out_dir: Path,
    *,
    best_score: float,
    best_step: int | None,
    saved_run_id: Any,
) -> tuple[BestGeneration | None, bool]:
    """Select the verified best generation for a checkpoint (shared by resume and --upload-only).

    Returns `(generation, recovered_better)` where `recovered_better` is True when a verified
    generation from the same run has a strictly better score than `latest.pt` recorded
    (regardless of optimizer step, so replay reusing a step number still recovers it).
    Corrupt, stale, or unrelated generations return `(None, False)`.
    """
    try:
        restored_gen = resolve_best_generation(out_dir)
    except Exception:
        return None, False

    same_run_better = (
        isinstance(saved_run_id, str)
        and bool(saved_run_id)
        and restored_gen.run_id == saved_run_id
        and restored_gen.best_score < best_score
    )
    if same_run_better:
        return restored_gen, True

    exact_match = (
        math.isfinite(best_score)
        and (best_step is None or restored_gen.step == best_step)
        and (
            not isinstance(saved_run_id, str)
            or not saved_run_id
            or restored_gen.run_id is None
            or restored_gen.run_id == saved_run_id
        )
    )
    if exact_match:
        return restored_gen, False
    return None, False


def _reconcile_eval_log(eval_csv_path: Path, max_step: int) -> bool:
    """Keep only eval_log.csv rows with step <= max_step so resumed logs stay aligned."""
    if not eval_csv_path.is_file() or eval_csv_path.stat().st_size == 0:
        return False
    kept_rows: list[list[str]] = []
    with eval_csv_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != list(EVAL_LOG_COLUMNS):
            return False
        for row in reader:
            raw_step = row.get("step")
            if raw_step is None or any(row.get(col) is None for col in EVAL_LOG_COLUMNS):
                continue
            try:
                row_step = int(raw_step)
            except ValueError:
                continue
            if row_step <= max_step:
                kept_rows.append([str(row[col]) for col in EVAL_LOG_COLUMNS])
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(EVAL_LOG_COLUMNS)
    writer.writerows(kept_rows)
    _atomic_write_bytes(eval_csv_path, buf.getvalue().encode("utf-8"))
    return True


def push_artifacts_to_hf(out_dir: Path, repo_id: str, *, expected_step: int | None = None) -> None:
    """Upload a verified best generation to Hugging Face Hub in one atomic commit (opt-in)."""
    gen = resolve_best_generation(out_dir, expected_step=expected_step)

    from huggingface_hub import CommitOperationAdd, HfApi

    operations = [
        CommitOperationAdd(path_in_repo="best.npz", path_or_fileobj=str(gen.npz_path)),
        CommitOperationAdd(path_in_repo="best.pt", path_or_fileobj=str(gen.pt_path)),
        CommitOperationAdd(path_in_repo="best_summary.json", path_or_fileobj=str(gen.summary_path)),
    ]
    eval_csv = out_dir / "eval_log.csv"
    if eval_csv.is_file():
        operations.append(
            CommitOperationAdd(path_in_repo="eval_log.csv", path_or_fileobj=str(eval_csv))
        )

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
    api.create_commit(
        repo_id=repo_id,
        repo_type="model",
        operations=operations,
        commit_message=f"Upload neural corrector best generation (step {gen.step})",
    )


# -- Training loop ----------------------------------------------------------------------------


def _lr_for_progress(base_lr: float, progress: float, step: int, warmup_steps: int) -> float:
    if step <= warmup_steps:
        return base_lr * (step / max(1, warmup_steps))
    clamped = max(0.0, min(1.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * clamped))
    return base_lr * (0.05 + 0.95 * cosine)


def _compute_loss(
    model: InContextCorrectorNet,
    batch: dict[str, torch.Tensor],
    pos_weight: torch.Tensor,
) -> tuple[torch.Tensor, float, float]:
    pred_corr, bump_logit = model(batch["history"], batch["query"])
    per_elem = F.smooth_l1_loss(pred_corr, batch["target_corr_mm"], beta=1.0, reduction="none")
    per_sample = per_elem.mean(dim=-1)
    weights = batch["corr_weight"]
    corr_loss = (per_sample * weights).sum() / weights.sum().clamp(min=1.0)

    bump_valid = batch["bump_valid"]
    if bool(bump_valid.any()):
        bce = F.binary_cross_entropy_with_logits(
            bump_logit[bump_valid],
            batch["bump_label"][bump_valid],
            pos_weight=pos_weight,
        )
    else:
        bce = torch.zeros((), device=pred_corr.device, dtype=pred_corr.dtype)

    total = corr_loss + 0.1 * bce
    return total, float(corr_loss.detach().item()), float(bce.detach().item())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--hours", type=float, default=0.1, help="wall-clock training budget in hours"
    )
    parser.add_argument(
        "--max-steps", type=int, default=None, help="optional hard cap on optimizer steps"
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results/neural_corrector"),
        help="output directory (gitignored)",
    )
    parser.add_argument("--batch-size", type=int, default=128, help="episodes per step")
    parser.add_argument("--episode-steps", type=int, default=64, help="taps per training episode")
    parser.add_argument("--d-model", type=int, default=DEFAULT_D_MODEL)
    parser.add_argument("--layers", type=int, default=DEFAULT_NUM_LAYERS)
    parser.add_argument("--heads", type=int, default=DEFAULT_NHEAD)
    parser.add_argument(
        "--d-ff", type=int, default=None, help="FFN width (defaults to 2 * d_model)"
    )
    parser.add_argument("--context-len", type=int, default=DEFAULT_CONTEXT_LEN)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-every", type=int, default=200, help="steps between held-out evals")
    parser.add_argument(
        "--eval-episodes",
        type=int,
        default=50,
        help="held-out episodes per suite (seeds 10_000..10_000+N-1)",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=4,
        help="CPU threads for torch (keeps shared VM responsive for overnight_sim.py)",
    )
    parser.add_argument(
        "--trials-csv",
        type=Path,
        default=None,
        help="optional real trials.csv for empirical domain-randomization anchoring",
    )
    parser.add_argument("--empirical-mix", type=float, default=0.25)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--resume", action="store_true", help="resume from <out>/latest.pt if it exists"
    )
    parser.add_argument("--hf-repo", type=str, default=None, help="optional HF model repo id")
    parser.add_argument(
        "--push-hf",
        action="store_true",
        help="actually upload best artifacts to --hf-repo after training",
    )
    parser.add_argument(
        "--upload-only",
        action="store_true",
        help="skip training and upload the verified best generation from --out to --hf-repo",
    )
    return parser


def _validate_train_args(args: argparse.Namespace) -> None:
    if getattr(args, "upload_only", False):
        if not args.hf_repo:
            raise ValueError("--upload-only requires --hf-repo")
        return
    if not math.isfinite(args.hours) or args.hours < 0.0:
        raise ValueError(f"--hours must be finite and >= 0, got {args.hours!r}")
    if args.max_steps is None and args.hours <= 0.0:
        raise ValueError("either --hours > 0 or --max-steps must be specified")
    if args.max_steps is not None and args.max_steps < 1:
        raise ValueError(f"--max-steps must be >= 1, got {args.max_steps!r}")
    if args.batch_size < 1:
        raise ValueError(f"--batch-size must be >= 1, got {args.batch_size!r}")
    if args.episode_steps < 1:
        raise ValueError(f"--episode-steps must be >= 1, got {args.episode_steps!r}")
    if args.eval_every < 1:
        raise ValueError(f"--eval-every must be >= 1, got {args.eval_every!r}")
    if args.eval_episodes < 1:
        raise ValueError(f"--eval-episodes must be >= 1, got {args.eval_episodes!r}")
    if args.threads < 0:
        raise ValueError(f"--threads must be >= 0, got {args.threads!r}")
    if not math.isfinite(args.lr) or args.lr <= 0.0:
        raise ValueError(f"--lr must be finite and > 0, got {args.lr!r}")
    if not math.isfinite(args.empirical_mix) or not (0.0 <= args.empirical_mix <= 1.0):
        raise ValueError(f"--empirical-mix must be in [0, 1], got {args.empirical_mix!r}")
    if args.push_hf and not args.hf_repo:
        raise ValueError("--push-hf requires --hf-repo")


def train(args: argparse.Namespace) -> dict[str, Any]:
    _validate_train_args(args)
    if args.threads > 0:
        torch.set_num_threads(args.threads)
        try:
            torch.set_num_interop_threads(min(2, args.threads))
        except RuntimeError:
            pass

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    use_bf16 = device.type == "cuda"

    d_ff = args.d_ff if args.d_ff is not None else 2 * args.d_model
    model = InContextCorrectorNet(
        d_model=args.d_model,
        nhead=args.heads,
        num_layers=args.layers,
        d_ff=d_ff,
        context_len=args.context_len,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    latest_path = out_dir / "latest.pt"
    eval_csv_path = out_dir / "eval_log.csv"

    step = 0
    prior_elapsed_s = 0.0
    best_score = float("inf")
    best_step: int | None = None
    last_eval_step = 0
    eval_pending = False
    pending_eval_loss: float | None = None
    resumed_lr: float | None = None
    run_id = uuid.uuid4().hex
    best_generation_valid = False
    resumed = False
    if args.resume and latest_path.exists():
        ckpt = torch.load(latest_path, map_location=device, weights_only=True)
        saved_cfg = ckpt.get("model_config")
        expected_cfg = model.model_config()
        if (
            not isinstance(saved_cfg, dict)
            or any(isinstance(v, bool) for v in saved_cfg.values())
            or saved_cfg != expected_cfg
        ):
            raise ValueError(
                f"checkpoint {latest_path} model_config {saved_cfg!r} does not match "
                f"requested architecture {expected_cfg!r}"
            )
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        step = int(ckpt["step"])
        prior_elapsed_s = float(ckpt.get("elapsed_s", 0.0))
        best_score = float(ckpt.get("best_score", float("inf")))
        raw_best_step = ckpt.get("best_step")
        best_step = None if raw_best_step is None else int(raw_best_step)
        last_eval_step = int(ckpt.get("last_eval_step", step))
        eval_pending = bool(ckpt.get("eval_pending", False))
        raw_pending_loss = ckpt.get("pending_eval_loss")
        pending_eval_loss = None if raw_pending_loss is None else float(raw_pending_loss)
        raw_last_lr = ckpt.get("last_lr")
        resumed_lr = None if raw_last_lr is None else float(raw_last_lr)
        saved_run_id = ckpt.get("run_id")
        run_id = (
            saved_run_id if isinstance(saved_run_id, str) and saved_run_id else uuid.uuid4().hex
        )
        resumed = True

        # Recover or validate the active best generation from best_pointer.json.
        # Adopt any verified strictly better generation from the same run even if latest.pt
        # lagged or replay reused its step number; keep rejecting corrupt or unrelated sets.
        restored_gen, recovered_better = _select_best_generation_for_checkpoint(
            out_dir,
            best_score=best_score,
            best_step=best_step,
            saved_run_id=saved_run_id,
        )
        if restored_gen is not None:
            if recovered_better:
                best_score = restored_gen.best_score
                print(
                    f"Recovered verified best generation at step {restored_gen.step} "
                    f"({best_score:.3f} mm) ahead of latest.pt step {step}.",
                    flush=True,
                )
            best_step = restored_gen.step
            best_generation_valid = True
            _sync_top_level_best(out_dir, restored_gen)
        elif math.isfinite(best_score):
            print(
                f"Warning: best artifacts in {out_dir} are missing or out of sync; "
                "resetting best_score so the next evaluation repairs them.",
                flush=True,
            )
            best_score = float("inf")
            best_step = None
            best_generation_valid = False
        print(
            f"Resumed from {latest_path} at step {step} "
            f"(prior elapsed {prior_elapsed_s / 60:.1f} min, best {best_score:.3f} mm)",
            flush=True,
        )
    elif args.resume:
        print(f"No checkpoint found at {latest_path}; starting fresh training run.", flush=True)

    empirical: SimConfig | None = None
    if args.trials_csv is not None:
        empirical = load_empirical_config(args.trials_csv)
        print(f"Loaded empirical augmentation from {args.trials_csv}: {empirical}", flush=True)

    eval_seeds = list(range(EVAL_SEED_START, EVAL_SEED_START + args.eval_episodes))
    print(
        f"Evaluating classical baselines on {len(eval_seeds)} held-out episodes x {len(SUITES)} "
        "suites...",
        flush=True,
    )
    baseline_results = evaluate_baselines(eval_seeds)
    for b_name in BASELINES:
        score = composite_score(baseline_results[b_name])
        print(f"  baseline {b_name:<6}: composite = {score:.3f} mm", flush=True)

    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"Training InContextCorrectorNet ({n_params:,} params) on {device} "
        f"(bf16={use_bf16}, batch={args.batch_size}x{args.episode_steps}="
        f"{args.batch_size * args.episode_steps} taps/step)",
        flush=True,
    )

    # Append to eval_log.csv only when a checkpoint was actually restored, pruning any rows
    # ahead of the last committed evaluation step so pending evaluations never duplicate rows.
    append_csv = resumed and _reconcile_eval_log(eval_csv_path, last_eval_step)
    csv_file = eval_csv_path.open("a" if append_csv else "w", newline="", encoding="utf-8")
    csv_writer = csv.writer(csv_file)
    if not append_csv:
        csv_writer.writerow(EVAL_LOG_COLUMNS)
        csv_file.flush()

    train_gen = torch.Generator(device=device)
    train_gen.manual_seed(args.seed + 7919 + step)
    pos_weight = torch.tensor(10.0, device=device, dtype=torch.float32)

    budget_s = max(0.0, args.hours * 3600.0)
    run_start = time.monotonic()
    warmup_steps = min(200, max(1, (args.max_steps or 10_000) // 20))
    loss_history: list[float] = []
    last_summary: dict[str, Any] = {}
    start_step = step
    in_eval = False

    def run_eval(cur_step: int, cur_elapsed: float, avg_loss: float, cur_lr: float) -> None:
        nonlocal best_score, best_step, best_generation_valid, last_summary, last_eval_step
        nonlocal eval_pending, in_eval, pending_eval_loss
        in_eval = True
        model.eval()
        neural_res = evaluate_neural_batched(model, eval_seeds, device)
        score = composite_score(neural_res)
        is_best = score < best_score
        if is_best:
            candidate_summary = {
                "step": cur_step,
                "elapsed_s": round(cur_elapsed, 2),
                "train_loss": round(avg_loss, 5),
                "best_composite_mean_mm": round(score, 4),
                "eval_episodes_per_suite": len(eval_seeds),
                "eval_seed_range": [eval_seeds[0], eval_seeds[-1]],
                "model_config": model.model_config(),
                "param_count": n_params,
                "device": str(device),
                "suites": {
                    suite: {
                        **{
                            b_name: baseline_results[b_name][suite].to_dict()
                            for b_name in BASELINES
                        },
                        "neural": neural_res[suite].to_dict(),
                    }
                    for suite in SUITES
                },
            }
            committed_gen, committed_summary = _stage_and_commit_best_generation(
                out_dir=out_dir,
                model=model,
                optimizer=optimizer,
                step=cur_step,
                elapsed_s=cur_elapsed,
                score=score,
                summary=candidate_summary,
                run_id=run_id,
                centre_mm=CENTRE_MM,
            )
            # Pointer switch succeeded: publish new best state before refreshing top-level copies.
            best_score = score
            best_step = cur_step
            best_generation_valid = True
            last_summary = committed_summary
            _sync_top_level_best(out_dir, committed_gen)

        def fmt_opt(val: float | None) -> str:
            return "" if val is None else f"{val:.2f}"

        # Flush the CSV row BEFORE replacing latest.pt; on resume, any row ahead of latest.pt
        # is pruned, so rows are never permanently lost or duplicated across restarts.
        csv_writer.writerow(
            [
                cur_step,
                f"{cur_elapsed:.1f}",
                f"{avg_loss:.5f}",
                f"{cur_lr:.6g}",
                f"{score:.4f}",
                f"{neural_res['standard_sim'].mean_mm:.4f}",
                f"{neural_res['standard_sim'].final:.4f}",
                fmt_opt(neural_res["standard_sim"].taps_to_1mm),
                f"{neural_res['nonlinear_backlash'].mean_mm:.4f}",
                f"{neural_res['nonlinear_backlash'].final:.4f}",
                fmt_opt(neural_res["nonlinear_backlash"].taps_to_1mm),
                f"{neural_res['outlier_stress'].mean_mm:.4f}",
                f"{neural_res['outlier_stress'].final:.4f}",
                fmt_opt(neural_res["outlier_stress"].taps_to_1mm),
                int(is_best),
            ]
        )
        csv_file.flush()

        save_checkpoint(
            latest_path,
            model=model,
            optimizer=optimizer,
            step=cur_step,
            elapsed_s=cur_elapsed,
            best_score=best_score,
            best_step=best_step,
            last_eval_step=cur_step,
            eval_pending=False,
            pending_eval_loss=None,
            last_lr=cur_lr,
            run_id=run_id,
        )
        last_eval_step = cur_step
        eval_pending = False
        pending_eval_loss = None
        in_eval = False

        tag = " *NEW BEST*" if is_best else ""
        print(
            f"\n[step {cur_step} | {cur_elapsed / 60:.1f} min | loss {avg_loss:.4f} | "
            f"lr {cur_lr:.2e}] neural composite={score:.3f} mm{tag}",
            flush=True,
        )
        print(format_comparison_table(baseline_results, neural_res), flush=True)
        model.train()

    rolling_losses: list[float] = []
    committed_lr = args.lr if resumed_lr is None else resumed_lr
    in_optimizer_step = False
    interrupted = False
    try:
        model.train()
        while True:
            elapsed_run = time.monotonic() - run_start
            total_elapsed = prior_elapsed_s + elapsed_run
            if args.max_steps is not None and step >= args.max_steps:
                break
            if args.max_steps is None and total_elapsed >= budget_s:
                break

            next_step = step + 1
            progress = (
                next_step / args.max_steps
                if args.max_steps is not None
                else min(1.0, total_elapsed / max(1.0, budget_s))
            )
            step_lr = _lr_for_progress(args.lr, progress, next_step, warmup_steps)
            for group in optimizer.param_groups:
                group["lr"] = step_lr

            batch = sample_training_batch(
                args.batch_size,
                args.episode_steps,
                args.context_len,
                device,
                generator=train_gen,
                empirical=empirical,
                empirical_mix=args.empirical_mix,
            )
            optimizer.zero_grad(set_to_none=True)
            if use_bf16:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss, _, _ = _compute_loss(model, batch, pos_weight)
            else:
                loss, _, _ = _compute_loss(model, batch, pos_weight)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(
                    f"non-finite training loss at step {next_step}: {loss.detach().item()!r}"
                )
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not bool(torch.isfinite(grad_norm)):
                optimizer.zero_grad(set_to_none=True)
                raise FloatingPointError(
                    f"non-finite gradient norm at step {next_step}: {float(grad_norm)!r}"
                )

            # Only commit `step` and `committed_lr` once optimizer.step() completes cleanly.
            in_optimizer_step = True
            optimizer.step()
            step = next_step
            committed_lr = step_lr
            in_optimizer_step = False

            loss_val = float(loss.detach().item())
            loss_history.append(loss_val)
            rolling_losses.append(loss_val)

            if step % args.eval_every == 0:
                avg_loss = statistics.fmean(rolling_losses)
                rolling_losses.clear()
                run_eval(
                    step, prior_elapsed_s + (time.monotonic() - run_start), avg_loss, committed_lr
                )

        # Run final evaluation if an interrupted unevaluated step is pending at the step cap
        # or if new steps completed since startup without being evaluated yet.
        has_pending_eval = (step > start_step and step != last_eval_step) or (
            eval_pending and step > 0 and step != last_eval_step
        )
        if has_pending_eval or (step > start_step and not best_generation_valid):
            if rolling_losses:
                avg_loss = statistics.fmean(rolling_losses)
            elif pending_eval_loss is not None:
                avg_loss = pending_eval_loss
            elif loss_history:
                avg_loss = loss_history[-1]
            else:
                avg_loss = float("nan")
            run_eval(step, prior_elapsed_s + (time.monotonic() - run_start), avg_loss, committed_lr)
    except KeyboardInterrupt:
        interrupted = True
        if in_optimizer_step:
            print(
                "\nInterrupted during optimizer update; retaining last consistent checkpoint.",
                flush=True,
            )
        elif in_eval or (
            step > start_step and step % args.eval_every == 0 and step != last_eval_step
        ):
            print(
                "\nInterrupted during evaluation before logging/checkpointing; "
                "retaining previous checkpoint.",
                flush=True,
            )
        elif step > start_step and step != last_eval_step:
            print(
                f"\nInterrupted at step {step}; saving latest checkpoint before exit...",
                flush=True,
            )
            for group in optimizer.param_groups:
                group["lr"] = committed_lr
            save_checkpoint(
                latest_path,
                model=model,
                optimizer=optimizer,
                step=step,
                elapsed_s=prior_elapsed_s + (time.monotonic() - run_start),
                best_score=best_score,
                best_step=best_step,
                last_eval_step=last_eval_step,
                eval_pending=True,
                pending_eval_loss=(
                    statistics.fmean(rolling_losses) if rolling_losses else pending_eval_loss
                ),
                last_lr=committed_lr,
                run_id=run_id,
            )
        else:
            print(
                "\nInterrupted before completing a new step; retaining existing state.",
                flush=True,
            )
    finally:
        csv_file.close()

    if args.hf_repo:
        if interrupted:
            print("Skipping Hugging Face upload because training was interrupted.", flush=True)
        elif args.push_hf:
            if not best_generation_valid or best_step is None:
                raise ValueError(
                    f"refusing to upload to {args.hf_repo}: no verified best generation "
                    f"matches the current run in {out_dir}"
                )
            print(f"Uploading best artifacts to Hugging Face repo {args.hf_repo}...", flush=True)
            push_artifacts_to_hf(out_dir, args.hf_repo, expected_step=best_step)
            print(f"Uploaded: https://huggingface.co/{args.hf_repo}", flush=True)
        else:
            upload_cmd = shlex.join(
                [
                    "python",
                    "scripts/train_neural_corrector.py",
                    "--upload-only",
                    "--out",
                    str(out_dir),
                    "--hf-repo",
                    args.hf_repo,
                ]
            )
            print(
                "To publish the verified best generation to HF Hub in one atomic commit "
                f"(never git!), run:\n  {upload_cmd}",
                flush=True,
            )

    return {
        "steps": step,
        "loss_history": loss_history,
        "best_score": best_score,
        "summary": last_summary,
        "out_dir": str(out_dir),
        "interrupted": interrupted,
    }


def upload_only(out_dir: Path, repo_id: str) -> int:
    """Validate and upload the active best generation from `out_dir` without running training."""
    expected_step: int | None = None
    latest_path = out_dir / "latest.pt"
    if latest_path.is_file():
        ckpt = torch.load(latest_path, map_location="cpu", weights_only=True)
        best_score = float(ckpt.get("best_score", float("inf")))
        raw_best_step = ckpt.get("best_step")
        best_step = None if raw_best_step is None else int(raw_best_step)
        gen, _ = _select_best_generation_for_checkpoint(
            out_dir,
            best_score=best_score,
            best_step=best_step,
            saved_run_id=ckpt.get("run_id"),
        )
        if gen is None:
            raise ValueError(
                f"refusing to upload: no verified best generation in {out_dir} "
                f"matches {latest_path}"
            )
        expected_step = gen.step
    print(f"Uploading verified best generation from {out_dir} to {repo_id}...", flush=True)
    push_artifacts_to_hf(out_dir, repo_id, expected_step=expected_step)
    print(f"Uploaded: https://huggingface.co/{repo_id}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.upload_only:
        _validate_train_args(args)
        return upload_only(Path(args.out), args.hf_repo)
    result = train(args)
    return 130 if result.get("interrupted") else 0


if __name__ == "__main__":
    sys.exit(main())
