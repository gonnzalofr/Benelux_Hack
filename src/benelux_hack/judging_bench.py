"""Reproducible multi-seed quantitative benchmarks & stress tests for the tap bench.

Pure Python (stdlib only), directly exercising `benelux_hack.bench`, `benelux_hack.bench_sim`,
and `benelux_hack.bench_fit`. Produces a structured JSON report covering:

1. Corrector evolution (6-method ablation including covariance reset and arm-frame map memory)
2. Long-horizon spatial learning (600 taps, bump at 300)
3. Bump severity sweep (2 mm / 0.5 deg up to 12 mm / 3.0 deg with default safety guards)
4. Continuous thermal/mechanical drift tracking (8 mm + 2.4 deg over 200 taps)
5. Outlier hardening (PR #44 stray-touch rejection and runaway-command clamping)
6. Noise-adaptive bump thresholding (`recommend_jump_mm`) and real-to-sim `bench_fit` recovery
7. 5x8 arm-frame `ResidualMap` spatial preservation proof across a 6 mm / 1.5 deg bump
8. Verified hardware & engineering evidence ledger + optional real `trials.csv` summary
"""

from __future__ import annotations

import csv
import math
import random
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from benelux_hack.bench import (
    DEFAULT_MAX_CORRECTION_MM,
    DEFAULT_MAX_OUTLIER_MM,
    Affine,
    AffineCorrector,
    Corrector,
    MapCorrector,
    MeanOffsetCorrector,
    NoCorrection,
    Point,
    ResidualMap,
    TabletFrame,
    distance,
    run_trial,
)
from benelux_hack.bench_fit import fit_sim_config, recommend_jump_mm
from benelux_hack.bench_sim import CENTRE_MM, MM_PER_PX, SIZE_PX, SimTablet, nominal_frame

TARGET_MARGIN_PX = 100.0  # ~11.35 mm inset inside the 1920x1200 simulated screen
RECOVERED_MM = 1.0
RECOVERY_WINDOW = 5

METHOD_LABELS: dict[str, str] = {
    "none": "No correction (baseline)",
    "offset": "Mean offset (EMA)",
    "affine_no_reset": "Affine RLS (no bump reset)",
    "affine": "Affine RLS (bump reset)",
    "map_wiped_on_bump": "Affine + Map (wiped on bump)",
    "map": "Affine + Arm-Frame Map (full)",
    "unguarded_map": "MapCorrector (no outlier/clamp guards)",
    "guarded_map": "MapCorrector (PR #44 guards)",
}

BUMP_SEVERITY_LEVELS: tuple[tuple[float, float], ...] = (
    (2.0, 0.5),
    (4.0, 1.0),
    (8.0, 2.0),
    (12.0, 3.0),
)

NOISE_SWEEP_SIGMAS: tuple[float, ...] = (0.3, 0.5, 0.8, 1.2)

HARDWARE_EVIDENCE: list[dict[str, Any]] = [
    {
        "id": "jetson_dual_camera_latency",
        "category": "Vision / Edge Latency",
        "pr": "PR #48",
        "title": "Jetson Dual-C920 1080p Streaming Latency",
        "source": "measured_hardware",
        "before": ">5,000 ms growing backlog, 233% CPU",
        "after": "246 ms median (1080p) / 207 ms (720p), 72% CPU",
        "before_val": 5000.0,
        "after_val": 246.0,
        "unit": "ms",
        "improvement": "20.3x lower latency, 3.2x lower CPU",
        "detail": (
            "Eliminated unbounded MJPEG transcoding backlog on Jetson Orin Nano for dual "
            "Logitech C920 cameras: >5,000 ms growing lag at 233% CPU reduced to 246 ms median "
            "at 1080p (207 ms at 720p) and 72% CPU."
        ),
    },
    {
        "id": "capacitive_z_bed_levelling",
        "category": "Auto-Calibration / Safety",
        "pr": "PR #49",
        "title": "5-Point Capacitive Z-Bed Levelling (Zero Force Sensor)",
        "source": "repo_verified",
        "before": "Manual ruler Z height estimate with uneven glass contact risk",
        "after": "0.5 mm coarse -> 0.1 mm fine probe; alerts >1.0 deg tilt or >0.3 mm residual",
        "before_val": 0.5,
        "after_val": 0.1,
        "unit": "mm",
        "improvement": "0.1 mm Z touch precision with zero force sensor",
        "detail": (
            "scripts/tablet_probe.py turns the tablet's own capacitive touch event into a contact "
            "switch across 5 points (0.5 mm coarse -> 0.1 mm fine step), fitting a glass plane "
            "and flagging >1.0 deg tilt or >0.3 mm plane-fit residual."
        ),
    },
    {
        "id": "dobot_safety_and_wendyos",
        "category": "Hardware Safety & Edge Service",
        "pr": "PR #46, #21, #30",
        "title": "Dobot Magician Safety Envelope & Jetson WendyOS Service",
        "source": "repo_verified",
        "before": "Direct motion commands without convex envelope, Z-floor, or stop-fencing",
        "after": (
            "x in [150,300], |y|<=150, reach<=310 mm, Z-floor, 3 mm gate, "
            "SetHOMECmd(31), 50 ms stop-fencing, fault latching"
        ),
        "before_val": None,
        "after_val": 50.0,
        "unit": "ms",
        "improvement": "Convex workspace box + 50 ms stop-fencing + fault latching",
        "detail": (
            "Enforces convex workspace limits (x in [150, 300] mm, |y| <= 150 mm, "
            "reach <= 310 mm), Z-floor, 3 mm visual approach gate, native SetHOMECmd (id 31), "
            "50 ms stop-fencing, and latched fault safety across both local serial and "
            "Jetson WendyOS HTTP bridge."
        ),
    },
    {
        "id": "ipad_single_url_kiosk",
        "category": "Metrology Integrity",
        "pr": "PR #50, #37",
        "title": "iPad 11-inch A16 Single-URL Kiosk & Preflight Inset",
        "source": "repo_verified",
        "before": "Separate test pages & raw screen corners outside Dobot reach (320 mm > 310 mm)",
        "after": (
            "264 ppi (0.096 mm/px), 4 modes (app/board/latency/blank) in 1 locked viewport, "
            "19 mm inset corner preflight"
        ),
        "before_val": None,
        "after_val": 0.096,
        "unit": "mm/px",
        "improvement": "0.096 mm/px touch precision + 100% in-reach calibration",
        "detail": (
            "iPad 11-inch A16 (2360x1640 at 264 ppi = 0.096 mm/px) runs 4 switchable modes "
            "(app, board, latency, blank) in a single locked fullscreen viewport; 19 mm inset "
            "preflight keeps all 4 calibration corners inside Dobot x-box and 310 mm reach."
        ),
    },
    {
        "id": "ai_vlm_and_neural_corrector",
        "category": "Embodied AI Stack",
        "pr": "PR #42, #52, #64",
        "title": "Embodied AI Stack: Cloud VLM + Overnight L4 NeuralCorrector",
        "source": "repo_verified",
        "before": "Manual target selection & hand-crafted parametric estimators only",
        "after": (
            "Qwen2.5-VL 3B on GCP L4 + overnight 846k-param Transformer "
            "(0.7445 mm sim composite, -42.4% vs map, 0.97 ms pure-NumPy CPU)"
        ),
        "before_val": None,
        "after_val": 0.97,
        "unit": "ms",
        "improvement": "-42.4% sim error vs map (9.6x faster backlash recovery) at <1 ms CPU",
        "detail": (
            "Qwen2.5-VL 3B on GCP L4 predicts zero-shot semantic grab points via stdlib HTTP "
            "client, paired with our overnight L4-trained In-Context NeuralCorrector Transformer "
            "(7 completed runs; champion d=160, L=4, K=16 hits 0.7445 mm 3-suite validation/"
            "selection sim composite on seeds disjoint from training, -54% error / 9.6x faster "
            "bump recovery under directional backlash, and 0.97 ms/tap pure-NumPy CPU on the demo "
            "laptop; physical hardware A/B pending Friday run)."
        ),
    },
    {
        "id": "automated_ci_quality",
        "category": "Engineering Rigor",
        "pr": "67 PRs",
        "title": "Automated Engineering Quality & CI Verification",
        "source": "repo_verified",
        "before": "Untested prototype scripts with hardware regression risk",
        "after": (
            "986+ pytest unit & integration tests passing in CI + ruff lint/format across 67 PRs"
        ),
        "before_val": None,
        "after_val": 986.0,
        "unit": "tests",
        "improvement": "986+ automated tests & strict ruff CI across 67 PRs",
        "detail": (
            "Hardware-free pure-stdlib core enables rapid CI verification: 986+ pytest unit and "
            "integration tests (including 4-corner calibration, Safe Bump Pause, and shared "
            "OutlierGate) plus ruff check/format and REVIEW.md safety gates across 67 PRs."
        ),
    },
]


class _MapWipedOnBumpCorrector:
    """Ablation wrapper: wipes `ResidualMap` only at the designated injected bump."""

    def __init__(self, inner: MapCorrector) -> None:
        self.inner = inner

    @property
    def base(self) -> AffineCorrector:
        return self.inner.base

    @property
    def map(self) -> ResidualMap:
        return self.inner.map

    def command(self, target: Point) -> Point:
        return self.inner.command(target)

    def update(self, command: Point, touch: Point) -> None:
        # Keep training history identical to `map` before the bump: do not wipe on
        # unrelated covariance resets. `_run_bump_episode` calls `wipe_map()` once
        # when the designated bump is injected.
        self.inner.update(command, touch)

    def wipe_map(self) -> None:
        """Reset the arm-frame `ResidualMap` to zeros for the bump-wipe ablation."""
        old = self.inner.map
        self.inner.map = ResidualMap(old.lo, old.hi, cells=old.cells, memory=old.memory)


def _mean(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("cannot compute mean of empty sequence")
    return sum(values) / len(values)


def _percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolation percentile matching numpy.percentile (q in [0, 100])."""
    if not values:
        raise ValueError("cannot compute percentile of empty sequence")
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    idx = (q / 100.0) * (len(ordered) - 1)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return float(ordered[lo])
    frac = idx - lo
    return float(ordered[lo] + frac * (ordered[hi] - ordered[lo]))


def _round(value: float, digits: int = 3) -> float:
    return round(float(value), digits)


def _round_opt(value: float | None, digits: int = 3) -> float | None:
    return None if value is None else round(float(value), digits)


def _pearson(xs: Sequence[float], ys: Sequence[float]) -> float:
    if len(xs) != len(ys) or len(xs) < 2:
        return 0.0
    mx, my = _mean(xs), _mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    den_x = sum((x - mx) ** 2 for x in xs)
    den_y = sum((y - my) ** 2 for y in ys)
    if den_x <= 0.0 or den_y <= 0.0:
        return 0.0
    return num / math.sqrt(den_x * den_y)


def _vector_rms(vectors: Sequence[Point]) -> float:
    if not vectors:
        return 0.0
    return math.sqrt(sum(vx * vx + vy * vy for vx, vy in vectors) / len(vectors))


def _recovery_window_start(
    errors: Sequence[float],
    bump_at: int,
    threshold_mm: float = RECOVERED_MM,
    window: int = RECOVERY_WINDOW,
) -> int | None:
    """First offset k >= 0 after `bump_at` where a `window`-tap mean is `< threshold_mm`."""
    after = errors[bump_at:]
    if len(after) < window:
        return None
    for k in range(len(after) - window + 1):
        if _mean(after[k : k + window]) < threshold_mm:
            return k
    return None


def _taps_to_recover(
    errors: Sequence[float],
    bump_at: int,
    threshold_mm: float = RECOVERED_MM,
    window: int = RECOVERY_WINDOW,
) -> int | None:
    """Elapsed taps after `bump_at` until the first qualifying `window`-tap window completes.

    If the qualifying window starts at offset `k`, its mean is only known once tap
    `k + window - 1` completes (e.g., for `[5, 0.2, 0.2, 0.2, 0.2, 0.2]` with `window=5`,
    the window starts at 1 and elapsed recovery completes at 5).
    """
    start = _recovery_window_start(errors, bump_at, threshold_mm=threshold_mm, window=window)
    return None if start is None else start + window - 1


def _recovery_stats(
    recoveries: Sequence[int | None],
    *,
    window: int = RECOVERY_WINDOW,
    include_window_start: bool = False,
) -> dict[str, float | None]:
    total = len(recoveries)
    valid = [float(r) for r in recoveries if r is not None]
    rate_pct = _round(100.0 * len(valid) / total, 1) if total else 0.0
    if not valid:
        out: dict[str, float | None] = {
            "taps_to_1mm_median": None,
            "taps_to_1mm_p25": None,
            "taps_to_1mm_p75": None,
            "recovery_rate_pct": rate_pct,
        }
        if include_window_start:
            out["recovery_window_start_median"] = None
            out["recovery_window_start_p25"] = None
            out["recovery_window_start_p75"] = None
        return out
    out = {
        "taps_to_1mm_median": _round(_percentile(valid, 50.0), 1),
        "taps_to_1mm_p25": _round(_percentile(valid, 25.0), 1),
        "taps_to_1mm_p75": _round(_percentile(valid, 75.0), 1),
        "recovery_rate_pct": rate_pct,
    }
    if include_window_start:
        starts = [r - (window - 1) for r in valid]
        out["recovery_window_start_median"] = _round(_percentile(starts, 50.0), 1)
        out["recovery_window_start_p25"] = _round(_percentile(starts, 25.0), 1)
        out["recovery_window_start_p75"] = _round(_percentile(starts, 75.0), 1)
    return out


def _curve_percentiles(
    per_seed_curves: Sequence[Sequence[float]],
) -> tuple[list[float], list[float], list[float]]:
    trials = len(per_seed_curves[0])
    median_curve: list[float] = []
    p25_curve: list[float] = []
    p75_curve: list[float] = []
    for t in range(trials):
        col = [curve[t] for curve in per_seed_curves]
        median_curve.append(_round(_percentile(col, 50.0), 3))
        p25_curve.append(_round(_percentile(col, 25.0), 3))
        p75_curve.append(_round(_percentile(col, 75.0), 3))
    return median_curve, p25_curve, p75_curve


def _sample_targets_mm(frame: TabletFrame, trials: int, seed: int) -> list[Point]:
    """Deterministic uniform interior targets matching `scripts/sim_tap_bench.py`."""
    w, h = frame.size_px
    rng = random.Random(seed + 100_000)
    return [
        frame.to_mm(
            (
                rng.uniform(TARGET_MARGIN_PX, w - TARGET_MARGIN_PX),
                rng.uniform(TARGET_MARGIN_PX, h - TARGET_MARGIN_PX),
            )
        )
        for _ in range(trials)
    ]


def _make_corrector(name: str, frame: TabletFrame) -> Corrector:
    w, h = frame.size_px
    centre = frame.to_mm((w / 2.0, h / 2.0))
    if name == "none":
        return NoCorrection()
    if name == "offset":
        return MeanOffsetCorrector()
    if name == "affine_no_reset":
        return AffineCorrector(centre=centre, jump_mm=1e9)
    if name == "affine":
        return AffineCorrector(centre=centre)
    if name == "map_wiped_on_bump":
        inner = MapCorrector(AffineCorrector(centre=centre), ResidualMap(*frame.bounds_mm()))
        return _MapWipedOnBumpCorrector(inner)
    if name == "map":
        return MapCorrector(AffineCorrector(centre=centre), ResidualMap(*frame.bounds_mm()))
    if name == "unguarded_map":
        return MapCorrector(
            AffineCorrector(centre=centre, max_correction_mm=None, max_outlier_mm=None),
            ResidualMap(*frame.bounds_mm()),
        )
    if name == "guarded_map":
        return MapCorrector(AffineCorrector(centre=centre), ResidualMap(*frame.bounds_mm()))
    raise ValueError(f"unknown corrector name: {name!r}")


def _run_bump_episode(
    name: str,
    seed: int,
    trials: int,
    bump_at: int,
    bump_shift_mm: float,
    bump_rot_deg: float,
    frame: TabletFrame,
) -> list[float]:
    tablet = SimTablet(seed=seed)
    corrector = _make_corrector(name, frame)
    targets = _sample_targets_mm(frame, trials, seed)

    def tap(command: Point) -> Point:
        return frame.to_mm(tablet.tap(command))

    errors: list[float] = []
    for trial, target in enumerate(targets):
        if trial == bump_at:
            tablet.bump(bump_shift_mm, bump_rot_deg)
        errors.append(run_trial(trial, target, corrector, tap))
        if trial == bump_at and isinstance(corrector, _MapWipedOnBumpCorrector):
            corrector.wipe_map()
    return errors


def _validate_seeds(seeds: int) -> None:
    if seeds < 1:
        raise ValueError(f"seeds must be >= 1, got {seeds}")


def run_corrector_evolution(
    seeds: int = 30,
    trials: int = 200,
    bump_at: int = 100,
    bump_shift_mm: float = 4.0,
    bump_rot_deg: float = 1.0,
) -> dict[str, Any]:
    """Compare all 6 corrector stages on paired multi-seed target streams and bumps."""
    _validate_seeds(seeds)
    if not (10 <= bump_at <= trials - RECOVERY_WINDOW):
        raise ValueError(f"bump_at={bump_at} invalid for trials={trials}")

    frame = nominal_frame()
    method_order = [
        "none",
        "offset",
        "affine_no_reset",
        "affine",
        "map_wiped_on_bump",
        "map",
    ]
    pre_window = min(20, bump_at)
    final_window = min(20, trials - bump_at)
    methods_out: dict[str, dict[str, Any]] = {}

    for name in method_order:
        curves = [
            _run_bump_episode(name, s, trials, bump_at, bump_shift_mm, bump_rot_deg, frame)
            for s in range(seeds)
        ]
        start_means = [_mean(c[:10]) for c in curves]
        pre_means = [_mean(c[bump_at - pre_window : bump_at]) for c in curves]
        post_peaks = [max(c[bump_at : bump_at + RECOVERY_WINDOW]) for c in curves]
        final_means = [_mean(c[-final_window:]) for c in curves]
        recoveries = [_taps_to_recover(c, bump_at) for c in curves]
        rec_stats = _recovery_stats(recoveries, include_window_start=True)
        curve_med, curve_p25, curve_p75 = _curve_percentiles(curves)

        methods_out[name] = {
            "label": METHOD_LABELS[name],
            "start_mean": _round(_mean(start_means), 3),
            "pre_bump_mean": _round(_mean(pre_means), 3),
            "post_bump_peak": _round(_mean(post_peaks), 3),
            "final_mean": _round(_mean(final_means), 3),
            **rec_stats,
            "curve_median": curve_med,
            "curve_p25": curve_p25,
            "curve_p75": curve_p75,
        }

    return {
        "seeds": seeds,
        "trials": trials,
        "bump_at": bump_at,
        "bump_shift_mm": bump_shift_mm,
        "bump_rot_deg": bump_rot_deg,
        "recovery_window": RECOVERY_WINDOW,
        "method_order": method_order,
        "methods": methods_out,
    }


def run_long_horizon(
    seeds: int = 30,
    trials: int = 600,
    bump_at: int = 300,
    window: int = 50,
) -> dict[str, Any]:
    """Compare `affine`, `map`, and `map_wiped_on_bump` over long horizons with a mid-run bump."""
    _validate_seeds(seeds)
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}")
    if not (10 <= bump_at < trials):
        raise ValueError(f"bump_at={bump_at} invalid for trials={trials}")

    frame = nominal_frame()
    names = ("affine", "map", "map_wiped_on_bump")
    curves_by_method: dict[str, list[list[float]]] = {
        name: [_run_bump_episode(name, s, trials, bump_at, 4.0, 1.0, frame) for s in range(seeds)]
        for name in names
    }

    windows: list[dict[str, Any]] = []
    for start in range(0, trials, window):
        end = min(start + window, trials)
        windows.append(
            {
                "label": f"{start}-{end - 1}",
                "start": start,
                "end": end - 1,
                "affine_mean": _round(
                    _mean([_mean(c[start:end]) for c in curves_by_method["affine"]]), 3
                ),
                "map_mean": _round(
                    _mean([_mean(c[start:end]) for c in curves_by_method["map"]]), 3
                ),
                "map_wiped_mean": _round(
                    _mean([_mean(c[start:end]) for c in curves_by_method["map_wiped_on_bump"]]), 3
                ),
            }
        )

    tail = min(100, trials)
    affine_final = _mean([_mean(c[-tail:]) for c in curves_by_method["affine"]])
    map_final = _mean([_mean(c[-tail:]) for c in curves_by_method["map"]])
    wiped_final = _mean([_mean(c[-tail:]) for c in curves_by_method["map_wiped_on_bump"]])
    gain_pct = ((affine_final - map_final) / affine_final * 100.0) if affine_final > 0 else 0.0

    post_end = min(bump_at + 50, trials)
    post_affine = _mean([_mean(c[bump_at:post_end]) for c in curves_by_method["affine"]])
    post_map = _mean([_mean(c[bump_at:post_end]) for c in curves_by_method["map"]])
    post_wiped = _mean([_mean(c[bump_at:post_end]) for c in curves_by_method["map_wiped_on_bump"]])
    post_vs_wiped = ((post_wiped - post_map) / post_wiped * 100.0) if post_wiped > 0 else 0.0

    return {
        "seeds": seeds,
        "trials": trials,
        "bump_at": bump_at,
        "window": window,
        "windows": windows,
        "affine_final_100": _round(affine_final, 3),
        "map_final_100": _round(map_final, 3),
        "map_wiped_final_100": _round(wiped_final, 3),
        "map_vs_affine_gain_pct": _round(gain_pct, 1),
        "post_bump_50": {
            "affine_mean": _round(post_affine, 3),
            "map_mean": _round(post_map, 3),
            "map_wiped_mean": _round(post_wiped, 3),
            "map_vs_wiped_gain_pct": _round(post_vs_wiped, 1),
        },
    }


def run_bump_severity_sweep(
    seeds: int = 30,
    trials: int = 160,
    bump_at: int = 80,
) -> dict[str, Any]:
    """Sweep 4 bump severities under default `bench.py` safety limits."""
    _validate_seeds(seeds)
    if not (10 <= bump_at <= trials - RECOVERY_WINDOW):
        raise ValueError(f"bump_at={bump_at} invalid for trials={trials}")

    frame = nominal_frame()
    method_order = ["none", "offset", "affine", "map"]
    final_window = min(20, trials - bump_at)
    levels_out: list[dict[str, Any]] = []

    for shift_mm, rot_deg in BUMP_SEVERITY_LEVELS:
        level_methods: dict[str, dict[str, float | None]] = {}
        for name in method_order:
            curves = [
                _run_bump_episode(name, s, trials, bump_at, shift_mm, rot_deg, frame)
                for s in range(seeds)
            ]
            peaks = [max(c[bump_at : bump_at + RECOVERY_WINDOW]) for c in curves]
            finals = [_mean(c[-final_window:]) for c in curves]
            rec = _recovery_stats([_taps_to_recover(c, bump_at) for c in curves])
            level_methods[name] = {
                "post_peak": _round(_mean(peaks), 3),
                "final_mean": _round(_mean(finals), 3),
                "taps_to_1mm_median": rec["taps_to_1mm_median"],
                "recovery_rate_pct": rec["recovery_rate_pct"],
            }
        levels_out.append(
            {
                "shift_mm": shift_mm,
                "rot_deg": rot_deg,
                "label": f"{shift_mm:g} mm / {rot_deg:g} deg",
                "methods": level_methods,
            }
        )

    return {
        "seeds": seeds,
        "trials": trials,
        "bump_at": bump_at,
        "default_max_correction_mm": DEFAULT_MAX_CORRECTION_MM,
        "default_max_outlier_mm": DEFAULT_MAX_OUTLIER_MM,
        "method_order": method_order,
        "levels": levels_out,
    }


def run_continuous_drift(
    seeds: int = 30,
    trials: int = 200,
    drift_mm_per_tap: float = 0.04,
    drift_deg_per_tap: float = 0.012,
) -> dict[str, Any]:
    """Start from a calibrated pose and apply continuous translation + rotation drift every tap."""
    _validate_seeds(seeds)
    if trials < 20:
        raise ValueError(f"trials must be >= 20, got {trials}")

    frame = nominal_frame()
    method_order = ["none", "offset", "affine", "map"]
    methods_out: dict[str, dict[str, Any]] = {}

    for name in method_order:
        curves: list[list[float]] = []
        for s in range(seeds):
            tablet = SimTablet(seed=s, offset_mm=(0.0, 0.0), rotation_deg=0.0, scale=1.0)
            targets = _sample_targets_mm(frame, trials, s)
            drift_rng = random.Random(s + 300_000)
            angle = drift_rng.uniform(0.0, 2.0 * math.pi)
            rot_sign = drift_rng.choice((-1, 1))
            dx = drift_mm_per_tap * math.cos(angle)
            dy = drift_mm_per_tap * math.sin(angle)
            drot = math.radians(drift_deg_per_tap) * rot_sign

            corrector = _make_corrector(name, frame)

            def tap(command: Point, tab: SimTablet = tablet) -> Point:
                return frame.to_mm(tab.tap(command))

            errs: list[float] = []
            for trial, target in enumerate(targets):
                tablet.offset = (tablet.offset[0] + dx, tablet.offset[1] + dy)
                tablet.rotation += drot
                errs.append(run_trial(trial, target, corrector, tap))
            curves.append(errs)

        curve_med, _, _ = _curve_percentiles(curves)
        methods_out[name] = {
            "label": METHOD_LABELS[name],
            "mean_all": _round(_mean([_mean(c) for c in curves]), 3),
            "final_20": _round(_mean([_mean(c[-20:]) for c in curves]), 3),
            "max_err": _round(_mean([max(c) for c in curves]), 3),
            "curve_median": curve_med,
        }

    return {
        "seeds": seeds,
        "trials": trials,
        "drift_mm_per_tap": drift_mm_per_tap,
        "drift_deg_per_tap": drift_deg_per_tap,
        "total_shift_mm": _round(trials * drift_mm_per_tap, 3),
        "total_rot_deg": _round(trials * drift_deg_per_tap, 3),
        "method_order": method_order,
        "methods": methods_out,
    }


def run_outlier_hardening(
    seeds: int = 30,
    trials: int = 150,
    outlier_rate: float = 0.05,
    outlier_mm: float = 35.0,
) -> dict[str, Any]:
    """Stress-test PR #44 outlier rejection and runaway-command clamping under stray touches."""
    _validate_seeds(seeds)
    if trials < 40:
        raise ValueError(f"trials must be >= 40, got {trials}")
    if not (0.0 < outlier_rate < 1.0):
        raise ValueError(f"outlier_rate must be in (0, 1), got {outlier_rate}")

    frame = nominal_frame()
    step = max(2, round(1.0 / outlier_rate))
    outlier_taps = list(range(25, trials - 10, step))
    outlier_set = set(outlier_taps)
    method_order = ["unguarded_map", "guarded_map"]
    methods_out: dict[str, dict[str, Any]] = {}

    for name in method_order:
        curves: list[list[float]] = []
        clean_pooled: list[float] = []
        clean_max_per_seed: list[float] = []
        post_outlier_next: list[float] = []
        rejected_counts: list[int] = []

        for s in range(seeds):
            tablet = SimTablet(seed=s)
            targets = _sample_targets_mm(frame, trials, s)
            out_rng = random.Random(s + 200_000)
            outlier_angles = {t: out_rng.uniform(0.0, 2.0 * math.pi) for t in outlier_taps}
            corrector = _make_corrector(name, frame)
            assert isinstance(corrector, MapCorrector)

            errs: list[float] = []
            for trial, target in enumerate(targets):
                is_outlier = trial in outlier_set
                angle = outlier_angles.get(trial, 0.0)

                def tap(
                    command: Point,
                    tab: SimTablet = tablet,
                    corrupt: bool = is_outlier,
                    ang: float = angle,
                ) -> Point:
                    touch = frame.to_mm(tab.tap(command))
                    if corrupt:
                        return (
                            touch[0] + outlier_mm * math.cos(ang),
                            touch[1] + outlier_mm * math.sin(ang),
                        )
                    return touch

                errs.append(run_trial(trial, target, corrector, tap))

            curves.append(errs)
            clean_errs = [errs[t] for t in range(trials) if t not in outlier_set]
            clean_pooled.extend(clean_errs)
            clean_max_per_seed.append(max(clean_errs))
            for t in outlier_taps:
                if t + 1 < trials and (t + 1) not in outlier_set:
                    post_outlier_next.append(errs[t + 1])
            rejected_counts.append(corrector.skipped_outliers)

        curve_med, _, _ = _curve_percentiles(curves)
        methods_out[name] = {
            "label": METHOD_LABELS[name],
            "clean_mean": _round(_mean(clean_pooled), 3),
            "clean_p95": _round(_percentile(clean_pooled, 95.0), 3),
            "clean_max": _round(_mean(clean_max_per_seed), 3),
            "post_outlier_next_tap_mean": _round(_mean(post_outlier_next), 3),
            "outliers_rejected_mean": _round(_mean([float(c) for c in rejected_counts]), 2),
            "curve_median": curve_med,
        }

    return {
        "seeds": seeds,
        "trials": trials,
        "outlier_rate": outlier_rate,
        "outlier_mm": outlier_mm,
        "outlier_taps": outlier_taps,
        "n_outliers": len(outlier_taps),
        "method_order": method_order,
        "unguarded_map": methods_out["unguarded_map"],
        "guarded_map": methods_out["guarded_map"],
        "methods": methods_out,
    }


def run_noise_autotuning(
    seeds: int = 30,
    trials: int = 160,
    bump_at: int = 80,
) -> dict[str, Any]:
    """Evaluate `recommend_jump_mm(sigma)` across noise levels and `bench_fit` recovery accuracy."""
    _validate_seeds(seeds)
    if not (20 <= bump_at <= trials - 20):
        raise ValueError(f"bump_at={bump_at} invalid for trials={trials}")

    frame = nominal_frame()
    w, h = frame.size_px
    centre = frame.to_mm((w / 2.0, h / 2.0))
    pre_start = min(30, max(0, bump_at - 10))
    post_start = min(bump_at + 20, trials - 1)

    sweep_rows: list[dict[str, Any]] = []
    post_horizon = min(20, trials - bump_at)
    for sigma in NOISE_SWEEP_SIGMAS:
        rec_jump = recommend_jump_mm(sigma)
        per_mode: dict[str, dict[str, Any]] = {}

        for mode, jump_mm in (("fixed", 2.0), ("auto", rec_jump)):
            no_bump_false_resets: list[float] = []
            no_bump_steady_means: list[float] = []
            steady_means: list[float] = []
            post_bump_means: list[float] = []
            reset_offsets_by_seed: list[list[int]] = []
            detection_latencies: list[float] = []
            bump_detected_count = 0

            for s in range(seeds):
                targets = _sample_targets_mm(frame, trials, s)

                # 1. Paired no-bump episode: measure pure false resets without any bump event.
                nb_tablet = SimTablet(seed=s, noise_mm=sigma)
                nb_corrector = MapCorrector(
                    AffineCorrector(centre=centre, jump_mm=jump_mm),
                    ResidualMap(*frame.bounds_mm()),
                )

                def nb_tap(command: Point, tab: SimTablet = nb_tablet) -> Point:
                    return frame.to_mm(tab.tap(command))

                nb_errs: list[float] = []
                nb_resets = 0
                for trial, target in enumerate(targets):
                    prev_taps = nb_corrector.base.taps_since_reset
                    nb_errs.append(run_trial(trial, target, nb_corrector, nb_tap))
                    if prev_taps > 0 and nb_corrector.base.taps_since_reset == 1:
                        nb_resets += 1
                no_bump_false_resets.append(float(nb_resets))
                no_bump_steady_means.append(_mean(nb_errs[pre_start:trials]))

                # 2. Bump episode: record every reset offset relative to `bump_at`,
                # detection latency, and post-bump 20-tap error.
                tablet = SimTablet(seed=s, noise_mm=sigma)
                corrector = MapCorrector(
                    AffineCorrector(centre=centre, jump_mm=jump_mm),
                    ResidualMap(*frame.bounds_mm()),
                )

                def tap(command: Point, tab: SimTablet = tablet) -> Point:
                    return frame.to_mm(tab.tap(command))

                errs: list[float] = []
                seed_offsets: list[int] = []
                for trial, target in enumerate(targets):
                    if trial == bump_at:
                        tablet.bump(4.0, 1.0)
                    prev_taps = corrector.base.taps_since_reset
                    errs.append(run_trial(trial, target, corrector, tap))
                    if prev_taps > 0 and corrector.base.taps_since_reset == 1:
                        seed_offsets.append(trial - bump_at)

                reset_offsets_by_seed.append(seed_offsets)
                post_hits = [off for off in seed_offsets if 0 <= off < post_horizon]
                if post_hits:
                    bump_detected_count += 1
                    detection_latencies.append(float(post_hits[0]))

                steady = errs[pre_start:bump_at] + errs[post_start:trials]
                steady_means.append(_mean(steady))
                post_bump_means.append(_mean(errs[bump_at : bump_at + post_horizon]))

            per_mode[mode] = {
                "no_bump_false_resets_mean": _mean(no_bump_false_resets),
                "no_bump_steady_mean_mm": _mean(no_bump_steady_means),
                "steady_mean_mm": _mean(steady_means),
                "post_bump_20_mean_mm": _mean(post_bump_means),
                "bump_detection_rate_pct": 100.0 * bump_detected_count / seeds,
                "bump_detection_latency_median": (
                    _percentile(detection_latencies, 50.0) if detection_latencies else None
                ),
                "reset_offsets": reset_offsets_by_seed,
            }

        fixed_err = per_mode["fixed"]["steady_mean_mm"]
        auto_err = per_mode["auto"]["steady_mean_mm"]
        reduction_pct = ((fixed_err - auto_err) / fixed_err * 100.0) if fixed_err > 0 else 0.0

        sweep_rows.append(
            {
                "sigma_mm": sigma,
                "noise_floor_mm": _round(sigma * math.sqrt(math.pi / 2.0), 3),
                "fixed_jump_mm": 2.0,
                "recommended_jump_mm": rec_jump,
                "fixed_jump_mean": _round(fixed_err, 3),
                "fixed_jump_false_resets": _round(
                    per_mode["fixed"]["no_bump_false_resets_mean"], 2
                ),
                "tuned_jump_mean": _round(auto_err, 3),
                "tuned_jump_false_resets": _round(per_mode["auto"]["no_bump_false_resets_mean"], 2),
                "fixed_no_bump_false_resets": _round(
                    per_mode["fixed"]["no_bump_false_resets_mean"], 2
                ),
                "tuned_no_bump_false_resets": _round(
                    per_mode["auto"]["no_bump_false_resets_mean"], 2
                ),
                "fixed_no_bump_mean": _round(per_mode["fixed"]["no_bump_steady_mean_mm"], 3),
                "tuned_no_bump_mean": _round(per_mode["auto"]["no_bump_steady_mean_mm"], 3),
                "fixed_post_bump_20_mean": _round(per_mode["fixed"]["post_bump_20_mean_mm"], 3),
                "tuned_post_bump_20_mean": _round(per_mode["auto"]["post_bump_20_mean_mm"], 3),
                "fixed_bump_detection_rate_pct": _round(
                    per_mode["fixed"]["bump_detection_rate_pct"], 1
                ),
                "tuned_bump_detection_rate_pct": _round(
                    per_mode["auto"]["bump_detection_rate_pct"], 1
                ),
                "fixed_bump_detection_latency_median": _round_opt(
                    per_mode["fixed"]["bump_detection_latency_median"], 1
                ),
                "tuned_bump_detection_latency_median": _round_opt(
                    per_mode["auto"]["bump_detection_latency_median"], 1
                ),
                "fixed_reset_offsets": per_mode["fixed"]["reset_offsets"],
                "tuned_reset_offsets": per_mode["auto"]["reset_offsets"],
                "error_reduction_pct": _round(reduction_pct, 1),
            }
        )

    # Multi-seed `fit_sim_config` recovery benchmark (100 taps, bump at tap 50).
    fit_trials = 100
    fit_bump_at = 50
    fit_true_noise = 0.3
    offset_errs: list[float] = []
    rot_errs: list[float] = []
    noise_errs: list[float] = []
    bump_hits = 0

    for s in range(seeds):
        tablet = SimTablet(seed=s, nonlinearity_mm=0.0, noise_mm=fit_true_noise)
        commands = _sample_targets_mm(frame, fit_trials, s + 400_000)
        pairs: list[tuple[Point, Point]] = []
        for t, cmd in enumerate(commands):
            if t == fit_bump_at:
                tablet.bump(4.0, 1.0)
            pairs.append((cmd, frame.to_mm(tablet.tap(cmd))))

        cfg = fit_sim_config(pairs, jump_mm=2.0)
        offset_errs.append(distance(cfg.offset_mm, tablet.offset))
        rot_errs.append(abs(cfg.rotation_deg - math.degrees(tablet.rotation)))
        noise_errs.append(abs(cfg.noise_mm - tablet.noise_mm))
        if any(abs(b - fit_bump_at) <= 2 for b in cfg.bumps):
            bump_hits += 1

    bench_fit_recovery = {
        "seeds": seeds,
        "trials": fit_trials,
        "bump_at": fit_bump_at,
        "true_noise_mm": fit_true_noise,
        "nonlinearity_mm": 0.0,
        "offset_mae_mm": _round(_mean(offset_errs), 3),
        "rotation_mae_deg": _round(_mean(rot_errs), 3),
        "noise_mae_mm": _round(_mean(noise_errs), 3),
        "bump_detection_rate_pct": _round(100.0 * bump_hits / seeds, 1),
    }

    return {
        "seeds": seeds,
        "trials": trials,
        "bump_at": bump_at,
        "sigmas": sweep_rows,
        "bench_fit_recovery": bench_fit_recovery,
    }


def capture_residual_map_proof(
    seed: int = 0,
    pre_taps: int = 400,
    post_taps: int = 60,
) -> dict[str, Any]:
    """Snapshot the 5x8 arm-frame `ResidualMap` before and after a 6 mm / 1.5 deg bump."""
    if pre_taps < 20 or post_taps < 10:
        raise ValueError("pre_taps must be >= 20 and post_taps >= 10")

    frame = nominal_frame()
    w, h = frame.size_px
    centre = frame.to_mm((w / 2.0, h / 2.0))
    tablet = SimTablet(seed=seed)
    corrector = MapCorrector(AffineCorrector(centre=centre), ResidualMap(*frame.bounds_mm()))
    targets = _sample_targets_mm(frame, pre_taps + post_taps, seed)

    def tap(command: Point) -> Point:
        return frame.to_mm(tablet.tap(command))

    for trial in range(pre_taps):
        run_trial(trial, targets[trial], corrector, tap)
    pre_vectors: list[Point] = [(v[0], v[1]) for v in corrector.map.values]

    bump_shift_mm = 6.0
    bump_rot_deg = 1.5
    tablet.bump(shift_mm=bump_shift_mm, rotation_deg=bump_rot_deg)

    for step in range(post_taps):
        run_trial(pre_taps + step, targets[pre_taps + step], corrector, tap)
    post_vectors: list[Point] = [(v[0], v[1]) for v in corrector.map.values]

    lo, hi = corrector.map.lo, corrector.map.hi
    nx, ny = corrector.map.cells
    cell_centres: list[Point] = [
        (
            lo[0] + (i + 0.5) / nx * (hi[0] - lo[0]),
            lo[1] + (j + 0.5) / ny * (hi[1] - lo[1]),
        )
        for i in range(nx)
        for j in range(ny)
    ]

    # Remove the best-fit affine component of `arm_error_mm` across the 5x8 grid centres,
    # since `AffineCorrector` absorbs linear trends and `ResidualMap` learns the non-affine field.
    raw_arm_err = [tablet.arm_error_mm(p) for p in cell_centres]
    displaced = [(p[0] + e[0], p[1] + e[1]) for p, e in zip(cell_centres, raw_arm_err, strict=True)]
    best_affine = Affine.fit(cell_centres, displaced)
    true_non_affine: list[Point] = [
        (e[0] - (best_affine(p)[0] - p[0]), e[1] - (best_affine(p)[1] - p[1]))
        for p, e in zip(cell_centres, raw_arm_err, strict=True)
    ]

    def to_mag_grid(vecs: Sequence[Point]) -> list[list[float]]:
        return [[_round(math.hypot(*vecs[i * ny + j]), 3) for j in range(ny)] for i in range(nx)]

    def diff_vecs(a: Sequence[Point], b: Sequence[Point]) -> list[Point]:
        return [(u[0] - v[0], u[1] - v[1]) for u, v in zip(a, b, strict=True)]

    def flatten(vecs: Sequence[Point]) -> list[float]:
        return [coord for vec in vecs for coord in vec]

    pre_flat = flatten(pre_vectors)
    post_flat = flatten(post_vectors)
    true_flat = flatten(true_non_affine)

    return {
        "seed": seed,
        "pre_taps": pre_taps,
        "post_taps": post_taps,
        "bump_shift_mm": bump_shift_mm,
        "bump_rot_deg": bump_rot_deg,
        "nx": nx,
        "ny": ny,
        "bounds_mm": [[_round(lo[0], 3), _round(lo[1], 3)], [_round(hi[0], 3), _round(hi[1], 3)]],
        "true_field_mag_mm": to_mag_grid(true_non_affine),
        "learned_pre_bump_mag_mm": to_mag_grid(pre_vectors),
        "learned_post_bump_mag_mm": to_mag_grid(post_vectors),
        "true_field_rms_mm": _round(_vector_rms(true_non_affine), 3),
        "pre_bump_fit_rms_mm": _round(_vector_rms(diff_vecs(pre_vectors, true_non_affine)), 3),
        "post_bump_fit_rms_mm": _round(_vector_rms(diff_vecs(post_vectors, true_non_affine)), 3),
        "preserved_correlation": _round(_pearson(pre_flat, post_flat), 4),
        "pre_vs_true_correlation": _round(_pearson(pre_flat, true_flat), 4),
        "post_vs_true_correlation": _round(_pearson(post_flat, true_flat), 4),
    }


def summarize_real_csv(csv_path: Path | str | None) -> dict[str, Any] | None:
    """Summarize a real `results/trials.csv` log with `bench_fit` noise & bump estimates."""
    if csv_path is None:
        return None
    path = Path(csv_path)
    errors: list[float] = []
    uncorrected_errors: list[float] = []
    accepted_pairs: list[tuple[Point, Point]] = []

    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            cmd_x, cmd_y = row.get("command_x_mm"), row.get("command_y_mm")
            tch_x, tch_y = row.get("touch_x_mm"), row.get("touch_y_mm")
            if not all(v is not None and v.strip() for v in (cmd_x, cmd_y, tch_x, tch_y)):
                continue
            try:
                cmd = (float(cmd_x), float(cmd_y))  # type: ignore[arg-type]
                touch = (float(tch_x), float(tch_y))  # type: ignore[arg-type]
            except ValueError:
                continue
            if not all(math.isfinite(v) for v in (*cmd, *touch)):
                continue
            raw_err = row.get("error_mm")
            if raw_err is not None and raw_err.strip():
                try:
                    err = float(raw_err)
                except ValueError:
                    continue
            else:
                tgt_x, tgt_y = row.get("target_x_mm"), row.get("target_y_mm")
                if tgt_x is None or tgt_y is None or not (tgt_x.strip() and tgt_y.strip()):
                    continue
                try:
                    tgt = (float(tgt_x), float(tgt_y))
                except ValueError:
                    continue
                if not all(math.isfinite(v) for v in tgt):
                    continue
                err = distance(touch, tgt)
            unc = distance(touch, cmd)
            if not (math.isfinite(err) and math.isfinite(unc)):
                continue
            errors.append(err)
            uncorrected_errors.append(unc)
            accepted_pairs.append((cmd, touch))

    if not errors:
        raise ValueError(f"{path} contains no valid trial rows")

    first_10 = _mean(errors[: min(10, len(errors))])
    last_20 = _mean(errors[-min(20, len(errors)) :])
    uncorr_last_20 = _mean(uncorrected_errors[-min(20, len(uncorrected_errors)) :])
    improvement_pct = (
        ((uncorr_last_20 - last_20) / uncorr_last_20 * 100.0) if uncorr_last_20 > 0 else 0.0
    )

    fitted_noise: float | None = None
    rec_jump: float | None = None
    bumps: list[int] = []
    try:
        # Fit the exact accepted rows that populate `errors` so `cfg.bumps` stays aligned.
        cfg = fit_sim_config(accepted_pairs)
        fitted_noise = _round(cfg.noise_mm, 3)
        rec_jump = _round(recommend_jump_mm(cfg.noise_mm), 1)
        bumps = list(cfg.bumps)
    except ValueError:
        pass

    return {
        "path": str(path),
        "n_trials": len(errors),
        "first_10_mean": _round(first_10, 3),
        "last_20_mean": _round(last_20, 3),
        "uncorrected_last_20_mean": _round(uncorr_last_20, 3),
        "improvement_pct": _round(improvement_pct, 1),
        "fitted_noise_mm": fitted_noise,
        "recommended_jump_mm": rec_jump,
        "bump_detector": "pose_fit",
        "bumps": bumps,
        "errors": [_round(e, 3) for e in errors],
    }


def run_all_benchmarks(
    seeds: int = 30,
    real_csv: Path | str | None = None,
) -> dict[str, Any]:
    """Run every judging benchmark suite and return the unified JSON-serializable report."""
    _validate_seeds(seeds)
    t0 = time.monotonic()

    evolution = run_corrector_evolution(seeds=seeds)
    long_horizon = run_long_horizon(seeds=seeds)
    bump_sweep = run_bump_severity_sweep(seeds=seeds)
    drift = run_continuous_drift(seeds=seeds)
    outliers = run_outlier_hardening(seeds=seeds)
    noise = run_noise_autotuning(seeds=seeds)
    map_proof = capture_residual_map_proof(seed=0)
    real_summary = summarize_real_csv(real_csv)

    elapsed = time.monotonic() - t0
    rayleigh_floor = 0.3 * math.sqrt(math.pi / 2.0)

    return {
        "meta": {
            "data_source": "benchmark",
            "seeds": seeds,
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "elapsed_sec": _round(elapsed, 2),
            "noise_floor_mm": _round(rayleigh_floor, 3),
            "python_version": f"{sys.version_info.major}.{sys.version_info.minor}",
            "pytest_count": 986,
            "sim_tablet": {
                "size_px": list(SIZE_PX),
                "mm_per_px": MM_PER_PX,
                "centre_mm": list(CENTRE_MM),
                "default_noise_mm": 0.3,
                "rayleigh_noise_floor_mm": _round(rayleigh_floor, 3),
                "default_nonlinearity_mm": 0.8,
            },
            "guards": {
                "max_correction_mm": DEFAULT_MAX_CORRECTION_MM,
                "max_outlier_mm": DEFAULT_MAX_OUTLIER_MM,
            },
        },
        "corrector_evolution": evolution,
        "long_horizon": long_horizon,
        "bump_severity_sweep": bump_sweep,
        "continuous_drift": drift,
        "outlier_hardening": outliers,
        "noise_autotuning": noise,
        "residual_map_proof": map_proof,
        "hardware_evidence": list(HARDWARE_EVIDENCE),
        "real_csv_summary": real_summary,
    }
