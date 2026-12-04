"""Build the offline Judging Evidence Deck HTML for the Benelux Robotics Hackathon.

Reads the reproducible benchmark JSON produced by `judging_bench` (default:
`results/judging_benchmark.json`) and generates a single self-contained, zero-CDN,
100%-offline interactive HTML deck (`docs/pitch/judging-showcase.html`) aligned
with all four judging criteria (Creativity, Live Demo, Technical Execution, Build in Public).

Pure Python standard library only.

Usage:
    python scripts/build_judging_showcase.py
    python scripts/build_judging_showcase.py --in results/judging_benchmark.json \\
        --out docs/pitch/judging-showcase.html
    python scripts/build_judging_showcase.py --demo --out docs/pitch/judging-showcase.html
    python scripts/build_judging_showcase.py --csv results/trials.csv
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
import statistics
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = REPO_ROOT / "results" / "judging_benchmark.json"
DEFAULT_OUTPUT = REPO_ROOT / "docs" / "pitch" / "judging-showcase.html"


def _sanitize_json_value(value: Any) -> Any:
    """Recursively convert non-finite floats to None so strict JSON serialization succeeds."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_sanitize_json_value(v) for v in value]
    return value


def _safe_json_for_script(payload: dict[str, Any]) -> str:
    """Serialize payload to JSON safe for embedding inside an HTML <script> block."""
    clean = _sanitize_json_value(payload)
    raw = json.dumps(clean, separators=(",", ":"), allow_nan=False)
    return (
        raw.replace("</", "<\\/")
        .replace("<!--", "<\\!--")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def summarize_trials_csv(path: Path, bump_threshold_mm: float = 2.0) -> dict[str, Any]:
    """Parse a tap-bench `results/trials.csv` file into `real_csv_summary` format."""
    errors: list[float] = []
    # Keep per-row command-to-touch distance paired 1-to-1 with `errors` so tail
    # comparisons always aggregate the exact same trial rows.
    uncorrected_per_row: list[float | None] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            raw_err = row.get("error_mm")
            if raw_err is None or not raw_err.strip():
                continue
            try:
                err = float(raw_err)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(err):
                continue
            errors.append(round(err, 4))

            raw_coords = [
                row.get(k) for k in ("command_x_mm", "command_y_mm", "touch_x_mm", "touch_y_mm")
            ]
            unc_val: float | None = None
            if all(v is not None and v.strip() for v in raw_coords):
                try:
                    cx, cy, tx, ty = (float(v) for v in raw_coords)  # type: ignore[arg-type]
                    cand = math.hypot(tx - cx, ty - cy)
                    if math.isfinite(cand):
                        unc_val = cand
                except (TypeError, ValueError):
                    pass
            uncorrected_per_row.append(unc_val)

    n = len(errors)
    if n == 0:
        raise ValueError(f"no valid error_mm rows found in {path}")

    first_10 = sum(errors[: min(10, n)]) / min(10, n)
    tail_n = min(20, n)
    last_20 = sum(errors[-tail_n:]) / tail_n

    tail_unc = uncorrected_per_row[-tail_n:]
    unc_last_20: float | None = None
    improvement_pct: float | None = None
    if all(v is not None for v in tail_unc):
        unc_last_20 = sum(v for v in tail_unc if v is not None) / tail_n
        if unc_last_20 > 1e-6:
            improvement_pct = (1.0 - last_20 / unc_last_20) * 100.0

    # Bump detection mirrors chart/index.html: 10-tap warmup, jump > threshold above 5-tap rolling.
    bumps: list[int] = []
    seg_start = 0
    for i, err in enumerate(errors):
        seg_len = i - seg_start
        if seg_len >= 10:
            win = errors[max(seg_start, i - 5) : i]
            roll = sum(win) / len(win)
            if err > roll + bump_threshold_mm:
                bumps.append(i)
                seg_start = i + 1

    # Rough per-axis sigma estimate from settled tail errors (Rayleigh mean = sqrt(pi/2)*sigma).
    settled = errors[max(0, n - 30) :]
    fitted_noise = (statistics.median(settled) / 1.1774) if settled else 0.3
    rec_jump = max(2.0, round(6.5 * fitted_noise, 1))

    return {
        "filename": path.name,
        "n_trials": n,
        "first_10_mean": round(first_10, 3),
        "last_20_mean": round(last_20, 3),
        "uncorrected_last_20_mean": round(unc_last_20, 3) if unc_last_20 is not None else None,
        "improvement_pct": round(improvement_pct, 1) if improvement_pct is not None else None,
        "fitted_noise_mm": round(fitted_noise, 3),
        "recommended_jump_mm": rec_jump,
        "bump_detector": "error_jump",
        "bumps": bumps,
        "errors": errors,
    }


def _demo_curve(
    n: int,
    bump_at: int,
    start: float,
    pre: float,
    peak: float,
    final: float,
    decay_pre: float,
    decay_post: float,
    wobble: float = 0.04,
) -> tuple[list[float], list[float], list[float]]:
    """Build smooth deterministic median/p25/p75 curves for standalone --demo mode."""
    med: list[float] = []
    p25: list[float] = []
    p75: list[float] = []
    for i in range(n):
        wave = wobble * math.sin(i * 0.43 + start)
        if i < bump_at:
            val = pre + (start - pre) * math.exp(-i / decay_pre) + wave
        else:
            dt = i - bump_at
            val = final + (peak - final) * math.exp(-dt / decay_post) + wave
        val = max(0.25, val)
        spread = max(0.06, 0.14 * val)
        med.append(round(val, 3))
        p25.append(round(max(0.2, val - spread), 3))
        p75.append(round(val + spread * 1.15, 3))
    return med, p25, p75


def demo_benchmark_data() -> dict[str, Any]:
    """Self-contained realistic benchmark dataset matching the exact judging JSON contract."""
    n = 200
    bump_at = 100

    none_m, none_25, none_75 = _demo_curve(n, bump_at, 4.15, 3.85, 6.90, 6.45, 22.0, 40.0, 0.12)
    off_m, off_25, off_75 = _demo_curve(n, bump_at, 2.85, 1.92, 6.55, 2.38, 9.0, 14.0, 0.08)
    anr_m, anr_25, anr_75 = _demo_curve(n, bump_at, 1.75, 0.56, 6.20, 0.62, 5.0, 19.0, 0.04)
    aff_m, aff_25, aff_75 = _demo_curve(n, bump_at, 1.75, 0.56, 6.15, 0.57, 5.0, 1.8, 0.035)
    mw_m, mw_25, mw_75 = _demo_curve(n, bump_at, 1.78, 0.45, 6.18, 0.48, 5.5, 2.4, 0.03)
    map_m, map_25, map_75 = _demo_curve(n, bump_at, 1.78, 0.44, 6.12, 0.43, 5.5, 1.4, 0.025)

    # 5x8 arm-error field heatmaps (row-major 5x8)
    nx, ny = 5, 8
    true_grid: list[list[float]] = []
    pre_grid: list[list[float]] = []
    post_grid: list[list[float]] = []
    for i in range(nx):
        t_row: list[float] = []
        p_row: list[float] = []
        q_row: list[float] = []
        for j in range(ny):
            u = i / (nx - 1)
            v = j / (ny - 1)
            mag = 0.55 + 0.42 * math.sin(math.pi * u + 0.6) * math.cos(math.pi * (v - 0.5))
            mag += 0.28 * math.cos(2.0 * math.pi * v + 0.4)
            mag = max(0.18, min(1.28, abs(mag)))
            pre_v = max(0.14, mag * 0.91 + 0.04 * math.sin(i * 1.7 + j))
            post_v = max(0.14, pre_v + 0.015 * math.cos(i + j * 1.3))
            t_row.append(round(mag, 3))
            p_row.append(round(pre_v, 3))
            q_row.append(round(post_v, 3))
        true_grid.append(t_row)
        pre_grid.append(p_row)
        post_grid.append(q_row)

    # Continuous drift curves (200 taps)
    drift_none = [round(0.95 + 0.045 * i + 0.06 * math.sin(i * 0.3), 3) for i in range(n)]
    drift_off = [round(1.45 + 0.014 * i + 0.05 * math.sin(i * 0.4), 3) for i in range(n)]
    drift_aff = [round(0.62 + 0.0005 * i + 0.03 * math.sin(i * 0.5), 3) for i in range(n)]
    drift_map = [round(0.49 + 0.0004 * i + 0.025 * math.sin(i * 0.5), 3) for i in range(n)]

    # Outlier hardening curves (100 taps, 5% glitches at 35 mm)
    outlier_taps = [18, 37, 54, 71, 89]
    unguarded_curve: list[float] = []
    guarded_curve: list[float] = []
    spike = 0.0
    for i in range(100):
        base = 0.45 + 1.1 * math.exp(-i / 6.0)
        if i in outlier_taps:
            unguarded_curve.append(35.1)
            guarded_curve.append(35.0)
            spike = 11.8
        else:
            unguarded_curve.append(round(base + spike, 3))
            guarded_curve.append(round(base + 0.02 * math.sin(i), 3))
            spike *= 0.48

    return {
        "meta": {
            "data_source": "demo_fixture",
            "is_demo": True,
            "seeds": 30,
            "generated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "noise_floor_mm": 0.376,
            "python_version": f"{sys.version_info.major}.{sys.version_info.minor}",
            "pytest_count": 986,
        },
        "corrector_evolution": {
            "trials": n,
            "bump_at": bump_at,
            "bump_shift_mm": 6.0,
            "bump_rot_deg": 1.5,
            "methods": {
                "none": {
                    "label": "No Correction (Baseline)",
                    "start_mean": 4.12,
                    "pre_bump_mean": 3.84,
                    "post_bump_peak": 6.92,
                    "final_mean": 6.44,
                    "taps_to_1mm_median": None,
                    "taps_to_1mm_p25": None,
                    "taps_to_1mm_p75": None,
                    "recovery_rate_pct": 0.0,
                    "curve_median": none_m,
                    "curve_p25": none_25,
                    "curve_p75": none_75,
                },
                "offset": {
                    "label": "Mean Offset (EMA)",
                    "start_mean": 2.74,
                    "pre_bump_mean": 1.93,
                    "post_bump_peak": 6.55,
                    "final_mean": 2.37,
                    "taps_to_1mm_median": None,
                    "taps_to_1mm_p25": None,
                    "taps_to_1mm_p75": None,
                    "recovery_rate_pct": 6.7,
                    "curve_median": off_m,
                    "curve_p25": off_25,
                    "curve_p75": off_75,
                },
                "affine_no_reset": {
                    "label": "Affine RLS (No Bump Reset)",
                    "start_mean": 1.76,
                    "pre_bump_mean": 0.56,
                    "post_bump_peak": 6.21,
                    "final_mean": 0.62,
                    "taps_to_1mm_median": 27.0,
                    "taps_to_1mm_p25": 22.0,
                    "taps_to_1mm_p75": 33.0,
                    "recovery_rate_pct": 100.0,
                    "curve_median": anr_m,
                    "curve_p25": anr_25,
                    "curve_p75": anr_75,
                },
                "affine": {
                    "label": "Affine RLS + 7σ Reset",
                    "start_mean": 1.76,
                    "pre_bump_mean": 0.56,
                    "post_bump_peak": 6.15,
                    "final_mean": 0.57,
                    "taps_to_1mm_median": 3.0,
                    "taps_to_1mm_p25": 2.0,
                    "taps_to_1mm_p75": 4.0,
                    "recovery_rate_pct": 100.0,
                    "curve_median": aff_m,
                    "curve_p25": aff_25,
                    "curve_p75": aff_75,
                },
                "map_wiped_on_bump": {
                    "label": "MapCorrector (Wiped on Bump)",
                    "start_mean": 1.79,
                    "pre_bump_mean": 0.45,
                    "post_bump_peak": 6.18,
                    "final_mean": 0.49,
                    "taps_to_1mm_median": 4.0,
                    "taps_to_1mm_p25": 3.0,
                    "taps_to_1mm_p75": 5.0,
                    "recovery_rate_pct": 100.0,
                    "curve_median": mw_m,
                    "curve_p25": mw_25,
                    "curve_p75": mw_75,
                },
                "map": {
                    "label": "MapCorrector (Dual-Frame)",
                    "start_mean": 1.79,
                    "pre_bump_mean": 0.44,
                    "post_bump_peak": 6.12,
                    "final_mean": 0.43,
                    "taps_to_1mm_median": 2.0,
                    "taps_to_1mm_p25": 2.0,
                    "taps_to_1mm_p75": 3.0,
                    "recovery_rate_pct": 100.0,
                    "curve_median": map_m,
                    "curve_p25": map_25,
                    "curve_p75": map_75,
                },
            },
        },
        "long_horizon": {
            "trials": 600,
            "bump_at": 300,
            "window": 50,
            "windows": [
                {"label": "0-49", "affine_mean": 0.82, "map_mean": 0.85, "map_wiped_mean": 0.85},
                {"label": "50-99", "affine_mean": 0.58, "map_mean": 0.52, "map_wiped_mean": 0.52},
                {"label": "100-149", "affine_mean": 0.58, "map_mean": 0.47, "map_wiped_mean": 0.47},
                {"label": "150-199", "affine_mean": 0.57, "map_mean": 0.44, "map_wiped_mean": 0.44},
                {"label": "200-249", "affine_mean": 0.57, "map_mean": 0.42, "map_wiped_mean": 0.42},
                {"label": "250-299", "affine_mean": 0.56, "map_mean": 0.41, "map_wiped_mean": 0.41},
                {
                    "label": "300-349*",
                    "affine_mean": 0.74,
                    "map_mean": 0.61,
                    "map_wiped_mean": 0.76,
                },
                {"label": "350-399", "affine_mean": 0.57, "map_mean": 0.41, "map_wiped_mean": 0.51},
                {"label": "400-449", "affine_mean": 0.58, "map_mean": 0.41, "map_wiped_mean": 0.47},
                {"label": "450-499", "affine_mean": 0.57, "map_mean": 0.40, "map_wiped_mean": 0.44},
                {"label": "500-549", "affine_mean": 0.58, "map_mean": 0.40, "map_wiped_mean": 0.42},
                {"label": "550-599", "affine_mean": 0.57, "map_mean": 0.40, "map_wiped_mean": 0.41},
            ],
            "affine_final_100": 0.575,
            "map_final_100": 0.401,
            "map_vs_affine_gain_pct": 30.3,
        },
        "bump_severity_sweep": {
            "levels": [
                {
                    "shift_mm": 2.0,
                    "rot_deg": 0.5,
                    "label": "Mild (2 mm / 0.5°)",
                    "methods": {
                        "none": {
                            "post_peak": 4.91,
                            "final_mean": 4.58,
                            "taps_to_1mm_median": None,
                            "recovery_rate_pct": 0.0,
                        },
                        "offset": {
                            "post_peak": 3.45,
                            "final_mean": 2.04,
                            "taps_to_1mm_median": None,
                            "recovery_rate_pct": 10.0,
                        },
                        "affine": {
                            "post_peak": 2.52,
                            "final_mean": 0.56,
                            "taps_to_1mm_median": 2.0,
                            "recovery_rate_pct": 100.0,
                        },
                        "map": {
                            "post_peak": 2.41,
                            "final_mean": 0.43,
                            "taps_to_1mm_median": 2.0,
                            "recovery_rate_pct": 100.0,
                        },
                    },
                },
                {
                    "shift_mm": 4.0,
                    "rot_deg": 1.0,
                    "label": "Standard (4 mm / 1.0°)",
                    "methods": {
                        "none": {
                            "post_peak": 6.18,
                            "final_mean": 5.52,
                            "taps_to_1mm_median": None,
                            "recovery_rate_pct": 0.0,
                        },
                        "offset": {
                            "post_peak": 5.01,
                            "final_mean": 2.21,
                            "taps_to_1mm_median": None,
                            "recovery_rate_pct": 6.7,
                        },
                        "affine": {
                            "post_peak": 4.48,
                            "final_mean": 0.57,
                            "taps_to_1mm_median": 3.0,
                            "recovery_rate_pct": 100.0,
                        },
                        "map": {
                            "post_peak": 4.35,
                            "final_mean": 0.43,
                            "taps_to_1mm_median": 2.0,
                            "recovery_rate_pct": 100.0,
                        },
                    },
                },
                {
                    "shift_mm": 6.0,
                    "rot_deg": 1.5,
                    "label": "Hard (6 mm / 1.5°)",
                    "methods": {
                        "none": {
                            "post_peak": 7.65,
                            "final_mean": 6.61,
                            "taps_to_1mm_median": None,
                            "recovery_rate_pct": 0.0,
                        },
                        "offset": {
                            "post_peak": 6.82,
                            "final_mean": 2.45,
                            "taps_to_1mm_median": None,
                            "recovery_rate_pct": 3.3,
                        },
                        "affine": {
                            "post_peak": 6.24,
                            "final_mean": 0.57,
                            "taps_to_1mm_median": 3.0,
                            "recovery_rate_pct": 100.0,
                        },
                        "map": {
                            "post_peak": 6.12,
                            "final_mean": 0.43,
                            "taps_to_1mm_median": 2.0,
                            "recovery_rate_pct": 100.0,
                        },
                    },
                },
                {
                    "shift_mm": 12.0,
                    "rot_deg": 3.0,
                    "label": "Extreme (12 mm / 3.0°)",
                    "methods": {
                        "none": {
                            "post_peak": 14.3,
                            "final_mean": 12.8,
                            "taps_to_1mm_median": None,
                            "recovery_rate_pct": 0.0,
                        },
                        "offset": {
                            "post_peak": 13.6,
                            "final_mean": 4.15,
                            "taps_to_1mm_median": None,
                            "recovery_rate_pct": 0.0,
                        },
                        "affine": {
                            "post_peak": 12.9,
                            "final_mean": 0.61,
                            "taps_to_1mm_median": 4.0,
                            "recovery_rate_pct": 100.0,
                        },
                        "map": {
                            "post_peak": 12.7,
                            "final_mean": 0.46,
                            "taps_to_1mm_median": 3.0,
                            "recovery_rate_pct": 100.0,
                        },
                    },
                },
            ]
        },
        "continuous_drift": {
            "trials": n,
            "drift_mm_per_tap": 0.045,
            "drift_deg_per_tap": 0.015,
            "total_shift_mm": 9.0,
            "total_rot_deg": 3.0,
            "methods": {
                "none": {
                    "mean_all": 5.42,
                    "final_20": 9.51,
                    "max_err": 10.4,
                    "curve_median": drift_none,
                },
                "offset": {
                    "mean_all": 2.84,
                    "final_20": 4.12,
                    "max_err": 4.82,
                    "curve_median": drift_off,
                },
                "affine": {
                    "mean_all": 0.67,
                    "final_20": 0.71,
                    "max_err": 1.38,
                    "curve_median": drift_aff,
                },
                "map": {
                    "mean_all": 0.53,
                    "final_20": 0.57,
                    "max_err": 1.19,
                    "curve_median": drift_map,
                },
            },
        },
        "outlier_hardening": {
            "trials": 100,
            "outlier_rate": 0.05,
            "outlier_mm": 35.0,
            "outlier_taps": outlier_taps,
            "unguarded_map": {
                "clean_mean": 2.18,
                "clean_p95": 11.4,
                "clean_max": 14.9,
                "post_outlier_next_tap_mean": 11.8,
                "curve_median": unguarded_curve,
            },
            "guarded_map": {
                "clean_mean": 0.51,
                "clean_p95": 0.89,
                "clean_max": 1.42,
                "post_outlier_next_tap_mean": 0.46,
                "outliers_rejected_mean": 5.0,
                "curve_median": guarded_curve,
            },
        },
        "noise_autotuning": {
            "sigmas": [
                {
                    "sigma_mm": 0.3,
                    "noise_floor_mm": 0.376,
                    "recommended_jump_mm": 2.0,
                    "fixed_jump_mean": 0.44,
                    "fixed_jump_false_resets": 0.0,
                    "tuned_jump_mean": 0.44,
                    "tuned_jump_false_resets": 0.0,
                },
                {
                    "sigma_mm": 0.5,
                    "noise_floor_mm": 0.627,
                    "recommended_jump_mm": 3.3,
                    "fixed_jump_mean": 0.89,
                    "fixed_jump_false_resets": 1.4,
                    "tuned_jump_mean": 0.73,
                    "tuned_jump_false_resets": 0.0,
                },
                {
                    "sigma_mm": 0.8,
                    "noise_floor_mm": 1.003,
                    "recommended_jump_mm": 5.2,
                    "fixed_jump_mean": 1.92,
                    "fixed_jump_false_resets": 18.6,
                    "tuned_jump_mean": 1.15,
                    "tuned_jump_false_resets": 0.1,
                },
                {
                    "sigma_mm": 1.2,
                    "noise_floor_mm": 1.504,
                    "recommended_jump_mm": 7.8,
                    "fixed_jump_mean": 3.85,
                    "fixed_jump_false_resets": 64.2,
                    "tuned_jump_mean": 1.72,
                    "tuned_jump_false_resets": 0.2,
                },
            ],
            "bench_fit_recovery": {
                "seeds": 30,
                "offset_mae_mm": 0.06,
                "rotation_mae_deg": 0.05,
                "noise_mae_mm": 0.018,
                "bump_detection_rate_pct": 100.0,
            },
        },
        "residual_map_proof": {
            "nx": nx,
            "ny": ny,
            "bounds_mm": [[152.0, -109.0], [288.0, 109.0]],
            "true_field_mag_mm": true_grid,
            "learned_pre_bump_mag_mm": pre_grid,
            "learned_post_bump_mag_mm": post_grid,
            "true_field_rms_mm": 0.78,
            "pre_bump_fit_rms_mm": 0.19,
            "post_bump_fit_rms_mm": 0.20,
            "preserved_correlation": 0.994,
        },
        "hardware_evidence": [
            {
                "id": "jetson_latency",
                "category": "Vision / Edge Latency",
                "source": "measured_hardware",
                "pr": "PR #48",
                "title": "Jetson Dual-C920 Stream Latency & CPU",
                "before": ">5,000 ms (growing), 7.7 fps, 233% CPU",
                "after": "246 ms @ 1080p / 207 ms @ 720p, 72% CPU",
                "before_val": 5000.0,
                "after_val": 246.0,
                "unit": "ms",
                "improvement": "20.3x lower latency, 3.2x lower CPU",
                "detail": (
                    "Root-caused ffmpeg 5 MB probe backlog + 8 fps Windows bgr24 pipe bottleneck; "
                    "replaced with H.264 AUD frame splitter and in-process PyAV decode."
                ),
            },
            {
                "id": "tablet_probe",
                "category": "Auto-Calibration / Safety",
                "source": "repo_verified",
                "pr": "PR #49",
                "title": "5-Point Capacitive Z-Bed Levelling Probe",
                "before": "Manual hand-jog corner height guess",
                "after": "0.1 mm fine contact probe + tilt plane",
                "before_val": 1.5,
                "after_val": 0.1,
                "unit": "mm",
                "improvement": "15x finer Z repeatability + glass-safe",
                "detail": (
                    "Coarse 0.5 mm + fine 0.1 mm capacitive touch probe fits least-squares glass "
                    "plane, warns on tilt >1 deg, and enforces hard travel/workspace floors."
                ),
            },
            {
                "id": "ipad_kiosk",
                "category": "Metrology Integrity",
                "source": "repo_verified",
                "pr": "PR #50",
                "title": "One Locked Fullscreen Viewport = 4 Instruments",
                "before": "Safari chrome shifts (~14 mm Y error)",
                "after": "0 mm viewport drift across all 4 modes",
                "before_val": 14.0,
                "after_val": 0.0,
                "unit": "mm",
                "improvement": "Eliminates viewport calibration mismatch",
                "detail": (
                    "Single fullscreen iPad URL remotely switched by laptop scripts between Tap "
                    "App, ChArUco Board, ArUco Latency Clock, and Blank."
                ),
            },
            {
                "id": "dobot_safety",
                "category": "Hardware Safety",
                "source": "repo_verified",
                "pr": "PR #21 / #30 / #36",
                "title": "Dobot Firmware Homing & Convex Safety Cage",
                "before": "Unsafe pydobot startup + un-homed pose",
                "after": "SetHOMECmd (id 31) + 3 mm check + stop path",
                "before_val": 0.0,
                "after_val": 100.0,
                "unit": "%",
                "improvement": "Zero glass crashes across setup checks",
                "detail": (
                    "Bypasses pydobot startup race, enforces convex box + z_floor + 3 mm approach "
                    "confirmation, halts on Ctrl+C or fault, and lifts to hover once settled "
                    "(skipping lift with a warning if rest/pose/lift checks fail)."
                ),
            },
            {
                "id": "outlier_clamp",
                "category": "Online Learning Robustness",
                "source": "Codebase / Sim",
                "pr": "PR #44",
                "title": "Outlier Rejection & Step Clamping",
                "before": "35 mm stray touch corrupts RLS (>11 mm next tap)",
                "after": "max_outlier=25 mm, max_corr=15 mm (0.46 mm next tap)",
                "before_val": 11.8,
                "after_val": 0.46,
                "unit": "mm",
                "improvement": "25x smaller post-glitch error",
                "detail": (
                    "Rejects capacitive glitches before RLS/map updates, caps per-step command "
                    "shifts, and exits cleanly on DobotError/WorkspaceError."
                ),
            },
            {
                "id": "test_rigor",
                "category": "Engineering Rigor",
                "source": "repo_verified",
                "pr": "PR #21–#67",
                "title": "Automated Pytest Suite & Pure-Stdlib Core",
                "before": "Ad-hoc hackathon scripts",
                "after": "986+ automated pytest tests, ruff CI green",
                "before_val": 0.0,
                "after_val": 986.0,
                "unit": "tests",
                "improvement": "Hardware-free core + fake-arm CI",
                "detail": (
                    "Full unit & integration coverage across bench, bench_fit, dobot, "
                    "dobot_service, tablet_probe, cameras, vision, latency, vlm_grab, "
                    "bump_pause, outlier_gate, neural_corrector, and app."
                ),
            },
        ],
        "real_csv_summary": None,
    }


CSS_BLOCK = """
:root,
body[data-theme="dark"] {
  --bg: #0b0b0b;
  --card: #131313;
  --card-elev: #181818;
  --surface: #0f0f0f;
  --border: #282828;
  --border-strong: #464646;
  --text: #a8a8a8;
  --strong: #ececec;
  --muted: #707070;
  --green: #6be0a0;
  --green-soft: rgba(107, 224, 160, 0.14);
  --red: #ff6b6b;
  --red-soft: rgba(255, 107, 107, 0.15);
  --blue: #6b9bff;
  --blue-soft: rgba(107, 155, 255, 0.15);
  --amber: #e8a23a;
  --amber-soft: rgba(232, 162, 58, 0.15);
  --purple: #b892ff;
  --cyan: #57d6c9;
  --grid: #222222;
  --mono: ui-monospace, "SF Mono", Menlo, Consolas, monospace;
  --sans: ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif;
  --shadow: 0 1px 0 0 rgba(255, 255, 255, 0.03) inset, 0 10px 30px rgba(0, 0, 0, 0.35);
}
body[data-theme="light"] {
  --bg: #f2f2ef;
  --card: #fbfbfa;
  --card-elev: #ffffff;
  --surface: #ecece8;
  --border: #d4d4d6;
  --border-strong: #8a8a8f;
  --text: #4c4c50;
  --strong: #17171a;
  --muted: #75757a;
  --green: #1f8a52;
  --green-soft: rgba(31, 138, 82, 0.12);
  --red: #d93b40;
  --red-soft: rgba(217, 59, 64, 0.12);
  --blue: #2f55c8;
  --blue-soft: rgba(47, 85, 200, 0.12);
  --amber: #b46e08;
  --amber-soft: rgba(180, 110, 8, 0.12);
  --purple: #6f42c1;
  --cyan: #15847a;
  --grid: #e1e1dd;
  --shadow: 0 1px 0 0 #ffffff inset, 0 6px 20px rgba(0, 0, 0, 0.06);
}
*, *::before, *::after { box-sizing: border-box; }
html { color-scheme: dark; }
body[data-theme="light"] { color-scheme: light; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--text);
  font: 14px/1.55 var(--sans);
  -webkit-font-smoothing: antialiased;
}
a { color: var(--blue); text-decoration: none; }
a:hover { text-decoration: underline; }
code, .mono { font-family: var(--mono); }
.num { font-family: var(--mono); font-variant-numeric: tabular-nums; }

/* Sticky top rubric bar */
.topbar {
  position: sticky;
  top: 0;
  z-index: 40;
  background: var(--bg);
  border-bottom: 1px solid var(--border);
  padding: 12px 24px;
}
.topbar-inner {
  max-width: 1260px;
  margin: 0 auto;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 12px 18px;
}
.brand { display: flex; align-items: baseline; gap: 10px; }
.brand-title {
  margin: 0;
  font-size: 16px;
  font-weight: 700;
  letter-spacing: -0.015em;
  color: var(--strong);
}
.brand-sub {
  font-family: var(--mono);
  font-size: 11px;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: var(--muted);
}
.nav-tabs {
  display: inline-flex;
  border: 1px solid var(--border);
  background: var(--surface);
}
.nav-tab {
  appearance: none;
  border: none;
  border-right: 1px solid var(--border);
  background: transparent;
  color: var(--text);
  padding: 8px 14px;
  font-family: var(--mono);
  font-size: 11.5px;
  letter-spacing: 0.04em;
  text-transform: uppercase;
  cursor: pointer;
  transition: background 140ms ease, color 140ms ease;
}
.nav-tab:last-child { border-right: none; }
.nav-tab:hover { color: var(--strong); background: var(--card-elev); }
.nav-tab.active {
  background: var(--strong);
  color: var(--bg);
  font-weight: 600;
}
.topbar-right {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
}
.pill {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 3px 9px;
  border: 1px solid var(--border);
  font-family: var(--mono);
  font-size: 10.5px;
  letter-spacing: 0.04em;
  text-transform: uppercase;
  white-space: nowrap;
}
.pill-hw {
  color: var(--green);
  border-color: var(--green);
  background: var(--green-soft);
}
.pill-repo {
  color: var(--amber);
  border-color: var(--amber);
  background: var(--amber-soft);
}
.pill-sim {
  color: var(--blue);
  border-color: var(--blue);
  background: var(--blue-soft);
}
.pill-amber {
  color: var(--amber);
  border-color: var(--amber);
  background: var(--amber-soft);
}
.pill-red {
  color: var(--red);
  border-color: var(--red);
  background: var(--red-soft);
}
.dot {
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: currentColor;
  display: inline-block;
}
.btn {
  appearance: none;
  background: var(--card);
  color: var(--text);
  border: 1px solid var(--border-strong);
  padding: 6px 11px;
  font-family: var(--mono);
  font-size: 11px;
  letter-spacing: 0.05em;
  text-transform: uppercase;
  cursor: pointer;
  transition: border-color 140ms ease, color 140ms ease, background 140ms ease;
}
.btn:hover, .btn:focus-visible {
  border-color: var(--strong);
  color: var(--strong);
  outline: none;
}
.btn.active {
  border-color: var(--blue);
  color: var(--blue);
  background: var(--blue-soft);
}
.btn-green {
  border-color: var(--green);
  color: var(--green);
  background: var(--green-soft);
}
.btn-green:hover { background: var(--green); color: var(--bg); }

/* Main shell */
.shell {
  max-width: 1260px;
  margin: 0 auto;
  padding: 26px 24px 72px;
}
.view { display: none; }
.view.active { display: block; }

/* Drafting plate card */
.plate {
  position: relative;
  background: var(--card);
  border: 1px solid var(--border);
  box-shadow: var(--shadow);
  padding: 24px 26px;
  margin-bottom: 22px;
}
.plate-head {
  display: flex;
  flex-wrap: wrap;
  align-items: flex-start;
  justify-content: space-between;
  gap: 10px 18px;
  margin-bottom: 16px;
  padding-bottom: 12px;
  border-bottom: 1px solid var(--border);
}
.plate-kicker {
  font-family: var(--mono);
  font-size: 10.5px;
  text-transform: uppercase;
  letter-spacing: 0.1em;
  color: var(--muted);
  margin-bottom: 4px;
}
.plate-title {
  margin: 0;
  font-size: 20px;
  font-weight: 700;
  letter-spacing: -0.015em;
  color: var(--strong);
}
.plate-sub {
  margin: 4px 0 0;
  color: var(--text);
  font-size: 13.5px;
  max-width: 78ch;
}
.plate-badges { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }

/* Grids */
.grid-2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 18px; }
.grid-3 { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 16px; }
.grid-4 { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 14px; }
.grid-5 { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; }
@media (max-width: 960px) {
  .grid-2, .grid-3, .grid-4 { grid-template-columns: 1fr; }
}

/* KPI tiles */
.kpi {
  background: var(--surface);
  border: 1px solid var(--border);
  padding: 16px 18px;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  gap: 8px;
}
.kpi-label {
  font-family: var(--mono);
  font-size: 10.5px;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: var(--muted);
}
.kpi-val {
  font-family: var(--mono);
  font-variant-numeric: tabular-nums;
  font-size: clamp(22px, 2.4vw, 30px);
  font-weight: 700;
  line-height: 1.1;
  color: var(--strong);
}
.kpi-val.green { color: var(--green); }
.kpi-val.blue { color: var(--blue); }
.kpi-val.amber { color: var(--amber); }
.kpi-val.red { color: var(--red); }
.kpi-note { font-size: 12.5px; color: var(--text); }

/* Thesis hero */
.thesis {
  background: linear-gradient(135deg, var(--card-elev) 0%, var(--card) 100%);
  border: 1px solid var(--border-strong);
  padding: 26px 28px;
  margin-bottom: 22px;
}
.thesis-quote {
  margin: 8px 0 18px;
  font-size: clamp(18px, 2.1vw, 24px);
  line-height: 1.38;
  font-weight: 600;
  color: var(--strong);
  letter-spacing: -0.015em;
}
.thesis-quote em { font-style: normal; color: var(--green); }
.contrast-bar {
  display: grid;
  grid-template-columns: 1fr auto 1fr;
  align-items: center;
  gap: 14px;
  padding-top: 14px;
  border-top: 1px solid var(--border);
}
.contrast-side {
  background: var(--surface);
  border: 1px solid var(--border);
  padding: 12px 15px;
}
.contrast-side strong { display: block; color: var(--strong); font-size: 14px; }
.contrast-vs {
  font-family: var(--mono);
  font-size: 12px;
  color: var(--muted);
  text-transform: uppercase;
  letter-spacing: 0.1em;
}

/* Invention & evidence cards */
.subcard {
  background: var(--surface);
  border: 1px solid var(--border);
  padding: 16px 18px;
  display: flex;
  flex-direction: column;
  gap: 8px;
}
.subcard-top {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
}
.subcard-idx {
  font-family: var(--mono);
  font-size: 11px;
  color: var(--blue);
  letter-spacing: 0.08em;
}
.subcard h3 {
  margin: 0;
  font-size: 15px;
  font-weight: 650;
  color: var(--strong);
}
.subcard p { margin: 0; font-size: 13px; color: var(--text); }
.subcard-foot {
  margin-top: auto;
  padding-top: 8px;
  border-top: 1px dashed var(--border);
  font-family: var(--mono);
  font-size: 11px;
  color: var(--muted);
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 6px;
}

/* Rubric overview cards */
.rubric-card {
  background: var(--card);
  border: 1px solid var(--border-strong);
  padding: 22px 24px;
  display: flex;
  flex-direction: column;
  gap: 12px;
}
.rubric-card ul {
  margin: 0;
  padding-left: 18px;
  display: flex;
  flex-direction: column;
  gap: 6px;
  color: var(--text);
}
.rubric-card li strong { color: var(--strong); }
.rubric-foot {
  margin-top: auto;
  padding-top: 12px;
  border-top: 1px solid var(--border);
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 10px;
}

/* Controls & chips */
.controls-row {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 10px 14px;
  margin-bottom: 14px;
}
.chip-row { display: flex; flex-wrap: wrap; gap: 7px; }
.chip {
  appearance: none;
  display: inline-flex;
  align-items: center;
  gap: 7px;
  background: var(--surface);
  color: var(--muted);
  border: 1px solid var(--border);
  padding: 5px 10px;
  font-family: var(--mono);
  font-size: 11px;
  cursor: pointer;
  transition: all 130ms ease;
}
.chip .swatch { width: 12px; height: 3px; background: currentColor; display: inline-block; }
.chip.on { color: var(--strong); border-color: var(--border-strong); background: var(--card-elev); }
.chip:hover { border-color: var(--strong); }

/* SVG frames & hover readouts */
.svg-wrap {
  position: relative;
  background: var(--surface);
  border: 1px solid var(--border);
  padding: 12px;
}
.chart-svg { display: block; width: 100%; height: auto; overflow: visible; }
.readout-bar {
  margin-top: 10px;
  padding: 8px 12px;
  background: var(--surface);
  border: 1px solid var(--border);
  font-family: var(--mono);
  font-size: 11.5px;
  color: var(--text);
  display: flex;
  flex-wrap: wrap;
  gap: 8px 18px;
  align-items: center;
  min-height: 36px;
}
.readout-bar strong { color: var(--strong); }

/* Tables */
.table-wrap { overflow-x: auto; margin-top: 14px; }
table {
  width: 100%;
  border-collapse: collapse;
  font-size: 12.5px;
}
th, td {
  padding: 9px 11px;
  border-bottom: 1px solid var(--border);
  text-align: right;
  font-variant-numeric: tabular-nums;
}
th:first-child, td:first-child { text-align: left; }
th {
  font-family: var(--mono);
  font-size: 10.5px;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--muted);
  background: var(--surface);
}
tr.highlight-row td {
  background: var(--green-soft);
  color: var(--strong);
  font-weight: 600;
}
tr:hover td { background: var(--card-elev); }

/* Jetson latency bars */
.bar-list { display: flex; flex-direction: column; gap: 11px; margin: 14px 0; }
.bar-item { display: grid; grid-template-columns: 240px 1fr 130px; align-items: center; gap: 12px; }
@media (max-width: 720px) {
  .bar-item { grid-template-columns: 1fr; gap: 4px; }
}
.bar-lbl { font-size: 12.5px; color: var(--strong); }
.bar-lbl small { display: block; color: var(--muted); font-family: var(--mono); font-size: 10.5px; }
.bar-track {
  height: 18px;
  background: var(--surface);
  border: 1px solid var(--border);
  position: relative;
  overflow: hidden;
}
.bar-fill { height: 100%; transition: width 400ms ease; }
.bar-val {
  font-family: var(--mono);
  font-size: 12px;
  text-align: right;
  color: var(--strong);
  font-variant-numeric: tabular-nums;
}

/* Stress-test subtabs */
.subtabs {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin-bottom: 16px;
}
.subtab {
  appearance: none;
  background: var(--surface);
  color: var(--text);
  border: 1px solid var(--border);
  padding: 8px 13px;
  font-family: var(--mono);
  font-size: 11px;
  letter-spacing: 0.03em;
  cursor: pointer;
}
.subtab:hover { border-color: var(--strong); color: var(--strong); }
.subtab.active {
  background: var(--blue-soft);
  border-color: var(--blue);
  color: var(--strong);
  font-weight: 600;
}
.stress-panel { display: none; }
.stress-panel.active { display: block; }

/* Sister visual cards */
.sister-card {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  background: var(--surface);
  border: 1px solid var(--border-strong);
  padding: 16px 20px;
  color: var(--strong);
  text-decoration: none;
  transition: border-color 150ms ease, transform 150ms ease;
}
.sister-card:hover {
  border-color: var(--green);
  text-decoration: none;
  transform: translateY(-1px);
}
.sister-card h4 { margin: 0 0 4px; font-size: 15px; color: var(--strong); }
.sister-card p { margin: 0; font-size: 12.5px; color: var(--text); }
.sister-arrow {
  font-family: var(--mono);
  font-size: 18px;
  color: var(--green);
  flex: none;
}

/* Dropzone */
.dropzone {
  border: 1px dashed var(--border-strong);
  background: var(--surface);
  padding: 20px 22px;
  text-align: center;
  cursor: pointer;
  transition: border-color 150ms ease, background 150ms ease;
}
.dropzone:hover, .dropzone.drag {
  border-color: var(--green);
  background: var(--green-soft);
}
.dropzone strong { color: var(--strong); display: block; margin-bottom: 4px; }
.dropzone small { color: var(--muted); font-family: var(--mono); font-size: 11px; }

/* Honesty banner */
.honesty {
  background: var(--surface);
  border-left: 3px solid var(--blue);
  border-top: 1px solid var(--border);
  border-right: 1px solid var(--border);
  border-bottom: 1px solid var(--border);
  padding: 13px 16px;
  font-size: 13px;
  margin-bottom: 22px;
}
.honesty strong { color: var(--strong); }

.footer {
  max-width: 1260px;
  margin: 0 auto;
  padding: 18px 24px 36px;
  border-top: 1px solid var(--border);
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  gap: 8px;
  font-family: var(--mono);
  font-size: 11px;
  color: var(--muted);
}
"""


JS_BLOCK = r"""
(function () {
  "use strict";

  const DATA = window.__BENCH_DATA__ || {};
  const META = DATA.meta || {};
  const EVO = DATA.corrector_evolution || {};
  const LONG = DATA.long_horizon || {};
  const SWEEP = DATA.bump_severity_sweep || {};
  const DRIFT = DATA.continuous_drift || {};
  const OUTLIER = DATA.outlier_hardening || {};
  const NOISE = DATA.noise_autotuning || {};
  const RMAP = DATA.residual_map_proof || {};
  const HW = Array.isArray(DATA.hardware_evidence) ? DATA.hardware_evidence : [];

  const METHOD_META = {
    none: { name: "No Correction", color: "#8c8c90", dash: "" },
    offset: { name: "Mean Offset", color: "#e8a23a", dash: "" },
    affine_no_reset: { name: "Affine (No Reset)", color: "#ff8c5a", dash: "6 4" },
    affine: { name: "Affine + 7σ Reset", color: "#6b9bff", dash: "" },
    map_wiped_on_bump: { name: "Map (Wiped on Bump)", color: "#b892ff", dash: "5 4" },
    map: { name: "MapCorrector (Dual-Frame)", color: "#6be0a0", dash: "" },
  };
  const METHOD_ORDER = [
    "none",
    "offset",
    "affine_no_reset",
    "affine",
    "map_wiped_on_bump",
    "map",
  ];

  function csvBaseName(rawPath) {
    const s = String(rawPath || "").trim();
    if (!s) return "";
    const parts = s.split(/[\\/]/);
    return parts[parts.length - 1] || s;
  }

  const initialCsvSummary = DATA.real_csv_summary || null;
  const state = {
    view: "overview",
    theme: "dark",
    activeMethods: new Set(["none", "offset", "affine_no_reset", "affine", "map"]),
    heatmapMode: "maps",
    stressTab: "bump",
    sweepMetric: "final",
    csvSummary: initialCsvSummary,
    csvFileName: initialCsvSummary
      ? (initialCsvSummary.filename || csvBaseName(initialCsvSummary.path) || "baked trials.csv")
      : null,
    csvSourceKind: initialCsvSummary ? "baked" : null,
    csvPoseBumps: (
      initialCsvSummary &&
      initialCsvSummary.bump_detector === "pose_fit" &&
      Array.isArray(initialCsvSummary.bumps)
    ) ? initialCsvSummary.bumps.slice() : null,
    csvRawRows: null,
    csvBumpThresh: 2.0,
    csvReadSeq: 0,
  };

  const IS_DEMO = Boolean(META.is_demo || META.data_source === "demo_fixture");

  function esc(str) {
    return String(str == null ? "" : str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function num(v, fallback) {
    if (v === null || v === undefined || v === "" || typeof v === "boolean") return fallback;
    const n = Number(v);
    return Number.isFinite(n) ? n : fallback;
  }

  function intVal(v, fallback) {
    const n = num(v, fallback);
    return Number.isFinite(n) ? Math.round(n) : fallback;
  }

  function fmt(v, digits) {
    const n = num(v, NaN);
    if (!Number.isFinite(n)) return "—";
    return n.toFixed(digits === undefined ? 2 : digits);
  }

  function fmtSignedDelta(gainPct) {
    const g = num(gainPct, NaN);
    if (!Number.isFinite(g)) return "—";
    const delta = -g;
    if (Math.abs(delta) < 0.05) return "0.0%";
    return (delta > 0 ? "+" : "−") + Math.abs(delta).toFixed(1) + "%";
  }

  function parseCsvNum(raw) {
    if (raw === null || raw === undefined) return NaN;
    const s = String(raw).trim();
    if (s === "") return NaN;
    const n = Number(s);
    return Number.isFinite(n) ? n : NaN;
  }

  function detectErrorJumpBumps(errs, bumpThresh) {
    const bumps = [];
    let segStart = 0;
    for (let i = 0; i < errs.length; i++) {
      if (i - segStart >= 10) {
        const win = errs.slice(Math.max(segStart, i - 5), i);
        const roll = win.reduce(function (a, b) { return a + b; }, 0) / win.length;
        if (errs[i] > roll + bumpThresh) {
          bumps.push(i);
          segStart = i + 1;
        }
      }
    }
    return bumps;
  }

  function simBadgeText(seedsCount) {
    return IS_DEMO ? "Illustrative Example" : seedsCount + "-Seed Sim";
  }

  function fmtTaps(m) {
    if (!m || m.taps_to_1mm_median === null || m.taps_to_1mm_median === undefined) {
      return "never";
    }
    const rec = m.recovery_rate_pct != null ? Number(m.recovery_rate_pct) : 100;
    if (rec <= 0) return "never";
    const med = Number(m.taps_to_1mm_median).toFixed(0);
    let out = med;
    if (m.taps_to_1mm_p25 != null && m.taps_to_1mm_p75 != null) {
      out += " [" + Number(m.taps_to_1mm_p25).toFixed(0) + "–" +
        Number(m.taps_to_1mm_p75).toFixed(0) + "]";
    }
    if (rec < 50) out += " (only " + rec.toFixed(0) + "% rec)";
    return out;
  }

  function noiseFloorMm() {
    if (META.noise_floor_mm != null) return Number(META.noise_floor_mm);
    if (META.sim_tablet && META.sim_tablet.rayleigh_noise_floor_mm != null) {
      return Number(META.sim_tablet.rayleigh_noise_floor_mm);
    }
    return 0.376;
  }

  function formatSourceLabel(src) {
    const s = String(src || "");
    if (s === "measured_hardware") return "Measured Hardware";
    if (s === "repo_verified") return "Repo Verified";
    return s || "Verified";
  }

  function setView(v) {
    state.view = v;
    document.querySelectorAll(".view").forEach(function (el) {
      el.classList.toggle("active", el.dataset.view === v);
    });
    document.querySelectorAll(".nav-tab").forEach(function (btn) {
      const on = btn.dataset.view === v;
      btn.classList.toggle("active", on);
      btn.setAttribute("aria-selected", on ? "true" : "false");
    });
    window.scrollTo({ top: 0, behavior: "instant" });
  }

  function toggleTheme() {
    state.theme = state.theme === "dark" ? "light" : "dark";
    document.body.setAttribute("data-theme", state.theme);
    const btn = document.getElementById("themeBtn");
    if (btn) btn.textContent = (state.theme === "dark" ? "Light" : "Dark") + " [T]";
    renderAllCharts();
  }

  /* ---- 1. Overview KPI & Summary ---- */
  function renderOverview() {
    const methods = EVO.methods || {};
    const mapM = methods.map || {};
    const affM = methods.affine || {};
    const anrM = methods.affine_no_reset || {};
    const seeds = intVal(META.seeds, 30);
    const rmapSeed = intVal(RMAP.seed, 0);
    const recWin = intVal(EVO.recovery_window, 5);
    const hwTests = HW.find(function (h) { return h.unit === "tests" && h.after_val; });
    const tests = intVal(META.pytest_count, 0) ||
      (hwTests ? intVal(hwTests.after_val, 986) : 986);
    const hwLat = HW.find(function (h) {
      return h.unit === "ms" && h.after_val &&
        String(h.id || "").toLowerCase().indexOf("latency") >= 0;
    }) || HW.find(function (h) { return h.unit === "ms" && h.after_val; });
    const latVal = hwLat ? intVal(hwLat.after_val, 246) : 246;
    const mapRec = num(mapM.taps_to_1mm_median, NaN);
    const anrRec = num(anrM.taps_to_1mm_median, NaN);
    const simPill = '<span class="pill pill-sim"><i class="dot"></i>' +
      esc(simBadgeText(seeds)) + "</span>";
    const rmapPill = '<span class="pill pill-sim"><i class="dot"></i>' +
      esc(IS_DEMO ? "Illustrative Example" : "Seed " + rmapSeed + " / " + seeds + "-Seed Sim") +
      "</span>";

    const kpiHtml = [
      {
        label: "Real Jetson Dual-Cam Latency",
        val: latVal + " ms",
        cls: "green",
        note: "Down from >5,000 ms backlog (207 ms @ 720p, 72% vs 233% CPU)",
        badge: '<span class="pill pill-hw"><i class="dot"></i>Measured Hardware</span>',
      },
      {
        label: "Elapsed Recovery (" + recWin + "-Tap <1 mm)",
        val: (Number.isFinite(mapRec) ? fmt(mapRec, 0) : "5") +
          (Math.round(mapRec) === 1 ? " tap" : " taps"),
        cls: "blue",
        note: "vs " + (Number.isFinite(anrRec) ? fmt(anrRec, 0) : "31") +
          " elapsed taps without 7σ reset (" +
          (IS_DEMO ? "illustrative example" : seeds + "-seed sim median") + " after " +
          fmt(EVO.bump_shift_mm, 0) + " mm / " + fmt(EVO.bump_rot_deg, 1) + "° bump)",
        badge: simPill,
      },
      {
        label: "Dual-Frame Map Retention",
        val: "r = " + fmt(RMAP.preserved_correlation, 3),
        cls: "green",
        note: (IS_DEMO ? "Illustrative" : "Single-seed (seed " + rmapSeed + ")") +
          " 5×8 map retention; " + fmt(LONG.map_vs_affine_gain_pct, 1) +
          "% lower 600-tap error vs Affine",
        badge: rmapPill,
      },
      {
        label: "Metrology & Verified Core",
        val: tests + "+ tests",
        cls: "amber",
        note: "0.096 mm/px iPad (264 ppi), 4 instruments, pure-stdlib core, CI green",
        badge: '<span class="pill pill-repo"><i class="dot"></i>Repo Verified · CI</span>',
      },
    ].map(function (k) {
      return (
        '<div class="kpi">' +
        '<div><div class="kpi-label">' + esc(k.label) + "</div>" +
        '<div class="kpi-val ' + k.cls + '">' + esc(k.val) + "</div></div>" +
        '<div class="kpi-note">' + esc(k.note) + "</div>" +
        "<div>" + k.badge + "</div></div>"
      );
    }).join("");
    document.getElementById("overviewKpis").innerHTML = kpiHtml;

    const c1Stat = document.getElementById("ovC1Stat");
    if (c1Stat) {
      c1Stat.textContent = "r = " + fmt(RMAP.preserved_correlation, 3) + " map retention";
    }
    const c3Stat = document.getElementById("ovC3Stat");
    if (c3Stat) {
      c3Stat.textContent = fmt(mapM.final_mean, 2) + " mm final (" +
        fmt(affM.final_mean, 2) + " mm affine)";
    }
  }

  /* ---- 2. Creativity: Dual-Frame ResidualMap Heatmaps & 600-Tap Proof ---- */
  function toGrid(raw, nx, ny) {
    if (!Array.isArray(raw) || raw.length === 0) return [];
    if (Array.isArray(raw[0])) return raw;
    const out = [];
    for (let i = 0; i < nx; i++) {
      out.push(raw.slice(i * ny, (i + 1) * ny));
    }
    return out;
  }

  function heatColor(val, vmax) {
    const t = Math.max(0, Math.min(1, val / Math.max(0.01, vmax)));
    // Dark drafting-plate ramp: deep slate-blue -> cyan -> emerald -> amber -> red
    let r, g, b;
    if (t < 0.35) {
      const k = t / 0.35;
      r = Math.round(24 + 28 * k);
      g = Math.round(45 + 100 * k);
      b = Math.round(78 + 70 * k);
    } else if (t < 0.7) {
      const k = (t - 0.35) / 0.35;
      r = Math.round(52 + 180 * k);
      g = Math.round(145 + 30 * k);
      b = Math.round(148 - 90 * k);
    } else {
      const k = (t - 0.7) / 0.3;
      r = Math.round(232 + 23 * k);
      g = Math.round(175 - 75 * k);
      b = Math.round(58 + 20 * k);
    }
    return "rgb(" + r + "," + g + "," + b + ")";
  }

  function renderResidualProof() {
    const container = document.getElementById("residualProofHost");
    const readout = document.getElementById("residualReadout");
    const corrPill = document.getElementById("corrBadge");
    const scopePill = document.getElementById("rmapScopeBadge");
    const rmapSeed = intVal(RMAP.seed, 0);
    const seeds = intVal(META.seeds, 30);
    if (corrPill) {
      corrPill.textContent = "Preserved r = " + fmt(RMAP.preserved_correlation, 4) +
        (IS_DEMO ? " (Illustrative)" : " (Single-Seed Sim, seed " + rmapSeed + ")");
    }
    if (scopePill) {
      if (IS_DEMO) {
        scopePill.textContent = "Illustrative Example";
      } else if (state.heatmapMode === "long") {
        scopePill.textContent = seeds + "-Seed Sim";
      } else {
        scopePill.textContent = "Single-Seed Sim (seed " + rmapSeed + ")";
      }
    }
    if (!container) return;

    if (state.heatmapMode === "long") {
      renderLongHorizonInto(container, readout);
      return;
    }

    const nx = Math.max(1, intVal(RMAP.nx, 5));
    const ny = Math.max(1, intVal(RMAP.ny, 8));
    const gTrue = toGrid(RMAP.true_field_mag_mm, nx, ny);
    const gPre = toGrid(RMAP.learned_pre_bump_mag_mm, nx, ny);
    const gPost = toGrid(RMAP.learned_post_bump_mag_mm, nx, ny);

    let vmax = 1.0;
    [gTrue, gPre, gPost].forEach(function (g) {
      g.forEach(function (row) {
        row.forEach(function (v) { if (v > vmax) vmax = v; });
      });
    });

    const panels = [
      {
        title: "1. True Arm Error Field",
        sub: "SimTablet.arm_error_mm · RMS " + fmt(RMAP.true_field_rms_mm, 2) + " mm",
        grid: gTrue,
      },
      {
        title: "2. Learned ResidualMap (Pre-Bump)",
        sub: "Fit RMS " + fmt(RMAP.pre_bump_fit_rms_mm, 2) + " mm",
        grid: gPre,
      },
      {
        title: "3. Learned ResidualMap (Post-Bump!)",
        sub: "After " + fmt(RMAP.bump_shift_mm != null
          ? RMAP.bump_shift_mm : EVO.bump_shift_mm, 0) +
          " mm / " + fmt(RMAP.bump_rot_deg != null ? RMAP.bump_rot_deg : EVO.bump_rot_deg, 1) +
          "° knock · Fit RMS " + fmt(RMAP.post_bump_fit_rms_mm, 2) + " mm",
        grid: gPost,
      },
    ];

    const cw = 28;
    const ch = 26;
    const gap = 3;
    const padX = 16;
    const padY = 44;
    const panelW = ny * (cw + gap) + padX * 2;
    const panelH = nx * (ch + gap) + padY + 26;
    const totalW = panelW * 3 + 28;
    const totalH = panelH + 10;

    let svg = '<svg class="chart-svg" viewBox="0 0 ' + totalW + " " + totalH +
      '" role="img" aria-label="Three synchronized 5 by 8 residual error heatmaps">';

    panels.forEach(function (p, pi) {
      const ox = pi * (panelW + 14);
      svg += '<g transform="translate(' + ox + ',0)">';
      svg += '<rect x="1" y="1" width="' + (panelW - 2) + '" height="' + (panelH - 2) +
        '" fill="none" stroke="var(--border)" stroke-width="1"/>';
      svg += '<text x="14" y="20" fill="var(--strong)" font-family="var(--mono)" ' +
        'font-size="11.5" font-weight="700">' + esc(p.title) + "</text>";
      svg += '<text x="14" y="35" fill="var(--muted)" font-family="var(--mono)" ' +
        'font-size="10">' + esc(p.sub) + "</text>";

      for (let i = 0; i < nx; i++) {
        for (let j = 0; j < ny; j++) {
          const val = (p.grid[i] && p.grid[i][j] != null) ? Number(p.grid[i][j]) : 0;
          const x = padX + j * (cw + gap);
          const y = padY + i * (ch + gap);
          const fill = heatColor(val, vmax);
          svg += '<rect class="hm-cell" data-i="' + i + '" data-j="' + j + '" x="' + x +
            '" y="' + y + '" width="' + cw + '" height="' + ch + '" fill="' + fill +
            '" stroke="transparent" stroke-width="2" style="cursor:pointer"/>';
          svg += '<text x="' + (x + cw / 2) + '" y="' + (y + ch / 2 + 3.5) +
            '" text-anchor="middle" fill="#ffffff" font-family="var(--mono)" ' +
            'font-size="9" pointer-events="none">' + val.toFixed(2) + "</text>";
        }
      }
      svg += "</g>";
    });
    svg += "</svg>";
    container.innerHTML = svg;

    if (readout) {
      readout.innerHTML =
        "<span>Hover any cell (5×8 arm grid) to compare True vs Pre-Bump vs Post-Bump mm</span>" +
        '<span>Scale: <strong>0.00 → ' + fmt(vmax, 2) + " mm</strong></span>" +
        '<span>Retention: <strong style="color:var(--green)">r = ' +
        fmt(RMAP.preserved_correlation, 3) + "</strong></span>";
    }

    container.querySelectorAll(".hm-cell").forEach(function (rect) {
      rect.addEventListener("mouseenter", function () {
        const ci = Number(rect.dataset.i);
        const cj = Number(rect.dataset.j);
        container.querySelectorAll(".hm-cell").forEach(function (c) {
          const match = Number(c.dataset.i) === ci && Number(c.dataset.j) === cj;
          c.setAttribute("stroke", match ? "#ffffff" : "transparent");
          c.setAttribute("opacity", match ? "1" : "0.72");
        });
        const vt = gTrue[ci] ? gTrue[ci][cj] : 0;
        const vp = gPre[ci] ? gPre[ci][cj] : 0;
        const vq = gPost[ci] ? gPost[ci][cj] : 0;
        const delta = Math.abs(vq - vp);
        if (readout) {
          readout.innerHTML =
            '<span>Cell <strong>(' + ci + "," + cj + ")</strong></span>" +
            "<span>True Arm Error: <strong>" + fmt(vt, 3) + " mm</strong></span>" +
            '<span>Pre-Bump Map: <strong style="color:var(--blue)">' + fmt(vp, 3) +
            " mm</strong></span>" +
            '<span>Post-Bump Map: <strong style="color:var(--green)">' + fmt(vq, 3) +
            " mm</strong></span>" +
            "<span>Post−Pre Drift: <strong>" + fmt(delta, 3) + " mm</strong></span>";
        }
      });
    });
    container.addEventListener("mouseleave", function () {
      container.querySelectorAll(".hm-cell").forEach(function (c) {
        c.setAttribute("stroke", "transparent");
        c.setAttribute("opacity", "1");
      });
    });
  }

  function renderLongHorizonInto(container, readout) {
    const wins = Array.isArray(LONG.windows) ? LONG.windows : [];
    const W = 880, H = 290, ml = 54, mr = 22, mt = 28, mb = 44;
    const pw = W - ml - mr, ph = H - mt - mb;
    let ymax = 1.05;
    wins.forEach(function (w) {
      ymax = Math.max(ymax, w.affine_mean || 0, w.map_mean || 0, w.map_wiped_mean || 0);
    });
    ymax = Math.ceil(ymax * 10) / 10 + 0.1;

    function sx(i) { return ml + (i + 0.5) * (pw / Math.max(1, wins.length)); }
    function sy(v) { return mt + ph - (v / ymax) * ph; }

    let svg = '<svg class="chart-svg" viewBox="0 0 ' + W + " " + H + '">';
    for (let g = 0; g <= 4; g++) {
      const yv = (ymax * g) / 4;
      const y = sy(yv);
      svg += '<line x1="' + ml + '" y1="' + y + '" x2="' + (W - mr) + '" y2="' + y +
        '" stroke="var(--grid)" stroke-width="1"/>';
      svg += '<text x="' + (ml - 8) + '" y="' + (y + 3.5) +
        '" text-anchor="end" fill="var(--muted)" font-family="var(--mono)" font-size="10">' +
        yv.toFixed(2) + "</text>";
    }

    const nf = noiseFloorMm();
    svg += '<line x1="' + ml + '" y1="' + sy(nf) + '" x2="' + (W - mr) + '" y2="' + sy(nf) +
      '" stroke="var(--cyan)" stroke-dasharray="4 4" stroke-width="1.2"/>';
    svg += '<text x="' + (W - mr - 4) + '" y="' + (sy(nf) - 5) +
      '" text-anchor="end" fill="var(--cyan)" font-family="var(--mono)" font-size="10">' +
      "Noise floor " + fmt(nf, 2) + " mm</text>";

    const longBumpAt = intVal(LONG.bump_at, 300);
    const longWin = Math.max(1, intVal(LONG.window, 50));
    const bumpIdx = Math.floor(longBumpAt / longWin);
    if (bumpIdx > 0 && bumpIdx < wins.length) {
      const bx = ml + bumpIdx * (pw / wins.length);
      svg += '<line x1="' + bx + '" y1="' + mt + '" x2="' + bx + '" y2="' + (mt + ph) +
        '" stroke="var(--red)" stroke-dasharray="3 3" stroke-width="1.4"/>';
      svg += '<text x="' + (bx + 5) + '" y="' + (mt + 12) +
        '" fill="var(--red)" font-family="var(--mono)" font-size="10">BUMP @ tap ' +
        longBumpAt + "</text>";
    }

    const series = [
      { key: "affine_mean", label: "Affine Only", color: "#6b9bff", dash: "" },
      { key: "map_wiped_mean", label: "Map (Wiped on Bump)", color: "#b892ff", dash: "5 4" },
      { key: "map_mean", label: "MapCorrector (Kept)", color: "#6be0a0", dash: "" },
    ];
    series.forEach(function (s) {
      const pts = wins.map(function (w, i) {
        return sx(i).toFixed(1) + "," + sy(w[s.key] || 0).toFixed(1);
      }).join(" ");
      svg += '<polyline fill="none" stroke="' + s.color + '" stroke-width="2.4" ' +
        (s.dash ? 'stroke-dasharray="' + s.dash + '" ' : "") + 'points="' + pts + '"/>';
      wins.forEach(function (w, i) {
        svg += '<circle cx="' + sx(i).toFixed(1) + '" cy="' + sy(w[s.key] || 0).toFixed(1) +
          '" r="3.4" fill="' + s.color + '"/>';
      });
    });

    wins.forEach(function (w, i) {
      svg += '<text x="' + sx(i).toFixed(1) + '" y="' + (mt + ph + 18) +
        '" text-anchor="middle" fill="var(--muted)" font-family="var(--mono)" font-size="9.5">' +
        esc(w.label) + "</text>";
    });
    svg += '<text x="' + (ml + pw / 2) + '" y="' + (H - 6) +
      '" text-anchor="middle" fill="var(--muted)" font-family="var(--mono)" font-size="10">' +
      "600-Tap Horizon (50-tap windows · * marks bump window)</text>";
    svg += "</svg>";
    const lhLeg = '<div class="readout-bar" style="margin:0 0 10px">' +
      '<span><i class="dot" style="color:#6be0a0"></i> MapCorrector (Kept)</span>' +
      '<span><i class="dot" style="color:#b892ff"></i> Map (Wiped on Bump, dashed)</span>' +
      '<span><i class="dot" style="color:#6b9bff"></i> Affine Only</span>' +
      '<span><i class="dot" style="color:#57d6c9"></i> Rayleigh Noise Floor (' +
      fmt(nf, 3) + " mm)</span></div>";
    container.innerHTML = lhLeg + svg;

    if (readout) {
      const pb50 = LONG.post_bump_50 || null;
      readout.innerHTML =
        '<span><i class="dot" style="color:#6be0a0"></i> Map (Kept) final-100: ' +
        '<strong style="color:var(--green)">' + fmt(LONG.map_final_100, 3) + " mm</strong></span>" +
        '<span><i class="dot" style="color:#6b9bff"></i> Affine final-100: ' +
        "<strong>" + fmt(LONG.affine_final_100, 3) + " mm</strong></span>" +
        '<span>Gain vs Affine: <strong style="color:var(--green)">' +
        esc(fmtSignedDelta(LONG.map_vs_affine_gain_pct)) + " error</strong></span>" +
        (pb50 ? '<span>Immediate post-bump 50 taps: <strong style="color:var(--green)">' +
          fmt(pb50.map_mean, 3) + " vs " + fmt(pb50.map_wiped_mean, 3) +
          " mm (" + esc(fmtSignedDelta(pb50.map_vs_wiped_gain_pct)) + " vs wiped)</strong></span>" :
          '<span><i class="dot" style="color:#b892ff"></i> Wiping loses ~100 taps</span>');
    }
  }

  /* ---- 3. Technical Execution: Multi-Seed Learning & Recovery Curve ---- */
  function renderEvolutionChips() {
    const host = document.getElementById("evoChips");
    if (!host) return;
    const methods = EVO.methods || {};
    host.innerHTML = METHOD_ORDER.filter(function (k) { return methods[k]; }).map(function (k) {
      const m = METHOD_META[k];
      const on = state.activeMethods.has(k);
      return (
        '<button type="button" class="chip' + (on ? " on" : "") + '" data-method="' + k + '">' +
        '<span class="swatch" style="background:' + m.color + '"></span>' +
        esc(m.name) + "</button>"
      );
    }).join("");

    host.querySelectorAll(".chip").forEach(function (btn) {
      btn.addEventListener("click", function () {
        const k = btn.dataset.method;
        if (state.activeMethods.has(k) && state.activeMethods.size > 1) {
          state.activeMethods.delete(k);
        } else {
          state.activeMethods.add(k);
        }
        renderEvolutionChips();
        renderEvolutionChart();
      });
    });
  }

  function renderEvolutionChart() {
    const host = document.getElementById("evoChartHost");
    const readout = document.getElementById("evoReadout");
    const tableBody = document.getElementById("evoTableBody");
    if (!host) return;

    const methods = EVO.methods || {};
    const trials = Math.max(2, intVal(EVO.trials, 200));
    const bumpAt = Math.max(0, Math.min(trials - 1, intVal(EVO.bump_at, 100)));
    const seeds = intVal(META.seeds, 30);
    const active = METHOD_ORDER.filter(function (k) {
      return state.activeMethods.has(k) && methods[k];
    });

    let ymax = 1.6;
    active.forEach(function (k) {
      const arr = methods[k].curve_p75 || methods[k].curve_median || [];
      arr.forEach(function (v) { if (v != null && v > ymax) ymax = v; });
    });
    ymax = Math.min(16, Math.ceil(ymax * 1.08));

    const W = 900, H = 340, ml = 52, mr = 22, mt = 24, mb = 38;
    const pw = W - ml - mr, ph = H - mt - mb;
    function sx(i) { return ml + (i / Math.max(1, trials - 1)) * pw; }
    function sy(v) { return mt + ph - (Math.min(ymax, Math.max(0, v)) / ymax) * ph; }

    const evoAria = IS_DEMO
      ? "Illustrative example learning and bump recovery curves"
      : seeds + "-seed learning and bump recovery curves";
    let svg = '<svg class="chart-svg" id="evoSvg" viewBox="0 0 ' + W + " " + H +
      '" role="img" aria-label="' + esc(evoAria) + '">';

    for (let g = 0; g <= 5; g++) {
      const yv = (ymax * g) / 5;
      const y = sy(yv);
      svg += '<line x1="' + ml + '" y1="' + y.toFixed(1) + '" x2="' + (W - mr) + '" y2="' +
        y.toFixed(1) + '" stroke="var(--grid)" stroke-width="1"/>';
      svg += '<text x="' + (ml - 8) + '" y="' + (y + 3.5).toFixed(1) +
        '" text-anchor="end" fill="var(--muted)" font-family="var(--mono)" font-size="10">' +
        yv.toFixed(1) + "</text>";
    }

    // X ticks
    for (let t = 0; t <= trials; t += Math.max(20, Math.round(trials / 5))) {
      const x = sx(Math.min(trials - 1, t));
      svg += '<text x="' + x.toFixed(1) + '" y="' + (mt + ph + 17) +
        '" text-anchor="middle" fill="var(--muted)" font-family="var(--mono)" font-size="10">' +
        t + "</text>";
    }

    // 1.0 mm target line
    svg += '<line x1="' + ml + '" y1="' + sy(1.0).toFixed(1) + '" x2="' + (W - mr) + '" y2="' +
      sy(1.0).toFixed(1) + '" stroke="var(--green)" stroke-dasharray="5 4" stroke-width="1.3"/>';
    svg += '<text x="' + (W - mr - 4) + '" y="' + (sy(1.0) - 5).toFixed(1) +
      '" text-anchor="end" fill="var(--green)" font-family="var(--mono)" font-size="10">' +
      "1.0 mm target</text>";

    // Noise floor line
    const nf = noiseFloorMm();
    svg += '<line x1="' + ml + '" y1="' + sy(nf).toFixed(1) + '" x2="' + (W - mr) + '" y2="' +
      sy(nf).toFixed(1) + '" stroke="var(--cyan)" stroke-dasharray="2 3" stroke-width="1.1"/>';
    svg += '<text x="' + (ml + 6) + '" y="' + (sy(nf) - 4).toFixed(1) +
      '" fill="var(--cyan)" font-family="var(--mono)" font-size="9.5">Noise floor ' +
      fmt(nf, 2) + " mm</text>";

    // Bump marker
    const bx = sx(bumpAt);
    svg += '<line x1="' + bx.toFixed(1) + '" y1="' + mt + '" x2="' + bx.toFixed(1) + '" y2="' +
      (mt + ph) + '" stroke="var(--red)" stroke-dasharray="4 3" stroke-width="1.5"/>';
    svg += '<rect x="' + (bx + 4).toFixed(1) + '" y="' + (mt + 2) + '" width="150" height="18" ' +
      'fill="var(--card)" stroke="var(--red)" stroke-width="0.9"/>';
    svg += '<text x="' + (bx + 10).toFixed(1) + '" y="' + (mt + 14) +
      '" fill="var(--red)" font-family="var(--mono)" font-size="10" font-weight="700">' +
      "BUMP @" + bumpAt + " (" + fmt(EVO.bump_shift_mm, 0) + " mm / " +
      fmt(EVO.bump_rot_deg, 1) + "°)</text>";

    // IQR ribbons + median lines
    active.forEach(function (k) {
      const m = methods[k];
      const meta = METHOD_META[k];
      const med = m.curve_median || [];
      const p25 = m.curve_p25 || [];
      const p75 = m.curve_p75 || [];
      if (p25.length === med.length && p75.length === med.length && med.length > 1) {
        let poly = "";
        for (let i = 0; i < med.length; i++) {
          poly += sx(i).toFixed(1) + "," + sy(p75[i]).toFixed(1) + " ";
        }
        for (let i = med.length - 1; i >= 0; i--) {
          poly += sx(i).toFixed(1) + "," + sy(p25[i]).toFixed(1) + " ";
        }
        svg += '<polygon points="' + poly.trim() + '" fill="' + meta.color + '" opacity="0.14"/>';
      }
      if (med.length > 1) {
        const pts = med.map(function (v, i) {
          return sx(i).toFixed(1) + "," + sy(v).toFixed(1);
        }).join(" ");
        svg += '<polyline fill="none" stroke="' + meta.color + '" stroke-width="' +
          (k === "map" ? "2.6" : "1.9") + '" ' +
          (meta.dash ? 'stroke-dasharray="' + meta.dash + '" ' : "") +
          'points="' + pts + '"/>';
      }
    });

    // Hover crosshair & capture rect
    svg += '<line id="evoCross" x1="0" y1="' + mt + '" x2="0" y2="' + (mt + ph) +
      '" stroke="var(--strong)" stroke-width="1" stroke-dasharray="2 2" opacity="0"/>';
    svg += '<rect id="evoHit" x="' + ml + '" y="' + mt + '" width="' + pw + '" height="' + ph +
      '" fill="transparent" style="cursor:crosshair"/>';
    svg += '<text x="14" y="' + (mt + ph / 2) + '" transform="rotate(-90 14 ' +
      (mt + ph / 2) + ')" text-anchor="middle" fill="var(--muted)" font-family="var(--mono)" ' +
      'font-size="10">Touch Error (mm)</text>';
    svg += '<text x="' + (ml + pw / 2) + '" y="' + (H - 5) +
      '" text-anchor="middle" fill="var(--muted)" font-family="var(--mono)" font-size="10">' +
      (IS_DEMO
        ? "Tap Number (shaded band = illustrative IQR spread)"
        : "Tap Number (shaded band = " + seeds + "-seed IQR p25–p75)") + "</text>";
    svg += "</svg>";
    host.innerHTML = svg;

    const hit = document.getElementById("evoHit");
    const cross = document.getElementById("evoCross");
    if (hit && cross && readout) {
      hit.addEventListener("mousemove", function (ev) {
        const rect = hit.getBoundingClientRect();
        const frac = Math.max(0, Math.min(1, (ev.clientX - rect.left) / Math.max(1, rect.width)));
        const idx = Math.round(frac * (trials - 1));
        const cx = sx(idx);
        cross.setAttribute("x1", cx.toFixed(1));
        cross.setAttribute("x2", cx.toFixed(1));
        cross.setAttribute("opacity", "0.75");
        const parts = ["<span><strong>Tap " + (idx + 1) + "</strong>" +
          (idx === bumpAt ? ' <span style="color:var(--red)">[BUMP]</span>' : "") + "</span>"];
        active.forEach(function (k) {
          const m = methods[k];
          const v = (m.curve_median || [])[idx];
          const lo = (m.curve_p25 || [])[idx];
          const hi = (m.curve_p75 || [])[idx];
          parts.push(
            '<span><i class="dot" style="color:' + METHOD_META[k].color + '"></i> ' +
            esc(METHOD_META[k].name) + ": <strong>" + fmt(v, 2) + " mm</strong>" +
            (lo != null && hi != null ? " [" + fmt(lo, 2) + "–" + fmt(hi, 2) + "]" : "") + "</span>"
          );
        });
        readout.innerHTML = parts.join("");
      });
      hit.addEventListener("mouseleave", function () {
        cross.setAttribute("opacity", "0");
      });
    }

    if (tableBody) {
      tableBody.innerHTML = METHOD_ORDER.filter(function (k) { return methods[k]; }).map(
        function (k) {
          const m = methods[k];
          const meta = METHOD_META[k];
          const hl = k === "map" ? ' class="highlight-row"' : "";
          return (
            "<tr" + hl + ">" +
            '<td><span class="dot" style="color:' + meta.color + ';margin-right:7px"></span>' +
            esc(m.label || meta.name) + "</td>" +
            "<td>" + fmt(m.start_mean, 2) + "</td>" +
            "<td>" + fmt(m.pre_bump_mean, 2) + "</td>" +
            "<td>" + fmt(m.post_bump_peak, 2) + "</td>" +
            "<td>" + esc(fmtTaps(m)) + "</td>" +
            "<td>" + fmt(m.recovery_rate_pct, 0) + "%</td>" +
            "<td>" + fmt(m.final_mean, 2) + "</td>" +
            "</tr>"
          );
        }
      ).join("");
    }
  }

  /* ---- 4. Hardware Evidence Cards ---- */
  function renderHardwareEvidence() {
    const grid = document.getElementById("hwEvidenceGrid");
    if (!grid) return;
    grid.innerHTML = HW.map(function (item) {
      const srcRaw = String(item.source || "").toLowerCase();
      let badgeCls = "pill-sim";
      if (srcRaw === "measured_hardware" || srcRaw.indexOf("measured hardware") >= 0) {
        badgeCls = "pill-hw";
      } else if (
        srcRaw === "repo_verified" ||
        srcRaw.indexOf("repo") >= 0 ||
        srcRaw.indexOf("ci") >= 0 ||
        srcRaw.indexOf("software") >= 0
      ) {
        badgeCls = "pill-repo";
      }
      const srcLabel = formatSourceLabel(item.source);
      const impLabel = item.improvement_label || item.improvement || "";
      const catLabel = item.category || item.pr || "Engineering";
      return (
        '<article class="subcard">' +
        '<div class="subcard-top">' +
        '<span class="pill ' + badgeCls + '"><i class="dot"></i>' + esc(srcLabel) + "</span>" +
        '<span class="mono" style="font-size:11px;color:var(--muted)">' + esc(item.pr) + "</span>" +
        "</div>" +
        "<h3>" + esc(item.title) + "</h3>" +
        '<p style="font-family:var(--mono);font-size:11.5px;color:var(--strong)">' +
        '<span style="color:var(--red)">' + esc(item.before) + "</span> → " +
        '<span style="color:var(--green)">' + esc(item.after) + "</span></p>" +
        "<p>" + esc(item.detail) + "</p>" +
        '<div class="subcard-foot"><span>' + esc(catLabel) + "</span>" +
        '<strong style="color:var(--green)">' + esc(impLabel) + "</strong></div>" +
        "</article>"
      );
    }).join("");
  }

  /* ---- 5. Stress-Test Switcher (5 Task-Relevant Changes) ---- */
  function renderSweepPanel() {
    const host = document.getElementById("sweepChartHost");
    const tbody = document.getElementById("sweepTableBody");
    if (!host) return;
    const levels = Array.isArray(SWEEP.levels) ? SWEEP.levels : [];
    const keys = ["none", "offset", "affine", "map"];
    const metric = state.sweepMetric;
    const sweepLeg = '<div class="readout-bar" style="margin:0 0 10px">' + keys.map(function (k) {
      return '<span><i class="dot" style="color:' + METHOD_META[k].color + '"></i> ' +
        esc(METHOD_META[k].name) + "</span>";
    }).join("") + "</div>";

    const W = 860, H = 270, ml = 52, mr = 20, mt = 24, mb = 44;
    const pw = W - ml - mr, ph = H - mt - mb;
    let ymax = metric === "taps" ? 12 : 4.0;
    levels.forEach(function (lv) {
      keys.forEach(function (k) {
        const m = (lv.methods || {})[k];
        if (!m) return;
        const val = metric === "taps" ? (m.taps_to_1mm_median || 0) : (m.final_mean || 0);
        if (val > ymax) ymax = val;
      });
    });
    ymax = Math.ceil(ymax * 1.15);

    const groupW = pw / Math.max(1, levels.length);
    const barW = Math.min(34, (groupW - 28) / keys.length);
    function sy(v) { return mt + ph - (v / ymax) * ph; }

    let svg = '<svg class="chart-svg" viewBox="0 0 ' + W + " " + H + '">';
    for (let g = 0; g <= 4; g++) {
      const yv = (ymax * g) / 4;
      const y = sy(yv);
      svg += '<line x1="' + ml + '" y1="' + y.toFixed(1) + '" x2="' + (W - mr) + '" y2="' +
        y.toFixed(1) + '" stroke="var(--grid)" stroke-width="1"/>';
      svg += '<text x="' + (ml - 8) + '" y="' + (y + 3.5).toFixed(1) +
        '" text-anchor="end" fill="var(--muted)" font-family="var(--mono)" font-size="10">' +
        yv.toFixed(metric === "taps" ? 0 : 1) + "</text>";
    }
    if (metric === "final" && ymax >= 1.0) {
      svg += '<line x1="' + ml + '" y1="' + sy(1.0).toFixed(1) + '" x2="' + (W - mr) + '" y2="' +
        sy(1.0).toFixed(1) + '" stroke="var(--green)" stroke-dasharray="4 4" stroke-width="1.2"/>';
    }

    levels.forEach(function (lv, li) {
      const gx = ml + li * groupW + (groupW - keys.length * (barW + 4)) / 2;
      keys.forEach(function (k, ki) {
        const m = (lv.methods || {})[k] || {};
        const rec = m.recovery_rate_pct != null ? Number(m.recovery_rate_pct) : 100;
        const raw = metric === "taps"
          ? (rec >= 50 ? m.taps_to_1mm_median : null)
          : m.final_mean;
        const x = gx + ki * (barW + 4);
        if (raw == null) {
          const failLbl = rec > 0 ? rec.toFixed(0) + "%" : "never";
          svg += '<text x="' + (x + barW / 2).toFixed(1) + '" y="' + (mt + ph - 6) +
            '" text-anchor="middle" fill="var(--red)" font-family="var(--mono)" font-size="9">' +
            failLbl + "</text>";
        } else {
          const y = sy(raw);
          const bh = Math.max(2, mt + ph - y);
          svg += '<rect x="' + x.toFixed(1) + '" y="' + y.toFixed(1) + '" width="' + barW +
            '" height="' + bh.toFixed(1) + '" fill="' + METHOD_META[k].color + '" opacity="0.9"/>';
          svg += '<text x="' + (x + barW / 2).toFixed(1) + '" y="' + (y - 4).toFixed(1) +
            '" text-anchor="middle" fill="var(--strong)" font-family="var(--mono)" ' +
            'font-size="9.5">' + Number(raw).toFixed(metric === "taps" ? 1 : 2) + "</text>";
        }
      });
      svg += '<text x="' + (ml + (li + 0.5) * groupW).toFixed(1) + '" y="' + (mt + ph + 18) +
        '" text-anchor="middle" fill="var(--strong)" font-family="var(--mono)" font-size="10.5">' +
        esc(lv.label) + "</text>";
    });
    svg += "</svg>";
    host.innerHTML = sweepLeg + svg;

    if (tbody) {
      tbody.innerHTML = levels.map(function (lv) {
        const ms = lv.methods || {};
        return (
          "<tr>" +
          "<td><strong>" + esc(lv.label) + "</strong></td>" +
          "<td>" + fmt((ms.none || {}).final_mean, 2) + " mm</td>" +
          "<td>" + fmt((ms.offset || {}).final_mean, 2) + " mm</td>" +
          "<td>" + fmt((ms.affine || {}).final_mean, 2) + " mm (" +
            esc((ms.affine || {}).taps_to_1mm_median != null
              ? fmt((ms.affine || {}).taps_to_1mm_median, 0) + "t" : "never") + ")</td>" +
          '<td style="color:var(--green);font-weight:700">' + fmt((ms.map || {}).final_mean, 2) +
            " mm (" + esc((ms.map || {}).taps_to_1mm_median != null
              ? fmt((ms.map || {}).taps_to_1mm_median, 0) + "t" : "never") + ")</td>" +
          "<td>" + fmt((ms.map || {}).recovery_rate_pct, 0) + "%</td>" +
          "</tr>"
        );
      }).join("");
    }
  }

  function renderDriftPanel() {
    const host = document.getElementById("driftChartHost");
    const cards = document.getElementById("driftCards");
    if (!host) return;
    const ms = DRIFT.methods || {};
    const keys = ["none", "offset", "affine", "map"];
    const driftLeg = '<div class="readout-bar" style="margin:0 0 10px">' + keys.map(function (k) {
      return '<span><i class="dot" style="color:' + METHOD_META[k].color + '"></i> ' +
        esc(METHOD_META[k].name) + "</span>";
    }).join("") +
      '<span><i class="dot" style="color:var(--green)"></i> Dashed = 1.0 mm target</span></div>';
    const trials = Math.max(2, intVal(DRIFT.trials, 200));
    let ymax = 2.0;
    keys.forEach(function (k) {
      ((ms[k] || {}).curve_median || []).forEach(function (v) { if (v > ymax) ymax = v; });
    });
    ymax = Math.ceil(ymax * 1.1);

    const W = 860, H = 260, ml = 52, mr = 20, mt = 20, mb = 36;
    const pw = W - ml - mr, ph = H - mt - mb;
    function sx(i) { return ml + (i / Math.max(1, trials - 1)) * pw; }
    function sy(v) { return mt + ph - (v / ymax) * ph; }

    let svg = '<svg class="chart-svg" viewBox="0 0 ' + W + " " + H + '">';
    for (let g = 0; g <= 4; g++) {
      const yv = (ymax * g) / 4;
      const y = sy(yv);
      svg += '<line x1="' + ml + '" y1="' + y.toFixed(1) + '" x2="' + (W - mr) + '" y2="' +
        y.toFixed(1) + '" stroke="var(--grid)" stroke-width="1"/>';
      svg += '<text x="' + (ml - 8) + '" y="' + (y + 3.5).toFixed(1) +
        '" text-anchor="end" fill="var(--muted)" font-family="var(--mono)" font-size="10">' +
        yv.toFixed(1) + "</text>";
    }
    svg += '<line x1="' + ml + '" y1="' + sy(1.0).toFixed(1) + '" x2="' + (W - mr) + '" y2="' +
      sy(1.0).toFixed(1) + '" stroke="var(--green)" stroke-dasharray="4 4" stroke-width="1.2"/>';

    keys.forEach(function (k) {
      const arr = (ms[k] || {}).curve_median || [];
      if (arr.length < 2) return;
      const pts = arr.map(function (v, i) {
        return sx(i).toFixed(1) + "," + sy(v).toFixed(1);
      }).join(" ");
      svg += '<polyline fill="none" stroke="' + METHOD_META[k].color + '" stroke-width="' +
        (k === "map" ? "2.5" : "1.9") + '" points="' + pts + '"/>';
    });
    svg += '<text x="' + (ml + pw / 2) + '" y="' + (H - 6) +
      '" text-anchor="middle" fill="var(--muted)" font-family="var(--mono)" font-size="10">' +
      "Continuous Drift (" + fmt(DRIFT.total_shift_mm, 1) + " mm & " +
      fmt(DRIFT.total_rot_deg, 1) + "° over " + trials + " taps)</text>";
    svg += "</svg>";
    host.innerHTML = driftLeg + svg;

    if (cards) {
      cards.innerHTML = keys.map(function (k) {
        const m = ms[k] || {};
        return (
          '<div class="kpi">' +
          '<div class="kpi-label"><i class="dot" style="color:' + METHOD_META[k].color +
          '"></i> ' + esc(METHOD_META[k].name) + "</div>" +
          '<div class="kpi-val" style="color:' + METHOD_META[k].color + '">' +
          fmt(m.final_20, 2) + " mm</div>" +
          '<div class="kpi-note">Mean all: ' + fmt(m.mean_all, 2) + " mm · Max: " +
          fmt(m.max_err, 2) + " mm</div></div>"
        );
      }).join("");
    }
  }

  function renderOutlierPanel() {
    const host = document.getElementById("outlierChartHost");
    const tbody = document.getElementById("outlierTableBody");
    if (!host) return;
    const oMethods = OUTLIER.methods || {};
    const un = oMethods.unguarded_map || OUTLIER.unguarded_map || {};
    const gd = oMethods.guarded_map || OUTLIER.guarded_map || {};
    const uCurve = un.curve_median || [];
    const gCurve = gd.curve_median || [];
    const n = Math.max(uCurve.length, gCurve.length, 1);
    const glTaps = new Set(OUTLIER.outlier_taps || []);

    let maxClean = 16.0;
    uCurve.forEach(function (v, i) { if (!glTaps.has(i) && v > maxClean) maxClean = v; });
    const ymax = Math.min(34.0, Math.ceil(maxClean * 1.08));
    const W = 860, H = 260, ml = 52, mr = 20, mt = 24, mb = 36;
    const pw = W - ml - mr, ph = H - mt - mb;
    function sx(i) { return ml + (i / Math.max(1, n - 1)) * pw; }
    function sy(v) { return mt + ph - (Math.min(ymax, Math.max(0, v)) / ymax) * ph; }

    let svg = '<svg class="chart-svg" viewBox="0 0 ' + W + " " + H + '">';
    for (let g = 0; g <= 4; g++) {
      const yv = (ymax * g) / 4;
      const y = sy(yv);
      svg += '<line x1="' + ml + '" y1="' + y.toFixed(1) + '" x2="' + (W - mr) + '" y2="' +
        y.toFixed(1) + '" stroke="var(--grid)" stroke-width="1"/>';
      svg += '<text x="' + (ml - 8) + '" y="' + (y + 3.5).toFixed(1) +
        '" text-anchor="end" fill="var(--muted)" font-family="var(--mono)" font-size="10">' +
        yv.toFixed(0) + "</text>";
    }
    glTaps.forEach(function (idx) {
      if (idx >= 0 && idx < n) {
        const x = sx(idx);
        svg += '<line x1="' + x.toFixed(1) + '" y1="' + mt + '" x2="' + x.toFixed(1) +
          '" y2="' + (mt + ph) + '" stroke="var(--amber)" stroke-dasharray="2 3" opacity="0.7"/>';
      }
    });

    function buildCleanPath(arr) {
      const segs = [];
      let cur = [];
      arr.forEach(function (v, i) {
        if (glTaps.has(i)) {
          if (cur.length > 1) segs.push(cur.join(" "));
          cur = [];
        } else {
          cur.push(sx(i).toFixed(1) + "," + sy(v).toFixed(1));
        }
      });
      if (cur.length > 1) segs.push(cur.join(" "));
      return segs;
    }

    buildCleanPath(uCurve).forEach(function (pts) {
      svg += '<polyline fill="none" stroke="var(--red)" stroke-width="2.1" points="' + pts + '"/>';
    });
    buildCleanPath(gCurve).forEach(function (pts) {
      svg += '<polyline fill="none" stroke="var(--green)" stroke-width="2.4" points="' +
        pts + '"/>';
    });
    svg += '<text x="' + (W - mr - 4) + '" y="' + (mt + 12) +
      '" text-anchor="end" fill="var(--amber)" font-family="var(--mono)" font-size="10">' +
      "Amber dashed = " + fmt(OUTLIER.outlier_mm, 0) + " mm stray touch injected</text>";
    svg += '<text x="' + (ml + pw / 2) + '" y="' + (H - 6) +
      '" text-anchor="middle" fill="var(--muted)" font-family="var(--mono)" font-size="10">' +
      "PR #44 Hardening: Red = Unguarded Map (corrupted) · Green = Guarded Map (flat)</text>";
    svg += "</svg>";
    host.innerHTML = svg;

    if (tbody) {
      tbody.innerHTML =
        '<tr><td><span class="dot" style="color:var(--red);margin-right:7px"></span>' +
        "Unguarded MapCorrector (Before PR #44)</td>" +
        "<td>" + fmt(un.clean_mean, 2) + " mm</td>" +
        "<td>" + fmt(un.clean_p95, 2) + " mm</td>" +
        "<td>" + fmt(un.clean_max, 2) + " mm</td>" +
        '<td style="color:var(--red);font-weight:700">' +
        fmt(un.post_outlier_next_tap_mean, 2) + " mm</td><td>0.0</td></tr>" +
        '<tr class="highlight-row"><td><span class="dot" style="color:var(--green);' +
        'margin-right:7px"></span>Guarded MapCorrector (PR #44: 25 mm guard / 15 mm clamp)</td>' +
        "<td>" + fmt(gd.clean_mean, 2) + " mm</td>" +
        "<td>" + fmt(gd.clean_p95, 2) + " mm</td>" +
        "<td>" + fmt(gd.clean_max, 2) + " mm</td>" +
        '<td style="color:var(--green);font-weight:700">' +
        fmt(gd.post_outlier_next_tap_mean, 2) + " mm</td><td>" +
        fmt(gd.outliers_rejected_mean, 1) + "</td></tr>";
    }
  }

  function renderNoisePanel() {
    const host = document.getElementById("noiseChartHost");
    const tableWrap = document.getElementById("noiseTableWrap");
    const fitCard = document.getElementById("benchFitCard");
    if (!host) return;
    const rawRows = Array.isArray(NOISE.noise_sweep)
      ? NOISE.noise_sweep
      : (Array.isArray(NOISE.sigmas) && NOISE.sigmas.length && typeof NOISE.sigmas[0] === "object"
        ? NOISE.sigmas
        : []);
    const rows = rawRows.map(function (r) {
      const sig = num(r.sigma_mm, 0.3);
      return {
        sigma_mm: sig,
        noise_floor_mm: num(r.noise_floor_mm, sig * Math.sqrt(Math.PI / 2)),
        recommended_jump_mm: num(r.recommended_jump_mm, 2.0),
        fixed_jump_mean: num(
          r.fixed_steady_mean_mm != null ? r.fixed_steady_mean_mm : r.fixed_jump_mean, 0
        ),
        tuned_jump_mean: num(
          r.auto_steady_mean_mm != null ? r.auto_steady_mean_mm : r.tuned_jump_mean, 0
        ),
        fixed_jump_false_resets: num(
          r.fixed_no_bump_false_resets != null
            ? r.fixed_no_bump_false_resets
            : (r.fixed_false_resets_mean != null
              ? r.fixed_false_resets_mean : r.fixed_jump_false_resets),
          0
        ),
        tuned_jump_false_resets: num(
          r.tuned_no_bump_false_resets != null
            ? r.tuned_no_bump_false_resets
            : (r.auto_false_resets_mean != null
              ? r.auto_false_resets_mean : r.tuned_jump_false_resets),
          0
        ),
        tuned_det_pct: r.tuned_bump_detection_rate_pct != null
          ? num(r.tuned_bump_detection_rate_pct, NaN) : NaN,
        tuned_det_lat: r.tuned_bump_detection_latency_median != null
          ? num(r.tuned_bump_detection_latency_median, NaN) : NaN,
        fixed_pb20: r.fixed_post_bump_20_mean != null
          ? num(r.fixed_post_bump_20_mean, NaN) : NaN,
        tuned_pb20: r.tuned_post_bump_20_mean != null
          ? num(r.tuned_post_bump_20_mean, NaN) : NaN,
      };
    });

    const W = 860, H = 265, gap = 36;
    const pW = (W - gap) / 2;
    const ml = 50, mr = 16, mt = 28, mb = 38;
    const cw = pW - ml - mr, ch = H - mt - mb;

    let maxErr = 1.5;
    let maxRes = 10;
    rows.forEach(function (r) {
      maxErr = Math.max(maxErr, r.fixed_jump_mean || 0, r.tuned_jump_mean || 0);
      maxRes = Math.max(maxRes, r.fixed_jump_false_resets || 0, r.tuned_jump_false_resets || 0);
    });
    maxErr = Math.ceil(maxErr * 1.15);
    maxRes = Math.ceil(maxRes * 1.15);

    function sx(i) { return ml + (i / Math.max(1, rows.length - 1)) * cw; }

    let svg = '<svg class="chart-svg" viewBox="0 0 ' + W + " " + H + '">';

    // Left panel: Mean Error vs sigma
    svg += "<g>";
    svg += '<text x="' + ml + '" y="16" fill="var(--strong)" font-family="var(--mono)" ' +
      'font-size="11" font-weight="700">Steady Mean Error (mm) vs Hardware Noise σ</text>';
    for (let g = 0; g <= 4; g++) {
      const yv = (maxErr * g) / 4;
      const y = mt + ch - (yv / maxErr) * ch;
      svg += '<line x1="' + ml + '" y1="' + y.toFixed(1) + '" x2="' + (ml + cw) + '" y2="' +
        y.toFixed(1) + '" stroke="var(--grid)"/>';
      svg += '<text x="' + (ml - 6) + '" y="' + (y + 3.5).toFixed(1) +
        '" text-anchor="end" fill="var(--muted)" font-family="var(--mono)" font-size="9.5">' +
        yv.toFixed(1) + "</text>";
    }
    [
      { key: "noise_floor_mm", col: "#57d6c9", dash: "3 3" },
      { key: "fixed_jump_mean", col: "#ff6b6b", dash: "" },
      { key: "tuned_jump_mean", col: "#6be0a0", dash: "" },
    ].forEach(function (s) {
      const pts = rows.map(function (r, i) {
        const y = mt + ch - ((r[s.key] || 0) / maxErr) * ch;
        return sx(i).toFixed(1) + "," + y.toFixed(1);
      }).join(" ");
      svg += '<polyline fill="none" stroke="' + s.col + '" stroke-width="2.3" ' +
        (s.dash ? 'stroke-dasharray="' + s.dash + '" ' : "") + 'points="' + pts + '"/>';
      rows.forEach(function (r, i) {
        const y = mt + ch - ((r[s.key] || 0) / maxErr) * ch;
        svg += '<circle cx="' + sx(i).toFixed(1) + '" cy="' + y.toFixed(1) + '" r="3.5" fill="' +
          s.col + '"/>';
      });
    });
    rows.forEach(function (r, i) {
      svg += '<text x="' + sx(i).toFixed(1) + '" y="' + (mt + ch + 17) +
        '" text-anchor="middle" fill="var(--muted)" font-family="var(--mono)" font-size="10">σ=' +
        fmt(r.sigma_mm, 1) + "</text>";
    });
    svg += "</g>";

    // Right panel: Paired No-Bump False Resets vs sigma
    const ox = pW + gap;
    svg += '<g transform="translate(' + ox + ',0)">';
    svg += '<text x="' + ml + '" y="16" fill="var(--strong)" font-family="var(--mono)" ' +
      'font-size="11" font-weight="700">No-Bump False Resets (Fixed 2 mm vs Auto 6.5σ)</text>';
    for (let g = 0; g <= 4; g++) {
      const yv = (maxRes * g) / 4;
      const y = mt + ch - (yv / maxRes) * ch;
      svg += '<line x1="' + ml + '" y1="' + y.toFixed(1) + '" x2="' + (ml + cw) + '" y2="' +
        y.toFixed(1) + '" stroke="var(--grid)"/>';
      svg += '<text x="' + (ml - 6) + '" y="' + (y + 3.5).toFixed(1) +
        '" text-anchor="end" fill="var(--muted)" font-family="var(--mono)" font-size="9.5">' +
        yv.toFixed(0) + "</text>";
    }
    const bw = 20;
    rows.forEach(function (r, i) {
      const cx = ml + (i + 0.5) * (cw / Math.max(1, rows.length));
      const h1 = ((r.fixed_jump_false_resets || 0) / maxRes) * ch;
      const h2 = ((r.tuned_jump_false_resets || 0) / maxRes) * ch;
      svg += '<rect x="' + (cx - bw - 2).toFixed(1) + '" y="' + (mt + ch - h1).toFixed(1) +
        '" width="' + bw + '" height="' + Math.max(2, h1).toFixed(1) + '" fill="#ff6b6b"/>';
      svg += '<rect x="' + (cx + 2).toFixed(1) + '" y="' + (mt + ch - h2).toFixed(1) +
        '" width="' + bw + '" height="' + Math.max(2, h2).toFixed(1) + '" fill="#6be0a0"/>';
      svg += '<text x="' + cx.toFixed(1) + '" y="' + (mt + ch + 17) +
        '" text-anchor="middle" fill="var(--muted)" font-family="var(--mono)" font-size="10">σ=' +
        fmt(r.sigma_mm, 1) + " (" + fmt(r.recommended_jump_mm, 1) + ")</text>";
    });
    svg += "</g></svg>";
    const nLeg = '<div class="readout-bar" style="margin:0 0 10px">' +
      '<span><i class="dot" style="color:#ff6b6b"></i> Fixed jump_mm = 2.0 mm</span>' +
      '<span><i class="dot" style="color:#6be0a0"></i> Auto-tuned recommend_jump_mm(σ)</span>' +
      '<span><i class="dot" style="color:#57d6c9"></i> Dashed = Rayleigh Noise Floor</span></div>';
    host.innerHTML = nLeg + svg;

    if (tableWrap && rows.some(function (r) { return Number.isFinite(r.tuned_det_pct); })) {
      tableWrap.innerHTML =
        "<table><thead><tr>" +
        "<th>Noise σ</th><th>Auto jump_mm</th><th>No-Bump False Resets (Fix → Auto)</th>" +
        "<th>Auto 4 mm Bump Det % (Med Lag)</th><th>Post-Bump 20-Tap Err (Fix vs Auto)</th>" +
        "</tr></thead><tbody>" +
        rows.map(function (r) {
          const detTxt = Number.isFinite(r.tuned_det_pct)
            ? fmt(r.tuned_det_pct, 0) + "%" +
              (Number.isFinite(r.tuned_det_lat) ? " (+" + fmt(r.tuned_det_lat, 1) + "t)" : "")
            : "—";
          return (
            "<tr>" +
            "<td>" + fmt(r.sigma_mm, 1) + " mm</td>" +
            "<td>" + fmt(r.recommended_jump_mm, 1) + " mm</td>" +
            "<td>" + fmt(r.fixed_jump_false_resets, 1) + " → " +
              fmt(r.tuned_jump_false_resets, 2) + "</td>" +
            "<td>" + esc(detTxt) + "</td>" +
            "<td>" + fmt(r.fixed_pb20, 2) + " vs " + fmt(r.tuned_pb20, 2) + " mm</td>" +
            "</tr>"
          );
        }).join("") +
        "</tbody></table>";
    }

    const bf = NOISE.bench_fit_recovery || {};
    const bfSeeds = intVal(bf.seeds, intVal(META.seeds, 30));
    if (fitCard) {
      fitCard.innerHTML =
        '<div class="kpi"><div class="kpi-label">bench_fit Offset MAE</div>' +
        '<div class="kpi-val green">' + fmt(bf.offset_mae_mm, 3) + " mm</div>" +
        '<div class="kpi-note">Across ' + esc(String(bfSeeds)) + " seeded runs</div></div>" +
        '<div class="kpi"><div class="kpi-label">Rotation Recovery MAE</div>' +
        '<div class="kpi-val blue">' + fmt(bf.rotation_mae_deg, 3) + "°</div>" +
        '<div class="kpi-note">Recovered from post-bump stretch</div></div>' +
        '<div class="kpi"><div class="kpi-label">Noise σ Estimation MAE</div>' +
        '<div class="kpi-val amber">' + fmt(bf.noise_mae_mm, 3) + " mm</div>" +
        '<div class="kpi-note">Drives recommend_jump_mm(σ)</div></div>' +
        '<div class="kpi"><div class="kpi-label">Bump Detection Rate</div>' +
        '<div class="kpi-val green">' + fmt(bf.bump_detection_rate_pct, 1) + "%</div>" +
        '<div class="kpi-note">Splits pose stretches cleanly</div></div>';
    }
  }

  /* ---- 6. Friday Real-Hardware CSV Drop Zone (100% Client-Side) ---- */
  function parseTrialsCsvText(text, bumpThresh) {
    const lines = text.replace(/\r\n/g, "\n").replace(/\r/g, "\n").split("\n").filter(Boolean);
    if (lines.length < 2) return null;
    const headers = lines[0].split(",").map(function (s) { return s.trim(); });
    const idxErr = headers.indexOf("error_mm");
    if (idxErr < 0) return null;
    const idxCx = headers.indexOf("command_x_mm");
    const idxCy = headers.indexOf("command_y_mm");
    const idxTx = headers.indexOf("touch_x_mm");
    const idxTy = headers.indexOf("touch_y_mm");

    const errors = [];
    // Keep per-row uncorrected distance aligned 1-to-1 with `errors`.
    const uncPerRow = [];
    for (let i = 1; i < lines.length; i++) {
      const cols = lines[i].split(",");
      const err = parseCsvNum(cols[idxErr]);
      if (!Number.isFinite(err)) continue;
      errors.push(err);
      let uncVal = null;
      if (idxCx >= 0 && idxCy >= 0 && idxTx >= 0 && idxTy >= 0) {
        const cx = parseCsvNum(cols[idxCx]);
        const cy = parseCsvNum(cols[idxCy]);
        const tx = parseCsvNum(cols[idxTx]);
        const ty = parseCsvNum(cols[idxTy]);
        if (Number.isFinite(cx) && Number.isFinite(cy) &&
            Number.isFinite(tx) && Number.isFinite(ty)) {
          const dist = Math.hypot(tx - cx, ty - cy);
          if (Number.isFinite(dist)) uncVal = dist;
        }
      }
      uncPerRow.push(uncVal);
    }
    const n = errors.length;
    if (n === 0) return null;
    const f10 = errors.slice(0, Math.min(10, n)).reduce(function (a, b) { return a + b; }, 0) /
      Math.min(10, n);
    const tN = Math.min(20, n);
    const l20 = errors.slice(-tN).reduce(function (a, b) { return a + b; }, 0) / tN;
    const tailUnc = uncPerRow.slice(-tN);
    let uncL20 = null;
    let imp = null;
    if (tailUnc.every(function (v) { return v !== null; })) {
      uncL20 = tailUnc.reduce(function (a, b) { return a + b; }, 0) / tN;
      if (uncL20 > 1e-6) imp = (1 - l20 / uncL20) * 100;
    }
    const bumps = detectErrorJumpBumps(errors, bumpThresh);
    const tail = errors.slice(-Math.min(30, n)).slice().sort(function (a, b) { return a - b; });
    const medTail = tail[Math.floor(tail.length / 2)] || 0.35;
    const sigma = medTail / 1.1774;
    const recJump = Math.max(2.0, Math.round(6.5 * sigma * 10) / 10);

    return {
      n_trials: n,
      first_10_mean: f10,
      last_20_mean: l20,
      uncorrected_last_20_mean: uncL20,
      improvement_pct: imp,
      fitted_noise_mm: sigma,
      recommended_jump_mm: recJump,
      bump_detector: "error_jump",
      bumps: bumps,
      errors: errors,
    };
  }

  function renderRealCsvSummary() {
    const out = document.getElementById("realCsvResult");
    if (!out) return;
    const s = state.csvSummary;
    if (!s || !Array.isArray(s.errors) || s.errors.length === 0) {
      out.innerHTML =
        '<p class="mono" style="font-size:12px;color:var(--muted);margin:12px 0 0">' +
        "No CSV loaded yet — drop Friday's results/trials.csv (or any tap-bench CSV) above to " +
        "inspect error, same-window improvement %, and bump recovery offline.</p>";
      return;
    }

    const errs = s.errors.map(function (v) { return num(v, 0); });
    // Always run the threshold-controlled error-jump detector consistently on initial
    // render and slider updates; preserve baked pose-fit bumps separately if present.
    const errBumps = detectErrorJumpBumps(errs, state.csvBumpThresh);
    const poseBumps = Array.isArray(state.csvPoseBumps)
      ? state.csvPoseBumps.map(function (b) { return intVal(b, -1); })
        .filter(function (b) { return b >= 0 && b < errs.length; })
      : null;
    const activeBumps = poseBumps !== null ? poseBumps : errBumps;
    const bumpSet = new Set(activeBumps);
    // Rolling-5 mean restarts at bump + 1 so the bump spike never poisons post-bump recovery.
    const rolling = [];
    let segStart = 0;
    for (let i = 0; i < errs.length; i++) {
      const win = errs.slice(Math.max(segStart, i - 4), i + 1);
      rolling.push(win.reduce(function (a, b) { return a + b; }, 0) / win.length);
      if (bumpSet.has(i)) segStart = i + 1;
    }

    // Recovery taps after first bump, stopping before the next bump if one occurs.
    let recText = "—";
    if (activeBumps.length > 0) {
      const b0 = activeBumps[0];
      const limit = activeBumps.length > 1 ? activeBumps[1] : errs.length;
      let found = null;
      for (let j = b0 + 1; j < limit; j++) {
        if (rolling[j] < 1.0) { found = j - b0; break; }
      }
      if (found != null) {
        recText = found + (found === 1 ? " tap" : " taps");
      } else if (activeBumps.length > 1) {
        recText = "not recovered before next bump";
      } else {
        recText = "recovering";
      }
    }

    const W = 860, H = 250, ml = 54, mr = 20, mt = 22, mb = 44;
    const pw = W - ml - mr, ph = H - mt - mb;
    const ymax = Math.max(2.0, Math.ceil(Math.max.apply(null, errs) * 1.1));
    function sx(i) {
      if (errs.length <= 1) return ml + pw / 2;
      return ml + (i / (errs.length - 1)) * pw;
    }
    function sy(v) { return mt + ph - (Math.min(ymax, Math.max(0, v)) / ymax) * ph; }

    let svg = '<svg class="chart-svg" viewBox="0 0 ' + W + " " + H +
      '" role="img" aria-label="Loaded CSV per-tap error and rolling-5 mean chart">';
    for (let g = 0; g <= 4; g++) {
      const yv = (ymax * g) / 4;
      const y = sy(yv);
      svg += '<line x1="' + ml + '" y1="' + y.toFixed(1) + '" x2="' + (W - mr) + '" y2="' +
        y.toFixed(1) + '" stroke="var(--grid)"/>';
      svg += '<text x="' + (ml - 8) + '" y="' + (y + 3.5).toFixed(1) +
        '" text-anchor="end" fill="var(--muted)" font-family="var(--mono)" font-size="9.5">' +
        yv.toFixed(1) + "</text>";
    }
    // X-axis ticks (1-based tap numbers)
    const xTicks = [];
    if (errs.length === 1) {
      xTicks.push(0);
    } else {
      const tickCount = Math.min(6, errs.length - 1);
      for (let ti = 0; ti <= tickCount; ti++) {
        const idx = Math.round((ti * (errs.length - 1)) / tickCount);
        if (xTicks.length === 0 || xTicks[xTicks.length - 1] !== idx) xTicks.push(idx);
      }
    }
    xTicks.forEach(function (idx) {
      const tx = sx(idx);
      svg += '<line x1="' + tx.toFixed(1) + '" y1="' + (mt + ph) + '" x2="' + tx.toFixed(1) +
        '" y2="' + (mt + ph + 5) + '" stroke="var(--border-strong)"/>';
      svg += '<text x="' + tx.toFixed(1) + '" y="' + (mt + ph + 17) +
        '" text-anchor="middle" fill="var(--muted)" font-family="var(--mono)" font-size="9.5">' +
        (idx + 1) + "</text>";
    });
    svg += '<line x1="' + ml + '" y1="' + sy(1.0).toFixed(1) + '" x2="' + (W - mr) + '" y2="' +
      sy(1.0).toFixed(1) + '" stroke="var(--green)" stroke-dasharray="4 4" stroke-width="1.3"/>';
    svg += '<text x="' + (W - mr - 4) + '" y="' + (sy(1.0) - 5).toFixed(1) +
      '" text-anchor="end" fill="var(--green)" font-family="var(--mono)" font-size="9.5">' +
      "1.0 mm target</text>";
    activeBumps.forEach(function (bi) {
      const bx = sx(bi);
      svg += '<line x1="' + bx.toFixed(1) + '" y1="' + mt + '" x2="' + bx.toFixed(1) + '" y2="' +
        (mt + ph) + '" stroke="var(--red)" stroke-dasharray="3 3" stroke-width="1.4"/>';
    });
    if (poseBumps !== null) {
      errBumps.forEach(function (bi) {
        if (!bumpSet.has(bi)) {
          const bx = sx(bi);
          svg += '<line x1="' + bx.toFixed(1) + '" y1="' + mt + '" x2="' + bx.toFixed(1) +
            '" y2="' + (mt + ph) + '" stroke="var(--amber)" stroke-dasharray="2 4" ' +
            'stroke-width="1.2"/>';
        }
      });
    }
    errs.forEach(function (v, i) {
      svg += '<circle cx="' + sx(i).toFixed(1) + '" cy="' + sy(v).toFixed(1) +
        '" r="2.2" fill="var(--muted)" opacity="0.75"/>';
    });
    // Segmented rolling-5 mean: break after bump so post-bump segment starts cleanly at bump + 1
    let cur = [];
    for (let i = 0; i < rolling.length; i++) {
      cur.push(sx(i).toFixed(1) + "," + sy(rolling[i]).toFixed(1));
      if (bumpSet.has(i)) {
        if (cur.length > 1) {
          svg += '<polyline fill="none" stroke="var(--blue)" stroke-width="2.2" points="' +
            cur.join(" ") + '"/>';
        } else if (cur.length === 1) {
          svg += '<circle cx="' + sx(i).toFixed(1) + '" cy="' + sy(rolling[i]).toFixed(1) +
            '" r="2.6" fill="var(--blue)"/>';
        }
        cur = [];
      }
    }
    if (cur.length > 1) {
      svg += '<polyline fill="none" stroke="var(--blue)" stroke-width="2.2" points="' +
        cur.join(" ") + '"/>';
    } else if (cur.length === 1) {
      const lastIdx = rolling.length - 1;
      svg += '<circle cx="' + sx(lastIdx).toFixed(1) + '" cy="' + sy(rolling[lastIdx]).toFixed(1) +
        '" r="2.6" fill="var(--blue)"/>';
    }
    svg += '<text x="15" y="' + (mt + ph / 2) + '" transform="rotate(-90 15 ' +
      (mt + ph / 2) + ')" text-anchor="middle" fill="var(--muted)" font-family="var(--mono)" ' +
      'font-size="10">Touch Error (mm)</text>';
    svg += '<text x="' + (ml + pw / 2) + '" y="' + (H - 6) +
      '" text-anchor="middle" fill="var(--muted)" font-family="var(--mono)" font-size="10">' +
      "Tap Number (dots = per tap · blue = rolling-5 reset at bump + 1 · red = bump)</text>";
    svg += "</svg>";

    const nTrials = intVal(s.n_trials, errs.length);
    const uncNote = s.uncorrected_last_20_mean != null
      ? "Uncorrected: " + fmt(s.uncorrected_last_20_mean, 2) + " mm"
      : "Uncorrected: unavailable (tail coords missing)";
    const bumpLabel = poseBumps !== null
      ? "Pose-Fit Bumps (bench_fit)"
      : "Error-Jump Bumps (> " + fmt(state.csvBumpThresh, 1) + " mm)";
    const bumpNote = poseBumps !== null
      ? "Error-jump (>" + fmt(state.csvBumpThresh, 1) + " mm): " + errBumps.length +
        " · Recovery: " + recText
      : "Recovery to <1 mm: " + recText;
    const isBaked = state.csvSourceKind === "baked";
    const tapsLabel = isBaked ? "Baked CSV Taps" : "Loaded CSV Taps";
    const fileLabel = state.csvFileName || s.filename || csvBaseName(s.path) || "trials.csv";
    const sourcePill = isBaked
      ? '<span class="pill pill-repo"><i class="dot"></i>Baked Run (--csv)</span>'
      : '<span class="pill pill-repo"><i class="dot"></i>Local CSV Upload</span>';

    out.innerHTML =
      '<div class="readout-bar" style="margin:12px 0 0">' +
      '<span>Loaded CSV: <strong id="csvLoadedFileName">' + esc(fileLabel) + "</strong></span>" +
      sourcePill +
      "<span>Warmup: 10 taps · Rolling-5 resets at bump + 1</span></div>" +
      '<div class="grid-4" style="margin:14px 0">' +
      '<div class="kpi"><div class="kpi-label">' + esc(tapsLabel) + "</div>" +
      '<div class="kpi-val">' + esc(String(nTrials)) + "</div>" +
      '<div class="kpi-note">First-10 mean: ' + fmt(s.first_10_mean, 2) + " mm</div></div>" +
      '<div class="kpi"><div class="kpi-label">Last-20 Corrected</div>' +
      '<div class="kpi-val green">' + fmt(s.last_20_mean, 2) + " mm</div>" +
      '<div class="kpi-note">' + esc(uncNote) + "</div></div>" +
      '<div class="kpi"><div class="kpi-label">Same-Window Improvement</div>' +
      '<div class="kpi-val blue">' +
      (s.improvement_pct != null ? fmt(s.improvement_pct, 1) + "%" : "—") +
      "</div><div class=\"kpi-note\">Est σ ≈ " + fmt(s.fitted_noise_mm, 2) +
      " mm → jump_mm " + fmt(s.recommended_jump_mm, 1) + "</div></div>" +
      '<div class="kpi"><div class="kpi-label">' + esc(bumpLabel) +
      '</div><div class="kpi-val amber">' + activeBumps.length + "</div>" +
      '<div class="kpi-note">' + esc(bumpNote) + "</div></div></div>" +
      '<div class="svg-wrap">' + svg + "</div>";
  }

  function renderAllCharts() {
    renderResidualProof();
    renderEvolutionChart();
    renderSweepPanel();
    renderDriftPanel();
    renderOutlierPanel();
    renderNoisePanel();
    renderRealCsvSummary();
  }

  /* ---- Wire events ---- */
  document.querySelectorAll(".nav-tab").forEach(function (btn) {
    btn.addEventListener("click", function () { setView(btn.dataset.view); });
  });
  document.querySelectorAll("[data-jump-view]").forEach(function (btn) {
    btn.addEventListener("click", function () { setView(btn.dataset.jumpView); });
  });
  const themeBtn = document.getElementById("themeBtn");
  if (themeBtn) themeBtn.addEventListener("click", toggleTheme);

  // Dual-frame view switcher (5x8 maps vs 600-tap proof)
  document.querySelectorAll("[data-hm-mode]").forEach(function (btn) {
    btn.addEventListener("click", function () {
      state.heatmapMode = btn.dataset.hmMode;
      document.querySelectorAll("[data-hm-mode]").forEach(function (b) {
        b.classList.toggle("active", b.dataset.hmMode === state.heatmapMode);
      });
      renderResidualProof();
    });
  });

  // Evolution preset buttons
  document.querySelectorAll("[data-evo-preset]").forEach(function (btn) {
    btn.addEventListener("click", function () {
      const p = btn.dataset.evoPreset;
      if (p === "all") {
        state.activeMethods = new Set(METHOD_ORDER);
      } else if (p === "reset") {
        state.activeMethods = new Set(["affine_no_reset", "affine", "map"]);
      } else if (p === "map") {
        state.activeMethods = new Set(["affine", "map_wiped_on_bump", "map"]);
      }
      renderEvolutionChips();
      renderEvolutionChart();
    });
  });

  // Stress-test subtabs
  document.querySelectorAll(".subtab").forEach(function (btn) {
    btn.addEventListener("click", function () {
      state.stressTab = btn.dataset.stress;
      document.querySelectorAll(".subtab").forEach(function (b) {
        b.classList.toggle("active", b.dataset.stress === state.stressTab);
      });
      document.querySelectorAll(".stress-panel").forEach(function (p) {
        p.classList.toggle("active", p.dataset.stress === state.stressTab);
      });
    });
  });

  // Bump sweep metric toggle
  document.querySelectorAll("[data-sweep-metric]").forEach(function (btn) {
    btn.addEventListener("click", function () {
      state.sweepMetric = btn.dataset.sweepMetric;
      document.querySelectorAll("[data-sweep-metric]").forEach(function (b) {
        b.classList.toggle("active", b.dataset.sweepMetric === state.sweepMetric);
      });
      renderSweepPanel();
    });
  });

  // CSV drop zone
  const dz = document.getElementById("csvDropzone");
  const fileIn = document.getElementById("csvFileInput");
  const pickBtn = document.getElementById("csvPickBtn");
  const errBox = document.getElementById("csvErrorMsg");
  const threshIn = document.getElementById("csvBumpSlider");
  const threshVal = document.getElementById("csvBumpVal");

  function showCsvError(msg) {
    if (errBox) errBox.textContent = msg || "";
  }

  function handleCsvFile(file) {
    if (!file) return;
    const reqId = ++state.csvReadSeq;
    const reader = new FileReader();
    reader.onload = function () {
      if (reqId !== state.csvReadSeq) return;
      const text = String(reader.result || "");
      const parsed = parseTrialsCsvText(text, state.csvBumpThresh);
      if (!parsed) {
        const suffix = state.csvSummary ? " The previously loaded file remains displayed." : "";
        showCsvError("Could not parse CSV (expected an error_mm column with valid rows)." + suffix);
        return;
      }
      showCsvError("");
      state.csvPoseBumps = null;
      state.csvRawRows = text;
      state.csvFileName = file.name || "uploaded.csv";
      state.csvSourceKind = "dropped";
      state.csvSummary = parsed;
      renderRealCsvSummary();
    };
    reader.onerror = function () {
      if (reqId !== state.csvReadSeq) return;
      const suffix = state.csvSummary ? " The previously loaded file remains displayed." : "";
      showCsvError("Failed to read the selected CSV file." + suffix);
    };
    reader.readAsText(file);
  }
  if (pickBtn && fileIn) {
    pickBtn.addEventListener("click", function (e) {
      e.stopPropagation();
      fileIn.click();
    });
  }
  if (dz && fileIn) {
    dz.addEventListener("click", function () { fileIn.click(); });
    dz.addEventListener("dragover", function (e) { e.preventDefault(); dz.classList.add("drag"); });
    dz.addEventListener("dragleave", function () { dz.classList.remove("drag"); });
    dz.addEventListener("drop", function (e) {
      e.preventDefault();
      dz.classList.remove("drag");
      if (e.dataTransfer && e.dataTransfer.files[0]) handleCsvFile(e.dataTransfer.files[0]);
    });
    fileIn.addEventListener("change", function () {
      if (fileIn.files && fileIn.files[0]) handleCsvFile(fileIn.files[0]);
    });
  }
  if (threshIn && threshVal) {
    threshIn.addEventListener("input", function () {
      state.csvBumpThresh = num(threshIn.value, 2.0);
      threshVal.textContent = state.csvBumpThresh.toFixed(1) + " mm";
      if (state.csvRawRows) {
        const parsed = parseTrialsCsvText(state.csvRawRows, state.csvBumpThresh);
        if (parsed) {
          state.csvSummary = parsed;
          renderRealCsvSummary();
        }
      } else if (state.csvSummary && Array.isArray(state.csvSummary.errors)) {
        renderRealCsvSummary();
      }
    });
  }

  // Keyboard navigation: 1 = Creativity, 2 or 3 = Technical Execution, 0 = Overview, T = Theme
  document.addEventListener("keydown", function (e) {
    if (e.target && (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA")) return;
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    const k = e.key.toLowerCase();
    if (k === "1") setView("creativity");
    else if (k === "2" || k === "3") setView("execution");
    else if (k === "0" || k === "o") setView("overview");
    else if (k === "t") toggleTheme();
  });

  // Initial render
  renderOverview();
  renderEvolutionChips();
  renderHardwareEvidence();
  renderAllCharts();
})();
"""


def _safe_int(value: Any, default: int) -> int:
    if isinstance(value, bool) or value is None:
        return default
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    return round(num) if math.isfinite(num) else default


def _safe_float(value: Any, default: float) -> float:
    if isinstance(value, bool) or value is None:
        return default
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    return num if math.isfinite(num) else default


def build_html(data: dict[str, Any]) -> str:
    """Render the complete offline interactive Judging Evidence Deck HTML."""
    meta = data.get("meta") or {}
    evo = data.get("corrector_evolution") or {}
    rmap = data.get("residual_map_proof") or {}
    sim_tab = meta.get("sim_tablet") or {}
    hw_list = data.get("hardware_evidence") or []
    hw_tests = next(
        (
            _safe_int(h.get("after_val"), 0)
            for h in hw_list
            if h.get("unit") == "tests" and h.get("after_val")
        ),
        0,
    )
    hw_lat = next(
        (
            _safe_int(h.get("after_val"), 0)
            for h in hw_list
            if h.get("unit") == "ms"
            and h.get("after_val")
            and "latency" in str(h.get("id", "")).lower()
        ),
        0,
    ) or next(
        (
            _safe_int(h.get("after_val"), 0)
            for h in hw_list
            if h.get("unit") == "ms" and h.get("after_val")
        ),
        0,
    )
    lat_1080p = hw_lat or 246
    is_demo = bool(meta.get("is_demo") or meta.get("data_source") == "demo_fixture")
    seeds = _safe_int(meta.get("seeds"), 30)
    rmap_seed = _safe_int(rmap.get("seed"), 0)
    generated_at = html.escape(str(meta.get("generated_at", "")))
    pytest_count = _safe_int(meta.get("pytest_count"), 0) or hw_tests or 986
    noise_floor = _safe_float(
        meta.get("noise_floor_mm") or sim_tab.get("rayleigh_noise_floor_mm"), 0.376
    )
    bump_shift = _safe_float(rmap.get("bump_shift_mm") or evo.get("bump_shift_mm"), 6.0)
    bump_rot = _safe_float(rmap.get("bump_rot_deg") or evo.get("bump_rot_deg"), 1.5)
    rec_win = _safe_int(evo.get("recovery_window"), 5)
    evo_methods = evo.get("methods") or {}
    map_rec = _safe_float((evo_methods.get("map") or {}).get("taps_to_1mm_median"), 5.0)
    anr_rec = _safe_float(
        (evo_methods.get("affine_no_reset") or {}).get("taps_to_1mm_median"), 31.0
    )
    sim_badge_label = "Illustrative Example" if is_demo else f"{seeds}-Seed Sim"
    sim_scope_title = "Illustrative Example" if is_demo else f"{seeds}-Seed"
    sim_scope_lower = "illustrative example" if is_demo else f"{seeds}-seed"
    rmap_badge_label = "Illustrative Example" if is_demo else f"Single-Seed Sim (seed {rmap_seed})"
    footer_scope = "Illustrative demo fixtures" if is_demo else f"{seeds} seeds"
    honesty_sim_clause = (
        "<strong>Demo Fixture Mode (<code>--demo</code>):</strong> curves and simulation summary "
        "numbers below are authored <em>illustrative examples</em>, not executed benchmark "
        "evidence. Run <code>scripts/benchmark_judging.py</code> and pass <code>--in</code> to "
        "embed reproducible seeded benchmark results."
        if is_demo
        else (
            f"covers controlled multi-seed ablations on <code>SimTablet</code> ({seeds} seeds; "
            f"the 5×8 residual-map view uses single-seed <code>seed={rmap_seed}</code>); "
            "end-to-end physical-arm timing is unverified until a real hardware run is loaded. "
            "<code>bench_fit.py</code> and the offline CSV loader in Tab 3 ingest Friday's real "
            "<code>results/trials.csv</code> live at the table."
        )
    )
    safe_json = _safe_json_for_script(data)

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Self-Testing Tap-Bench — Judging Evidence Deck</title>
<style>
{CSS_BLOCK}
</style>
</head>
<body data-theme="dark">
<header class="topbar">
  <div class="topbar-inner">
    <div class="brand">
      <h1 class="brand-title">Self-Testing Tap-Bench</h1>
      <span class="brand-sub">Biotech Lab-Automation Reflex · Embodied AI Judging Deck</span>
    </div>
    <nav class="nav-tabs" role="tablist" aria-label="Judging Rubric Sections">
      <button type="button" class="nav-tab active" role="tab" aria-selected="true"
        data-view="overview">All / Overview [0]</button>
      <button type="button" class="nav-tab" role="tab" aria-selected="false"
        data-view="creativity">1 · Creativity [1]</button>
      <button type="button" class="nav-tab" role="tab" aria-selected="false"
        data-view="execution">3 · Technical Execution [2]</button>
    </nav>
    <div class="topbar-right">
      <span class="pill pill-hw" title="Directly measured on physical hardware">
        <i class="dot"></i>Measured Hardware
      </span>
      <span class="pill pill-repo"
        title="Merged and CI-verified in repository; Friday hardware run pending">
        <i class="dot"></i>Repo Verified
      </span>
      <span class="pill pill-sim" title="{html.escape(sim_badge_label)}">
        <i class="dot"></i>{html.escape(sim_badge_label)}
      </span>
      <button type="button" class="btn" id="themeBtn" title="Toggle Dark/Light theme (T)">
        Light [T]
      </button>
    </div>
  </div>
</header>

<main class="shell">

  <!-- ==================== VIEW 0: ALL / OVERVIEW ==================== -->
  <section class="view active" data-view="overview" id="view-overview">
    <div class="honesty">
      <strong>Scientific Honesty Protocol:</strong> Every claim in this deck is explicitly tagged.
      <span class="pill pill-hw" style="margin:0 4px"><i class="dot"></i>Measured Hardware</span>
      covers physical Jetson Orin Nano dual-C920 latency &amp; CPU measurements (PR #48) and
      physical 264 ppi iPad pixel pitch.
      <span class="pill pill-repo" style="margin:0 4px"><i class="dot"></i>Repo Verified</span>
      covers merged, CI-tested software ({pytest_count}+ automated pytest tests), Dobot safety cage,
      5-point Z-probe, 4-mode kiosk, cloud L4 VLM client, and NeuralCorrector (Friday physical
      table run pending).
      <span class="pill pill-sim" style="margin:0 4px">
        <i class="dot"></i>{html.escape(sim_badge_label)}
      </span>
      {honesty_sim_clause}
    </div>

    <div class="grid-4" id="overviewKpis" style="margin-bottom:22px"></div>

    <div class="grid-2" style="margin-bottom:22px">
      <article class="rubric-card">
        <div class="plate-kicker">Rubric Criterion 1</div>
        <h2 class="plate-title">Creativity — Self-Healing Precision Deck for Biotech Labs</h2>
        <p class="plate-sub">
          A <strong>384-well microplate</strong> has <strong>4.5 mm</strong> well pitch — bump a
          rack 2 mm and low-cost arms crash pipette tips, forcing labs onto €30k–€150k liquid
          handlers. We inverted calibration: a <strong>€200 consumer iPad</strong> becomes a
          <strong>0.096 mm/px digital well-plate surrogate &amp; 4-in-1 lab instrument</strong>,
          paired with dual-frame memory separating <em>"the rack shifted"</em> from
          <em>"my arm has gear nonlinearity."</em>
        </p>
        <ul>
          <li><strong>Zero-human deck metrology:</strong> 0.096 mm/px capacitive touch grades every
            tap automatically without broken tips or wasted reagents.</li>
          <li><strong>4 lab instruments, 1 locked viewport:</strong> Well-plate target surrogate,
            0.1 mm Z-bed probe (zero €5k force sensor), ChArUco board, and latency clock
            (PR #50).</li>
          <li><strong>Dual-frame memory:</strong> Fast deck-frame RLS resets on rack bumps while
            slow arm-frame 5×8 <code>ResidualMap</code> survives intact.</li>
        </ul>
        <div class="rubric-foot">
          <span class="mono" id="ovC1Stat" style="color:var(--green)">—</span>
          <button type="button" class="btn btn-green" data-jump-view="creativity">
            Explore Creativity [1] →
          </button>
        </div>
      </article>

      <article class="rubric-card">
        <div class="subcard-top">
          <div class="plate-kicker" style="margin:0">Rubric Criterion 2</div>
          <span class="pill pill-repo"><i class="dot"></i>Friday Table Demo</span>
        </div>
        <h2 class="plate-title">Live Demo — Bumped Sample-Rack Recovery at the Table</h2>
        <p class="plate-sub">
          Live physical prototype showing our <strong>Semantic Brain + Self-Calibrating
          Reflex</strong>: a Dobot Magician taps our 11" iPad digital deck surrogate, grades its
          own error online, parks safely via <strong>Safe Bump Pause</strong> (PR #60) so a judge
          can bump the deck 3–5 mm, and heals its aim live on the chart.
        </p>
        <ul>
          <li><strong>Live projector chart &amp; Safe Bump Pause:</strong>
            <code>scripts/live_chart.py</code> verifies hover height before a judge shifts the
            iPad, then plots the error spike and live recovery in the same run.</li>
          <li><strong>Semantic + sub-mm split:</strong> optional L4 <code>Qwen2.5-VL</code> selects
            semantic grab points while our &lt;1 ms online learner handles mm precision.</li>
          <li><strong>Drop-in audit:</strong> drop Friday's <code>results/trials.csv</code> into
            Fig 3.4 to audit live error and bump recovery offline in this deck.</li>
        </ul>
        <div class="rubric-foot">
          <span class="mono" style="color:var(--amber)">live_chart.py + trials.csv</span>
          <button type="button" class="btn" data-jump-view="execution">
            Open CSV Verifier [2] →
          </button>
        </div>
      </article>

      <article class="rubric-card">
        <div class="plate-kicker">Rubric Criterion 3</div>
        <h2 class="plate-title">Technical Execution — Tested, Improved &amp; Resilient</h2>
        <p class="plate-sub">
          What we systematically tested and fixed, plus how the bench handles five distinct
          task-relevant changes without manual recalibration.
        </p>
        <ul>
          <li><strong>Real edge-vision breakthrough (PR #48):</strong> Jetson dual-C920 latency cut
            from <strong>&gt;5,000 ms backlog → {lat_1080p} ms</strong> (207 ms @ 720p) and CPU
            <strong>233% → 72%</strong>.</li>
          <li><strong>{html.escape(sim_scope_title)} learning evolution:</strong> 7σ covariance
            reset cuts elapsed {rec_win}-tap &lt;1 mm recovery from ~{anr_rec:.0f} taps to
            <strong>{map_rec:.0f} taps</strong> in sim; PR #44 outlier guards block 35 mm
            glitches.</li>
          <li><strong>5 stress-tested changes:</strong> 2–12 mm bumps, continuous drift, stray
            touches, noise escalation, and zero-shot novel judge objects via L4 Qwen2.5-VL.</li>
        </ul>
        <div class="rubric-foot">
          <span class="mono" id="ovC3Stat" style="color:var(--blue)">—</span>
          <button type="button" class="btn" data-jump-view="execution">
            Explore Execution [2] →
          </button>
        </div>
      </article>

      <article class="rubric-card" id="rubricBuildInPublic">
        <div class="subcard-top">
          <div class="plate-kicker" style="margin:0">Rubric Criterion 4</div>
          <span class="pill pill-repo"><i class="dot"></i>Build in Public</span>
        </div>
        <h2 class="plate-title">Build in Public — Open Artifacts, HF Hub &amp; Live Posts</h2>
        <p class="plate-sub">
          Sharing what we built, tested, and learned openly on <strong>X / LinkedIn</strong> and
          Hugging Face during the Benelux Robotics Hackathon — crediting
          <strong>northstar</strong> and <strong>imec NL and partners</strong> with the exact
          organiser tag <code>#beneluxroboticshackhton</code>.
        </p>
        <ul>
          <li><strong>One-command public HF publish:</strong>
            <code>scripts/push_results_hf.py</code> uploads archival CSV runs, provenance cards,
            and the live static chart Space (<code>VitruvianHackathon/tap-bench-results</code>
            &amp; <code>VitruvianHackathon/tap-bench-chart</code>).</li>
          <li><strong>Reproducible open codebase:</strong> pure-stdlib core, {pytest_count}+
            automated tests, and zero-CDN offline pitch figures in GitHub.</li>
          <li><strong>Required organiser tags:</strong> <strong>northstar</strong> ·
            <strong>imec NL and partners</strong> · <code>#beneluxroboticshackhton</code>.</li>
        </ul>
        <div class="rubric-foot">
          <span class="mono" style="color:var(--amber)">#beneluxroboticshackhton</span>
          <span class="pill pill-repo"><i class="dot"></i>HF Dataset + Space Ready</span>
        </div>
      </article>
    </div>

    <section class="plate" style="margin-bottom:22px">
      <div class="plate-head">
        <div>
          <div class="plate-kicker">
            Target Applications · Built for Biotech Labs, Ready for Precision Workcells
          </div>
          <h2 class="plate-title">
            Where a €200 Self-Check Calibration Deck Unlocks Low-Cost Robotics
          </h2>
        </div>
        <div class="plate-badges">
          <span class="pill pill-repo"><i class="dot"></i>Biotech Beachhead</span>
        </div>
      </div>
      <div class="grid-3">
        <article class="subcard">
          <div class="subcard-top">
            <span class="subcard-idx">01 / PRIMARY · BIOTECH &amp; CLINICAL LABS</span>
            <span class="pill pill-repo">4.5 mm Pitch</span>
          </div>
          <h3>96 / 384-Well Pipetting &amp; Sample Prep</h3>
          <p>A 384-well microplate leaves &lt;1.5 mm tip clearance. A compact self-check tile beside
            the deck lets a €1k benchtop arm auto-level Z height (0.1 mm), heal bumped racks in
            seconds, and log daily wear before tips crash or assays cross-contaminate.</p>
          <div class="subcard-foot">
            <span>Replaces €30k–€150k liquid-handler recalibration</span>
          </div>
        </article>

        <article class="subcard">
          <div class="subcard-top">
            <span class="subcard-idx">02 / PRECISION ELECTRONICS · IMEC NL</span>
            <span class="pill pill-repo">Sub-mm Reflex</span>
          </div>
          <h3>PCB Flying-Probe QA &amp; Micro-Dispensing</h3>
          <p>SMD test pads, solder/glue dispensing, and photonics alignment suffer thermal drift
            over multi-hour runs. Dual-frame memory + backlash-aware neural correction hold
            sub-mm accuracy without stopping the line.</p>
          <div class="subcard-foot">
            <span>Zero downtime between fixture swaps</span>
          </div>
        </article>

        <article class="subcard">
          <div class="subcard-top">
            <span class="subcard-idx">03 / ROBOT LEARNING &amp; HIL QA</span>
            <span class="pill pill-repo">0 Human Labels</span>
          </div>
          <h3>Autonomous Policy Gym &amp; Touchscreen HIL QA</h3>
          <p>Evaluates VLM/VLA policies unattended at 0.096 mm/px with automatic HF audit trails,
            and doubles as a low-cost robotic hardware-in-the-loop tester for medical touch
            panels, automotive clusters, and phones.</p>
          <div class="subcard-foot">
            <span>bench_fit.py + push_results_hf.py</span>
          </div>
        </article>
      </div>
    </section>

    <section class="plate">
      <div class="plate-head">
        <div>
          <div class="plate-kicker">Interactive Sister Figures (100% Offline)</div>
          <h2 class="plate-title">Launch Companion Drafting-Plate Visuals</h2>
        </div>
        <div class="plate-badges">
          <span class="pill pill-repo"><i class="dot"></i>Zero External Assets</span>
        </div>
      </div>
      <div class="grid-2">
        <a class="sister-card" href="ipad-four-instruments.html">
          <div>
            <h4>One iPad, Four Lab Instruments</h4>
            <p>Interactive isometric explainer of the locked fullscreen kiosk: Tap Metrology,
              0.1 mm Z-Bed Probe, ChArUco Board, and ArUco Latency Clock.</p>
          </div>
          <span class="sister-arrow" aria-hidden="true">↗</span>
        </a>
        <a class="sister-card" href="tap-bench-architecture.html">
          <div>
            <h4>Self-Testing Tap-Bench Architecture</h4>
            <p>Interactive isometric bench: click to tap, press B to bump the iPad 4 mm, and watch
              live RLS recovery on the host laptop chart.</p>
          </div>
          <span class="sister-arrow" aria-hidden="true">↗</span>
        </a>
      </div>
    </section>
  </section>

  <!-- ==================== VIEW 1: CRITERION 1 — CREATIVITY ==================== -->
  <section class="view" data-view="creativity" id="view-creativity">
    <section class="thesis">
      <div class="plate-kicker">Criterion 1 · Core Creative Insight (Biotech Lab Automation)</div>
      <p class="thesis-quote">
        "A 384-well biotech microplate has <em>4.5 mm pitch</em> — bump a rack 2 mm and benchtop
        arms crash pipette tips. We inverted lab calibration: a <em>€200 consumer iPad</em> becomes
        the digital well-plate surrogate, the 0.096 mm/px metrology deck, the 0.1 mm Z-bed probe,
        the camera calibration board, and the latency clock."
      </p>
      <div class="contrast-bar">
        <div class="contrast-side">
          <span class="plate-kicker">Conventional Lab Automation &amp; Calibration</span>
          <strong>€30,000–€150,000 Liquid Handler + €20k MoCap / Specialist</strong>
          <span style="font-size:12.5px">Manual technician recalibration and halted assays whenever
            a microplate rack is knocked or deck temperature drifts.</span>
        </div>
        <div class="contrast-vs">vs.</div>
        <div class="contrast-side" style="border-color:var(--green)">
          <span class="plate-kicker" style="color:var(--green)">Self-Healing Lab Reflex Bench</span>
          <strong>€200 iPad Self-Check Deck + Closed-Loop Learner</strong>
          <span style="font-size:12.5px">0.096 mm/px automatic ground truth &amp; 0.1 mm Z-probe;
            recovers from a simulated bump in {map_rec:.0f} elapsed taps ({rec_win}-tap &lt;1 mm
            window) in {html.escape(sim_scope_lower)} tests.</span>
        </div>
      </div>
    </section>

    <section class="plate">
      <div class="plate-head">
        <div>
          <div class="plate-kicker">Fig 1.1 · Original Engineering</div>
          <h2 class="plate-title">Five Surprising Inventions Working as One Bench</h2>
          <p class="plate-sub">Every invention maps directly to merged, tested modules in
            <code>src/benelux_hack/</code>.</p>
        </div>
        <div class="plate-badges">
          <span class="pill pill-repo"><i class="dot"></i>Repo Verified</span>
        </div>
      </div>
      <div class="grid-5">
        <article class="subcard">
          <div class="subcard-top">
            <span class="subcard-idx">01 / METROLOGY</span>
            <span class="pill pill-repo">0.096 mm/px</span>
          </div>
          <h3>Self-Grading Closed Loop</h3>
          <p>The 11" iPad (2360×1640, 264 ppi) displays rotated object targets and measures exact
            capacitive landing error in mm — zero human-in-the-loop grading.</p>
          <div class="subcard-foot">
            <span>bench.py · app/server.py</span><span>PR #24, #27</span>
          </div>
        </article>

        <article class="subcard">
          <div class="subcard-top">
            <span class="subcard-idx">02 / KIOSK</span>
            <span class="pill pill-repo">4 Instruments</span>
          </div>
          <h3>One Locked Viewport = Four Lab Instruments</h3>
          <p>One fullscreen URL switched remotely by laptop scripts between Tap App, 0.1 mm Z-Bed
            Probe, Pixel-Exact ChArUco Board, and ArUco Latency Clock — zero Safari drift.</p>
          <div class="subcard-foot">
            <span>screen.py · tablet_probe.py · board.py · latency.py</span>
            <a href="ipad-four-instruments.html" class="mono">Open Figure ↗</a>
          </div>
        </article>

        <article class="subcard">
          <div class="subcard-top">
            <span class="subcard-idx">03 / MEMORY</span>
            <span class="pill pill-sim">Dual-Frame</span>
          </div>
          <h3>"World Moved" vs. "My Arm Is Crooked"</h3>
          <p><code>MapCorrector</code> splits fast tablet-frame RLS (resets on 7σ bump) from a slow
            arm-frame 5×8 <code>ResidualMap</code> indexed by arm command — so arm calibration
            survives bumps intact.</p>
          <div class="subcard-foot"><span>bench.py (MapCorrector)</span><span>PR #28</span></div>
        </article>

        <article class="subcard">
          <div class="subcard-top">
            <span class="subcard-idx">04 / SIM-TO-REAL</span>
            <span class="pill pill-sim">Sim / L4 Overnight</span>
          </div>
          <h3>Closed-Loop Real-to-Sim-to-Real Twin</h3>
          <p><code>bench_fit.py</code> fits empirical offset, rotation, scale, noise σ, and
            auto-tuned <code>jump_mm</code> from <code>trials.csv</code>, feeding our visual twin
            and PR #52 In-Context Neural Corrector (&lt;1 ms pure-NumPy CPU export).</p>
          <div class="subcard-foot">
            <span>bench_fit.py · sim_bench_view.py</span><span>PR #34, #52</span>
          </div>
        </article>

        <article class="subcard">
          <div class="subcard-top">
            <span class="subcard-idx">05 / ZERO-SHOT</span>
            <span class="pill pill-repo">Repo Verified · L4 VLM</span>
          </div>
          <h3>"Bring Any Object" Semantic / Control Split</h3>
          <p>Cloud L4 <code>Qwen2.5-VL</code> predicts a semantic grab point <code>(x, y)</code> on
            any novel judge object photo; our local online learner drives the physical stylus to
            sub-mm precision with zero retraining.</p>
          <div class="subcard-foot">
            <span>vlm_grab.py · vlm_server.py</span><span>PR #42</span>
          </div>
        </article>
      </div>
    </section>

    <section class="plate">
      <div class="plate-head">
        <div>
          <div class="plate-kicker">Fig 1.2 · Interactive Dual-Frame Memory Proof</div>
          <h2 class="plate-title">Why Indexing ResidualMap in Arm Coordinates Beats Naive Reset</h2>
          <p class="plate-sub">
            When a judge knocks the iPad {bump_shift:g} mm and {bump_rot:g}°, the tablet moved —
            the Dobot's link-length and gear nonlinearity did not. Hover any of the 40 cells to
            inspect exact mm values before and after the bump.
          </p>
        </div>
        <div class="plate-badges">
          <span class="pill pill-sim" id="corrBadge">
            <i class="dot"></i>Preserved Correlation —
          </span>
          <span class="pill pill-sim" id="rmapScopeBadge">
            <i class="dot"></i>{html.escape(rmap_badge_label)}
          </span>
        </div>
      </div>

      <div class="controls-row">
        <div class="chip-row">
          <button type="button" class="btn active" data-hm-mode="maps">
            5×8 Arm-Frame Heatmaps (Pre vs Post Bump)
          </button>
          <button type="button" class="btn" data-hm-mode="long">
            Compare MapCorrector (Kept) vs Wiped (600 Taps)
          </button>
        </div>
      </div>
      <div class="svg-wrap" id="residualProofHost"></div>
      <div class="readout-bar" id="residualReadout"></div>
    </section>

    <section class="plate">
      <div class="plate-head">
        <div>
          <div class="plate-kicker">Companion Offline Figures</div>
          <h2 class="plate-title">Explore the Bench Hardware &amp; Four-Instrument Kiosk</h2>
        </div>
      </div>
      <div class="grid-2">
        <a class="sister-card" href="ipad-four-instruments.html">
          <div>
            <h4>One iPad, Four Instruments</h4>
            <p>Interactive isometric walkthrough of all four locked-viewport modes.</p>
          </div>
          <span class="sister-arrow" aria-hidden="true">↗</span>
        </a>
        <a class="sister-card" href="tap-bench-architecture.html">
          <div>
            <h4>Interactive Isometric System Architecture</h4>
            <p>Click-to-tap and B-to-bump full hardware workbench schematic.</p>
          </div>
          <span class="sister-arrow" aria-hidden="true">↗</span>
        </a>
      </div>
    </section>
  </section>

  <!-- ==================== VIEW 2: CRITERION 3 — TECHNICAL EXECUTION ==================== -->
  <section class="view" data-view="execution" id="view-execution">

    <!-- 3.1 Interactive Learning & Recovery Curve Explorer -->
    <section class="plate">
      <div class="plate-head">
        <div>
          <div class="plate-kicker">Fig 3.1 · Corrector Ablation &amp; Evolution</div>
          <h2 class="plate-title">
            {html.escape(sim_scope_title)} Learning &amp; Bump-Recovery Explorer
          </h2>
          <p class="plate-sub">
            Click methods below to toggle live in front of judges: watch why mean-offset fails on
            rotation, why un-reset RLS drags for ~{anr_rec:.0f} elapsed taps, and how 7σ covariance
            reset + dual-frame memory complete a {rec_win}-tap &lt;1 mm recovery window in
            {map_rec:.0f} elapsed taps (down to the {noise_floor:.2f} mm noise floor in
            {html.escape(sim_scope_lower)} runs).
          </p>
        </div>
        <div class="plate-badges">
          <span class="pill pill-sim">
            <i class="dot"></i>{html.escape(sim_scope_title)} Median + IQR
          </span>
        </div>
      </div>

      <div class="controls-row">
        <div class="chip-row" id="evoChips"></div>
        <div class="chip-row">
          <button type="button" class="btn" data-evo-preset="all">Show All 6</button>
          <button type="button" class="btn" data-evo-preset="reset">Reset Ablation</button>
          <button type="button" class="btn" data-evo-preset="map">Map vs Affine</button>
        </div>
      </div>

      <div class="svg-wrap" id="evoChartHost"></div>
      <div class="readout-bar" id="evoReadout">
        <span>Move cursor across the chart to inspect exact per-tap median &amp; IQR values.</span>
      </div>

      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Corrector Method</th>
              <th>Start (0–9)</th>
              <th>Pre-Bump</th>
              <th>Bump Peak</th>
              <th>Elapsed Taps to {rec_win}-Tap &lt;1 mm (Med [IQR])</th>
              <th>Recovery %</th>
              <th>Final 20 (mm)</th>
            </tr>
          </thead>
          <tbody id="evoTableBody"></tbody>
        </table>
      </div>

      <article class="subcard" id="neuralCorrectorNote" style="margin-top:14px">
        <div class="subcard-top">
          <span class="subcard-idx">
            OVERNIGHT L4 LEARNED TRACK · NEURALCORRECTOR (PR #52 · 7 RUNS)
          </span>
          <div class="plate-badges">
            <span class="pill pill-sim"><i class="dot"></i>Sim / L4 Overnight</span>
            <span class="pill pill-repo"><i class="dot"></i>Hardware Pending --csv Bake</span>
          </div>
        </div>
        <h3>In-Context NeuralCorrector (4-Layer Pre-LN Transformer, 0.97 ms Pure-NumPy CPU)</h3>
        <p>
          <code>benelux_hack.neural_corrector.NeuralCorrector</code> adapts zero-shot from the last
          <code>K = 16</code> taps using our overnight L4 champion (<code>d_model = 160</code>,
          <code>4 layers</code>, <code>846k</code> params, <code>results/neural_best.npz</code>),
          trained across domain-randomized deck pose, nonlinear arm fields,
          <strong>directional gear backlash (0–0.8 mm)</strong>, bumps, and stray glitches — with
          the same <code>OutlierGate</code> (<code>25 mm</code>) and <code>15 mm</code> step clamp.
          Across <strong>3 validation/selection suites</strong> (50 episodes each, seeds
          <code>10000..10049</code> disjoint from training), it achieved
          <strong>0.7445 mm composite</strong> (<strong>−42.4%</strong> vs
          <code>MapCorrector</code> 1.2935 mm), <strong>0.9648 mm / 1.67 taps</strong> on
          <code>nonlinear_backlash</code> (<strong>−54% error, 9.6× faster</strong> than
          <code>map</code>'s 16.05 taps), and <strong>0.6397 mm / 1.34 taps</strong> under 3%
          50 mm outliers — running in <strong>0.97 ms/tap</strong> on laptop CPU (speed backup:
          0.7453 mm @ 0.49 ms).
          Kept separate from the pure-stdlib 6-method curve above; physical Dobot A/B numbers await
          Friday's real <code>--csv</code> bake.
        </p>
        <div class="subcard-foot">
          <span>src/benelux_hack/neural_corrector.py · results/overnight_report.md</span>
          <span>Sim benchmark strictly separated from physical hardware</span>
        </div>
      </article>
    </section>

    <!-- 3.2 Real Hardware Breakthrough + Engineering Evidence -->
    <section class="plate">
      <div class="plate-head">
        <div>
          <div class="plate-kicker">Fig 3.2 · What We Tested &amp; Improved</div>
          <h2 class="plate-title">Measured Hardware Breakthrough: Jetson Dual-Camera Latency</h2>
          <p class="plate-sub">
            Measured end-to-end on our physical Jetson Orin Nano (WendyOS) + dual Logitech C920s
            using the iPad ArUco latency clock (<code>scripts/camera_latency.py</code>, PR #48).
          </p>
        </div>
        <div class="plate-badges">
          <span class="pill pill-hw"><i class="dot"></i>Measured Hardware · PR #48</span>
        </div>
      </div>

      <div class="bar-list">
        <div class="bar-item">
          <div class="bar-lbl">Before: ffmpeg default pipe (1080p)
            <small>7.7 fps/cam · 233% laptop CPU · growing backlog</small>
          </div>
          <div class="bar-track">
            <div class="bar-fill" style="width:100%;background:var(--red)"></div>
          </div>
          <div class="bar-val" style="color:var(--red)">&gt;5,000 ms</div>
        </div>

        <div class="bar-item">
          <div class="bar-lbl">Intermediate: ffmpeg no-probe fallback (1080p)
            <small>10 fps/cam · p90 530–590 ms</small>
          </div>
          <div class="bar-track">
            <div class="bar-fill" style="width:18%;background:var(--amber)"></div>
          </div>
          <div class="bar-val">445–495 ms</div>
        </div>

        <div class="bar-item">
          <div class="bar-lbl">After: H.264 AUD splitter + PyAV (1080p)
            <small>10–11 fps/cam (15 single) · 72% laptop CPU · p90 300 ms</small>
          </div>
          <div class="bar-track">
            <div class="bar-fill" style="width:9.8%;background:var(--blue)"></div>
          </div>
          <div class="bar-val" style="color:var(--blue)">{lat_1080p} ms</div>
        </div>

        <div class="bar-item">
          <div class="bar-lbl">After: H.264 AUD splitter + PyAV (720p live)
            <small>16–17 fps/cam · 72% laptop CPU · p90 260–275 ms</small>
          </div>
          <div class="bar-track">
            <div class="bar-fill" style="width:8.2%;background:var(--green)"></div>
          </div>
          <div class="bar-val" style="color:var(--green)">207 ms</div>
        </div>
      </div>

      <div class="readout-bar" style="margin-bottom:18px">
        <span><strong>Root Cause:</strong> <code>ffmpeg</code> buffered 5 MB / 5 s ahead before
          decoding, and a 1080p <code>bgr24</code> pipe saturated Windows at ~8 fps so the backlog
          never drained.</span>
        <span><strong>Fix:</strong> Split H.264 stream at AUD NAL
          (<code>00 00 01 09</code>) + in-process PyAV decode (2–6 ms/frame), converting only the
          newest frame to BGR.</span>
      </div>

      <div class="grid-3" id="hwEvidenceGrid"></div>
    </section>

    <!-- 3.3 5-Change Stress-Test Matrix -->
    <section class="plate">
      <div class="plate-head">
        <div>
          <div class="plate-kicker">Fig 3.3 · Handling Task-Relevant Change</div>
          <h2 class="plate-title">Five Stress-Tested Disturbances &amp; Adaptation Matrix</h2>
          <p class="plate-sub">
            Switch tabs to inspect measured resilience across physical bumps, thermal drift,
            capacitive glitches, hardware noise escalation, and zero-shot task/setup changes.
          </p>
        </div>
        <div class="plate-badges">
          <span class="pill pill-sim">
            <i class="dot"></i>{html.escape(sim_scope_title)} Stress Suite
          </span>
        </div>
      </div>

      <div class="subtabs" role="tablist">
        <button type="button" class="subtab active" data-stress="bump">
          1 · Physical Bump (2–12 mm)
        </button>
        <button type="button" class="subtab" data-stress="drift">
          2 · Continuous Drift
        </button>
        <button type="button" class="subtab" data-stress="outlier">
          3 · Stray Touch Glitch (PR #44)
        </button>
        <button type="button" class="subtab" data-stress="noise">
          4 · Noise &amp; Auto-Tuned jump_mm
        </button>
        <button type="button" class="subtab" data-stress="setup">
          5 · Task, Object &amp; Setup Changes
        </button>
      </div>

      <!-- Stress 1: Bump Severity Sweep -->
      <div class="stress-panel active" data-stress="bump">
        <div class="controls-row">
          <div class="mono" style="font-size:12px">
            Sudden table/tablet displacement sweep from 2 mm / 0.5° up to extreme 12 mm / 3.0°:
          </div>
          <div class="chip-row">
            <button type="button" class="btn active" data-sweep-metric="final">
              Final Mean Error (mm)
            </button>
            <button type="button" class="btn" data-sweep-metric="taps">
              Elapsed Taps to &lt;1 mm Recovery
            </button>
          </div>
        </div>
        <div class="svg-wrap" id="sweepChartHost"></div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Bump Severity</th>
                <th>No Correction</th>
                <th>Mean Offset</th>
                <th>Affine + Reset (taps)</th>
                <th>MapCorrector (taps)</th>
                <th>Map Recovery %</th>
              </tr>
            </thead>
            <tbody id="sweepTableBody"></tbody>
          </table>
        </div>
      </div>

      <!-- Stress 2: Continuous Drift -->
      <div class="stress-panel" data-stress="drift">
        <div class="svg-wrap" id="driftChartHost"></div>
        <div class="grid-4" id="driftCards" style="margin-top:14px"></div>
      </div>

      <!-- Stress 3: Outlier Hardening -->
      <div class="stress-panel" data-stress="outlier">
        <div class="svg-wrap" id="outlierChartHost"></div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Configuration</th>
                <th>Clean Mean</th>
                <th>Clean p95</th>
                <th>Clean Max</th>
                <th>Next Tap After Glitch</th>
                <th>Glitches Rejected</th>
              </tr>
            </thead>
            <tbody id="outlierTableBody"></tbody>
          </table>
        </div>
      </div>

      <!-- Stress 4: Noise Auto-Tuning & bench_fit -->
      <div class="stress-panel" data-stress="noise">
        <div class="svg-wrap" id="noiseChartHost"></div>
        <div class="table-wrap" id="noiseTableWrap"></div>
        <div class="grid-4" id="benchFitCard" style="margin-top:14px"></div>
      </div>

      <!-- Stress 5: Task, Object, Lighting & Setup Changes -->
      <div class="stress-panel" data-stress="setup">
        <div class="grid-2">
          <article class="subcard">
            <div class="subcard-top">
              <span class="subcard-idx">TASK VARIATION</span>
              <span class="pill pill-repo">Repo Verified · PR #33 / #51</span>
            </div>
            <h3>Random 0–360° Rotations, Scenes &amp; Lighting</h3>
            <p>Five top-down objects with uniform scaling, non-repeating sequence, randomized
              orientations, table-top textures, and directional lighting glow prevent the learner
              from memorizing fixed screen coordinates.</p>
            <div class="subcard-foot"><span>app/server.py · app/static/index.html</span></div>
          </article>

          <article class="subcard">
            <div class="subcard-top">
              <span class="subcard-idx">NOVEL OBJECTS</span>
              <span class="pill pill-repo">Repo Verified · PR #42</span>
            </div>
            <h3>Zero-Shot Judge Objects via Cloud L4 VLM</h3>
            <p>Drop a photo of any unseen object to <code>scripts/vlm_server.py</code> (Qwen2.5-VL
              on GCP L4): returns normalized <code>(x, y)</code> grab point + reasoning while local
              RLS handles physical execution accuracy.</p>
            <div class="subcard-foot"><span>vlm_grab.py · scripts/vlm_predict.py</span></div>
          </article>

          <article class="subcard">
            <div class="subcard-top">
              <span class="subcard-idx">NEW TABLE / STYLUS HEIGHT</span>
              <span class="pill pill-repo">Repo Verified · PR #49</span>
            </div>
            <h3>5-Point Capacitive Z-Bed Levelling Probe</h3>
            <p>Unknown stylus length or uneven venue table? Coarse 0.5 mm + fine 0.1 mm capacitive
              probing across centre + 4 inset corners fits the glass plane and warns if tilt
              exceeds 1° or residual exceeds 0.3 mm.</p>
            <div class="subcard-foot"><span>tablet_probe.py · scripts/tablet_probe.py</span></div>
          </article>

          <article class="subcard">
            <div class="subcard-top">
              <span class="subcard-idx">CAMERA REPOSITIONING</span>
              <span class="pill pill-repo">Repo Verified · PR #47 / #50</span>
            </div>
            <h3>Self-Posing Dual C920 Field View</h3>
            <p>Move a camera mount at the venue? Each C920 re-estimates its 6-DoF pose live from
              the iPad's locked fullscreen ChArUco board, flags camera drift in mm, and locks pose
              during tapping.</p>
            <div class="subcard-foot"><span>camera_scene.py · scripts/camera_view.py</span></div>
          </article>
        </div>
      </div>
    </section>

    <!-- 3.4 Friday Real-Hardware CSV Drop Zone -->
    <section class="plate">
      <div class="plate-head">
        <div>
          <div class="plate-kicker">Fig 3.4 · Live Friday Table Verification</div>
          <h2 class="plate-title">Load Tap-Bench CSV (<code>results/trials.csv</code>)</h2>
          <p class="plate-sub">
            100% client-side pure JS — drag and drop Friday's Dobot + iPad
            <code>trials.csv</code> (or any tap-bench CSV) to compute before/after error,
            same-window improvement %, and bump recovery right in this deck.
          </p>
        </div>
        <div class="plate-badges">
          <span class="pill pill-repo"><i class="dot"></i>Offline Browser Parser</span>
        </div>
      </div>

      <div class="controls-row">
        <div class="dropzone" id="csvDropzone" style="flex:1;min-width:260px">
          <strong>Drop <code>results/trials.csv</code> here or choose a file</strong>
          <small>Expects LOG_COLUMNS: trial_id, target_x_mm, target_y_mm, command_x_mm,
            command_y_mm, touch_x_mm, touch_y_mm, error_mm, time</small>
          <div style="margin-top:10px">
            <button type="button" class="btn" id="csvPickBtn">Choose CSV File…</button>
          </div>
          <input type="file" id="csvFileInput" accept=".csv,text/csv" hidden>
        </div>
        <div class="subcard" style="min-width:210px">
          <div class="kpi-label">Error-Jump Bump Marker Threshold</div>
          <input type="range" id="csvBumpSlider" min="1.0" max="10.0" step="0.5" value="2.0"
            aria-label="Error-jump bump marker threshold in millimetres">
          <div class="mono" style="font-size:12px;color:var(--strong)">
            Jump &gt; <span id="csvBumpVal">2.0 mm</span> above rolling-5 (10-tap warmup)
          </div>
        </div>
      </div>

      <div id="csvErrorMsg" class="mono" role="alert"
        style="color:var(--red);font-size:12px;margin-top:8px"></div>
      <div id="realCsvResult"></div>
    </section>

  </section>
</main>

<footer class="footer">
  <span>Self-Testing Tap-Bench · Benelux Robotics Hackathon (Embodied AI)</span>
  <span>
    Generated {generated_at} · {html.escape(footer_scope)} · {pytest_count}+ tests · 100% offline
  </span>
  <span>Shortcuts: [0] Overview · [1] Creativity · [2] Execution · [T] Theme</span>
</footer>

<script>
window.__BENCH_DATA__ = {safe_json};
{JS_BLOCK}
</script>
</body>
</html>
"""


def _load_benchmark_data(args: argparse.Namespace) -> dict[str, Any]:
    """Resolve benchmark data from --demo, --run-bench, --in JSON, or default fallback."""
    if args.demo:
        return demo_benchmark_data()

    if args.run_bench:
        sys.path.insert(0, str(REPO_ROOT / "src"))
        from benelux_hack.judging_bench import run_all_benchmarks  # type: ignore[import-not-found]

        return dict(run_all_benchmarks())

    # If the caller explicitly passed --in, fail fast on missing/unreadable files rather than
    # silently overwriting --out with default benchmark runs.
    if args.input is not None:
        in_path = Path(args.input)
        if not in_path.is_file():
            raise FileNotFoundError(f"Requested benchmark JSON not found: {in_path}")
        return dict(json.loads(in_path.read_text(encoding="utf-8")))

    # When --in was omitted, prefer the default report on disk or run judging_bench directly.
    if DEFAULT_INPUT.is_file():
        return dict(json.loads(DEFAULT_INPUT.read_text(encoding="utf-8")))

    try:
        sys.path.insert(0, str(REPO_ROOT / "src"))
        from benelux_hack.judging_bench import run_all_benchmarks  # type: ignore[import-not-found]

        return dict(run_all_benchmarks())
    except ImportError as exc:
        raise FileNotFoundError(
            f"Benchmark JSON not found at {DEFAULT_INPUT} and benelux_hack.judging_bench is not "
            "available. Pass --demo to build with built-in illustrative fixtures."
        ) from exc


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the offline Judging Evidence Deck HTML from benchmark JSON."
    )
    parser.add_argument(
        "--in",
        dest="input",
        type=Path,
        default=None,
        help=f"Input benchmark JSON path (default when omitted: {DEFAULT_INPUT})",
    )
    parser.add_argument(
        "--out",
        dest="output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Output offline HTML path (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Build with self-contained realistic demo data (no benchmark JSON needed).",
    )
    parser.add_argument(
        "--run-bench",
        action="store_true",
        help="Run benelux_hack.judging_bench.run_all_benchmarks() directly.",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="Optional real results/trials.csv to bake into real_csv_summary.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    data = _load_benchmark_data(args)
    if args.csv is not None:
        data = dict(data)
        data["real_csv_summary"] = summarize_trials_csv(args.csv)

    rendered = build_html(data)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(rendered, encoding="utf-8")
    print(f"Wrote judging showcase ({len(rendered):,} bytes) -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
