"""Run the multi-seed Technical Execution benchmark suite and write judging JSON.

Examples:
    python scripts/benchmark_judging.py --seeds 30 --out results/judging_benchmark.json
    python scripts/benchmark_judging.py --quick
    python scripts/benchmark_judging.py --seeds 30 --real-csv results/trials.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from benelux_hack import config  # noqa: E402
from benelux_hack.judging_bench import run_all_benchmarks  # noqa: E402

DEFAULT_OUT = config.REPO_ROOT / "results" / "judging_benchmark.json"


def _fmt_opt(value: float | int | None, digits: int = 1) -> str:
    if value is None:
        return "never"
    if isinstance(value, int):
        return str(value)
    return f"{value:.{digits}f}"


def _fmt_err_delta(gain_pct: float) -> str:
    """Format an error-reduction percentage with a single sign (negative = lower error)."""
    delta = -float(gain_pct)
    if abs(delta) < 0.05:
        return "0.0%"
    return f"{delta:+.1f}%"


def format_report(report: dict[str, Any]) -> str:
    """Format a concise, ASCII-safe terminal summary of every benchmark suite."""
    lines: list[str] = []
    meta = report["meta"]
    lines.append(
        f"=== Technical Execution Benchmark ({meta['seeds']} seeds, {meta['elapsed_sec']:.2f}s) ==="
    )
    lines.append(
        f"Noise floor (Rayleigh, sigma={meta['sim_tablet']['default_noise_mm']} mm): "
        f"{meta['sim_tablet']['rayleigh_noise_floor_mm']:.3f} mm | "
        f"Guards: clamp={meta['guards']['max_correction_mm']} mm, "
        f"outlier={meta['guards']['max_outlier_mm']} mm"
    )

    # 1. Corrector evolution
    evo = report["corrector_evolution"]
    rec_win = evo.get("recovery_window", 5)
    lines.append(
        f"\n1. Corrector Evolution ({evo['trials']} taps, bump {evo['bump_shift_mm']} mm / "
        f"{evo['bump_rot_deg']} deg @ tap {evo['bump_at']}; elapsed taps to {rec_win}-tap <1 mm)"
    )
    lines.append(
        f"  {'method':<18} {'start':>7} {'pre':>7} {'peak':>7} {'final':>7} "
        f"{'elapsed<1mm (p25-p75)':>22} {'rec%':>6}"
    )
    for name in evo["method_order"]:
        m = evo["methods"][name]
        if m["taps_to_1mm_median"] is None:
            rec_str = "never"
        else:
            rec_str = (
                f"{m['taps_to_1mm_median']:.1f} "
                f"({m['taps_to_1mm_p25']:.1f}-{m['taps_to_1mm_p75']:.1f})"
            )
        lines.append(
            f"  {name:<18} {m['start_mean']:>7.3f} {m['pre_bump_mean']:>7.3f} "
            f"{m['post_bump_peak']:>7.3f} {m['final_mean']:>7.3f} "
            f"{rec_str:>22} {m['recovery_rate_pct']:>5.1f}%"
        )

    # 2. Long horizon
    lh = report["long_horizon"]
    pb = lh["post_bump_50"]
    lines.append(f"\n2. Long Horizon ({lh['trials']} taps, bump @ tap {lh['bump_at']})")
    lines.append(
        f"  Final 100 taps: affine={lh['affine_final_100']:.3f} mm, "
        f"map={lh['map_final_100']:.3f} mm, map_wiped={lh['map_wiped_final_100']:.3f} mm "
        f"(map vs affine: {_fmt_err_delta(lh['map_vs_affine_gain_pct'])})"
    )
    lines.append(
        f"  Post-bump 50 taps: affine={pb['affine_mean']:.3f} mm, "
        f"map_wiped={pb['map_wiped_mean']:.3f} mm, map={pb['map_mean']:.3f} mm "
        f"(keeping map vs wiping: {_fmt_err_delta(pb['map_vs_wiped_gain_pct'])})"
    )

    # 3. Bump severity sweep
    bs = report["bump_severity_sweep"]
    lines.append(f"\n3. Bump Severity Sweep ({bs['trials']} taps, bump @ tap {bs['bump_at']})")
    lines.append(
        f"  {'severity':<18} {'none fin':>9} {'off fin':>9} {'aff fin':>9} "
        f"{'map fin':>9} {'map taps':>9} {'map rec%':>9}"
    )
    for lvl in bs["levels"]:
        ms = lvl["methods"]
        lines.append(
            f"  {lvl['label']:<18} {ms['none']['final_mean']:>9.3f} "
            f"{ms['offset']['final_mean']:>9.3f} {ms['affine']['final_mean']:>9.3f} "
            f"{ms['map']['final_mean']:>9.3f} "
            f"{_fmt_opt(ms['map']['taps_to_1mm_median']):>9} "
            f"{ms['map']['recovery_rate_pct']:>8.1f}%"
        )

    # 4. Continuous drift
    dr = report["continuous_drift"]
    lines.append(
        f"\n4. Continuous Drift ({dr['trials']} taps, "
        f"total {dr['total_shift_mm']} mm + {dr['total_rot_deg']} deg)"
    )
    for name in dr["method_order"]:
        m = dr["methods"][name]
        lines.append(
            f"  {name:<10} mean={m['mean_all']:.3f} mm  "
            f"final20={m['final_20']:.3f} mm  peak={m['max_err']:.3f} mm"
        )

    # 5. Outlier hardening
    oh = report["outlier_hardening"]
    lines.append(
        f"\n5. Outlier Hardening (PR #44: {oh['n_outliers']} stray {oh['outlier_mm']} mm touches)"
    )
    for name in oh["method_order"]:
        m = oh["methods"][name]
        lines.append(
            f"  {name:<15} clean_mean={m['clean_mean']:.3f} mm  "
            f"p95={m['clean_p95']:.3f} mm  next_tap={m['post_outlier_next_tap_mean']:.3f} mm  "
            f"rejected={m['outliers_rejected_mean']:.2f}/{oh['n_outliers']}"
        )

    # 6. Noise autotuning + bench_fit
    na = report["noise_autotuning"]
    lines.append(
        f"\n6. Noise Autotuning ({na['trials']} taps, paired no-bump + bump @ tap {na['bump_at']})"
    )
    lines.append(
        f"  {'sigma':>5} {'rec_j':>5} {'fix_nb':>6} {'auto_nb':>7} "
        f"{'fix_err':>7} {'auto_err':>8} {'auto_det':>9} {'auto_lat':>8} {'auto_pb20':>9}"
    )
    for row in na["sigmas"]:
        det_pct = row.get("tuned_bump_detection_rate_pct")
        det_str = f"{det_pct:.0f}%" if det_pct is not None else "n/a"
        lat_str = _fmt_opt(row.get("tuned_bump_detection_latency_median"))
        pb20_str = _fmt_opt(row.get("tuned_post_bump_20_mean"), 3)
        lines.append(
            f"  {row['sigma_mm']:>5.1f} {row['recommended_jump_mm']:>5.1f} "
            f"{row.get('fixed_no_bump_false_resets', row['fixed_jump_false_resets']):>6.2f} "
            f"{row.get('tuned_no_bump_false_resets', row['tuned_jump_false_resets']):>7.2f} "
            f"{row['fixed_jump_mean']:>7.3f} {row['tuned_jump_mean']:>8.3f} "
            f"{det_str:>9} {lat_str:>8} {pb20_str:>9}"
        )
    bf = na["bench_fit_recovery"]
    lines.append(
        f"  bench_fit recovery ({bf['trials']} taps, bump @ {bf['bump_at']}): "
        f"offset MAE={bf['offset_mae_mm']:.3f} mm, rot MAE={bf['rotation_mae_deg']:.3f} deg, "
        f"noise MAE={bf['noise_mae_mm']:.3f} mm, bump det={bf['bump_detection_rate_pct']:.1f}%"
    )

    # 7. Residual map proof
    rm = report["residual_map_proof"]
    lines.append(
        f"\n7. Arm-Frame ResidualMap Proof ({rm['nx']}x{rm['ny']} grid, "
        f"bump {rm['bump_shift_mm']} mm / {rm['bump_rot_deg']} deg)"
    )
    lines.append(
        f"  true_rms={rm['true_field_rms_mm']:.3f} mm  "
        f"pre_fit_rms={rm['pre_bump_fit_rms_mm']:.3f} mm  "
        f"post_fit_rms={rm['post_bump_fit_rms_mm']:.3f} mm  "
        f"preserved_corr={rm['preserved_correlation']:.4f}  "
        f"true_corr={rm['pre_vs_true_correlation']:.4f} -> {rm['post_vs_true_correlation']:.4f}"
    )

    # 8. Hardware evidence & optional real CSV
    lines.append(
        f"\n8. Verified Hardware & Engineering Evidence: {len(report['hardware_evidence'])}"
    )
    if report["real_csv_summary"] is not None:
        rc = report["real_csv_summary"]
        lines.append(
            f"  Real CSV ({rc['n_trials']} trials): first10={rc['first_10_mean']:.3f} mm, "
            f"last20={rc['last_20_mean']:.3f} mm vs "
            f"uncorrected={rc['uncorrected_last_20_mean']:.3f} mm "
            f"({_fmt_err_delta(rc['improvement_pct'])}), "
            f"noise={_fmt_opt(rc['fitted_noise_mm'], 3)} mm, bumps={rc['bumps']}"
        )

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, default=30, help="number of random seeds per suite")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="fast smoke run (overrides --seeds to 5)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help="output JSON path (default: results/judging_benchmark.json)",
    )
    parser.add_argument(
        "--real-csv",
        type=Path,
        default=None,
        help="optional path to a real results/trials.csv to summarize",
    )
    args = parser.parse_args(argv)
    seeds = 5 if args.quick else args.seeds
    if seeds < 1:
        parser.error("--seeds must be >= 1")

    report = run_all_benchmarks(seeds=seeds, real_csv=args.real_csv)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    print(format_report(report))
    print(f"\nWrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
