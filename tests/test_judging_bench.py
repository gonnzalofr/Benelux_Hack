"""Tests for the pure-stdlib judging benchmark & stress-test suite."""

from __future__ import annotations

import importlib.util
import json
import random
from pathlib import Path

import pytest

from benelux_hack.bench import (
    DEFAULT_MAX_CORRECTION_MM,
    DEFAULT_MAX_OUTLIER_MM,
    AffineCorrector,
    MapCorrector,
    ResidualMap,
    TrialLog,
    run_trial,
)
from benelux_hack.bench_sim import CENTRE_MM, SimTablet, nominal_frame
from benelux_hack.judging_bench import (
    HARDWARE_EVIDENCE,
    RECOVERY_WINDOW,
    _taps_to_recover,
    capture_residual_map_proof,
    run_all_benchmarks,
    run_bump_severity_sweep,
    run_continuous_drift,
    run_corrector_evolution,
    run_long_horizon,
    run_noise_autotuning,
    run_outlier_hardening,
    summarize_real_csv,
)

CLI_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "benchmark_judging.py"


def _load_cli_module():
    spec = importlib.util.spec_from_file_location("benchmark_judging", CLI_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_corrector_evolution_is_deterministic_and_shows_expected_hierarchy():
    res_a = run_corrector_evolution(seeds=3, trials=140, bump_at=70)
    res_b = run_corrector_evolution(seeds=3, trials=140, bump_at=70)
    assert res_a == res_b

    expected = ["none", "offset", "affine_no_reset", "affine", "map_wiped_on_bump", "map"]
    assert res_a["method_order"] == expected
    methods = res_a["methods"]
    for name in expected:
        entry = methods[name]
        assert len(entry["curve_median"]) == 140
        assert len(entry["curve_p25"]) == 140
        assert len(entry["curve_p75"]) == 140
        assert 0.0 <= entry["recovery_rate_pct"] <= 100.0

    # Covariance reset beats no-reset dramatically on bump recovery speed.
    assert methods["affine"]["taps_to_1mm_median"] is not None
    assert methods["affine_no_reset"]["taps_to_1mm_median"] is not None
    assert (
        methods["affine"]["taps_to_1mm_median"] < methods["affine_no_reset"]["taps_to_1mm_median"]
    )

    # Full arm-frame map beats baseline, offset, and affine on final accuracy.
    assert methods["map"]["recovery_rate_pct"] == 100.0
    assert methods["map"]["final_mean"] < methods["affine"]["final_mean"]
    assert methods["affine"]["final_mean"] < methods["offset"]["final_mean"]
    assert methods["offset"]["final_mean"] < methods["none"]["final_mean"]


def test_long_horizon_proves_arm_frame_map_and_bump_preservation():
    res = run_long_horizon(seeds=3, trials=300, bump_at=150, window=50)
    assert res["trials"] == 300
    assert res["bump_at"] == 150
    assert res["window"] == 50
    assert [w["label"] for w in res["windows"]] == [
        "0-49",
        "50-99",
        "100-149",
        "150-199",
        "200-249",
        "250-299",
    ]
    assert res["map_final_100"] < res["affine_final_100"]
    assert res["map_vs_affine_gain_pct"] > 5.0
    # Keeping the arm-frame map beats wiping it immediately after the bump.
    assert res["post_bump_50"]["map_mean"] < res["post_bump_50"]["map_wiped_mean"]


def test_bump_severity_sweep_covers_all_four_levels_with_default_guards():
    res = run_bump_severity_sweep(seeds=2, trials=120, bump_at=60)
    assert res["default_max_correction_mm"] == DEFAULT_MAX_CORRECTION_MM
    assert res["default_max_outlier_mm"] == DEFAULT_MAX_OUTLIER_MM
    assert [(lvl["shift_mm"], lvl["rot_deg"]) for lvl in res["levels"]] == [
        (2.0, 0.5),
        (4.0, 1.0),
        (8.0, 2.0),
        (12.0, 3.0),
    ]
    for lvl in res["levels"]:
        assert set(lvl["methods"]) == {"none", "offset", "affine", "map"}
        for stats in lvl["methods"].values():
            assert set(stats) == {
                "post_peak",
                "final_mean",
                "taps_to_1mm_median",
                "recovery_rate_pct",
            }
    # At 4 mm / 1 deg and 8 mm / 2 deg, map beats baseline and offset decisively.
    for idx in (1, 2):
        ms = res["levels"][idx]["methods"]
        assert ms["map"]["recovery_rate_pct"] == 100.0
        assert ms["map"]["final_mean"] < ms["offset"]["final_mean"] < ms["none"]["final_mean"]


def test_continuous_drift_affine_and_map_track_translation_and_rotation():
    res = run_continuous_drift(seeds=3, trials=120, drift_mm_per_tap=0.04, drift_deg_per_tap=0.012)
    assert res["total_shift_mm"] == pytest.approx(4.8)
    assert res["total_rot_deg"] == pytest.approx(1.44)
    methods = res["methods"]
    for name in ("none", "offset", "affine", "map"):
        assert len(methods[name]["curve_median"]) == 120
    assert methods["map"]["final_20"] < methods["offset"]["final_20"]
    assert methods["affine"]["final_20"] < methods["offset"]["final_20"]
    assert methods["offset"]["final_20"] < methods["none"]["final_20"]


def test_outlier_hardening_guards_prevent_stray_touch_corruption():
    res = run_outlier_hardening(seeds=3, trials=150, outlier_rate=0.05, outlier_mm=35.0)
    assert res["outlier_taps"] == [25, 45, 65, 85, 105, 125]
    guarded = res["guarded_map"]
    unguarded = res["unguarded_map"]
    assert res["methods"]["guarded_map"] == guarded
    assert res["methods"]["unguarded_map"] == unguarded

    assert guarded["outliers_rejected_mean"] == pytest.approx(6.0)
    assert unguarded["outliers_rejected_mean"] == pytest.approx(0.0)
    assert guarded["post_outlier_next_tap_mean"] < 1.5
    assert unguarded["post_outlier_next_tap_mean"] > 10.0
    assert guarded["clean_mean"] < unguarded["clean_mean"] / 2.0
    assert guarded["clean_p95"] < unguarded["clean_p95"] / 3.0


def test_noise_autotuning_cuts_false_resets_and_recovers_sim_config():
    res = run_noise_autotuning(seeds=3, trials=120, bump_at=60)
    assert [row["sigma_mm"] for row in res["sigmas"]] == [0.3, 0.5, 0.8, 1.2]
    by_sigma = {row["sigma_mm"]: row for row in res["sigmas"]}

    high = by_sigma[1.2]
    assert high["recommended_jump_mm"] > high["fixed_jump_mm"]
    assert high["tuned_jump_false_resets"] < high["fixed_jump_false_resets"] / 5.0
    assert high["tuned_jump_mean"] < high["fixed_jump_mean"]

    bf = res["bench_fit_recovery"]
    assert bf["bump_detection_rate_pct"] == 100.0
    assert bf["offset_mae_mm"] < 0.3
    assert bf["rotation_mae_deg"] < 0.3
    assert bf["noise_mae_mm"] < 0.1


def test_residual_map_proof_preserves_5x8_field_across_bump():
    res = capture_residual_map_proof(seed=0, pre_taps=250, post_taps=40)
    assert res["nx"] == 5
    assert res["ny"] == 8
    for key in ("true_field_mag_mm", "learned_pre_bump_mag_mm", "learned_post_bump_mag_mm"):
        grid = res[key]
        assert len(grid) == 5
        assert all(len(row) == 8 for row in grid)

    assert res["preserved_correlation"] > 0.90
    assert res["pre_bump_fit_rms_mm"] < res["true_field_rms_mm"]
    assert res["post_bump_fit_rms_mm"] < res["true_field_rms_mm"]


def test_hardware_evidence_schema_and_real_csv_summary(tmp_path):
    assert len(HARDWARE_EVIDENCE) >= 6
    for entry in HARDWARE_EVIDENCE:
        assert entry["source"] in {"measured_hardware", "repo_verified"}
        assert (
            entry["pr"]
            and entry["title"]
            and entry["after"]
            and entry["category"]
            and entry["improvement"]
        )

    assert summarize_real_csv(None) is None

    # Generate a realistic logged run with a mid-run bump and summarize it.
    csv_path = tmp_path / "trials.csv"
    frame = nominal_frame()
    w, h = frame.size_px
    tablet = SimTablet(seed=2, nonlinearity_mm=0.0, noise_mm=0.3)
    corrector = MapCorrector(AffineCorrector(centre=CENTRE_MM), ResidualMap(*frame.bounds_mm()))
    rng = random.Random(42)

    with TrialLog(csv_path) as log:
        for t in range(80):
            if t == 40:
                tablet.bump(4.0, 1.0)
            target = frame.to_mm((rng.uniform(100, w - 100), rng.uniform(100, h - 100)))
            run_trial(t, target, corrector, lambda c: frame.to_mm(tablet.tap(c)), log)

    summary = summarize_real_csv(csv_path)
    assert summary is not None
    assert summary["n_trials"] == 80
    assert len(summary["errors"]) == 80
    assert summary["last_20_mean"] < summary["uncorrected_last_20_mean"]
    assert summary["improvement_pct"] > 50.0
    assert summary["fitted_noise_mm"] is not None
    assert summary["recommended_jump_mm"] is not None
    assert any(abs(b - 40) <= 2 for b in summary["bumps"])

    # Tiny 2-row CSV still summarizes errors cleanly even when fit_sim_config cannot fit.
    tiny = tmp_path / "tiny.csv"
    with TrialLog(tiny) as log:
        log.write(0, (220.0, 0.0), (220.0, 0.0), (223.0, 4.0), at=1.0)
        log.write(1, (225.0, 5.0), (222.0, 1.0), (225.0, 5.0), at=2.0)
    tiny_summary = summarize_real_csv(tiny)
    assert tiny_summary is not None
    assert tiny_summary["n_trials"] == 2
    assert tiny_summary["fitted_noise_mm"] is None
    assert tiny_summary["bumps"] == []


def test_run_all_benchmarks_and_cli_round_trip(tmp_path, capsys):
    cli = _load_cli_module()
    out_path = tmp_path / "judging_benchmark.json"
    rc = cli.main(["--seeds", "2", "--out", str(out_path)])
    assert rc == 0
    assert out_path.exists()

    stdout = capsys.readouterr().out
    assert "Corrector Evolution" in stdout
    assert "Outlier Hardening" in stdout

    data = json.loads(out_path.read_text(encoding="utf-8"))
    expected_keys = {
        "meta",
        "corrector_evolution",
        "long_horizon",
        "bump_severity_sweep",
        "continuous_drift",
        "outlier_hardening",
        "noise_autotuning",
        "residual_map_proof",
        "hardware_evidence",
        "real_csv_summary",
    }
    assert set(data) == expected_keys
    assert data["meta"]["seeds"] == 2
    assert data["real_csv_summary"] is None

    # Direct API call matches contract too.
    direct = run_all_benchmarks(seeds=1)
    assert set(direct) == expected_keys


def test_validation_errors():
    with pytest.raises(ValueError, match="seeds"):
        run_corrector_evolution(seeds=0)
    with pytest.raises(ValueError, match="bump_at"):
        run_corrector_evolution(seeds=1, trials=50, bump_at=48)
    with pytest.raises(ValueError, match="outlier_rate"):
        run_outlier_hardening(seeds=1, outlier_rate=1.5)
    with pytest.raises(ValueError, match="window"):
        run_long_horizon(seeds=1, window=0)


def test_map_wiped_ablation_matches_map_strictly_before_bump():
    """Kept and wiped maps must share identical pre-bump training history."""
    # Direct unit test: a non-bump covariance reset must NOT wipe the ablation map.
    from benelux_hack.judging_bench import _MapWipedOnBumpCorrector

    frame = nominal_frame()
    inner = MapCorrector(AffineCorrector(centre=CENTRE_MM), ResidualMap(*frame.bounds_mm()))
    ablation = _MapWipedOnBumpCorrector(inner)
    # Seed a non-zero learned cell and trigger a covariance reset without arming a bump wipe.
    inner.map.values[0] = [0.75, -0.5]
    inner.base.taps_since_reset = 15
    ablation.update((220.0, 0.0), (225.0, 0.0))  # > jump_mm -> covariance reset
    assert inner.map.values[0] != [0.0, 0.0], "Non-bump covariance reset wiped ResidualMap"

    lh = run_long_horizon(seeds=10, trials=200, bump_at=100, window=50)
    for win in lh["windows"]:
        if win["end"] < 100:
            assert win["map_mean"] == win["map_wiped_mean"], (
                f"Pre-bump window {win['label']} diverged: "
                f"map={win['map_mean']} vs wiped={win['map_wiped_mean']}"
            )

    evo = run_corrector_evolution(seeds=10, trials=140, bump_at=70)
    m_kept = evo["methods"]["map"]
    m_wiped = evo["methods"]["map_wiped_on_bump"]
    assert m_kept["start_mean"] == m_wiped["start_mean"]
    assert m_kept["pre_bump_mean"] == m_wiped["pre_bump_mean"]
    assert m_kept["curve_median"][:70] == m_wiped["curve_median"][:70]


def test_taps_to_recover_reports_elapsed_window_end_not_start():
    """Qualifying 5-tap window starting at offset 1 completes at elapsed tap 5."""
    errs = [0.2, 0.2, 5.0, 0.2, 0.2, 0.2, 0.2, 0.2]
    assert _taps_to_recover(errs, bump_at=2, threshold_mm=1.0, window=5) == 5

    evo = run_corrector_evolution(seeds=2, trials=140, bump_at=70)
    m_map = evo["methods"]["map"]
    assert m_map["taps_to_1mm_median"] is not None
    assert "recovery_window_start_median" in m_map
    assert m_map["recovery_window_start_median"] is not None
    assert m_map["taps_to_1mm_median"] == pytest.approx(
        m_map["recovery_window_start_median"] + (RECOVERY_WINDOW - 1), abs=0.1
    )


def test_noise_autotuning_reports_no_bump_false_resets_and_bump_detection():
    """Noise sweep must separate paired no-bump false resets from bump detection & recovery."""
    res = run_noise_autotuning(seeds=2, trials=120, bump_at=60)
    for row in res["sigmas"]:
        for key in (
            "fixed_no_bump_false_resets",
            "tuned_no_bump_false_resets",
            "fixed_bump_detection_rate_pct",
            "tuned_bump_detection_rate_pct",
            "fixed_bump_detection_latency_median",
            "tuned_bump_detection_latency_median",
            "fixed_post_bump_20_mean",
            "tuned_post_bump_20_mean",
            "fixed_reset_offsets",
            "tuned_reset_offsets",
        ):
            assert key in row, f"Missing noise autotuning key: {key}"
        assert len(row["fixed_reset_offsets"]) == 2
        assert len(row["tuned_reset_offsets"]) == 2


def test_summarize_real_csv_rejects_non_finite_coords_and_aligns_bumps(tmp_path):
    """Non-finite coordinates must be skipped (strict JSON) and bumps must align with errors."""
    # Part A: finite error_mm with NaN command coordinate must not emit NaN into summary/JSON.
    nan_csv = tmp_path / "nan_coords.csv"
    nan_csv.write_text(
        "trial_id,target_x_mm,target_y_mm,command_x_mm,command_y_mm,"
        "touch_x_mm,touch_y_mm,error_mm,time\n"
        "0,220,0,216,0,220.4,0,0.4,1.0\n"
        "1,220,0,NaN,0,220.5,0,0.5,2.0\n"
        "2,220,0,216,0,220.3,0,0.3,3.0\n",
        encoding="utf-8",
    )
    nan_summary = summarize_real_csv(nan_csv)
    assert nan_summary is not None
    assert nan_summary["n_trials"] == 2
    json.dumps(nan_summary, allow_nan=False)

    # Part B: valid-coordinate rows with NaN error_mm before a bump must not shift bump indices.
    aligned_csv = tmp_path / "aligned_bumps.csv"
    frame = nominal_frame()
    w, h = frame.size_px
    tablet = SimTablet(seed=2, nonlinearity_mm=0.0, noise_mm=0.25)
    corrector = MapCorrector(AffineCorrector(centre=CENTRE_MM), ResidualMap(*frame.bounds_mm()))
    rng = random.Random(42)

    raw_rows: list[str] = [
        "trial_id,target_x_mm,target_y_mm,command_x_mm,command_y_mm,"
        "touch_x_mm,touch_y_mm,error_mm,time"
    ]
    tmp_log = tmp_path / "raw_sim.csv"
    with TrialLog(tmp_log) as log:
        for t in range(60):
            if t == 30:
                tablet.bump(5.0, 1.0)
            target = frame.to_mm((rng.uniform(100, w - 100), rng.uniform(100, h - 100)))
            run_trial(t, target, corrector, lambda c: frame.to_mm(tablet.tap(c)), log)

    sim_lines = tmp_log.read_text(encoding="utf-8").splitlines()[1:]
    # Insert 3 valid-coordinate rows with NaN error_mm BEFORE the bump (around row 10).
    bad_rows = [
        "900,220.0,0.0,218.0,1.0,220.0,0.0,NaN,10.1",
        "901,225.0,5.0,223.0,6.0,225.0,5.0,NaN,10.2",
        "902,215.0,-5.0,213.0,-4.0,215.0,-5.0,NaN,10.3",
    ]
    raw_rows.extend(sim_lines[:10])
    raw_rows.extend(bad_rows)
    raw_rows.extend(sim_lines[10:])
    aligned_csv.write_text("\n".join(raw_rows) + "\n", encoding="utf-8")

    summary = summarize_real_csv(aligned_csv)
    assert summary is not None
    assert summary["n_trials"] == 60
    assert summary["bumps"], "Expected bump to be detected"
    bump_idx = summary["bumps"][0]
    assert bump_idx == 30, f"Expected bump aligned at error index 30, got {bump_idx}"
    assert summary["errors"][bump_idx] > 2.5


def test_benchmark_cli_formats_negative_improvement_with_single_sign():
    """Negative error improvements must not render as double-minus ('--100.0%')."""
    cli = _load_cli_module()
    report = run_all_benchmarks(seeds=1)
    report["long_horizon"]["map_vs_affine_gain_pct"] = -12.5
    report["long_horizon"]["post_bump_50"]["map_vs_wiped_gain_pct"] = -4.2
    report["real_csv_summary"] = {
        "n_trials": 20,
        "first_10_mean": 1.5,
        "last_20_mean": 2.0,
        "uncorrected_last_20_mean": 1.0,
        "improvement_pct": -100.0,
        "fitted_noise_mm": 0.3,
        "recommended_jump_mm": 2.0,
        "bumps": [],
        "errors": [2.0] * 20,
    }
    text = cli.format_report(report)
    assert "--" not in text
    assert "+100.0%" in text
    assert "+12.5%" in text
    assert "+4.2%" in text
