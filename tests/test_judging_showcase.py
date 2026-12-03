"""Tests for the offline Judging Evidence Deck HTML generator."""

from __future__ import annotations

import copy
import csv
import importlib.util
import json
import re
from pathlib import Path

import pytest

SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "build_judging_showcase.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("build_judging_showcase", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MOD = _load_module()


def _extract_embedded_json(html_text: str) -> dict:
    match = re.search(r"window\.__BENCH_DATA__\s*=\s*(\{.*?\});\n", html_text, re.DOTALL)
    assert match is not None, "Expected window.__BENCH_DATA__ JSON payload in HTML"
    # Reverse the HTML-safe script escape sequence <\/ back to </ before JSON decode.
    raw = match.group(1).replace("<\\/", "</").replace("<\\!--", "<!--")
    return json.loads(raw)


def test_build_html_contains_all_sections_and_is_strictly_offline():
    data = MOD.demo_benchmark_data()
    html_text = MOD.build_html(data)

    assert html_text.startswith("<!doctype html>")
    assert "</html>" in html_text

    # Strictly offline: zero external http:// or https:// dependencies or links.
    assert "http://" not in html_text.lower()
    assert "https://" not in html_text.lower()
    assert "fonts.googleapis" not in html_text.lower()
    assert "cdn." not in html_text.lower()

    # Required rubric tabs, interactive visual sections, and offline sister links.
    for marker in (
        'data-view="overview"',
        'data-view="creativity"',
        'data-view="execution"',
        "ipad-four-instruments.html",
        "tap-bench-architecture.html",
        "residualProofHost",
        "evoChartHost",
        "hwEvidenceGrid",
        "sweepChartHost",
        "driftChartHost",
        "outlierChartHost",
        "noiseChartHost",
        "csvDropzone",
        "Measured Hardware",
        "PR #48",
    ):
        assert marker in html_text, f"Missing expected section/marker: {marker}"

    parsed = _extract_embedded_json(html_text)
    assert parsed["meta"]["seeds"] == 30
    assert parsed["real_csv_summary"] is None


def test_build_html_escapes_script_injection_and_non_finite_floats():
    data = copy.deepcopy(MOD.demo_benchmark_data())
    payload = "</script><script>alert('xss')</script><!--comment-->\u2028\u2029"
    data["hardware_evidence"][0]["title"] = payload
    data["corrector_evolution"]["methods"]["none"]["taps_to_1mm_median"] = float("nan")
    data["corrector_evolution"]["methods"]["none"]["post_bump_peak"] = float("inf")

    html_text = MOD.build_html(data)

    # Exactly one closing </script> tag should exist (the real one at the end of the page).
    assert html_text.lower().count("</script>") == 1
    assert "</script><script>alert" not in html_text
    assert "\u2028" not in html_text
    assert "\u2029" not in html_text

    parsed = _extract_embedded_json(html_text)
    assert parsed["hardware_evidence"][0]["title"] == payload
    assert parsed["corrector_evolution"]["methods"]["none"]["taps_to_1mm_median"] is None
    assert parsed["corrector_evolution"]["methods"]["none"]["post_bump_peak"] is None


def test_build_html_with_populated_real_csv_summary():
    data = copy.deepcopy(MOD.demo_benchmark_data())
    data["real_csv_summary"] = {
        "n_trials": 45,
        "first_10_mean": 3.42,
        "last_20_mean": 0.58,
        "uncorrected_last_20_mean": 4.15,
        "improvement_pct": 86.0,
        "fitted_noise_mm": 0.34,
        "recommended_jump_mm": 2.2,
        "bumps": [22],
        "errors": [3.9, 2.5, 1.2, 0.6, 0.5] * 9,
    }

    html_text = MOD.build_html(data)
    parsed = _extract_embedded_json(html_text)
    assert parsed["real_csv_summary"]["n_trials"] == 45
    assert parsed["real_csv_summary"]["improvement_pct"] == 86.0
    assert parsed["real_csv_summary"]["bumps"] == [22]


def test_summarize_trials_csv_computes_metrics_and_detects_bump(tmp_path: Path):
    csv_path = tmp_path / "trials.csv"
    rows = []
    # 15 calm taps (~0.5 mm), bump at index 15 (4.8 mm), then 14 calm taps (~0.45 mm).
    for i in range(30):
        err = 4.8 if i == 15 else (2.4 if i < 3 else 0.45)
        rows.append(
            {
                "trial_id": i + 1,
                "target_x_mm": 220.0,
                "target_y_mm": 0.0,
                "command_x_mm": 216.0,
                "command_y_mm": 2.0,
                "touch_x_mm": 220.0 + err,
                "touch_y_mm": 0.0,
                "error_mm": err,
                "time": 1700000000.0 + i,
            }
        )
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = MOD.summarize_trials_csv(csv_path, bump_threshold_mm=2.0)
    assert summary["n_trials"] == 30
    assert summary["bumps"] == [15]
    assert summary["last_20_mean"] < summary["first_10_mean"]
    assert summary["uncorrected_last_20_mean"] is not None
    assert summary["improvement_pct"] is not None and summary["improvement_pct"] > 70.0
    assert len(summary["errors"]) == 30


def test_cli_smoke_demo_and_json_input(tmp_path: Path):
    out_demo = tmp_path / "demo_showcase.html"
    rc = MOD.main(["--demo", "--out", str(out_demo)])
    assert rc == 0
    assert out_demo.is_file()
    demo_html = out_demo.read_text(encoding="utf-8")
    assert "Self-Testing Tap-Bench" in demo_html
    assert "http://" not in demo_html.lower()

    # Now test reading an explicit JSON input + explicit CSV summary injection.
    in_json = tmp_path / "judging_benchmark.json"
    in_json.write_text(json.dumps(MOD.demo_benchmark_data()), encoding="utf-8")
    csv_path = tmp_path / "real_trials.csv"
    csv_path.write_text(
        "trial_id,target_x_mm,target_y_mm,command_x_mm,command_y_mm,"
        "touch_x_mm,touch_y_mm,error_mm,time\n"
        "1,220,0,216,0,220.4,0,0.4,1000.0\n"
        "2,220,0,216,0,220.5,0,0.5,1001.0\n",
        encoding="utf-8",
    )
    out_real = tmp_path / "real_showcase.html"
    rc2 = MOD.main(["--in", str(in_json), "--csv", str(csv_path), "--out", str(out_real)])
    assert rc2 == 0
    parsed = _extract_embedded_json(out_real.read_text(encoding="utf-8"))
    assert parsed["real_csv_summary"]["n_trials"] == 2
    assert parsed["real_csv_summary"]["last_20_mean"] == pytest.approx(0.45, abs=1e-3)


def test_build_html_supports_real_judging_bench_schema_variant():
    """Verify compatibility with judging_bench.py's nested schema (noise_sweep, outlier methods)."""
    data = copy.deepcopy(MOD.demo_benchmark_data())
    data["meta"] = {
        "seeds": 30,
        "generated_at": "2026-12-03T18:23:53+0100",
        "sim_tablet": {"rayleigh_noise_floor_mm": 0.376},
    }
    data["outlier_hardening"] = {
        "trials": 150,
        "outlier_mm": 35.0,
        "outlier_taps": [25, 45],
        "methods": {
            "unguarded_map": data["outlier_hardening"]["unguarded_map"],
            "guarded_map": data["outlier_hardening"]["guarded_map"],
        },
    }
    data["noise_autotuning"] = {
        "sigmas": [0.3, 0.8],
        "noise_sweep": [
            {
                "sigma_mm": 0.3,
                "recommended_jump_mm": 2.0,
                "fixed_false_resets_mean": 2.4,
                "auto_false_resets_mean": 2.4,
                "fixed_steady_mean_mm": 0.51,
                "auto_steady_mean_mm": 0.51,
            },
            {
                "sigma_mm": 0.8,
                "recommended_jump_mm": 5.2,
                "fixed_false_resets_mean": 67.1,
                "auto_false_resets_mean": 0.87,
                "fixed_steady_mean_mm": 2.07,
                "auto_steady_mean_mm": 1.27,
            },
        ],
        "bench_fit_recovery": data["noise_autotuning"]["bench_fit_recovery"],
    }
    data["hardware_evidence"][0]["improvement_label"] = "20.3x lower latency"
    data["hardware_evidence"][0]["source"] = "measured_hardware"

    html_text = MOD.build_html(data)
    assert "http://" not in html_text.lower()
    assert "0.38 mm noise floor" in html_text
    parsed = _extract_embedded_json(html_text)
    assert parsed["noise_autotuning"]["noise_sweep"][1]["fixed_false_resets_mean"] == 67.1
