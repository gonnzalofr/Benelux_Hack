"""Tests for the offline Judging Evidence Deck HTML generator."""

from __future__ import annotations

import copy
import csv
import importlib.util
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from benelux_hack.judging_bench import run_all_benchmarks, run_noise_autotuning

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


def test_summarize_trials_csv_pairs_target_and_coord_rows_in_tail(tmp_path: Path):
    """Tail uncorrected comparison must use the exact same trial rows as last_20_mean."""
    csv_path = tmp_path / "mismatched_tail.csv"
    lines = [
        "trial_id,target_x_mm,target_y_mm,command_x_mm,command_y_mm,"
        "touch_x_mm,touch_y_mm,error_mm,time"
    ]
    for i in range(20):
        lines.append(f"{i},220,0,216,0,220.4,0,0.4,{1000 + i}")
    # Row 21 has valid error_mm but blank coordinates -> selected 20-row tail lacks coordinates.
    lines.append("20,220,0,,,220.5,0,0.5,1020")
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    summary = MOD.summarize_trials_csv(csv_path)
    assert summary["n_trials"] == 21
    assert summary["uncorrected_last_20_mean"] is None
    assert summary["improvement_pct"] is None


def test_demo_labels_illustrative_real_uses_report_seeds_and_single_seed_heatmap():
    """Demo mode is marked illustrative, real mode uses report seeds, heatmap is single-seed."""
    demo_html = MOD.build_html(MOD.demo_benchmark_data())
    assert "Illustrative Example" in demo_html
    assert "30-Seed Sim" not in demo_html
    assert "30-Seed Learning" not in demo_html
    assert "245 ms" not in demo_html
    assert "246 ms" in demo_html
    # Heatmap correlation pill must not be styled as hardware evidence (pill-hw).
    assert 'class="pill pill-hw" id="corrBadge"' not in demo_html
    assert "Single-Seed Sim" in demo_html or "Illustrative Example" in demo_html
    # Keyboard-accessible native button for CSV picker (not a click-only div).
    assert 'id="csvPickBtn"' in demo_html

    real_5 = run_all_benchmarks(seeds=2)
    real_5["meta"]["seeds"] = 5
    real_html = MOD.build_html(real_5)
    assert "5-Seed" in real_html
    assert "30-Seed" not in real_html
    assert "30-seed" not in real_html
    assert 'class="pill pill-hw" id="corrBadge"' not in real_html
    assert "Single-Seed Sim" in real_html
    assert "245 ms" not in real_html


def test_cli_fails_when_explicit_input_report_is_missing(tmp_path: Path):
    """Explicit --in pointing to a missing report must fail and leave --out untouched."""
    out_path = tmp_path / "existing.html"
    out_path.write_text("KEEP_ORIGINAL", encoding="utf-8")
    missing_in = tmp_path / "missing_report.json"

    with pytest.raises(FileNotFoundError, match="missing_report.json"):
        MOD.main(["--in", str(missing_in), "--out", str(out_path)])

    assert out_path.read_text(encoding="utf-8") == "KEEP_ORIGINAL"


def _extract_inline_script(html_text: str) -> str:
    match = re.search(r"<script>\n(.*?)\n</script>", html_text, re.DOTALL)
    assert match is not None
    return match.group(1)


def test_js_runtime_xss_csv_edge_cases_bump_consistency_and_noise_schema(tmp_path: Path):
    """Execute generated JS in Node to verify XSS safety, CSV parsing, bumps, and noise chart."""
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")

    # Build a deck from REAL run_noise_autotuning() schema + XSS payload in report fields
    # + baked pose-fit real_csv_summary with flat error_mm and a pose-fit bump at index 10.
    data = run_all_benchmarks(seeds=2)
    data["noise_autotuning"] = run_noise_autotuning(seeds=2, trials=100, bump_at=50)
    data["noise_autotuning"]["bench_fit_recovery"]["seeds"] = '<img src=x onerror="window.__XSS=1">'
    data["long_horizon"]["bump_at"] = '<svg onload="window.__XSS=3">'
    data["corrector_evolution"]["bump_at"] = "<script>window.__XSS=4</script>"
    data["continuous_drift"]["trials"] = '<img src=y onerror="window.__XSS=5">'
    data["real_csv_summary"] = {
        "n_trials": 20,
        "first_10_mean": 0.4,
        "last_20_mean": 0.4,
        "uncorrected_last_20_mean": 4.0,
        "improvement_pct": 90.0,
        "fitted_noise_mm": 0.3,
        "recommended_jump_mm": 2.0,
        "bumps": [10],
        "bump_detector": "pose_fit",
        "errors": [0.4] * 20,
    }

    html_text = MOD.build_html(data)
    script_src = _extract_inline_script(html_text)
    harness = tmp_path / "harness.mjs"
    harness.write_text(
        r"""
import fs from "node:fs";
import vm from "node:vm";

function makeEl(id = "") {
  return {
    id,
    innerHTML: "",
    textContent: "",
    value: "2.0",
    dataset: {},
    style: {},
    attrs: {},
    listeners: {},
    classList: { toggle() {}, add() {}, remove() {} },
    setAttribute(k, v) { this.attrs[k] = String(v); },
    getAttribute(k) { return this.attrs[k] ?? null; },
    addEventListener(ev, fn) { (this.listeners[ev] ||= []).push(fn); },
    querySelectorAll() { return []; },
    getBoundingClientRect() { return { left: 0, width: 100 }; },
    click() {},
  };
}

const byId = {};
const ids = [
  "overviewKpis", "ovC1Stat", "ovC3Stat", "corrBadge", "rmapScopeBadge",
  "residualProofHost", "residualReadout", "evoChips", "evoChartHost",
  "evoReadout", "evoTableBody", "hwEvidenceGrid", "sweepChartHost",
  "sweepTableBody", "driftChartHost", "driftCards", "outlierChartHost",
  "outlierTableBody", "noiseChartHost", "benchFitCard", "realCsvResult",
  "csvDropzone", "csvFileInput", "csvPickBtn", "csvBumpSlider", "csvBumpVal",
  "csvErrorMsg", "themeBtn",
];
for (const id of ids) byId[id] = makeEl(id);

const readers = [];
class FakeFileReader {
  readAsText(file) {
    this._file = file;
    readers.push(this);
  }
}

const sandbox = {
  window: { scrollTo() {} },
  document: {
    body: makeEl("body"),
    getElementById(id) { return byId[id] || null; },
    querySelectorAll() { return []; },
    addEventListener() {},
  },
  FileReader: FakeFileReader,
  Number, String, Array, Set, Object, Math, JSON, Error, console,
};
sandbox.window.document = sandbox.document;

const code = fs.readFileSync(process.argv[2], "utf8");
vm.runInNewContext(code, sandbox);

const checks = {};

// 1. XSS check across all rendered containers
const allRendered = [
  byId.overviewKpis.innerHTML,
  byId.residualProofHost.innerHTML,
  byId.evoChartHost.innerHTML,
  byId.driftChartHost.innerHTML,
  byId.noiseChartHost.innerHTML,
  byId.benchFitCard.innerHTML,
  byId.realCsvResult.innerHTML,
].join("\n");
checks.no_xss_img = !allRendered.includes("<img");
checks.no_xss_onload = !allRendered.includes("onload=");
checks.no_xss_script = !allRendered.includes("<script>");

// 2. Real noise_autotuning() schema rendered in noiseChartHost
checks.noise_has_sigma_03 = byId.noiseChartHost.innerHTML.includes("σ=0.3");
checks.noise_has_sigma_12 = byId.noiseChartHost.innerHTML.includes("σ=1.2");
checks.noise_has_bars = byId.noiseChartHost.innerHTML.includes("<rect");

// 3. Initial baked pose-fit bump preserved after moving slider away and back to 2.0
const initialCsvHtml = byId.realCsvResult.innerHTML;
checks.initial_has_pose_bump = initialCsvHtml.includes("Pose-fit") || initialCsvHtml.includes("1");
byId.csvBumpSlider.value = "3.5";
for (const fn of byId.csvBumpSlider.listeners.input || []) fn();
byId.csvBumpSlider.value = "2.0";
for (const fn of byId.csvBumpSlider.listeners.input || []) fn();
const afterSliderCsvHtml = byId.realCsvResult.innerHTML;
checks.slider_roundtrip_matches_initial = initialCsvHtml === afterSliderCsvHtml;

// 4. Test CSV upload: blank error_mm rejected, numeric 0 kept, blank coords not zeroed,
//    paired tail check, two-bump recovery stops at next bump, and failed import preserves state.
const csvGood = [
  "trial_id,target_x_mm,target_y_mm,command_x_mm,command_y_mm,touch_x_mm,touch_y_mm,error_mm,time",
  "1,220,0,216,0,220.0,0,0,1000",
  "2,220,0,216,0,220.4,0,,1001",
  "3,220,0,,0,220.5,0,0.5,1002",
].join("\n");

byId.csvFileInput.files = [{ name: "good.csv", text: csvGood }];
for (const fn of byId.csvFileInput.listeners.change || []) fn();
const rGood = readers.pop();
rGood.result = csvGood;
rGood.onload();
checks.blank_err_skipped_zero_kept = byId.realCsvResult.innerHTML.includes(">2<");
checks.blank_coord_not_zeroed = !byId.realCsvResult.innerHTML.includes("Uncorrected: 2");

// Failed CSV upload must keep previous valid summary intact and show an error message.
const prevValidHtml = byId.realCsvResult.innerHTML;
byId.csvFileInput.files = [{ name: "bad.csv" }];
for (const fn of byId.csvFileInput.listeners.change || []) fn();
const rBad = readers.pop();
rBad.result = "foo,bar\n1,2\n";
rBad.onload();
checks.bad_csv_preserves_summary = byId.realCsvResult.innerHTML === prevValidHtml;
checks.bad_csv_shows_error = byId.csvErrorMsg.textContent.length > 0;
// Slider after failed CSV must still reparse the previous valid CSV, not the failed file.
byId.csvBumpSlider.value = "2.5";
for (const fn of byId.csvBumpSlider.listeners.input || []) fn();
checks.bad_csv_slider_still_uses_prev = byId.realCsvResult.innerHTML.includes(">2<");

// Stale FileReader race: select A then B; B finishes first, A finishes later -> B wins.
const csvA = [
  "trial_id,target_x_mm,target_y_mm,command_x_mm,command_y_mm,touch_x_mm,touch_y_mm,error_mm,time",
  "1,220,0,216,0,220.4,0,0.4,1000",
].join("\n");
const csvB = [
  "trial_id,target_x_mm,target_y_mm,command_x_mm,command_y_mm,touch_x_mm,touch_y_mm,error_mm,time",
  "1,220,0,216,0,220.4,0,0.4,1000",
  "2,220,0,216,0,220.5,0,0.5,1001",
  "3,220,0,216,0,220.6,0,0.6,1002",
  "4,220,0,216,0,220.7,0,0.7,1003",
].join("\n");
byId.csvFileInput.files = [{ name: "A.csv" }];
for (const fn of byId.csvFileInput.listeners.change || []) fn();
const rA = readers.pop();
byId.csvFileInput.files = [{ name: "B.csv" }];
for (const fn of byId.csvFileInput.listeners.change || []) fn();
const rB = readers.pop();
rB.result = csvB;
rB.onload();
rA.result = csvA;
rA.onload();
checks.stale_reader_ignored = byId.realCsvResult.innerHTML.includes(">4<");

// Paired tail check in JS: 21 rows where row 21 lacks coordinates -> uncorrected unavailable.
const tailLines = [
  "trial_id,target_x_mm,target_y_mm,command_x_mm,command_y_mm,touch_x_mm,touch_y_mm,error_mm,time",
];
for (let i = 0; i < 20; i++) tailLines.push(`${i},220,0,216,0,220.4,0,0.4,${1000 + i}`);
tailLines.push("20,220,0,,,220.5,0,0.5,1020");
byId.csvFileInput.files = [{ name: "tail.csv" }];
for (const fn of byId.csvFileInput.listeners.change || []) fn();
const rTail = readers.pop();
rTail.result = tailLines.join("\n");
rTail.onload();
checks.js_paired_tail_missing_coord =
  byId.realCsvResult.innerHTML.includes("unavailable");

// Two-bump CSV (with 10-tap warmup matching chart/index.html) where first post-bump segment
// stays >1 mm and second post-bump segment drops <1 mm.
const twoBumpLines = [
  "trial_id,target_x_mm,target_y_mm,command_x_mm,command_y_mm,touch_x_mm,touch_y_mm,error_mm,time",
];
const errsTwo = [
  0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4,
  4.5,
  2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0,
  6.0,
  0.3, 0.3, 0.3, 0.3,
];
errsTwo.forEach((e, i) => {
  twoBumpLines.push(`${i},220,0,216,0,${(220 + e).toFixed(1)},0,${e},${1000 + i}`);
});
byId.csvFileInput.files = [{ name: "two_bump.csv" }];
for (const fn of byId.csvFileInput.listeners.change || []) fn();
const rTwo = readers.pop();
rTwo.result = twoBumpLines.join("\n");
rTwo.onload();
checks.stops_recovery_at_next_bump =
  byId.realCsvResult.innerHTML.includes("not recovered before next bump");
checks.displays_dropped_filename =
  byId.realCsvResult.innerHTML.includes("two_bump.csv");
checks.honest_dropped_label =
  byId.realCsvResult.innerHTML.includes("Loaded CSV Taps") &&
  !byId.realCsvResult.innerHTML.includes("Real Taps Logged");
checks.csv_svg_has_axis_labels =
  byId.realCsvResult.innerHTML.includes("Touch Error (mm)") &&
  byId.realCsvResult.innerHTML.includes("Tap Number");

// Warmup=10 check + rolling-5 reset at bump + 1: early spike at tap 4 must NOT trigger a bump;
// bump at tap 12 (6.0 mm) followed immediately by 0.4 mm at tap 13 must recover in 1 tap (not
// poisoned by the 6.0 mm bump spike!).
const warmupLines = [
  "trial_id,target_x_mm,target_y_mm,command_x_mm,command_y_mm,touch_x_mm,touch_y_mm,error_mm,time",
];
const errsWarmup = [
  0.4, 0.4, 0.4, 0.4, 5.5, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4,
  6.0,
  0.4, 0.4, 0.4,
];
errsWarmup.forEach((e, i) => {
  warmupLines.push(`${i},220,0,216,0,${(220 + e).toFixed(1)},0,${e},${1000 + i}`);
});
byId.csvFileInput.files = [{ name: "warmup_reset.csv" }];
for (const fn of byId.csvFileInput.listeners.change || []) fn();
const rWarmup = readers.pop();
rWarmup.result = warmupLines.join("\n");
rWarmup.onload();
checks.warmup_ignores_early_spike_and_recovers_in_1_tap =
  byId.realCsvResult.innerHTML.includes("Recovery to &lt;1 mm: 1 tap") &&
  byId.realCsvResult.innerHTML.includes('<div class="kpi-val amber">1</div>');

console.log(JSON.stringify(checks));
""",
        encoding="utf-8",
    )
    script_file = tmp_path / "deck.js"
    script_file.write_text(script_src, encoding="utf-8")

    proc = subprocess.run(
        [node, str(harness), str(script_file)],
        check=True,
        capture_output=True,
        text=True,
    )
    checks = json.loads(proc.stdout.strip())
    failed = {k: v for k, v in checks.items() if not v}
    assert not failed, f"JS runtime checks failed: {failed} (all={checks})"


def test_showcase_honesty_rubric_fig34_and_regenerated_html(tmp_path: Path):
    """Verify Fig 3.4 fixes, 4-criterion rubric, pill hygiene, and regenerated showcase HTML."""
    demo_html = MOD.build_html(MOD.demo_benchmark_data())
    committed_path = (
        Path(__file__).resolve().parent.parent / "docs" / "pitch" / "judging-showcase.html"
    )
    committed_html = committed_path.read_text(encoding="utf-8")

    for label, text in (("demo", demo_html), ("committed", committed_html)):
        assert "http://" not in text.lower(), f"{label} HTML must stay strictly offline"
        assert "https://" not in text.lower(), f"{label} HTML must stay strictly offline"

        # Fig 3.4 fixes: 10-tap warmup, bump + 1 rolling reset, slider max 10.0, honest labels
        assert "i - segStart >= 10" in text, f"{label}: expected 10-tap bump warmup"
        assert "if (bumpSet.has(i)) segStart = i + 1;" in text, (
            f"{label}: expected rolling-5 segment reset at bump + 1"
        )
        assert 'id="csvBumpSlider" min="1.0" max="10.0"' in text, (
            f"{label}: expected slider max 10.0 mm"
        )
        assert "Real Taps Logged" not in text, f"{label}: misleading 'Real Taps Logged' remains"
        assert "Loaded CSV Taps" in text, f"{label}: missing honest 'Loaded CSV Taps' label"

        # All 4 rubric criteria including Criterion 4 Build in Public with exact organiser tags
        for marker in (
            "Rubric Criterion 1",
            "Rubric Criterion 2",
            "Rubric Criterion 3",
            "Rubric Criterion 4",
            "Build in Public",
            "northstar",
            "imec NL and partners",
            "#beneluxroboticshackhton",
            "NeuralCorrector",
            "Sim / L4 Overnight",
        ):
            assert marker in text, f"{label}: missing required marker {marker!r}"

        # Pill hygiene: separate Measured Hardware (pill-hw) vs Repo Verified (pill-repo)
        assert ".pill-hw" in text and ".pill-repo" in text
        assert "Repo Verified" in text
        assert '<span class="pill pill-hw">L4 Qwen2.5-VL</span>' not in text
        assert '<span class="pill pill-hw">PR #42</span>' not in text
        assert '<span class="pill pill-hw">PR #49</span>' not in text
        assert '<span class="pill pill-hw"><i class="dot"></i>Baked Run (--csv)</span>' not in text

        # No stale PR #52 status or conflicting legacy test counts
        assert "PR #52 in review" not in text
        for stale in ("403+", "419+", "435+", "440+"):
            assert stale not in text, f"{label}: stale test count {stale} found"

    # Python summarize_trials_csv must also apply the 10-tap warmup and record filename.
    csv_path = tmp_path / "warmup_test.csv"
    lines = ["trial_id,error_mm"]
    errs = [0.4, 0.4, 0.4, 0.4, 5.5, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 5.2, 0.4, 0.4]
    for idx, e in enumerate(errs):
        lines.append(f"{idx + 1},{e}")
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    summary = MOD.summarize_trials_csv(csv_path, bump_threshold_mm=2.0)
    assert summary["filename"] == "warmup_test.csv"
    assert summary["bumps"] == [12]  # spike at index 4 ignored during 10-tap warmup


def test_pitch_sister_html_honesty_and_preserved_residual_map():
    """Verify ipad-four-instruments.html and tap-bench-architecture.html honesty & bump fixes."""
    pitch_dir = Path(__file__).resolve().parent.parent / "docs" / "pitch"
    ipad_html = (pitch_dir / "ipad-four-instruments.html").read_text(encoding="utf-8")
    arch_html = (pitch_dir / "tap-bench-architecture.html").read_text(encoding="utf-8")

    # iPad mockup clearly tags simulated/illustrative telemetry
    assert "SIM / ILLUSTRATIVE" in ipad_html
    assert ipad_html.count("SIM / ILLUSTRATIVE") >= 2
    assert 'data-part="app-err-hud"' in ipad_html

    # Architecture mockup preserves arm-frame residuals on bump and avoids absolute 2-3 taps claim
    assert "if (lastReset) { cov = diag(); residuals = []; }" not in arch_html
    assert arch_html.count("residuals = []") == 1  # initial declaration only, never wiped on bump
    assert "if (lastReset) { cov = diag(); }" in arch_html
    assert "2–3 taps" not in arch_html
    assert "2-3 taps" not in arch_html

    # Execute createCorrector from tap-bench-architecture.html in Node if available to prove
    # residuals survive a bump reset.
    node = shutil.which("node")
    if node:
        match = re.search(
            r"const CENTRE_MM = .*?function createCorrector\(\) \{.*?\n\}\n",
            arch_html,
            re.DOTALL,
        )
        assert match is not None, "Expected createCorrector block in tap-bench-architecture.html"
        snippet = (
            match.group(0)
            + """
const sim = createSim(7);
const corr = createCorrector();
for (let i = 0; i < 12; i++) {
  const tgt = [210 + (i % 3) * 15, -30 + (i % 4) * 20];
  const cmd = corr.command(tgt);
  corr.update(cmd, sim.tap(cmd));
}
sim.bump(4.0, 1.0);
let sawReset = false;
for (let i = 0; i < 8; i++) {
  const tgt = [210 + (i % 3) * 15, -30 + (i % 4) * 20];
  const cmd = corr.command(tgt);
  corr.update(cmd, sim.tap(cmd));
  if (corr.didReset()) sawReset = true;
}
const finalTgt = [220, 0];
const finalCmd = corr.command(finalTgt);
const finalTouch = sim.tap(finalCmd);
const finalErr = Math.hypot(finalTouch[0] - finalTgt[0], finalTouch[1] - finalTgt[1]);
console.log(JSON.stringify({ sawReset, finalErr }));
"""
        )
        proc = subprocess.run([node, "-e", snippet], check=True, capture_output=True, text=True)
        res = json.loads(proc.stdout.strip())
        assert res["sawReset"] is True
        assert res["finalErr"] < 2.0
