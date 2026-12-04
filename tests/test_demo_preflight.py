"""Unit and integration tests for scripts/demo_preflight.py."""

from __future__ import annotations

import importlib.util
import json
import sys
import threading
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from benelux_hack import config

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"


def load_preflight():
    spec = importlib.util.spec_from_file_location(
        "demo_preflight_script", SCRIPTS / "demo_preflight.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["demo_preflight_script"] = module
    spec.loader.exec_module(module)
    return module


def _write_tiny_npz(path: Path) -> Path:
    pytest.importorskip("numpy")
    from benelux_hack.neural_corrector import NumpyTransformerWeights

    NumpyTransformerWeights.random_init(
        d_model=8, nhead=2, num_layers=1, d_ff=16, context_len=4, seed=3
    ).save_npz(path)
    return path


def _fresh_timestamp(offset_s: float = 0.0) -> str:
    return (datetime.now().astimezone() - timedelta(seconds=offset_s)).isoformat(
        timespec="milliseconds"
    )


def _start_json_server(routes: dict[str, tuple[int, Any]], *, expected_auth: str | None = None):
    methods: list[tuple[str, str]] = []

    class Handler(BaseHTTPRequestHandler):
        def _handle(self, method: str) -> None:
            methods.append((method, self.path))
            if expected_auth is not None and self.headers.get("Authorization") != expected_auth:
                body = json.dumps({"error": "unauthorized"}).encode("utf-8")
                self.send_response(401)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            status, payload = routes.get(self.path, (404, {"error": "not found"}))
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            self._handle("GET")

        def do_POST(self) -> None:  # noqa: N802
            self._handle("POST")

        def log_message(self, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_port}", methods


def _write_level_json(path: Path, *, z: float = -52.3, tilt: float = 0.22, warnings=None) -> None:
    payload: dict[str, Any] = {
        "timestamp": "2026-12-04T08:45:00+01:00",
        "mode": "auto",
        "points": [{"index": 1, "x": 220.0, "y": 0.0, "z": z, "residual": 0.04}],
        "plane": {"a": z, "b": 0.0, "c": 0.0},
        "tilt_deg": tilt,
        "centre": {"x": 220.0, "y": 0.0, "z": z},
        "recommended": {"DOBOT_TABLET_Z": z, "DOBOT_PRESS_MM": 0.5},
        "warnings": [] if warnings is None else warnings,
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def _write_anchor_json(path: Path, *, z: float = -52.25, tilt: float = 0.18, warnings=None) -> None:
    payload: dict[str, Any] = {
        "timestamp": "2026-12-04T08:50:00+01:00",
        "centre": {"x": 220.0, "y": 0.0, "z": z},
        "tilt_deg": tilt,
    }
    if warnings is not None:
        payload["warnings"] = warnings
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_readonly_preflight_passes_and_prints_matched_demo_commands(tmp_path, monkeypatch, capsys):
    preflight = load_preflight()
    env_file = tmp_path / ".env"
    env_file.write_text("# test\n", encoding="utf-8")
    monkeypatch.setattr(config, "ENV_FILE", env_file)

    results_dir = tmp_path / "results"
    results_dir.mkdir()
    _write_level_json(results_dir / "tablet_level.json", z=-52.3, tilt=0.22)
    _write_anchor_json(results_dir / "tablet_anchor.json", z=-52.2, tilt=0.18)
    has_numpy = importlib.util.find_spec("numpy") is not None
    weights = _write_tiny_npz(results_dir / "neural_best.npz") if has_numpy else None
    weights_before = weights.read_bytes() if weights is not None else None

    app_srv, app_url, app_methods = _start_json_server(
        {
            "/api/current": (200, {"trial_id": 0, "run_id": "2026-12-04T09:00:00+01:00"}),
            "/api/screen": (
                200,
                {
                    "mode": "app",
                    "version": 1,
                    "shown": {
                        "version": 1,
                        "mode": "app",
                        "display": "fullscreen",
                        "css_px": [1180, 820],
                        "at": _fresh_timestamp(),
                    },
                },
            ),
        }
    )
    dobot_srv, dobot_url, dobot_methods = _start_json_server(
        {
            "/health": (
                200,
                {
                    "ok": True,
                    "connected": False,
                    "busy": False,
                    "fault": None,
                    "tablet": {"surface_z": -52.3},
                },
            )
        },
        expected_auth="Bearer secret-token",
    )
    vlm_srv, vlm_url, vlm_methods = _start_json_server(
        {"/health": (200, {"ok": True, "backend": "qwen2_vl", "model": "qwen", "device": "cuda:0"})}
    )
    try:
        # Realistic remote setup: supported Jetson height (-52.3 mm), no laptop DOBOT_TABLET_Z.
        env = {
            "DOBOT_URL": dobot_url,
            "DOBOT_API_TOKEN": "secret-token",
            "VLM_URL": vlm_url,
            "CHART_PORT": "8055",
        }
        monkeypatch.setattr(config, "get", lambda name, path=config.ENV_FILE: env.get(name))

        rc = preflight.main(
            ["--app-url", app_url, "--results-dir", str(results_dir), "--jump-mm", "2.5"]
        )
        out = capsys.readouterr().out
        assert rc == 0, out
        assert "Demo preflight PASSED" in out
        assert "tablet_level.json: centre z=-52.30 mm, tilt=0.22 deg" in out
        assert "tablet_anchor.json: z=-52.20 mm, tilt=0.18 deg" in out
        assert "tablet screen OK: mode=app, display=fullscreen" in out
        assert f"--corrector affine --jump-mm 2.5 --trials 40 --calibrate --server {app_url}" in out
        expected_sim = (
            f"--tapper sim --corrector affine --jump-mm 2.5 --trials 60 --bump-at 30 "
            f"--server {app_url}"
        )
        assert expected_sim in out
        assert "--calibrate --yes" not in out
        assert "http://127.0.0.1:8055/?bump=2.5" in out
        # When numpy is available, tonight's weights dry-load so both affine and neural runs print.
        expected_files = ["tablet_anchor.json", "tablet_level.json"]
        if has_numpy and weights is not None:
            assert "OK    neural weights load" in out
            assert "--corrector neural --weights" in out and "neural_best.npz" in out
            assert "trials_affine_" in out and "trials_neural_" in out
            assert weights.read_bytes() == weights_before
            expected_files.insert(0, "neural_best.npz")
        assert sorted(p.name for p in results_dir.iterdir()) == expected_files
        # Strictly read-only: only GET requests were ever sent.
        assert all(m == "GET" for m, _ in app_methods + dobot_methods + vlm_methods)
    finally:
        for srv in (app_srv, dobot_srv, vlm_srv):
            srv.shutdown()
            srv.server_close()


@pytest.mark.parametrize(
    ("screen_payload", "expected_snippet"),
    [
        ({"mode": "app", "version": 0, "shown": None}, "shown is null"),
        (
            {
                "mode": "app",
                "version": 0,
                "shown": {
                    "version": 0,
                    "mode": "app",
                    "display": "browser",
                    "at": _fresh_timestamp(),
                },
            },
            "shown.display='browser'",
        ),
        (
            {
                "mode": "app",
                "version": 1,
                "shown": {
                    "version": 1,
                    "mode": "board",
                    "display": "fullscreen",
                    "at": _fresh_timestamp(),
                },
            },
            "shown.mode='board'",
        ),
        (
            {
                "mode": "board",
                "version": 1,
                "shown": {
                    "version": 1,
                    "mode": "app",
                    "display": "fullscreen",
                    "at": _fresh_timestamp(),
                },
            },
            "screen mode is 'board'",
        ),
        (
            {
                "mode": "app",
                "version": 1,
                "shown": {
                    "version": 1,
                    "mode": "app",
                    "display": "fullscreen",
                    "at": _fresh_timestamp(offset_s=60.0),
                },
            },
            "stale",
        ),
        (
            {
                "mode": "app",
                "version": 1,
                "shown": {
                    "version": 1,
                    "mode": "app",
                    "display": "fullscreen",
                },
            },
            "no timestamp",
        ),
    ],
)
def test_preflight_screen_check_requires_recent_fullscreen_and_app_mode(
    screen_payload, expected_snippet
):
    preflight = load_preflight()
    app_srv, app_url, _ = _start_json_server(
        {
            "/api/current": (200, {"trial_id": 0, "run_id": "r1"}),
            "/api/screen": (200, screen_payload),
        }
    )
    try:
        rep = preflight.Reporter(quiet=True)
        preflight.check_app_and_screen(rep, app_url=app_url, timeout=2.0)
        fails = [r.message for r in rep.results if r.level == "FAIL"]
        assert fails, rep.results
        assert any(expected_snippet in m for m in fails), fails
    finally:
        app_srv.shutdown()
        app_srv.server_close()


def test_preflight_calibration_files_warn_on_tilt_and_z_mismatch_and_handle_malformed_warnings(
    tmp_path,
):
    preflight = load_preflight()
    _write_level_json(
        tmp_path / "tablet_level.json", z=-54.0, tilt=1.8, warnings=["tilt too large"]
    )
    _write_anchor_json(tmp_path / "tablet_anchor.json", z=-54.2, tilt=0.2)

    rep = preflight.Reporter(quiet=True)
    preflight.check_calibration_files(rep, tmp_path, active_tablet_z=-50.0)
    assert rep.failures == 0
    warns = [r.message for r in rep.results if r.level == "WARN"]
    assert any("tilt=1.80 deg" in m for m in warns)
    assert any("tilt too large" in m for m in warns)
    assert any("differs from tablet_level.json" in m for m in warns)
    assert any("differs from tablet_anchor.json" in m for m in warns)

    # Malformed non-list warnings field must be reported as FAIL without raising TypeError.
    _write_level_json(tmp_path / "tablet_level.json", z=-54.0, tilt=0.1, warnings=1)
    _write_anchor_json(tmp_path / "tablet_anchor.json", z=-54.0, tilt=0.1, warnings=42)
    rep_bad_warn = preflight.Reporter(quiet=True)
    preflight.check_calibration_files(rep_bad_warn, tmp_path, active_tablet_z=-54.0)
    fails = [r.message for r in rep_bad_warn.results if r.level == "FAIL"]
    assert any("tablet_level.json: invalid 'warnings'" in m for m in fails)
    assert any("tablet_anchor.json: invalid 'warnings'" in m for m in fails)

    (tmp_path / "tablet_anchor.json").write_text("{broken json", encoding="utf-8")
    rep2 = preflight.Reporter(quiet=True)
    preflight.check_calibration_files(rep2, tmp_path, active_tablet_z=-54.0)
    assert any(r.level == "FAIL" and "tablet_anchor.json" in r.message for r in rep2.results)


def _write_rehearsal_csvs(
    tmp_path: Path,
    errors: list[float],
    *,
    tap_count: int | None = None,
    include_target_cols: bool = True,
    reported_error_override: float | None = None,
):
    trials_csv = tmp_path / "trials.csv"
    taps_csv = tmp_path / "taps.csv"
    if include_target_cols:
        header = (
            "trial_id,target_x_mm,target_y_mm,command_x_mm,command_y_mm,"
            "touch_x_mm,touch_y_mm,error_mm,time\n"
        )
    else:
        header = "trial_id,command_x_mm,command_y_mm,touch_x_mm,touch_y_mm,error_mm,time\n"
    lines = [header]
    for idx, err in enumerate(errors, start=1):
        shown_err = err if reported_error_override is None else reported_error_override
        if include_target_cols:
            lines.append(
                f"{idx},220.000,0.000,220.000,0.000,{220 + err:.3f},0.000,"
                f"{shown_err:.3f},{1700000000 + idx}\n"
            )
        else:
            lines.append(
                f"{idx},220.000,0.000,{220 + err:.3f},0.000,{shown_err:.3f},{1700000000 + idx}\n"
            )
    trials_csv.write_text("".join(lines), encoding="utf-8")

    n_taps = len(errors) if tap_count is None else tap_count
    tap_lines = ["trial_id,object,touch_x,touch_y\n"]
    for idx in range(1, n_taps + 1):
        tap_lines.append(f"{idx},mug,0.5,0.5\n")
    taps_csv.write_text("".join(tap_lines), encoding="utf-8")
    return trials_csv, taps_csv


def test_verify_rehearsal_outputs_checks_rows_targets_convergence_and_recovery(tmp_path):
    preflight = load_preflight()

    good_errors = (
        [3.8, 1.8, 1.1, 0.8, 0.6]
        + [0.5] * 10
        + [4.2, 1.6, 0.9, 0.6, 0.5]
        + [0.45, 0.5, 0.4, 0.55, 0.48]
    )
    trials_csv, taps_csv = _write_rehearsal_csvs(tmp_path, good_errors)
    report = preflight.verify_rehearsal_outputs(trials_csv, taps_csv)
    assert report.ok, report.issues
    assert report.trials_count == 25 and report.taps_count == 25

    # Missing target columns must fail.
    trials_csv, taps_csv = _write_rehearsal_csvs(tmp_path, good_errors, include_target_cols=False)
    missing_targets = preflight.verify_rehearsal_outputs(trials_csv, taps_csv)
    assert not missing_targets.ok
    assert any("target_x_mm" in i for i in missing_targets.issues)

    # Inconsistent error_mm vs |touch - target| must fail.
    trials_csv, taps_csv = _write_rehearsal_csvs(tmp_path, good_errors, reported_error_override=0.1)
    bad_err = preflight.verify_rehearsal_outputs(trials_csv, taps_csv)
    assert not bad_err.ok
    assert any("does not match |touch - target|" in i for i in bad_err.issues)

    # Missing tap rows should fail.
    trials_csv, taps_csv = _write_rehearsal_csvs(tmp_path, good_errors, tap_count=20)
    bad_rows = preflight.verify_rehearsal_outputs(trials_csv, taps_csv)
    assert not bad_rows.ok
    assert any("taps.csv has 20 rows" in i for i in bad_rows.issues)

    # No pre-bump convergence should fail.
    no_converge = [3.0] * 15 + [4.5, 1.5, 0.8, 0.5, 0.5] + [0.5] * 5
    trials_csv, taps_csv = _write_rehearsal_csvs(tmp_path, no_converge)
    bad_conv = preflight.verify_rehearsal_outputs(trials_csv, taps_csv)
    assert not bad_conv.ok
    assert any("pre-bump mean error" in i for i in bad_conv.issues)

    # No post-bump recovery should fail.
    no_recover = [3.5, 1.5, 0.8] + [0.4] * 12 + [4.2] * 10
    trials_csv, taps_csv = _write_rehearsal_csvs(tmp_path, no_recover)
    bad_rec = preflight.verify_rehearsal_outputs(trials_csv, taps_csv)
    assert not bad_rec.ok
    assert any("post-bump mean error" in i for i in bad_rec.issues)


def test_rehearse_end_to_end_offline_leaves_no_repo_artifacts(capsys):
    pytest.importorskip("flask")
    preflight = load_preflight()

    repo_results = ROOT / "results"
    before = {
        p.name: p.stat().st_mtime_ns
        for p in (repo_results.iterdir() if repo_results.exists() else [])
    }

    rc = preflight.main(["--rehearse"])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "trials=25, taps=25" in out
    assert "OK    rehearsal:" in out

    after = {
        p.name: p.stat().st_mtime_ns
        for p in (repo_results.iterdir() if repo_results.exists() else [])
    }
    assert after == before


def test_rehearsal_strips_proxy_env_and_preserves_exit_code_if_proc_cleanup_fails(
    monkeypatch, capsys
):
    pytest.importorskip("flask")
    import subprocess

    preflight_mod = load_preflight()
    captured_env: dict[str, str] = {}
    server_events: list[str] = []
    closed_pipes: list[str] = []

    class FakePipe:
        def __init__(self, name: str) -> None:
            self.name = name

        def close(self) -> None:
            closed_pipes.append(self.name)

    class FakeHttp:
        server_port = 54321

        def serve_forever(self) -> None:
            pass

        def shutdown(self) -> None:
            server_events.append("shutdown")

        def server_close(self) -> None:
            server_events.append("close")

    def _make_failing_proc(first_exc: BaseException):
        class FailingTerminateProc:
            def __init__(self, cmd: list[str], **kwargs: Any) -> None:
                captured_env.update(kwargs["env"])
                self.returncode = None
                self.stdout = FakePipe("stdout")
                self.stderr = FakePipe("stderr")
                self._calls = 0

            def communicate(self, timeout: float | None = None) -> tuple[str, str]:
                self._calls += 1
                if self._calls == 1:
                    raise first_exc
                return ("", "")

            def poll(self) -> int | None:
                return None

            def terminate(self) -> None:
                raise OSError("cannot terminate child")

        return FailingTerminateProc

    monkeypatch.setenv("HTTP_PROXY", "http://proxy.invalid:8080")
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.invalid:8080")
    monkeypatch.setenv("ALL_PROXY", "socks5://proxy.invalid:1080")
    monkeypatch.setattr("werkzeug.serving.make_server", lambda *_a, **_kw: FakeHttp())
    monkeypatch.setattr(preflight_mod, "_wait_server_ready", lambda _url: None)

    # Timeout + terminate OSError must still return 1, close pipes, and shut down the server.
    monkeypatch.setattr(
        preflight_mod.subprocess,
        "Popen",
        _make_failing_proc(subprocess.TimeoutExpired(cmd=["sim"], timeout=0.1)),
    )
    rc_timeout = preflight_mod.run_rehearsal(timeout_s=0.1)
    out_timeout = capsys.readouterr().out
    assert rc_timeout == 1
    assert "cannot terminate child" in out_timeout
    assert not any(k.lower() in {"http_proxy", "https_proxy", "all_proxy"} for k in captured_env)
    assert "127.0.0.1" in captured_env.get("NO_PROXY", "")
    assert closed_pipes == ["stdout", "stderr"]
    assert server_events == ["shutdown", "close"]

    # Ctrl+C + terminate OSError must preserve exit code 130, close pipes, and shut down server.
    server_events.clear()
    closed_pipes.clear()
    monkeypatch.setattr(preflight_mod.subprocess, "Popen", _make_failing_proc(KeyboardInterrupt()))
    rc_interrupt = preflight_mod.run_rehearsal(timeout_s=0.1)
    capsys.readouterr()
    assert rc_interrupt == 130
    assert closed_pipes == ["stdout", "stderr"]
    assert server_events == ["shutdown", "close"]


def test_format_demo_commands_distinguishes_live_sim_backup_and_quotes_ipv6_for_all_shells():
    preflight_mod = load_preflight()
    text = preflight_mod.format_demo_commands(
        jump_mm=2.0, trials=40, chart_port=8050, server_url="http://127.0.0.1:5000"
    )
    assert "--server http://127.0.0.1:5000" in text
    assert "results/taps.csv" in text
    assert "results/trials.csv" in text
    assert "--rehearse" in text

    # IPv6 URLs must use double quotes (safe in bash/zsh, PowerShell, and Windows cmd.exe).
    ipv6_text = preflight_mod.format_demo_commands(
        jump_mm=2.0, trials=40, chart_port=8050, server_url="http://[::1]:5000"
    )
    assert '--server "http://[::1]:5000"' in ipv6_text
    assert "'http://[::1]:5000'" not in ipv6_text


def test_format_demo_commands_prints_affine_and_neural_with_non_overwriting_csvs(tmp_path):
    preflight_mod = load_preflight()
    weights = tmp_path / "neural_best.npz"
    neural = preflight_mod.NeuralWeights(path=weights, context_len=4)
    now = datetime(2026, 12, 4, 9, 10)
    (tmp_path / "trials_affine_20261204_0910.csv").write_text("earlier run", encoding="utf-8")

    text = preflight_mod.format_demo_commands(
        trials=100, chart_port=8050, neural=neural, results_dir=tmp_path, now=now
    )
    assert "--corrector affine --jump-mm 2 --trials 100 --calibrate --out " in text
    assert "trials_affine_20261204_0910_2.csv" in text  # the earlier run is never overwritten
    assert "--csv " in text and text.count("trials_affine_20261204_0910_2.csv") == 2
    assert "--corrector neural --weights " in text and "neural_best.npz" in text
    assert "trials_neural_20261204_0910.csv" in text
    assert "trials_sim_20261204_0910.csv" in text
    commands = [line for line in text.splitlines() if line.strip().startswith("python ")]
    assert len(commands) == 5
    assert not any("--yes" in line for line in commands)
    assert (tmp_path / "trials_affine_20261204_0910.csv").read_text(encoding="utf-8") == (
        "earlier run"
    )

    without = preflight_mod.format_demo_commands(results_dir=tmp_path, now=now)
    assert "--corrector neural" not in without
    assert "Neural corrector skipped" in without
    assert "--corrector affine" in without


def test_preflight_accepts_standalone_home_screen_display():
    preflight = load_preflight()
    app_srv, app_url, _ = _start_json_server(
        {
            "/api/current": (200, {"trial_id": 0, "run_id": "r1"}),
            "/api/screen": (
                200,
                {
                    "mode": "app",
                    "version": 1,
                    "shown": {
                        "version": 1,
                        "mode": "app",
                        "display": "standalone",
                        "at": _fresh_timestamp(),
                    },
                },
            ),
        }
    )
    try:
        rep = preflight.Reporter(quiet=True)
        preflight.check_app_and_screen(rep, app_url=app_url, timeout=2.0)
        assert rep.failures == 0, rep.results
        assert any("display=standalone" in r.message for r in rep.results if r.level == "OK")
    finally:
        app_srv.shutdown()
        app_srv.server_close()


def test_preflight_screen_failures_name_ipad_url_and_fix(monkeypatch):
    preflight = load_preflight()
    monkeypatch.setattr(preflight.preflight, "detect_lan_ipv4", lambda: "10.9.8.7")
    app_srv, app_url, _ = _start_json_server(
        {
            "/api/current": (200, {"trial_id": 0, "run_id": "r1"}),
            "/api/screen": (
                200,
                {
                    "mode": "app",
                    "version": 1,
                    "shown": {
                        "version": 1,
                        "mode": "app",
                        "display": "browser",
                        "at": _fresh_timestamp(offset_s=30.0),
                    },
                },
            ),
        }
    )
    try:
        rep = preflight.Reporter(quiet=True)
        preflight.check_app_and_screen(rep, app_url=app_url, timeout=2.0)
        fails = " | ".join(r.message for r in rep.results if r.level == "FAIL")
        assert "shown.display='browser'" in fails and "tap the iPad page once" in fails
        assert "stale" in fails and "http://10.9.8.7:5000/" in fails
    finally:
        app_srv.shutdown()
        app_srv.server_close()


def test_anchor_far_off_axis_warns_about_calibrate_reach(tmp_path):
    preflight = load_preflight()
    (tmp_path / "tablet_anchor.json").write_text(
        json.dumps({"centre": {"x": 220.0, "y": -38.9, "z": -100.0}}), encoding="utf-8"
    )
    rep = preflight.Reporter(quiet=True)
    preflight.check_calibration_files(rep, tmp_path)
    warns = [r.message for r in rep.results if r.level == "WARN"]
    assert any("y=-38.9 mm" in m and "310 mm reach" in m for m in warns)

    (tmp_path / "tablet_anchor.json").write_text(
        json.dumps({"centre": {"x": 220.0, "y": 4.0, "z": -100.0}}), encoding="utf-8"
    )
    rep_ok = preflight.Reporter(quiet=True)
    preflight.check_calibration_files(rep_ok, tmp_path)
    assert not any("reach" in r.message for r in rep_ok.results)


def test_unset_dobot_port_lists_detected_ports_and_env_line(tmp_path, monkeypatch):
    preflight = load_preflight()
    monkeypatch.setattr(config, "ENV_FILE", tmp_path / ".env")
    monkeypatch.setattr(config, "get", lambda name, path=config.ENV_FILE: None)
    monkeypatch.setattr(
        preflight.preflight,
        "list_serial_ports",
        lambda: {"FAKE_USB": "USB-Enhanced-SERIAL CH9102", "FAKE_BT": "Bluetooth link"},
    )
    rep = preflight.Reporter(quiet=True)
    assert preflight.check_env_and_dobot(rep) is None
    messages = [r.message for r in rep.results]
    assert any("neither DOBOT_PORT nor DOBOT_URL" in m for m in messages)
    assert "Fix: set this line in .env: DOBOT_PORT=FAKE_USB" in messages
    assert any("Fix 2:" in m and "--save-anchor" in m for m in messages)


def test_check_calibration_files_uses_explicit_level_and_anchor_paths(tmp_path):
    preflight = load_preflight()
    # Stale default pair is clean, while explicit fresh pair has tilt/anchor warnings.
    _write_level_json(tmp_path / "tablet_level.json", z=-52.0, tilt=0.1)
    _write_anchor_json(tmp_path / "tablet_anchor.json", z=-52.0, tilt=0.1)

    fresh_level = tmp_path / "tablet_level_2.json"
    fresh_anchor = tmp_path / "tablet_anchor_2.json"
    _write_level_json(fresh_level, z=-55.0, tilt=1.9)
    fresh_anchor.write_text(
        json.dumps({"centre": {"x": 220.0, "y": -32.0, "z": -55.0}}), encoding="utf-8"
    )

    rep = preflight.Reporter(quiet=True)
    preflight.check_calibration_files(
        rep,
        tmp_path,
        active_tablet_z=-52.0,
        level_file=fresh_level,
        anchor_file=fresh_anchor,
    )
    warns = " | ".join(r.message for r in rep.results if r.level == "WARN")
    assert rep.failures == 0
    assert "tablet_level_2.json: centre z=-55.00 mm, tilt=1.90 deg" in warns
    assert "differs from tablet_level_2.json" in warns
    assert "y=-32.0 mm" in warns
    assert "tablet_level.json" not in warns and "tablet_anchor.json" not in warns

    # Missing explicit level/anchor files must FAIL instead of falling back to old files.
    rep_missing = preflight.Reporter(quiet=True)
    preflight.check_calibration_files(
        rep_missing,
        tmp_path,
        level_file=tmp_path / "tablet_level_3.json",
        anchor_file=tmp_path / "tablet_anchor_3.json",
    )
    fails = [r.message for r in rep_missing.results if r.level == "FAIL"]
    assert any("tablet_level_3.json" in m for m in fails)
    assert any("tablet_anchor_3.json" in m for m in fails)

    # Explicit level_file rejected by TabletSetup.from_level_file (e.g. {}) must FAIL.
    empty_level = tmp_path / "tablet_level_empty.json"
    empty_level.write_text("{}", encoding="utf-8")
    rep_empty = preflight.Reporter(quiet=True)
    preflight.check_calibration_files(rep_empty, tmp_path, level_file=empty_level)
    empty_fails = [r.message for r in rep_empty.results if r.level == "FAIL"]
    assert any("missing a 'plane' object" in m for m in empty_fails), rep_empty.results
    assert not any(
        r.level == "OK" and "tablet_level_empty.json" in r.message for r in rep_empty.results
    )

    # Existing default results_dir/tablet_level.json containing {} must also FAIL loader check.
    default_dir = tmp_path / "default_only"
    default_dir.mkdir()
    (default_dir / "tablet_level.json").write_text("{}", encoding="utf-8")
    rep_default = preflight.Reporter(quiet=True)
    preflight.check_calibration_files(rep_default, default_dir)
    default_fails = [r.message for r in rep_default.results if r.level == "FAIL"]
    assert any("missing a 'plane' object" in m for m in default_fails), rep_default.results

    # Missing default results_dir/tablet_level.json stays optional (WARN, 0 failures).
    empty_dir = tmp_path / "no_default_level"
    empty_dir.mkdir()
    rep_opt = preflight.Reporter(quiet=True)
    preflight.check_calibration_files(rep_opt, empty_dir)
    assert rep_opt.failures == 0
    assert any(
        r.level == "WARN" and "tablet_level.json not found" in r.message for r in rep_opt.results
    )


def test_format_demo_commands_appends_level_file_to_dobot_commands_only(tmp_path):
    preflight = load_preflight()
    weights = tmp_path / "neural_best.npz"
    neural = preflight.NeuralWeights(path=weights, context_len=4)
    level = tmp_path / "tablet_level_2.json"

    text = preflight.format_demo_commands(
        trials=100,
        chart_port=8050,
        neural=neural,
        results_dir=tmp_path,
        level_file=level,
        now=datetime(2026, 12, 4, 9, 10),
    )
    cmd_lines = [line.strip() for line in text.splitlines() if "run_tap_bench.py" in line]
    affine_line = next(line for line in cmd_lines if "--tapper dobot --corrector affine" in line)
    neural_line = next(line for line in cmd_lines if "--tapper dobot --corrector neural" in line)
    sim_line = next(line for line in cmd_lines if "--tapper sim" in line)
    assert "--level-file " in affine_line and "tablet_level_2.json" in affine_line
    assert "--level-file " in neural_line and "tablet_level_2.json" in neural_line
    assert "--level-file" not in sim_line


def test_cli_accepts_explicit_level_and_anchor_files(tmp_path, monkeypatch, capsys):
    preflight = load_preflight()
    env_file = tmp_path / ".env"
    env_file.write_text("# test\n", encoding="utf-8")
    monkeypatch.setattr(config, "ENV_FILE", env_file)
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    _write_level_json(results_dir / "tablet_level.json", z=-53.0, tilt=0.1)
    _write_anchor_json(results_dir / "tablet_anchor.json", z=-53.0, tilt=0.1)
    fresh_level = results_dir / "tablet_level_2.json"
    fresh_anchor = results_dir / "tablet_anchor_2.json"
    _write_level_json(fresh_level, z=-53.0, tilt=0.2)
    _write_anchor_json(fresh_anchor, z=-53.0, tilt=0.2)
    has_numpy = importlib.util.find_spec("numpy") is not None
    if has_numpy:
        _write_tiny_npz(results_dir / "neural_best.npz")

    app_srv, app_url, _ = _start_json_server(
        {
            "/api/current": (200, {"trial_id": 0, "run_id": "r1"}),
            "/api/screen": (
                200,
                {
                    "mode": "app",
                    "version": 1,
                    "shown": {
                        "version": 1,
                        "mode": "app",
                        "display": "fullscreen",
                        "at": _fresh_timestamp(),
                    },
                },
            ),
        }
    )
    dobot_srv, dobot_url, _ = _start_json_server(
        {
            "/health": (
                200,
                {"ok": True, "connected": False, "busy": False, "tablet": {"surface_z": -53.0}},
            )
        }
    )
    try:
        # Local Dobot setup: explicit --level-file flows into printed dobot commands (never sim).
        local_env = {"DOBOT_PORT": "FAKE_USB", "DOBOT_TABLET_Z": "-53.0"}
        monkeypatch.setattr(config, "get", lambda name, path=config.ENV_FILE: local_env.get(name))
        monkeypatch.setattr(
            preflight.preflight, "list_serial_ports", lambda: {"FAKE_USB": "USB-SERIAL CH340"}
        )
        monkeypatch.setattr(
            preflight.preflight,
            "package_version",
            lambda name: "1.0.0" if name == "pydobot" else None,
        )

        rc = preflight.main(
            [
                "--app-url",
                app_url,
                "--results-dir",
                str(results_dir),
                "--level-file",
                str(fresh_level),
                "--anchor-file",
                str(fresh_anchor),
            ]
        )
        out = capsys.readouterr().out
        assert rc == 0, out
        assert "tablet_level_2.json: centre z=-53.00 mm" in out
        assert "tablet_anchor_2.json: z=-53.00 mm" in out
        assert "stop any chart already on this port" in out
        dobot_lines = [line for line in out.splitlines() if "--tapper dobot" in line]
        sim_lines = [line for line in out.splitlines() if "--tapper sim" in line]
        assert dobot_lines and all(
            "--level-file " in line and "tablet_level_2.json" in line for line in dobot_lines
        )
        assert sim_lines and all("--level-file" not in line for line in sim_lines)

        # Default results_dir/tablet_level.json is also appended to printed local dobot commands.
        rc_default = preflight.main(["--app-url", app_url, "--results-dir", str(results_dir)])
        out_default = capsys.readouterr().out
        assert rc_default == 0, out_default
        dobot_default = [line for line in out_default.splitlines() if "--tapper dobot" in line]
        sim_default = [line for line in out_default.splitlines() if "--tapper sim" in line]
        assert dobot_default and all(
            "--level-file " in line and "tablet_level.json" in line for line in dobot_default
        )
        assert sim_default and all("--level-file" not in line for line in sim_default)

        # Explicit level_file containing {} fails preflight and is not added to commands.
        empty_level = results_dir / "tablet_level_empty.json"
        empty_level.write_text("{}", encoding="utf-8")
        rc_empty = preflight.main(
            [
                "--app-url",
                app_url,
                "--results-dir",
                str(results_dir),
                "--level-file",
                str(empty_level),
                "--anchor-file",
                str(fresh_anchor),
            ]
        )
        out_empty = capsys.readouterr().out
        assert rc_empty == 1
        assert "missing a 'plane' object" in out_empty
        assert "--level-file" not in out_empty

        # Invalid default tablet_level.json ({}) also fails and is not added to commands.
        bad_default_dir = tmp_path / "bad_default"
        bad_default_dir.mkdir()
        (bad_default_dir / "tablet_level.json").write_text("{}", encoding="utf-8")
        rc_bad_default = preflight.main(
            ["--app-url", app_url, "--results-dir", str(bad_default_dir)]
        )
        out_bad_default = capsys.readouterr().out
        assert rc_bad_default == 1
        assert "missing a 'plane' object" in out_bad_default
        assert "--level-file" not in out_bad_default

        # Missing default tablet_level.json stays optional (passes with WARN, no --level-file).
        empty_results_dir = tmp_path / "empty_results"
        empty_results_dir.mkdir()
        rc_no_level = preflight.main(
            ["--app-url", app_url, "--results-dir", str(empty_results_dir)]
        )
        out_no_level = capsys.readouterr().out
        assert rc_no_level == 0, out_no_level
        assert "--level-file" not in out_no_level

        # Missing explicit level file fails the gate even though default tablet_level.json exists.
        rc_missing = preflight.main(
            [
                "--app-url",
                app_url,
                "--results-dir",
                str(results_dir),
                "--level-file",
                str(results_dir / "tablet_level_9.json"),
                "--anchor-file",
                str(fresh_anchor),
            ]
        )
        out_missing = capsys.readouterr().out
        assert rc_missing == 1
        assert "tablet_level_9.json" in out_missing

        # Remote Dobot (DOBOT_URL): run_tap_bench.py rejects --level-file, so it is omitted.
        remote_env = {"DOBOT_URL": dobot_url}
        monkeypatch.setattr(config, "get", lambda name, path=config.ENV_FILE: remote_env.get(name))
        rc_remote = preflight.main(["--app-url", app_url, "--results-dir", str(results_dir)])
        out_remote = capsys.readouterr().out
        assert rc_remote == 0, out_remote
        assert "--level-file" not in out_remote
    finally:
        for srv in (app_srv, dobot_srv):
            srv.shutdown()
            srv.server_close()
