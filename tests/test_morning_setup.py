"""Unit tests for scripts/morning_setup.py (connect-and-go morning assistant).

Everything is mocked: no service is started, no port is bound, nothing in results/ is touched.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from benelux_hack import config, preflight

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
NOW = datetime(2026, 12, 4, 9, 10)


def load_morning():
    spec = importlib.util.spec_from_file_location(
        "morning_setup_script", SCRIPTS / "morning_setup.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["morning_setup_script"] = module
    spec.loader.exec_module(module)
    return module


def _write_tiny_npz(path: Path) -> Path:
    pytest.importorskip("numpy")
    from benelux_hack.neural_corrector import NumpyTransformerWeights

    NumpyTransformerWeights.random_init(
        d_model=8, nhead=2, num_layers=1, d_ff=16, context_len=4, seed=5
    ).save_npz(path)
    return path


def _snapshot(folder: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(folder.iterdir()) if p.is_file()}


@pytest.fixture
def offline(monkeypatch):
    """No hardware, no network, no services: every probe answers 'not there'."""
    env: dict[str, str] = {}
    monkeypatch.setattr(config, "get", lambda name, path=config.ENV_FILE: env.get(name))
    versions = {"flask": "3.1.0", "numpy": "2.2.0", "pyserial": "3.5", "pydobot": "1.3.2"}
    monkeypatch.setattr(preflight, "package_version", versions.get)
    monkeypatch.setattr(preflight, "list_serial_ports", lambda: {"FAKE_USB": "USB-SERIAL CH340"})

    def no_server(url: str, **kwargs: Any) -> dict[str, Any]:
        raise preflight.ProbeError("connection refused")

    monkeypatch.setattr(preflight, "probe_http_json", no_server)
    monkeypatch.setattr(preflight, "port_listening", lambda *a, **kw: False)
    monkeypatch.setattr(preflight, "module_available", lambda _name: True)
    monkeypatch.setattr(preflight, "detect_lan_ipv4", lambda: "192.168.88.20")
    monkeypatch.setattr(preflight.shutil, "which", lambda _cmd: None)
    location = str(ROOT / "src" / "benelux_hack" / "__init__.py")
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess(a, 0, stdout=location + "\n", stderr=""),
    )
    return env


def test_run_status_reports_the_six_sections_in_order(tmp_path, offline):
    morning = load_morning()
    ctx = morning.Context(results_dir=tmp_path, timeout=1.0, lan_ip="192.168.88.20")

    sections = morning.run_status(ctx, quiet=True)

    assert [s["key"] for s in sections] == [
        "python",
        "dobot",
        "tablet",
        "calibration",
        "cameras",
        "model",
    ]
    by_key = {s["key"]: " | ".join(r["message"] for r in s["results"]) for s in sections}
    assert "imports from this checkout" in by_key["python"]
    assert "Fix: set this line in .env: DOBOT_PORT=FAKE_USB" in by_key["dobot"]
    assert "--save-anchor" in by_key["dobot"]
    assert "open http://192.168.88.20:5000/ on the iPad" in by_key["tablet"]
    assert "tablet app not reachable" in by_key["tablet"]
    assert "live chart not running" in by_key["tablet"]
    assert "tablet_level.json not found" in by_key["calibration"]
    assert "camera_frame.json not found" in by_key["calibration"]
    assert "CAMERAS not set" in by_key["cameras"]
    assert "camera_frame" not in by_key["cameras"]
    assert "gcloud compute scp sim-l4" in by_key["model"]
    assert morning.count_levels(sections, "FAIL") == 0
    assert list(tmp_path.iterdir()) == []


def test_status_flags_benelux_hack_from_another_checkout(tmp_path, offline, monkeypatch):
    morning = load_morning()
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess(
            a, 0, stdout="C:/elsewhere/src/benelux_hack/__init__.py\n", stderr=""
        ),
    )
    rep = preflight.Reporter(quiet=True)
    morning.check_python(rep, morning.Context(tmp_path, 1.0, None))
    warn = next(r.message for r in rep.results if r.level == "WARN")
    assert "not this checkout" in warn and "PYTHONPATH" in warn


def test_json_status_is_machine_readable(tmp_path, offline, capsys):
    morning = load_morning()
    rc = morning.main(["--json", "--results-dir", str(tmp_path)])
    report = json.loads(capsys.readouterr().out)

    assert rc == 0
    assert report["lan_ipv4"] == "192.168.88.20"
    assert report["ipad_url"] == "http://192.168.88.20:5000/"
    assert len(report["sections"]) == 6
    assert report["failures"] == 0 and report["ready"] is True
    assert report["warnings"] >= 1
    assert all({"level", "message"} <= set(r) for s in report["sections"] for r in s["results"])
    assert "plan" not in report and "services" not in report


def test_json_status_fails_on_invalid_tablet_height(tmp_path, offline, capsys):
    morning = load_morning()
    offline.update(DOBOT_PORT="FAKE_USB", DOBOT_TABLET_Z="-100")
    rc = morning.main(["--json", "--results-dir", str(tmp_path)])
    report = json.loads(capsys.readouterr().out)
    assert rc == 1 and report["ready"] is False and report["failures"] == 1
    dobot = next(s for s in report["sections"] if s["key"] == "dobot")
    assert any("below the z floor -80 mm" in r["message"] for r in dobot["results"])


def test_plan_data_run_never_names_an_existing_file(tmp_path, offline):
    morning = load_morning()
    for name in (
        "tablet_anchor.json",
        "tablet_level.json",
        "trials_affine_20261204_0910.csv",
        "trials_neural_20261204_0910.csv",
    ):
        (tmp_path / name).write_text("earlier run", encoding="utf-8")
    before = _snapshot(tmp_path)

    plan = "\n".join(
        morning.data_run_plan(
            results_dir=tmp_path,
            weights_path=tmp_path / "neural_best.npz",
            neural=None,
            trials=120,
            now=NOW,
        )
    )

    assert _snapshot(tmp_path) == before
    for fresh in (
        "tablet_anchor_2.json",
        "tablet_level_2.json",
        "trials_affine_20261204_0910_2.csv",
        "trials_neural_20261204_0910_2.csv",
        "neural_finetune_20261204_0910",
    ):
        assert fresh in plan
    for existing in before:
        assert f"{existing} " not in plan and not plan.rstrip().endswith(existing)
    assert "--corrector affine --trials 120 --calibrate --level-file" in plan
    assert "--corrector neural --weights" in plan
    assert "python -m benelux_hack.bench_fit" in plan
    assert "gcloud compute scp sim-l4:" in plan  # weights missing: fetch first
    gate_line = next(line for line in plan.splitlines() if "demo_preflight.py" in line)
    assert "--results-dir" in gate_line
    assert "--anchor-file" in gate_line and "tablet_anchor_2.json" in gate_line
    assert "--level-file" in gate_line and "tablet_level_2.json" in gate_line
    bench_section = plan.split("\n(b) ")[1].split("\n(c) ")[0]
    assert "stop the chart from --launch-services" in bench_section
    assert "run_tap_bench.py" in bench_section
    assert "--yes" not in bench_section  # bench runs print their checklist first


def test_plan_switches_back_to_app_mode_before_probing(tmp_path, offline):
    morning = load_morning()
    lines = morning.data_run_plan(
        results_dir=tmp_path, weights_path=tmp_path / "w.npz", neural=None, now=NOW
    )
    save = next(i for i, line in enumerate(lines) if "--save-anchor" in line)
    app = next(i for i, line in enumerate(lines) if "ipad_screen.py app" in line)
    probe = next(i for i, line in enumerate(lines) if "--max-travel 8 --yes" in line)
    assert save < app < probe
    assert any("(220, 0)" in line for line in lines)
    assert any("laptop browser tab" in line for line in lines)


def test_plan_with_valid_weights_and_remote_dobot(tmp_path, offline):
    morning = load_morning()
    weights = _write_tiny_npz(tmp_path / "neural_best.npz")
    neural = preflight.check_neural_weights(preflight.Reporter(quiet=True), path=weights)
    assert neural is not None

    plan = "\n".join(
        morning.data_run_plan(
            results_dir=tmp_path, weights_path=weights, neural=neural, remote=True, now=NOW
        )
    )
    assert "gcloud" not in plan
    assert "--level-file" not in plan  # the Jetson service keeps its own tablet height
    assert "DOBOT_URL is set" in plan
    assert "--corrector neural --weights" in plan


def test_main_plan_only_skips_status_and_writes_nothing(tmp_path, offline, capsys):
    morning = load_morning()
    _write_tiny_npz(tmp_path / "neural_best.npz")
    before = _snapshot(tmp_path)

    rc = morning.main(["--plan-data-run", "--json", "--results-dir", str(tmp_path)])
    report = json.loads(capsys.readouterr().out)

    assert rc == 0
    assert "sections" not in report
    assert any("--corrector neural --weights" in line for line in report["plan"])
    assert not any("gcloud" in line for line in report["plan"])
    assert _snapshot(tmp_path) == before

    rc_text = morning.main(["--plan-data-run", "--results-dir", str(tmp_path), "--trials", "150"])
    out = capsys.readouterr().out
    assert rc_text == 0
    assert "== 1. Python" not in out
    assert "(b) 150 real taps" in out


class FakeProc:
    def __init__(self, pid: int, returncode: int | None = None) -> None:
        self.pid = pid
        self.returncode = returncode

    def poll(self) -> int | None:
        return self.returncode


def _services(morning) -> list[Any]:
    return [
        morning.Service("app_server", "tablet app", 5999, ["python", "app/server.py"]),
        morning.Service("live_chart", "live chart", 8999, ["python", "scripts/live_chart.py"]),
    ]


def test_launch_services_is_idempotent(tmp_path):
    morning = load_morning()
    up: set[int] = set()
    launched: list[list[str]] = []

    def fake_popen(argv: list[str], **kwargs: Any) -> FakeProc:
        launched.append(argv)
        assert kwargs["stdin"] is subprocess.DEVNULL
        assert kwargs["cwd"] == str(morning.REPO_ROOT)
        up.add(5999 if "server.py" in argv[-1] else 8999)
        return FakeProc(pid=4242 + len(launched))

    def launch() -> list[dict[str, Any]]:
        return morning.launch_services(
            _services(morning),
            results_dir=tmp_path,
            wait_s=5.0,
            listening=lambda port: port in up,
            identify=lambda svc: svc.port in up,
            popen=fake_popen,
            sleep=lambda _s: None,
            now=NOW,
        )

    first = launch()
    assert [o["status"] for o in first] == ["started", "started"]
    assert len(launched) == 2
    assert first[0]["pid"] == 4243 and first[0]["log"].endswith("app_server_20261204_0910.log")
    assert (tmp_path / "logs" / "live_chart_20261204_0910.log").is_file()

    second = launch()
    assert [o["status"] for o in second] == ["already running", "already running"]
    assert len(launched) == 2  # nothing started twice
    assert all(o["pid"] is None for o in second)


def test_launch_services_reports_a_crashed_service(tmp_path, capsys):
    morning = load_morning()
    outcomes = morning.launch_services(
        _services(morning)[:1],
        results_dir=tmp_path,
        wait_s=5.0,
        listening=lambda port: False,
        popen=lambda argv, **kw: FakeProc(pid=7, returncode=1),
        sleep=lambda _s: None,
        now=NOW,
    )
    assert outcomes[0]["status"] == "exited with code 1"
    morning.print_services(outcomes)
    assert "FAIL  tablet app exited with code 1" in capsys.readouterr().out


def test_service_specs_follow_env_ports_and_chart_csv(offline):
    morning = load_morning()
    offline.update(APP_PORT="5055", CHART_PORT="8055")
    app, chart = morning.service_specs(chart_csv=Path("results/trials_affine_x.csv"))
    assert (app.port, chart.port) == (5055, 8055)
    assert app.argv[-1].endswith("server.py")
    assert chart.argv[-4:] == ["--port", "8055", "--csv", str(Path("results/trials_affine_x.csv"))]
    expected_stop = "taskkill /PID 12 /T /F" if os.name == "nt" else "kill 12"
    assert morning.stop_command(12) == expected_stop


def test_main_launch_services_json_includes_services_and_status(
    tmp_path, offline, monkeypatch, capsys
):
    morning = load_morning()
    calls: list[list[Any]] = []

    def fake_launch(services: list[Any], *, results_dir: Path) -> list[dict[str, Any]]:
        calls.append(services)
        return [{"service": s.key, "status": "already running"} for s in services]

    monkeypatch.setattr(morning, "launch_services", fake_launch)

    rc = morning.main(["--launch-services", "--json", "--results-dir", str(tmp_path)])
    report = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert report["ready"] is True
    assert len(calls) == 1 and [s.key for s in calls[0]] == ["app_server", "live_chart"]
    assert [s["status"] for s in report["services"]] == ["already running"] * 2
    assert len(report["sections"]) == 6


def test_main_launch_services_failure_sets_ready_false_even_without_status_fails(
    tmp_path, offline, monkeypatch, capsys
):
    morning = load_morning()

    def fake_launch(services: list[Any], *, results_dir: Path) -> list[dict[str, Any]]:
        return [
            {"service": services[0].key, "name": services[0].name, "status": "started"},
            {"service": services[1].key, "name": services[1].name, "status": "exited with code 1"},
        ]

    monkeypatch.setattr(morning, "launch_services", fake_launch)

    rc = morning.main(["--launch-services", "--json", "--results-dir", str(tmp_path)])
    report = json.loads(capsys.readouterr().out)
    assert rc == 1
    assert report["failures"] == 0
    assert report["ready"] is False


def test_launch_services_records_oserror_and_preserves_prior_outcomes(tmp_path, capsys):
    morning = load_morning()
    up: set[int] = set()

    def flaky_popen(argv: list[str], **kwargs: Any) -> FakeProc:
        if "server.py" in argv[-1]:
            up.add(5999)
            return FakeProc(pid=101)
        raise OSError("spawn permission denied")

    outcomes = morning.launch_services(
        _services(morning),
        results_dir=tmp_path,
        wait_s=1.0,
        listening=lambda port: port in up,
        identify=lambda svc: svc.port in up,
        popen=flaky_popen,
        sleep=lambda _s: None,
        now=NOW,
    )
    assert outcomes[0]["status"] == "started" and outcomes[0]["pid"] == 101
    assert outcomes[1]["status"] == "could not start: spawn permission denied"
    assert outcomes[1]["pid"] is None
    assert outcomes[1]["log"].endswith("live_chart_20261204_0910.log")
    morning.print_services(outcomes)
    out = capsys.readouterr().out
    assert "OK    started tablet app" in out
    assert "FAIL  live chart could not start: spawn permission denied" in out


def test_launch_services_reports_port_conflict_before_and_after_spawn(tmp_path, capsys):
    morning = load_morning()
    launched: list[list[str]] = []

    # Case 1: unrelated process already holds the port -> no launch, conflict reported.
    outcomes = morning.launch_services(
        _services(morning)[:1],
        results_dir=tmp_path,
        wait_s=0.1,
        listening=lambda _port: True,
        identify=lambda _svc: False,
        popen=lambda argv, **kw: launched.append(argv) or FakeProc(pid=1),
        sleep=lambda _s: None,
        now=NOW,
    )
    assert launched == []
    assert "conflict" in outcomes[0]["status"]
    assert outcomes[0]["pid"] is None and outcomes[0]["log"] is None
    morning.print_services(outcomes)
    out = capsys.readouterr().out
    assert "FAIL  tablet app port 5999 conflict" in out and "see None" not in out

    # Case 2: unrelated process takes port after initial check and our spawned proc exits.
    checks = {"n": 0}

    def port_taken_after_initial(_port: int) -> bool:
        checks["n"] += 1
        return checks["n"] > 1

    outcomes2 = morning.launch_services(
        _services(morning)[:1],
        results_dir=tmp_path,
        wait_s=0.1,
        listening=port_taken_after_initial,
        identify=lambda _svc: False,
        popen=lambda argv, **kw: FakeProc(pid=88, returncode=1),
        sleep=lambda _s: None,
        now=NOW,
    )
    assert outcomes2[0]["status"] != "started"
    assert "conflict" in outcomes2[0]["status"] and "exited with code 1" in outcomes2[0]["status"]

    # Case 3: another instance of the same service takes the port and our spawned proc exits.
    checks2 = {"n": 0}

    def same_service_raced(_port: int) -> bool:
        checks2["n"] += 1
        return checks2["n"] > 1

    outcomes3 = morning.launch_services(
        _services(morning)[:1],
        results_dir=tmp_path,
        wait_s=0.1,
        listening=same_service_raced,
        identify=lambda _svc: True,
        popen=lambda argv, **kw: FakeProc(pid=89, returncode=1),
        sleep=lambda _s: None,
        now=NOW,
    )
    assert outcomes3[0]["status"] != "started"
    assert "conflict" in outcomes3[0]["status"]

    # Case 4: unrelated process holds port while our proc is still alive -> conflict, not started.
    checks3 = {"n": 0}

    def taken_while_alive(_port: int) -> bool:
        checks3["n"] += 1
        return checks3["n"] > 1

    outcomes4 = morning.launch_services(
        _services(morning)[:1],
        results_dir=tmp_path,
        wait_s=0.05,
        listening=taken_while_alive,
        identify=lambda _svc: False,
        popen=lambda argv, **kw: FakeProc(pid=90, returncode=None),
        sleep=lambda _s: None,
        now=NOW,
    )
    assert outcomes4[0]["status"] != "started"
    assert "conflict" in outcomes4[0]["status"]


def test_identify_service_verifies_real_http_identities():
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    morning = load_morning()

    def start_server(routes: dict[str, tuple[int, str, bytes]]):
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                status, ctype, body = routes.get(self.path, (404, "text/plain", b"not found"))
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args: object) -> None:
                pass

        srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        srv.daemon_threads = True
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        return srv, srv.server_port

    app_srv, app_port = start_server(
        {"/api/current": (200, "application/json", b'{"trial_id": 0, "run_id": "r1"}')}
    )
    chart_srv, chart_port = start_server(
        {"/": (200, "text/html; charset=utf-8", b"<html><title>Tap Bench Accuracy</title></html>")}
    )
    other_srv, other_port = start_server(
        {"/": (200, "text/html; charset=utf-8", b"<html><title>Unrelated App</title></html>")}
    )
    try:
        assert morning.identify_service(morning.Service("app_server", "app", app_port, []))
        assert not morning.identify_service(morning.Service("app_server", "app", other_port, []))
        assert not morning.identify_service(morning.Service("app_server", "app", chart_port, []))

        assert morning.identify_service(morning.Service("live_chart", "chart", chart_port, []))
        assert not morning.identify_service(morning.Service("live_chart", "chart", other_port, []))
        assert not morning.identify_service(morning.Service("live_chart", "chart", app_port, []))
        assert not morning.identify_service(morning.Service("unknown", "x", app_port, []))
    finally:
        for srv in (app_srv, chart_srv, other_srv):
            srv.shutdown()
            srv.server_close()


def test_plan_omits_results_dir_on_gate_for_default_results_dir(offline):
    morning = load_morning()
    lines = morning.data_run_plan(
        results_dir=morning.REPO_ROOT / "results",
        weights_path=morning.REPO_ROOT / "results" / "neural_best.npz",
        neural=None,
        now=NOW,
    )
    gate_line = next(line for line in lines if "demo_preflight.py" in line)
    assert "--results-dir" not in gate_line
    assert "--anchor-file" in gate_line and "--level-file" in gate_line
