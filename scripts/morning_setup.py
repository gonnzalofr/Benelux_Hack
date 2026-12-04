"""Connect-and-go morning assistant for the Friday tap bench (read-only by default).

    python scripts/morning_setup.py                    # grouped status of the 6 subsystems
    python scripts/morning_setup.py --json             # the same status, machine-readable
    python scripts/morning_setup.py --launch-services  # start the tablet app + live chart if down
    python scripts/morning_setup.py --plan-data-run    # print today's data-collection commands

Never moves the arm, never opens a serial port, never writes calibration or trial files. The
status covers (1) Python/packages, (2) Dobot arm & Z height, (3) tablet app & iPad, (4)
calibration files, (5) Jetson & C920 cameras, (6) tonight's neural model & VLM; every problem
names its cause and the exact fix.

`--launch-services` starts `app/server.py` (APP_PORT, default 5000) and `scripts/live_chart.py`
(CHART_PORT, default 8050) only when nothing listens on those ports yet, waits until they answer,
then runs the status; their output is appended to `results/logs/`. `--plan-data-run` on its own
prints only the plan: home + red-dot anchor + 5-point probe, 100+ taps with `--corrector affine`,
the `bench_fit` noise / bump-threshold fit, then 100+ taps with tonight's `--corrector neural`.
Every file name in it is fresh and timestamped, so no earlier run is overwritten.
docs/MORNING_CHECKLIST.md is the timed playbook.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(SCRIPTS_DIR))
import demo_preflight  # noqa: E402
import doctor  # noqa: E402

from benelux_hack import config, preflight  # noqa: E402
from benelux_hack.preflight import (  # noqa: E402
    HTTP_TIMEOUT_S,
    NeuralWeights,
    Reporter,
    check_app_and_screen,
    check_camera_frame,
    check_cameras_and_jetson,
    check_dobot_connection,
    check_dobot_tablet_z,
    check_neural_weights,
    check_vlm_health,
    display_path,
    ipad_url,
    neural_fetch_commands,
    non_overwriting_path,
    run_stamp,
    trials_csv_path,
)

DEFAULT_CHART_PORT = 8050
DEFAULT_PLAN_TRIALS = 100
SERVICE_START_TIMEOUT_S = 20.0
SERVICE_POLL_S = 0.25
FINETUNE_HOURS = 0.17  # ~10 minutes
LIVE_CHART_TITLE_MARKER = "<title>Tap Bench Accuracy</title>"


@dataclass
class Context:
    results_dir: Path
    timeout: float
    lan_ip: str | None
    active_tablet_z: float | None = None
    neural: NeuralWeights | None = None


@dataclass(frozen=True)
class Service:
    key: str
    name: str
    port: int
    argv: list[str]


def chart_port() -> int:
    """CHART_PORT (default 8050), the live chart's port."""
    raw = config.get("CHART_PORT")
    try:
        port = int(raw) if raw is not None else DEFAULT_CHART_PORT
    except ValueError:
        return DEFAULT_CHART_PORT
    return port if 1 <= port <= 65535 else DEFAULT_CHART_PORT


def _arg(path: Path) -> str:
    """A path for a printed command: repo-relative, double-quoted only if it has spaces."""
    shown = display_path(path)
    return f'"{shown}"' if " " in shown else shown


# -- The six status sections ---------------------------------------------------------------------


def check_python(rep: Reporter, ctx: Context) -> None:
    doctor.check_friday_packages(rep)
    # Scripts add src/ themselves; `python -m benelux_hack...` relies on PYTHONPATH instead.
    try:
        found = subprocess.run(
            [sys.executable, "-c", "import benelux_hack; print(benelux_hack.__file__)"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        rep.report("WARN", f"could not check where benelux_hack imports from ({error})")
        return
    expected = (REPO_ROOT / "src" / "benelux_hack").resolve()
    location = found.stdout.strip()
    if found.returncode == 0 and location and Path(location).resolve().parent == expected:
        rep.report("OK", "python -m benelux_hack.* imports from this checkout")
    else:
        where = location or "nowhere (not importable)"
        rep.report(
            "WARN",
            f"python -m benelux_hack.* would import from {where}, not this checkout. "
            'Fix (PowerShell): $env:PYTHONPATH = "$PWD\\src"',
        )


def check_dobot(rep: Reporter, ctx: Context) -> None:
    present_ports = None if config.get("DOBOT_URL") else preflight.list_serial_ports()
    status = check_dobot_connection(rep, present_ports, timeout=ctx.timeout, check_pydobot=False)
    ctx.active_tablet_z = check_dobot_tablet_z(rep, status=status)


def check_tablet_app(rep: Reporter, ctx: Context) -> None:
    url = ipad_url(ctx.lan_ip)
    if ctx.lan_ip:
        rep.report("OK", f"laptop LAN IPv4 {ctx.lan_ip}: open {url} on the iPad")
    else:
        rep.report(
            "WARN",
            "could not detect this laptop's LAN IPv4. Cause: Wi-Fi off or not joined. Fix: join "
            f"the iPad's Wi-Fi, read the Wi-Fi IPv4 from ipconfig and open {url} on the iPad",
        )
    check_app_and_screen(rep, timeout=ctx.timeout, level="WARN", lan_ip=ctx.lan_ip)
    port = chart_port()
    if preflight.port_listening(port):
        if _is_live_chart(port, timeout=ctx.timeout):
            rep.report("OK", f"live chart listening on http://127.0.0.1:{port}/")
        else:
            rep.report(
                "WARN",
                f"port {port} is in use by something that is not the live chart. "
                "Fix: stop that process or set CHART_PORT=<free port> in .env",
            )
    else:
        rep.report(
            "INFO",
            f"live chart not running. Fix: python scripts/live_chart.py --port {port} "
            "(or morning_setup.py --launch-services)",
        )


def check_calibration(rep: Reporter, ctx: Context) -> None:
    demo_preflight.check_calibration_files(
        rep, ctx.results_dir, active_tablet_z=ctx.active_tablet_z
    )
    check_camera_frame(rep, ctx.results_dir)


def check_cameras(rep: Reporter, ctx: Context) -> None:
    check_cameras_and_jetson(
        rep, results_dir=ctx.results_dir, timeout=ctx.timeout, include_camera_frame=False
    )


def check_model(rep: Reporter, ctx: Context) -> None:
    ctx.neural = check_neural_weights(rep, results_dir=ctx.results_dir)
    check_vlm_health(rep, timeout=ctx.timeout)


SECTIONS: tuple[tuple[str, str, Callable[[Reporter, Context], None]], ...] = (
    ("python", "1. Python & packages", check_python),
    ("dobot", "2. Dobot arm & Z height", check_dobot),
    ("tablet", "3. Tablet app & iPad", check_tablet_app),
    ("calibration", "4. Calibration files", check_calibration),
    ("cameras", "5. Jetson & C920 cameras", check_cameras),
    ("model", "6. Tonight's neural model & VLM", check_model),
)


def run_status(ctx: Context, *, quiet: bool = False) -> list[dict[str, Any]]:
    """Run the six sections in order; return them as JSON-ready dicts."""
    sections = []
    for key, title, check in SECTIONS:
        if not quiet:
            print(f"\n== {title} ==")
        rep = Reporter(quiet=quiet)
        check(rep, ctx)
        sections.append({"key": key, "title": title, "results": [asdict(r) for r in rep.results]})
    return sections


def count_levels(sections: list[dict[str, Any]], level: str) -> int:
    return sum(1 for s in sections for r in s["results"] if r["level"] == level)


# -- --launch-services ---------------------------------------------------------------------------


def service_specs(*, chart_csv: Path | None = None) -> list[Service]:
    """The tablet app and the live chart, on the ports the rest of the stack expects."""
    chart_argv = [sys.executable, str(SCRIPTS_DIR / "live_chart.py"), "--port", str(chart_port())]
    if chart_csv is not None:
        chart_argv += ["--csv", str(chart_csv)]
    return [
        Service(
            "app_server",
            "tablet app (app/server.py)",
            preflight.app_port(),
            [sys.executable, str(REPO_ROOT / "app" / "server.py")],
        ),
        Service("live_chart", "live chart (scripts/live_chart.py)", chart_port(), chart_argv),
    ]


def _child_env() -> dict[str, str]:
    env = dict(os.environ)
    src = str(REPO_ROOT / "src")
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = f"{src}{os.pathsep}{existing}" if existing else src
    return env


def _detach_kwargs() -> dict[str, Any]:
    """Keep the service running after this script (and its console's Ctrl+C) ends."""
    if os.name == "nt":
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS}
    return {"start_new_session": True}


def stop_command(pid: int) -> str:
    # The Windows venv python.exe is a launcher with a child process: /T stops both.
    return f"taskkill /PID {pid} /T /F" if os.name == "nt" else f"kill {pid}"


def _is_app_server(port: int, *, timeout: float = HTTP_TIMEOUT_S) -> bool:
    try:
        payload = preflight.probe_http_json(f"http://127.0.0.1:{port}/api/current", timeout=timeout)
    except preflight.ProbeError:
        return False
    return "trial_id" in payload and "run_id" in payload


def _is_live_chart(port: int, *, timeout: float = HTTP_TIMEOUT_S) -> bool:
    try:
        body = preflight.probe_http_text(f"http://127.0.0.1:{port}/", timeout=timeout)
    except preflight.ProbeError:
        return False
    return LIVE_CHART_TITLE_MARKER in body


def identify_service(svc: Service, *, timeout: float = HTTP_TIMEOUT_S) -> bool:
    """Confirm that the TCP listener on `svc.port` is actually the expected service."""
    if svc.key == "app_server":
        return _is_app_server(svc.port, timeout=timeout)
    if svc.key == "live_chart":
        return _is_live_chart(svc.port, timeout=timeout)
    return False


def launch_services(
    services: list[Service],
    *,
    results_dir: Path,
    wait_s: float = SERVICE_START_TIMEOUT_S,
    listening: Callable[[int], bool] = preflight.port_listening,
    identify: Callable[[Service], bool] | None = None,
    popen: Callable[..., Any] = subprocess.Popen,
    sleep: Callable[[float], None] = time.sleep,
    now: datetime | None = None,
) -> list[dict[str, Any]]:
    """Start each service whose port is free; confirm identity before reporting running/started."""
    probe_timeout = min(HTTP_TIMEOUT_S, max(0.2, wait_s))
    verify = (
        identify
        if identify is not None
        else (lambda svc: identify_service(svc, timeout=probe_timeout))
    )
    outcomes = []
    for svc in services:
        outcome: dict[str, Any] = {
            "service": svc.key,
            "name": svc.name,
            "port": svc.port,
            "url": f"http://127.0.0.1:{svc.port}/",
            "pid": None,
            "log": None,
        }
        if listening(svc.port):
            if verify(svc):
                outcomes.append({**outcome, "status": "already running"})
            else:
                outcomes.append(
                    {
                        **outcome,
                        "status": f"port {svc.port} conflict: listener is not {svc.name}",
                    }
                )
            continue
        log_path = results_dir / "logs" / f"{svc.key}_{run_stamp(now)}.log"
        proc: Any = None
        try:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open("a", encoding="utf-8") as log:
                proc = popen(
                    svc.argv,
                    cwd=str(REPO_ROOT),
                    env=_child_env(),
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    **_detach_kwargs(),
                )
        except OSError as error:
            outcomes.append(
                {
                    **outcome,
                    "status": f"could not start: {error}",
                    "pid": getattr(proc, "pid", None) if proc is not None else None,
                    "log": display_path(log_path),
                }
            )
            continue
        status = f"not answering after {wait_s:g} s"
        saw_unverified_listener = False
        deadline = time.monotonic() + wait_s
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                if listening(svc.port):
                    if verify(svc):
                        status = (
                            f"port {svc.port} conflict: exited with code {proc.returncode} "
                            f"(another {svc.name} instance took the port)"
                        )
                    else:
                        status = (
                            f"port {svc.port} conflict: exited with code {proc.returncode} "
                            "(another process took the port)"
                        )
                else:
                    status = f"exited with code {proc.returncode}"
                break
            if listening(svc.port):
                if verify(svc):
                    if proc.poll() is not None:
                        status = (
                            f"port {svc.port} conflict: exited with code {proc.returncode} "
                            f"(another {svc.name} instance took the port)"
                        )
                    else:
                        status = "started"
                    break
                saw_unverified_listener = True
            sleep(SERVICE_POLL_S)
        else:
            if proc.poll() is not None:
                status = f"exited with code {proc.returncode}"
            elif saw_unverified_listener or (listening(svc.port) and not verify(svc)):
                status = f"port {svc.port} conflict: listener is not {svc.name}"
        outcomes.append(
            {**outcome, "status": status, "pid": proc.pid, "log": display_path(log_path)}
        )
    return outcomes


def print_services(outcomes: list[dict[str, Any]]) -> None:
    print("== Services ==")
    for out in outcomes:
        if out["status"] == "already running":
            print(f"OK    {out['name']} already running on {out['url']}")
        elif out["status"] == "started":
            print(
                f"OK    started {out['name']} on {out['url']} (pid {out['pid']}, log "
                f"{out['log']}; stop: {stop_command(out['pid'])})"
            )
        else:
            details: list[str] = []
            if out.get("pid") is not None:
                details.append(f"pid {out['pid']}; stop: {stop_command(out['pid'])}")
            if out.get("log"):
                details.append(f"see {out['log']}")
            suffix = f" ({', '.join(details)})" if details else ""
            print(f"FAIL  {out['name']} {out['status']}{suffix}")


# -- --plan-data-run -----------------------------------------------------------------------------


def data_run_plan(
    *,
    results_dir: Path,
    weights_path: Path,
    neural: NeuralWeights | None,
    trials: int = DEFAULT_PLAN_TRIALS,
    remote: bool = False,
    now: datetime | None = None,
) -> list[str]:
    """The safe, sequential morning data run, with fresh file names that overwrite nothing."""
    stamp = run_stamp(now)
    anchor = _arg(non_overwriting_path(results_dir / "tablet_anchor.json"))
    level = _arg(non_overwriting_path(results_dir / "tablet_level.json"))
    affine_csv = _arg(trials_csv_path("affine", results_dir, now))
    neural_csv = _arg(trials_csv_path("neural", results_dir, now))
    finetune_dir = _arg(non_overwriting_path(results_dir / f"neural_finetune_{stamp}"))
    weights = _arg(weights_path)
    port = chart_port()
    # --level-file drives the local arm only; the Jetson service keeps its own tablet height.
    level_flag = "" if remote else f" --level-file {level}"
    gate_cal_flags = "" if remote else f" --anchor-file {anchor} --level-file {level}"
    results_flag = (
        ""
        if results_dir.resolve() == (REPO_ROOT / "results").resolve()
        else f" --results-dir {_arg(results_dir)}"
    )
    bench = "python scripts/run_tap_bench.py --tapper dobot"

    lines = [
        f"Data-run plan {stamp}: nothing here runs by itself. Arm commands print a checklist",
        "first; re-run them with --yes once it is confirmed. Ctrl+C halts and lifts the arm.",
        f"Fresh files (nothing is overwritten): {anchor}, {level}, {affine_csv}, {neural_csv}",
        "",
        "(a) Home, red-dot anchor and 5-point probe",
    ]
    if remote:
        lines.append(
            "  # DOBOT_URL is set: probe with the arm on this laptop, or set the Jetson's tablet "
            "height (docs/DOBOT_ON_JETSON.md)"
        )
    lines += [
        "  python scripts/dobot_check.py --home              # prints the homing routine",
        "  python scripts/dobot_check.py --home --yes        # homes the arm (workspace clear)",
        "  # place the iPad centred near arm (220, 0), within ~15 mm in y, so the --calibrate",
        "  # corners stay inside the 310 mm reach; never open the app URL in a laptop browser tab",
        "  python scripts/ipad_screen.py centre              # red centre dot on the iPad",
        "  # hold the unlock button, put the stylus ~0.5-1 mm above the red dot (not touching):",
        f"  python scripts/tablet_probe.py --save-anchor --anchor-file {anchor}   # read-only",
        "  python scripts/ipad_screen.py app                 # centre mode ignores touches (423)",
        f"  # {preflight.tablet_z_floor_advice()}",
        f"  python scripts/tablet_probe.py --anchor-file {anchor} --out {level}   # plan only",
        f"  python scripts/tablet_probe.py --anchor-file {anchor} --out {level} "
        "--max-travel 8 --yes   # centre + 4 corners",
        "  # copy the printed DOBOT_TABLET_Z=... line into .env, then:",
        f"  python scripts/demo_preflight.py{results_flag}{gate_cal_flags}"
        "   # must PASS before (b)",
        "",
        f"(b) {trials} real taps, classical baseline (--corrector affine)",
        "  # stop the chart from --launch-services first (use the stop command printed under "
        "Services)",
        f"  python scripts/live_chart.py --port {port} --csv {affine_csv}",
        f"  {bench} --corrector affine --trials {trials} --calibrate{level_flag} "
        f"--out {affine_csv}",
        "",
        "(c) Fit noise and the bump threshold from those taps (read-only)",
        f"  python -m benelux_hack.bench_fit {affine_csv}",
        r'  # first: $env:PYTHONPATH = "$PWD\src"; note noise_mm, bumps, recommended_jump_mm',
        "",
        f"(d) {trials} real taps, tonight's neural corrector (its own CSV)",
    ]
    if neural is None:
        lines.append(f"  # {weights} is missing or invalid: fetch it first, then re-run this plan")
        lines += [f"  {command}" for command in neural_fetch_commands(weights_path)]
    lines += [
        f"  python scripts/live_chart.py --port {port} --csv {neural_csv}   # restart the chart",
        f"  {bench} --corrector neural --weights {weights} --trials {trials} --calibrate"
        f"{level_flag} --out {neural_csv}",
        "",
        "(e) Optional, while (d) runs: ~10 min CPU training anchored to the real taps",
        f"  python scripts/train_neural_corrector.py --hours {FINETUNE_HOURS:g} --threads 2 "
        f"--trials-csv {affine_csv} --out {finetune_dir}",
        "  # switch --weights to its best.npz only if its best_summary.json composite beats "
        "tonight's",
    ]
    return lines


# -- main ----------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json", action="store_true", help="print machine-readable JSON only")
    parser.add_argument(
        "--launch-services",
        action="store_true",
        help="start app/server.py and scripts/live_chart.py if their ports are free",
    )
    parser.add_argument(
        "--plan-data-run",
        action="store_true",
        help="print the safe data-collection commands (alone: the plan only, no status)",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=DEFAULT_PLAN_TRIALS,
        help=f"taps per run in the plan (default: {DEFAULT_PLAN_TRIALS})",
    )
    parser.add_argument(
        "--chart-csv", type=Path, help="trials CSV for the launched live chart (default: its own)"
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=REPO_ROOT / "results",
        help="results folder (default: results/)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=HTTP_TIMEOUT_S,
        help=f"HTTP probe timeout in seconds (default: {HTTP_TIMEOUT_S:g})",
    )
    args = parser.parse_args(argv)
    if args.trials < 1:
        parser.error("--trials must be >= 1")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be a positive finite number")

    results_dir = args.results_dir.resolve()
    ctx = Context(results_dir=results_dir, timeout=args.timeout, lan_ip=preflight.detect_lan_ipv4())
    report: dict[str, Any] = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "lan_ipv4": ctx.lan_ip,
        "ipad_url": ipad_url(ctx.lan_ip),
    }
    exit_code = 0
    launch_ok = True

    if args.launch_services:
        try:
            services = service_specs(chart_csv=args.chart_csv)
        except ValueError as error:
            parser.error(str(error))
        outcomes = launch_services(services, results_dir=results_dir)
        report["services"] = outcomes
        if not args.json:
            print_services(outcomes)
        launch_ok = all(o["status"] in ("started", "already running") for o in outcomes)
        if not launch_ok:
            exit_code = 1

    if args.plan_data_run and not args.launch_services:
        ctx.neural = check_neural_weights(Reporter(quiet=True), results_dir=results_dir)
    else:
        sections = run_status(ctx, quiet=args.json)
        failures = count_levels(sections, "FAIL")
        warnings = count_levels(sections, "WARN")
        report.update(sections=sections, failures=failures, warnings=warnings)
        report["ready"] = failures == 0 and launch_ok
        if failures:
            exit_code = 1
        if not args.json:
            launch_note = " (service launch failed)" if not launch_ok else ""
            print(
                f"\nConnect-and-go: {failures} FAIL, {warnings} WARN{launch_note}. Fix FAIL lines "
                "first (each names its fix); iPad URL: " + report["ipad_url"]
            )

    if args.plan_data_run:
        weights_path, _ = preflight.resolve_neural_weights_path(results_dir)
        plan = data_run_plan(
            results_dir=results_dir,
            weights_path=weights_path,
            neural=ctx.neural,
            trials=args.trials,
            remote=bool(config.get("DOBOT_URL")),
        )
        report["plan"] = plan
        if not args.json:
            print()
            print("\n".join(plan))

    if args.json:
        print(json.dumps(report, indent=2))
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
