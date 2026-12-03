"""Friday demo preflight checker (read-only) and offline end-to-end simulator rehearsal.

    python scripts/demo_preflight.py              # read-only hardware/app readiness check
    python scripts/demo_preflight.py --rehearse   # offline end-to-end sim check (zero hardware)

Default mode NEVER moves the arm, NEVER opens a serial port, and NEVER modifies results/. It
checks `.env` / Dobot config, `results/tablet_level.json` & `results/tablet_anchor.json`, the
tablet app (`/api/current` and `/api/screen` fullscreen/app state), optional `DOBOT_URL` and
`VLM_URL` health endpoints, and prints ready-to-paste Friday Demo v1 commands.

`--rehearse` starts `app/server.py` on an ephemeral localhost port in a temp dir, runs
`scripts/run_tap_bench.py --tapper sim --corrector affine --trials 25 --bump-at 15`, verifies
`trials.csv` & `taps.csv` rows, pre-bump convergence and post-bump recovery, tears everything down
cleanly, and exits 0 only on pass.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from benelux_hack import config, preflight  # noqa: E402
from benelux_hack.preflight import (  # noqa: E402
    HTTP_TIMEOUT_S,
    ProbeError,
    Reporter,
    check_dobot_connection,
    check_dobot_tablet_z,
    check_vlm_health,
    finite_number,
    probe_http_json,
    resolve_app_url,
)
from benelux_hack.tablet_probe import RESIDUAL_WARN_MM, TILT_WARN_DEG  # noqa: E402

DEFAULT_CHART_PORT = 8050
DEFAULT_JUMP_MM = 2.0
DEFAULT_DEMO_TRIALS = 40
REHEARSE_TRIALS = 25
REHEARSE_BUMP_AT = 15
REHEARSE_TIMEOUT_S = 60.0
REHEARSE_PRE_BUMP_MAX_MM = 1.0
REHEARSE_BUMP_PEAK_MIN_MM = 1.5
REHEARSE_POST_BUMP_MAX_MM = 1.2
Z_MISMATCH_WARN_MM = 0.5

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_SERVER_PATH = REPO_ROOT / "app" / "server.py"
RUN_TAP_BENCH_PATH = REPO_ROOT / "scripts" / "run_tap_bench.py"


@dataclass(frozen=True)
class RehearsalReport:
    ok: bool
    trials_count: int
    taps_count: int
    initial_error_mm: float
    pre_bump_mean_mm: float
    bump_peak_mm: float
    post_bump_mean_mm: float
    issues: list[str] = field(default_factory=list)


def _chart_port() -> int:
    raw = config.get("CHART_PORT")
    if raw is None:
        return DEFAULT_CHART_PORT
    try:
        port = int(raw)
    except ValueError:
        return DEFAULT_CHART_PORT
    return port if 1 <= port <= 65535 else DEFAULT_CHART_PORT


# -- Read-only preflight checks ----------------------------------------------------------------


def check_env_and_dobot(
    rep: Reporter,
    *,
    timeout: float = HTTP_TIMEOUT_S,
) -> float | None:
    """Check `.env`, DOBOT_PORT / DOBOT_URL (/health), and DOBOT_TABLET_Z (with DOBOT_Z_MIN)."""
    if config.ENV_FILE.is_file():
        rep.report("OK", f".env found ({config.ENV_FILE})")
    else:
        rep.report("WARN", f".env not found at {config.ENV_FILE} (reading env vars only)")

    present_ports = (
        preflight.list_serial_ports()
        if config.get("DOBOT_PORT") and not config.get("DOBOT_URL")
        else None
    )
    remote_surface_z = check_dobot_connection(
        rep,
        present_ports,
        timeout=timeout,
        require_configured=True,
        check_pydobot=True,
    )
    return check_dobot_tablet_z(rep, remote_surface_z=remote_surface_z, require_present=True)


def _load_json_dict(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"expected JSON object, got {type(data).__name__}")
    return data


def _extract_anchor_z(record: dict[str, Any]) -> float | None:
    for key in ("z", "anchor_z", "surface_z", "tablet_z"):
        val = finite_number(record.get(key))
        if val is not None:
            return val
    for container in ("centre", "center", "pose", "anchor", "contact"):
        sub = record.get(container)
        if isinstance(sub, dict):
            val = finite_number(sub.get("z"))
            if val is not None:
                return val
    rec = record.get("recommended")
    if isinstance(rec, dict):
        return finite_number(rec.get("DOBOT_TABLET_Z"))
    return None


def _extract_anchor_xy(record: dict[str, Any]) -> tuple[float, float] | None:
    x, y = finite_number(record.get("x")), finite_number(record.get("y"))
    if x is not None and y is not None:
        return (x, y)
    for container in ("centre", "center", "pose", "anchor", "contact"):
        sub = record.get(container)
        if isinstance(sub, dict):
            sx, sy = finite_number(sub.get("x")), finite_number(sub.get("y"))
            if sx is not None and sy is not None:
                return (sx, sy)
    return None


def check_calibration_files(
    rep: Reporter,
    results_dir: Path,
    *,
    active_tablet_z: float | None = None,
) -> None:
    """Summarize `results/tablet_level.json` and `results/tablet_anchor.json` (tilt & height)."""
    level_path = results_dir / "tablet_level.json"
    if not level_path.is_file():
        rep.report(
            "WARN",
            f"{level_path.name} not found in {results_dir}: run scripts/tablet_probe.py to verify "
            "tilt and glass height",
        )
    else:
        try:
            record = _load_json_dict(level_path)
        except (OSError, ValueError) as error:
            rep.report("FAIL", f"{level_path.name} is unreadable or invalid JSON ({error})")
        else:
            tilt = finite_number(record.get("tilt_deg"))
            centre = record.get("centre") if isinstance(record.get("centre"), dict) else {}
            centre_z = finite_number(centre.get("z"))
            recommended = (
                record.get("recommended") if isinstance(record.get("recommended"), dict) else {}
            )
            rec_z = finite_number(recommended.get("DOBOT_TABLET_Z"))
            points = record.get("points") if isinstance(record.get("points"), list) else []
            residuals = [
                abs(r)
                for p in points
                if isinstance(p, dict)
                for r in [finite_number(p.get("residual"))]
                if r is not None
            ]
            max_res = max(residuals) if residuals else None
            warnings = [
                str(w) for w in (record.get("warnings") or []) if isinstance(w, str) and w.strip()
            ]
            parts: list[str] = []
            if centre_z is not None:
                parts.append(f"centre z={centre_z:.2f} mm")
            if tilt is not None:
                parts.append(f"tilt={tilt:.2f} deg")
            if max_res is not None:
                parts.append(f"max residual={max_res:.2f} mm")
            if rec_z is not None:
                parts.append(f"recommended DOBOT_TABLET_Z={rec_z:.2f}")
            if record.get("timestamp"):
                parts.append(f"at {record['timestamp']}")
            summary = ", ".join(parts) or "present (no height/tilt fields)"
            has_issue = (
                (tilt is not None and tilt > TILT_WARN_DEG)
                or (max_res is not None and max_res > RESIDUAL_WARN_MM)
                or bool(warnings)
            )
            rep.report("WARN" if has_issue else "OK", f"tablet_level.json: {summary}")
            for warning in warnings:
                rep.report("WARN", f"tablet_level.json warning: {warning}")
            ref_z = rec_z if rec_z is not None else centre_z
            if (
                active_tablet_z is not None
                and ref_z is not None
                and abs(active_tablet_z - ref_z) > Z_MISMATCH_WARN_MM
            ):
                rep.report(
                    "WARN",
                    f"DOBOT_TABLET_Z ({active_tablet_z:.2f} mm) differs from tablet_level.json "
                    f"({ref_z:.2f} mm) by {abs(active_tablet_z - ref_z):.2f} mm",
                )

    anchor_path = results_dir / "tablet_anchor.json"
    if not anchor_path.is_file():
        rep.report("INFO", f"{anchor_path.name} not found in {results_dir} (optional anchor file)")
    else:
        try:
            record = _load_json_dict(anchor_path)
        except (OSError, ValueError) as error:
            rep.report("FAIL", f"{anchor_path.name} is unreadable or invalid JSON ({error})")
        else:
            anchor_z = _extract_anchor_z(record)
            tilt = finite_number(record.get("tilt_deg"))
            xy = _extract_anchor_xy(record)
            warnings = [
                str(w) for w in (record.get("warnings") or []) if isinstance(w, str) and w.strip()
            ]
            stamp = record.get("timestamp") or record.get("saved_at")
            parts = []
            if anchor_z is not None:
                parts.append(f"z={anchor_z:.2f} mm")
            if tilt is not None:
                parts.append(f"tilt={tilt:.2f} deg")
            if xy is not None:
                parts.append(f"xy=({xy[0]:.1f}, {xy[1]:.1f}) mm")
            if stamp:
                parts.append(f"at {stamp}")
            summary = ", ".join(parts) or f"keys={sorted(record)}"
            has_issue = (tilt is not None and tilt > TILT_WARN_DEG) or bool(warnings)
            rep.report("WARN" if has_issue else "OK", f"tablet_anchor.json: {summary}")
            for warning in warnings:
                rep.report("WARN", f"tablet_anchor.json warning: {warning}")
            if (
                active_tablet_z is not None
                and anchor_z is not None
                and abs(active_tablet_z - anchor_z) > Z_MISMATCH_WARN_MM
            ):
                rep.report(
                    "WARN",
                    f"DOBOT_TABLET_Z ({active_tablet_z:.2f} mm) differs from tablet_anchor.json "
                    f"({anchor_z:.2f} mm) by {abs(active_tablet_z - anchor_z):.2f} mm",
                )


def check_app_and_screen(
    rep: Reporter,
    *,
    app_url: str | None = None,
    timeout: float = HTTP_TIMEOUT_S,
) -> None:
    """Verify app server `/api/current` and `/api/screen` (`shown.display == fullscreen`, `app`)."""
    try:
        base_url = resolve_app_url(app_url)
    except ValueError as error:
        rep.report("FAIL", str(error))
        return

    try:
        current = probe_http_json(f"{base_url}/api/current", timeout=timeout)
    except ProbeError as error:
        rep.report(
            "FAIL",
            f"tablet app unreachable at {base_url} ({error}) — start with `python app/server.py`",
        )
        return
    if "trial_id" not in current:
        rep.report("FAIL", f"{base_url}/api/current returned unexpected JSON (missing trial_id)")
        return
    rep.report(
        "OK",
        f"tablet app /api/current OK at {base_url} "
        f"(trial_id={current.get('trial_id')}, run_id={current.get('run_id')})",
    )

    try:
        screen = probe_http_json(f"{base_url}/api/screen", timeout=timeout)
    except ProbeError as error:
        rep.report("FAIL", f"tablet app /api/screen failed ({error})")
        return

    server_mode = screen.get("mode")
    if server_mode != "app":
        rep.report(
            "FAIL",
            f"app server screen mode is {server_mode!r}, expected 'app' "
            "(run: python scripts/ipad_screen.py app)",
        )

    shown = screen.get("shown")
    if not isinstance(shown, dict):
        rep.report(
            "FAIL",
            "no tablet page reported /api/screen yet (shown is null): open the app URL on the "
            "iPad and tap once to enter fullscreen",
        )
        return

    shown_mode = shown.get("mode")
    display = shown.get("display")
    screen_ok = True
    if shown_mode != "app":
        screen_ok = False
        rep.report("FAIL", f"tablet reports shown.mode={shown_mode!r}, expected 'app'")
    if display != "fullscreen":
        screen_ok = False
        rep.report(
            "FAIL",
            f"tablet reports shown.display={display!r}, expected 'fullscreen' "
            "(tap the iPad page once for fullscreen)",
        )
    if screen_ok and server_mode == "app":
        rep.report(
            "OK",
            f"tablet screen OK: mode=app, display=fullscreen, "
            f"css_px={shown.get('css_px')}, at={shown.get('at')}",
        )

    srv_ver = screen.get("version")
    shown_ver = shown.get("version")
    if (
        isinstance(srv_ver, int)
        and not isinstance(srv_ver, bool)
        and isinstance(shown_ver, int)
        and not isinstance(shown_ver, bool)
        and shown_ver < srv_ver
    ):
        rep.report("WARN", f"tablet shown.version={shown_ver} lags server version={srv_ver}")


def format_demo_commands(
    *,
    jump_mm: float = DEFAULT_JUMP_MM,
    trials: int = DEFAULT_DEMO_TRIALS,
    chart_port: int | None = None,
) -> str:
    """Return ready-to-paste Friday Demo v1 commands with matching --jump-mm and ?bump=."""
    port = _chart_port() if chart_port is None else chart_port
    jump = f"{jump_mm:g}"
    lines = [
        f"Friday Demo v1 commands (--corrector affine, matching --jump-mm {jump} & ?bump={jump}):",
        "  1. Tablet app (if not running):",
        "     python app/server.py",
        "  2. Live chart (open in browser / projector):",
        f"     python scripts/live_chart.py --port {port}",
        f"     URL: http://127.0.0.1:{port}/?bump={jump}",
        "  3. Live Dobot demo run (4-corner calibrate + affine corrector):",
        f"     python scripts/run_tap_bench.py --tapper dobot --corrector affine "
        f"--jump-mm {jump} --trials {trials} --calibrate --yes",
        "  4. Offline sim backup (zero hardware):",
        f"     python scripts/run_tap_bench.py --tapper sim --corrector affine "
        f"--jump-mm {jump} --trials 60 --bump-at 30",
    ]
    return "\n".join(lines)


def run_preflight(
    *,
    app_url: str | None = None,
    results_dir: Path | None = None,
    timeout: float = HTTP_TIMEOUT_S,
    quiet: bool = False,
) -> Reporter:
    rep = Reporter(quiet=quiet)
    active_z = check_env_and_dobot(rep, timeout=timeout)
    check_calibration_files(
        rep,
        results_dir or (config.REPO_ROOT / "results"),
        active_tablet_z=active_z,
    )
    check_app_and_screen(rep, app_url=app_url, timeout=timeout)
    check_vlm_health(rep, timeout=timeout)
    return rep


# -- Offline rehearsal mode (--rehearse) -------------------------------------------------------


def verify_rehearsal_outputs(
    trials_csv: Path,
    taps_csv: Path,
    *,
    expected_trials: int = REHEARSE_TRIALS,
    bump_at: int = REHEARSE_BUMP_AT,
    pre_bump_max_mm: float = REHEARSE_PRE_BUMP_MAX_MM,
    bump_peak_min_mm: float = REHEARSE_BUMP_PEAK_MIN_MM,
    post_bump_max_mm: float = REHEARSE_POST_BUMP_MAX_MM,
) -> RehearsalReport:
    """Verify `trials.csv` & `taps.csv` rows, pre-bump convergence, and post-bump recovery."""
    issues: list[str] = []
    errors: list[float] = []
    trial_ids: list[int] = []
    taps_count = 0

    if not (0 < bump_at < expected_trials):
        issues.append(f"invalid bump_at={bump_at} for expected_trials={expected_trials}")

    if not trials_csv.is_file():
        issues.append(f"trials.csv missing at {trials_csv}")
    else:
        with trials_csv.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            required_cols = {
                "trial_id",
                "error_mm",
                "command_x_mm",
                "command_y_mm",
                "touch_x_mm",
                "touch_y_mm",
            }
            missing_cols = required_cols - set(reader.fieldnames or [])
            if missing_cols:
                issues.append(f"trials.csv missing columns: {sorted(missing_cols)}")
            else:
                for row in reader:
                    tid = finite_number(row.get("trial_id"))
                    err = finite_number(row.get("error_mm"))
                    coords_ok = all(
                        finite_number(row.get(col)) is not None
                        for col in ("command_x_mm", "command_y_mm", "touch_x_mm", "touch_y_mm")
                    )
                    if (
                        tid is None
                        or not tid.is_integer()
                        or err is None
                        or err < 0
                        or not coords_ok
                    ):
                        issues.append(f"trials.csv has invalid row: {row!r}")
                        break
                    trial_ids.append(int(tid))
                    errors.append(err)

    if len(errors) != expected_trials:
        issues.append(f"trials.csv has {len(errors)} rows, expected {expected_trials}")
    elif trial_ids != list(range(1, expected_trials + 1)):
        issues.append(
            f"trials.csv trial_ids are {trial_ids[:5]}..{trial_ids[-2:]}, "
            f"expected 1..{expected_trials}"
        )

    if not taps_csv.is_file():
        issues.append(f"taps.csv missing at {taps_csv}")
    else:
        with taps_csv.open(newline="", encoding="utf-8") as handle:
            tap_rows = list(csv.DictReader(handle))
        taps_count = len(tap_rows)
        if taps_count != expected_trials:
            issues.append(f"taps.csv has {taps_count} rows, expected {expected_trials}")
        else:
            tap_ids: list[int] = []
            for row in tap_rows:
                tid = finite_number(row.get("trial_id"))
                tx = finite_number(row.get("touch_x"))
                ty = finite_number(row.get("touch_y"))
                if (
                    tid is None
                    or not tid.is_integer()
                    or tx is None
                    or ty is None
                    or not (row.get("object") or "").strip()
                ):
                    issues.append(f"taps.csv has invalid row: {row!r}")
                    break
                tap_ids.append(int(tid))
            if not issues and tap_ids != list(range(1, expected_trials + 1)):
                issues.append(f"taps.csv trial_ids do not match 1..{expected_trials}")

    initial_err = errors[0] if errors else math.nan
    before = errors[:bump_at] if 0 < bump_at < len(errors) else []
    after = errors[bump_at:] if 0 < bump_at < len(errors) else []
    pre_bump_mean = statistics.fmean(before[-5:]) if len(before) >= 5 else math.nan
    bump_peak = max(after[:3]) if after else math.nan
    post_bump_mean = statistics.fmean(after[-5:]) if len(after) >= 5 else math.nan

    if not issues:
        if not (math.isfinite(pre_bump_mean) and pre_bump_mean < pre_bump_max_mm):
            issues.append(
                f"pre-bump mean error {pre_bump_mean:.2f} mm did not converge below "
                f"{pre_bump_max_mm:g} mm"
            )
        if math.isfinite(initial_err) and math.isfinite(pre_bump_mean):
            if pre_bump_mean >= initial_err:
                issues.append(
                    f"pre-bump mean error ({pre_bump_mean:.2f} mm) did not improve over initial "
                    f"error ({initial_err:.2f} mm)"
                )
        if not (math.isfinite(bump_peak) and bump_peak >= bump_peak_min_mm):
            issues.append(
                f"bump peak {bump_peak:.2f} mm is below expected perturbation "
                f"{bump_peak_min_mm:g} mm"
            )
        if not (math.isfinite(post_bump_mean) and post_bump_mean < post_bump_max_mm):
            issues.append(
                f"post-bump mean error {post_bump_mean:.2f} mm did not recover below "
                f"{post_bump_max_mm:g} mm"
            )
        if math.isfinite(bump_peak) and math.isfinite(post_bump_mean):
            if post_bump_mean >= bump_peak * 0.5:
                issues.append(
                    f"post-bump mean ({post_bump_mean:.2f} mm) did not drop below half of bump "
                    f"peak ({bump_peak:.2f} mm)"
                )

    return RehearsalReport(
        ok=not issues,
        trials_count=len(errors),
        taps_count=taps_count,
        initial_error_mm=initial_err,
        pre_bump_mean_mm=pre_bump_mean,
        bump_peak_mm=bump_peak,
        post_bump_mean_mm=post_bump_mean,
        issues=issues,
    )


def _wait_server_ready(base_url: str, *, timeout_s: float = 5.0) -> None:
    deadline = time.monotonic() + timeout_s
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        try:
            probe_http_json(f"{base_url}/api/current", timeout=0.5)
            return
        except ProbeError as error:
            last_error = error
            time.sleep(0.05)
    raise RuntimeError(f"rehearsal app server did not become ready at {base_url}: {last_error}")


def _load_app_server_module(taps_file: Path, board_file: Path) -> Any:
    spec = importlib.util.spec_from_file_location("demo_preflight_app_server", APP_SERVER_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load {APP_SERVER_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.TAPS_FILE = taps_file
    module.BOARD_FILE = board_file
    return module


def run_rehearsal(
    *,
    trials: int = REHEARSE_TRIALS,
    bump_at: int = REHEARSE_BUMP_AT,
    jump_mm: float = DEFAULT_JUMP_MM,
    seed: int = 0,
    timeout_s: float = REHEARSE_TIMEOUT_S,
) -> int:
    """Run an offline, zero-hardware simulation rehearsal through `app/server.py`."""
    try:
        from werkzeug.serving import WSGIRequestHandler, make_server
    except ImportError:
        print("FAIL  --rehearse requires flask/werkzeug: pip install flask")
        return 1

    class QuietHandler(WSGIRequestHandler):
        def log_request(self, code: int | str = "-", size: int | str = "-") -> None:
            pass

    with tempfile.TemporaryDirectory(prefix="benelux_rehearse_") as tmp:
        tmp_dir = Path(tmp)
        trials_csv = tmp_dir / "trials.csv"
        taps_csv = tmp_dir / "taps.csv"
        board_json = tmp_dir / "board.json"

        try:
            server_mod = _load_app_server_module(taps_csv, board_json)
        except ImportError as error:
            print(f"FAIL  could not import app/server.py ({error}): pip install flask")
            return 1

        http = make_server(
            "127.0.0.1", 0, server_mod.app, threaded=True, request_handler=QuietHandler
        )
        server_thread = threading.Thread(target=http.serve_forever, daemon=True)
        server_thread.start()
        base_url = f"http://127.0.0.1:{http.server_port}"
        proc: subprocess.Popen[str] | None = None

        try:
            _wait_server_ready(base_url)
            print(f"OK    started offline app/server.py on {base_url}")

            env = dict(os.environ)
            src_dir = str(REPO_ROOT / "src")
            existing_pp = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{existing_pp}" if existing_pp else src_dir
            env.pop("APP_URL", None)
            env.pop("APP_PORT", None)

            cmd = [
                sys.executable,
                str(RUN_TAP_BENCH_PATH),
                "--tapper",
                "sim",
                "--corrector",
                "affine",
                "--jump-mm",
                f"{jump_mm:g}",
                "--trials",
                str(trials),
                "--bump-at",
                str(bump_at),
                "--seed",
                str(seed),
                "--server",
                base_url,
                "--out",
                str(trials_csv),
            ]
            proc = subprocess.Popen(
                cmd,
                cwd=str(REPO_ROOT),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            stdout, stderr = proc.communicate(timeout=timeout_s)
            if proc.returncode != 0:
                print(f"FAIL  run_tap_bench.py exited with code {proc.returncode}")
                if stdout.strip():
                    print("stdout tail:\n" + "\n".join(stdout.strip().splitlines()[-10:]))
                if stderr.strip():
                    print("stderr tail:\n" + "\n".join(stderr.strip().splitlines()[-10:]))
                return 1

            report = verify_rehearsal_outputs(
                trials_csv,
                taps_csv,
                expected_trials=trials,
                bump_at=bump_at,
            )
            print(
                f"{'OK' if report.ok else 'FAIL':<4}  rehearsal: "
                f"trials={report.trials_count}, taps={report.taps_count}, "
                f"initial={report.initial_error_mm:.2f} mm, "
                f"pre-bump(5)={report.pre_bump_mean_mm:.2f} mm, "
                f"bump peak={report.bump_peak_mm:.2f} mm, "
                f"post-bump(5)={report.post_bump_mean_mm:.2f} mm"
            )
            for issue in report.issues:
                print(f"FAIL  {issue}")
            return 0 if report.ok else 1
        except subprocess.TimeoutExpired:
            print(f"FAIL  run_tap_bench.py timed out after {timeout_s:g} s")
            return 1
        except (RuntimeError, OSError) as error:
            print(f"FAIL  rehearsal setup failed: {error}")
            return 1
        except KeyboardInterrupt:
            print("Stopped (Ctrl+C).")
            return 130
        finally:
            if proc is not None:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.communicate(timeout=5.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.communicate(timeout=5.0)
                else:
                    if proc.stdout is not None:
                        proc.stdout.close()
                    if proc.stderr is not None:
                        proc.stderr.close()
            http.shutdown()
            http.server_close()
            server_thread.join(timeout=5.0)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--rehearse",
        action="store_true",
        help="run offline sim rehearsal through app/server.py (zero hardware)",
    )
    parser.add_argument(
        "--app-url",
        help="tablet app URL for read-only preflight (default: APP_URL or APP_PORT)",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        help="directory containing tablet_level.json / tablet_anchor.json (default: results/)",
    )
    parser.add_argument(
        "--jump-mm",
        type=float,
        default=DEFAULT_JUMP_MM,
        help=(
            f"bump-reset threshold for Demo v1 commands and ?bump= URL "
            f"(default: {DEFAULT_JUMP_MM:g})"
        ),
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=DEFAULT_DEMO_TRIALS,
        help=f"trial count for printed Demo v1 command (default: {DEFAULT_DEMO_TRIALS})",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=HTTP_TIMEOUT_S,
        help=f"HTTP probe timeout in seconds (default: {HTTP_TIMEOUT_S:g})",
    )
    args = parser.parse_args(argv)

    if not math.isfinite(args.jump_mm) or args.jump_mm <= 0:
        parser.error("--jump-mm must be a positive finite number")
    if args.trials < 1:
        parser.error("--trials must be >= 1")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be a positive finite number")

    if args.rehearse:
        return run_rehearsal(jump_mm=args.jump_mm)

    rep = run_preflight(
        app_url=args.app_url,
        results_dir=args.results_dir,
        timeout=args.timeout,
    )
    print()
    print(format_demo_commands(jump_mm=args.jump_mm, trials=args.trials))
    if not rep.failures:
        suffix = f" ({rep.warnings} warning(s))" if rep.warnings else ""
        print(f"\nDemo preflight PASSED{suffix}.")
        return 0
    print(f"\nDemo preflight FAILED: {rep.failures} failure(s), {rep.warnings} warning(s).")
    return 1


if __name__ == "__main__":
    sys.exit(main())
