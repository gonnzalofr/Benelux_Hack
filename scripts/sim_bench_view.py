"""Interactive visual simulator for the Dobot tap bench (no hardware, zero external deps).

    python scripts/sim_bench_view.py --open
    python scripts/sim_bench_view.py --from-csv results/trials.csv --open

Serves a single self-contained HTML5 Canvas page backed by the real Python `SimTablet` and
correctors (`none`, `offset`, `affine`). Shows a top-down Dobot Magician base and 2-link planar
arm moving to each commanded point, clicking the tablet, adapting online and recovering after a
live `SimTablet.bump()`.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from benelux_hack import config  # noqa: E402
from benelux_hack.bench import (  # noqa: E402
    AffineCorrector,
    Corrector,
    MeanOffsetCorrector,
    NoCorrection,
    Point,
    distance,
)
from benelux_hack.bench_fit import (  # noqa: E402
    DEFAULT_WORKSPACE,
    SimConfig,
    fit_sim_config,
    in_workspace,
    load_trial_pairs,
    recommend_jump_mm,
    tap_in_bounds,
)
from benelux_hack.bench_sim import CENTRE_MM, SimTablet, nominal_frame  # noqa: E402

CORRECTORS = ("none", "offset", "affine")
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8070
TARGET_MARGIN_PX = 100
ROLLING_WINDOW = 10
MAX_HISTORY = 300
MAX_BODY_BYTES = 65_536
# The arm in the view is a schematic 2-link drawing, not Dobot geometry: the real Magician's links
# move in a vertical plane that turns with the base (135 and 147 mm plus the end-effector offset),
# so from above it is a straight line from the base. These lengths just reach the whole workspace.
ARM_L1_MM = 175.0
ARM_L2_MM = 165.0


def _make_corrector(name: str, centre: Point, jump_mm: float) -> Corrector:
    if name == "affine":
        return AffineCorrector(centre=centre, jump_mm=jump_mm)
    if name == "offset":
        return MeanOffsetCorrector()
    if name == "none":
        return NoCorrection()
    raise ValueError(f"unknown corrector {name!r}; expected one of {CORRECTORS}")


def _actual_tablet_corners_mm(tablet: SimTablet) -> list[list[float]]:
    """Physical tablet corners in arm mm, inverting the linear mounting error of `SimTablet`."""
    cx, cy = CENTRE_MM
    ox, oy = tablet.offset
    cos_r = math.cos(tablet.rotation)
    sin_r = math.sin(tablet.rotation)
    inv_scale = 1.0 / tablet.scale
    corners: list[list[float]] = []
    for corner_px in tablet.frame.corners_px():
        px_mm, py_mm = tablet.frame.to_mm(corner_px)
        dx = px_mm - cx - ox
        dy = py_mm - cy - oy
        ax = cx + inv_scale * (cos_r * dx + sin_r * dy)
        ay = cy + inv_scale * (-sin_r * dx + cos_r * dy)
        corners.append([round(ax, 3), round(ay, 3)])
    return corners


class SimBenchSession:
    """Thread-safe simulation state backed by `SimTablet` and `bench.py` correctors."""

    def __init__(
        self,
        *,
        sim_config: SimConfig | None = None,
        source_csv: str | None = None,
        corrector: str = "affine",
        seed: int = 0,
    ) -> None:
        if corrector not in CORRECTORS:
            raise ValueError(f"unknown corrector {corrector!r}; expected one of {CORRECTORS}")
        self._lock = threading.Lock()
        self.sim_config = sim_config
        self.source_csv = source_csv
        self.corrector_name = corrector
        self.seed = seed
        self.frame = nominal_frame()
        self.jump_mm = recommend_jump_mm(sim_config.noise_mm) if sim_config is not None else 2.0
        self._init_run()

    @classmethod
    def from_csv(
        cls,
        csv_path: Path | str,
        *,
        corrector: str = "affine",
        seed: int = 0,
    ) -> SimBenchSession:
        """Create a session whose `SimTablet` and `jump_mm` are fitted from a real CSV log."""
        path = Path(csv_path)
        cfg = fit_sim_config(load_trial_pairs(path))
        return cls(sim_config=cfg, source_csv=str(path), corrector=corrector, seed=seed)

    def _init_run(self) -> None:
        if self.sim_config is not None:
            self.tablet = self.sim_config.to_tablet(seed=self.seed)
        else:
            self.tablet = SimTablet(seed=self.seed)
        w, h = self.frame.size_px
        centre = self.frame.to_mm((w / 2.0, h / 2.0))
        self.corrector = _make_corrector(self.corrector_name, centre, self.jump_mm)
        self.targets_rng = random.Random(self.seed + 1)
        self.trial_count = 0
        self.missed_count = 0
        self.bump_count = 0
        self.bump_trials: list[int] = []
        self.history: list[dict[str, Any]] = []
        self.last_step: dict[str, Any] | None = None
        self.arm_pos_mm: Point = CENTRE_MM
        self._recent_errors: list[float] = []
        self._error_sum = 0.0
        self._hit_count = 0
        self._pending_bump = False

    def _random_target_mm(self) -> Point:
        w, h = self.frame.size_px
        px = (
            self.targets_rng.uniform(TARGET_MARGIN_PX, w - TARGET_MARGIN_PX),
            self.targets_rng.uniform(TARGET_MARGIN_PX, h - TARGET_MARGIN_PX),
        )
        return self.frame.to_mm(px)

    def _snapshot_unlocked(self) -> dict[str, Any]:
        nominal_corners = [
            [round(p[0], 3), round(p[1], 3)]
            for p in (self.frame.to_mm(c) for c in self.frame.corners_px())
        ]
        rolling_mean = (
            round(sum(self._recent_errors) / len(self._recent_errors), 3)
            if self._recent_errors
            else None
        )
        overall_mean = round(self._error_sum / self._hit_count, 3) if self._hit_count else None
        last_error = (
            self.last_step["error_mm"]
            if self.last_step is not None and not self.last_step["missed"]
            else None
        )
        fitted = None
        if self.sim_config is not None:
            fitted = {**self.sim_config.to_dict(), "source_csv": self.source_csv}
        return {
            "trial_count": self.trial_count,
            "missed_count": self.missed_count,
            "corrector": self.corrector_name,
            "jump_mm": self.jump_mm,
            "seed": self.seed,
            "bump_count": self.bump_count,
            "bump_trials": list(self.bump_trials),
            "last_error_mm": last_error,
            "rolling_mean_mm": rolling_mean,
            "overall_mean_mm": overall_mean,
            "tablet": {
                "centre_mm": [CENTRE_MM[0], CENTRE_MM[1]],
                "size_px": list(self.frame.size_px),
                "nominal_corners_mm": nominal_corners,
                "actual_corners_mm": _actual_tablet_corners_mm(self.tablet),
                "offset_mm": [round(self.tablet.offset[0], 3), round(self.tablet.offset[1], 3)],
                "rotation_deg": round(math.degrees(self.tablet.rotation), 3),
                "scale": round(self.tablet.scale, 5),
                "noise_mm": round(self.tablet.noise_mm, 3),
                "nonlinearity_mm": round(self.tablet.nonlinearity_mm, 3),
            },
            "workspace": {
                "x": list(DEFAULT_WORKSPACE.x),
                "y": list(DEFAULT_WORKSPACE.y),
                "max_reach": DEFAULT_WORKSPACE.max_reach,
            },
            "arm": {
                "base_mm": [0.0, 0.0],
                "l1_mm": ARM_L1_MM,
                "l2_mm": ARM_L2_MM,
                "position_mm": [round(self.arm_pos_mm[0], 3), round(self.arm_pos_mm[1], 3)],
            },
            "fitted_config": fitted,
            "last_step": self.last_step,
            "history": list(self.history),
        }

    def state(self) -> dict[str, Any]:
        with self._lock:
            return self._snapshot_unlocked()

    def step(self, target_mm: Point | None = None) -> dict[str, Any]:
        if target_mm is not None:
            if not all(math.isfinite(v) for v in target_mm):
                raise ValueError("target_mm coordinates must be finite numbers")
            target = (float(target_mm[0]), float(target_mm[1]))
        else:
            target = None
        with self._lock:
            chosen = self._random_target_mm() if target is None else target
            command = self.corrector.command(chosen)
            cmd_ok = in_workspace(command, DEFAULT_WORKSPACE)
            touch_px = tap_in_bounds(self.tablet, command, workspace=DEFAULT_WORKSPACE)
            self.trial_count += 1
            bumped_before = self._pending_bump
            self._pending_bump = False

            if touch_px is None:
                self.missed_count += 1
                if cmd_ok:
                    self.arm_pos_mm = command
                entry: dict[str, Any] = {
                    "trial_id": self.trial_count,
                    "target_mm": [round(chosen[0], 3), round(chosen[1], 3)],
                    "command_mm": [round(command[0], 3), round(command[1], 3)],
                    "touch_mm": None,
                    "error_mm": None,
                    "missed": True,
                    "miss_reason": "off_glass" if cmd_ok else "workspace",
                    "bumped_before": bumped_before,
                    "corrector": self.corrector_name,
                }
            else:
                touch_mm = self.frame.to_mm(touch_px)
                self.corrector.update(command, touch_mm)
                err = distance(touch_mm, chosen)
                self.arm_pos_mm = command
                self._hit_count += 1
                self._error_sum += err
                self._recent_errors.append(err)
                if len(self._recent_errors) > ROLLING_WINDOW:
                    self._recent_errors.pop(0)
                entry = {
                    "trial_id": self.trial_count,
                    "target_mm": [round(chosen[0], 3), round(chosen[1], 3)],
                    "command_mm": [round(command[0], 3), round(command[1], 3)],
                    "touch_mm": [round(touch_mm[0], 3), round(touch_mm[1], 3)],
                    "error_mm": round(err, 3),
                    "missed": False,
                    "miss_reason": None,
                    "bumped_before": bumped_before,
                    "corrector": self.corrector_name,
                }

            self.last_step = entry
            self.history.append(entry)
            if len(self.history) > MAX_HISTORY:
                self.history.pop(0)
            return self._snapshot_unlocked()

    def bump(self, shift_mm: float = 4.0, rotation_deg: float = 1.0) -> dict[str, Any]:
        if not (math.isfinite(shift_mm) and shift_mm >= 0.0 and math.isfinite(rotation_deg)):
            raise ValueError("shift_mm must be finite >= 0 and rotation_deg must be finite")
        with self._lock:
            self.tablet.bump(shift_mm=shift_mm, rotation_deg=rotation_deg)
            self.bump_count += 1
            self.bump_trials.append(self.trial_count)
            self._pending_bump = True
            return self._snapshot_unlocked()

    def reset(self, *, corrector: str | None = None, seed: int | None = None) -> dict[str, Any]:
        if corrector is not None and corrector not in CORRECTORS:
            raise ValueError(f"unknown corrector {corrector!r}; expected one of {CORRECTORS}")
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
            raise ValueError("seed must be an integer")
        with self._lock:
            if corrector is not None:
                self.corrector_name = corrector
            if seed is not None:
                self.seed = seed
            self._init_run()
            return self._snapshot_unlocked()


def _parse_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    try:
        val = float(value)
    except OverflowError as error:
        raise ValueError(f"{name} must be finite, got {value!r}") from error
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return val


def _parse_target(payload: dict[str, Any]) -> Point | None:
    if "target_mm" in payload and payload["target_mm"] is not None:
        raw = payload["target_mm"]
        if not isinstance(raw, list) or len(raw) != 2:
            raise ValueError("target_mm must be a [x_mm, y_mm] pair")
        return (_parse_float(raw[0], "target_mm[0]"), _parse_float(raw[1], "target_mm[1]"))
    if "target_x_mm" in payload or "target_y_mm" in payload:
        if "target_x_mm" not in payload or "target_y_mm" not in payload:
            raise ValueError("both target_x_mm and target_y_mm are required")
        return (
            _parse_float(payload["target_x_mm"], "target_x_mm"),
            _parse_float(payload["target_y_mm"], "target_y_mm"),
        )
    return None


def make_handler(session: SimBenchSession) -> type[BaseHTTPRequestHandler]:
    class SimViewHandler(BaseHTTPRequestHandler):
        timeout = 10

        def _send_bytes(self, status: int, content_type: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, status: int, data: dict[str, Any]) -> None:
            self._send_bytes(
                status,
                "application/json; charset=utf-8",
                json.dumps(data).encode("utf-8"),
            )

        def _read_json(self) -> dict[str, Any]:
            raw_len = self.headers.get("Content-Length")
            if raw_len is None:
                length = 0
            elif not (raw_len.isascii() and raw_len.isdigit()):
                raise ValueError("invalid Content-Length header")
            else:
                length = int(raw_len)
            if length > MAX_BODY_BYTES:
                raise ValueError("request body too large")
            if length == 0:
                return {}
            raw = self.rfile.read(length)
            try:
                parsed = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                raise ValueError(f"invalid JSON body: {error}") from error
            if not isinstance(parsed, dict):
                raise ValueError("JSON body must be an object")
            return parsed

        def do_GET(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                self._send_bytes(
                    HTTPStatus.OK,
                    "text/html; charset=utf-8",
                    PAGE_HTML.encode("utf-8"),
                )
                return
            if path == "/api/state":
                self._send_json(HTTPStatus.OK, session.state())
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"not found: {path}"})

        def do_POST(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            try:
                body = self._read_json()
                if path == "/api/step":
                    target = _parse_target(body)
                    self._send_json(HTTPStatus.OK, session.step(target))
                    return
                if path == "/api/bump":
                    shift = _parse_float(body.get("shift_mm", 4.0), "shift_mm")
                    rot = _parse_float(body.get("rotation_deg", 1.0), "rotation_deg")
                    self._send_json(HTTPStatus.OK, session.bump(shift_mm=shift, rotation_deg=rot))
                    return
                if path == "/api/reset":
                    corr = body.get("corrector")
                    seed = body.get("seed")
                    self._send_json(HTTPStatus.OK, session.reset(corrector=corr, seed=seed))
                    return
            except (TypeError, ValueError) as error:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"not found: {path}"})

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            pass

    return SimViewHandler


def make_server(host: str, port: int, session: SimBenchSession) -> ThreadingHTTPServer:
    """Create a `ThreadingHTTPServer` bound to `(host, port)` serving `session`."""
    server = ThreadingHTTPServer((host, port), make_handler(session))
    server.daemon_threads = True
    return server


def default_port() -> int:
    raw = config.get("SIM_VIEW_PORT")
    if raw is None:
        return DEFAULT_PORT
    try:
        port = int(raw)
    except ValueError as error:
        raise ValueError(f"SIM_VIEW_PORT={raw!r} is not an integer port") from error
    if not 0 <= port <= 65535:
        raise ValueError(f"SIM_VIEW_PORT={port} must be in [0, 65535]")
    return port


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", default=DEFAULT_HOST, help=f"bind host (default {DEFAULT_HOST})")
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help=f"bind port (env SIM_VIEW_PORT or {DEFAULT_PORT})",
    )
    parser.add_argument("--open", action="store_true", help="open the simulator page in a browser")
    parser.add_argument(
        "--from-csv",
        type=Path,
        default=None,
        help="fit SimTablet parameters from a real results/trials.csv log",
    )
    parser.add_argument(
        "--corrector",
        choices=CORRECTORS,
        default="affine",
        help="initial corrector (default affine)",
    )
    parser.add_argument("--seed", type=int, default=0, help="random seed (default 0)")
    args = parser.parse_args(argv)

    try:
        port = default_port() if args.port is None else args.port
        if args.from_csv is not None:
            session = SimBenchSession.from_csv(
                args.from_csv, corrector=args.corrector, seed=args.seed
            )
            cfg = session.sim_config
            assert cfg is not None
            print(
                f"Fitted SimTablet from {args.from_csv} ({cfg.n_trials} trials): "
                f"offset=({cfg.offset_mm[0]:+.2f}, {cfg.offset_mm[1]:+.2f}) mm, "
                f"rot={cfg.rotation_deg:+.2f} deg, scale={cfg.scale:.4f}, "
                f"noise={cfg.noise_mm:.2f} mm, rms={cfg.residual_rms_mm:.2f} mm, "
                f"jump_mm={session.jump_mm:.1f}"
            )
        else:
            session = SimBenchSession(corrector=args.corrector, seed=args.seed)
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    server = make_server(args.host, port, session)
    bound_host, bound_port = server.server_address[:2]
    open_host = "127.0.0.1" if bound_host in ("0.0.0.0", "") else bound_host
    url = f"http://{open_host}:{bound_port}/"
    print(f"Tap bench visual simulator listening at {url} (Ctrl+C to stop)")
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()
    return 0


PAGE_HTML = """\
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Dobot Tap Bench Simulator</title>
<style>
  :root {
    --bg: #08090a;
    --panel: #111214;
    --card: #17191d;
    --border: rgba(255, 255, 255, 0.08);
    --border-strong: rgba(255, 255, 255, 0.16);
    --text: #f7f8f8;
    --muted: #9ca2ad;
    --text-3: #7c818c;
    --accent: #7c84f6;
    --focus: #a5abff;
    --green: #40b57f;
    --red: #d9434a;
    --amber: #e8a23a;
    --blue: #5bc0f8;
    --mono: "Cascadia Mono", Consolas, ui-monospace, SFMono-Regular, Menlo, monospace;
    --sans: Inter, "Segoe UI Variable Text", "Segoe UI", system-ui, -apple-system, sans-serif;
    color-scheme: dark;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background:
      radial-gradient(1000px 460px at 50% -10%, rgba(124, 132, 246, 0.13), transparent 62%),
      var(--bg);
    color: var(--text);
    font-family: var(--sans);
    -webkit-font-smoothing: antialiased;
    min-height: 100vh;
    display: flex;
    flex-direction: column;
  }
  header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 12px max(16px, 1.8vw);
    border-bottom: 1px solid var(--border);
    background: rgba(17, 18, 20, 0.86);
    backdrop-filter: blur(8px);
    gap: 12px;
    flex-wrap: wrap;
  }
  .title-wrap { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  .logo {
    width: 20px;
    height: 20px;
    border-radius: 6px;
    background: linear-gradient(135deg, #a5abff, var(--accent) 55%, #4b52c8);
    box-shadow: 0 0 14px rgba(124, 132, 246, 0.4);
    flex: none;
  }
  h1 { margin: 0; font-size: 16.5px; font-weight: 600; letter-spacing: -0.01em; }
  .pill {
    font-size: 12px;
    padding: 4px 10px;
    border-radius: 999px;
    border: 1px solid var(--border-strong);
    background: rgba(255, 255, 255, 0.03);
    color: var(--muted);
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
  }
  .pill.fitted {
    border-color: rgba(124, 132, 246, 0.45);
    color: #c7cbff;
    background: rgba(124, 132, 246, 0.14);
  }
  .layout {
    flex: 1;
    display: grid;
    grid-template-columns: minmax(0, 1fr) 356px;
    gap: 16px;
    padding: 16px max(16px, 1.8vw) 20px;
    max-width: 1480px;
    width: 100%;
    margin: 0 auto;
  }
  .stage, .sidebar { min-width: 0; }
  @media (max-width: 920px) {
    .layout { grid-template-columns: 1fr; }
  }
  .stage {
    background:
      linear-gradient(180deg, rgba(255, 255, 255, 0.03), rgba(255, 255, 255, 0.006)),
      var(--panel);
    border: 1px solid var(--border);
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.04), 0 12px 36px rgba(0, 0, 0, 0.34);
    border-radius: 14px;
    padding: 12px;
    display: flex;
    flex-direction: column;
    gap: 10px;
    position: relative;
  }
  #benchCanvas {
    width: 100%;
    height: clamp(360px, 62vh, 600px);
    display: block;
    border-radius: 10px;
    border: 1px solid var(--border);
    background: #0b0c0e;
  }
  .stage-bar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 12px;
    color: var(--muted);
    gap: 10px;
    flex-wrap: wrap;
  }
  .legend { display: flex; gap: 14px; align-items: center; flex-wrap: wrap; }
  .dot {
    display: inline-block;
    width: 9px;
    height: 9px;
    border-radius: 50%;
    margin-right: 5px;
    vertical-align: middle;
  }
  .sidebar {
    display: flex;
    flex-direction: column;
    gap: 12px;
  }
  .card {
    background:
      linear-gradient(180deg, rgba(255, 255, 255, 0.03), rgba(255, 255, 255, 0.006)),
      var(--panel);
    border: 1px solid var(--border);
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.04), 0 10px 30px rgba(0, 0, 0, 0.28);
    border-radius: 14px;
    padding: 14px;
  }
  .card h2 {
    margin: 0 0 10px 0;
    font-size: 11.5px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--muted);
  }
  .btn-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
  }
  button {
    appearance: none;
    border: 1px solid var(--border-strong);
    background: var(--card);
    color: var(--text);
    padding: 9px 12px;
    border-radius: 9px;
    font-family: inherit;
    font-size: 13px;
    font-weight: 600;
    cursor: pointer;
    transition: background 0.14s ease, border-color 0.14s ease, transform 0.08s ease;
  }
  button:hover { background: #21242b; border-color: rgba(255, 255, 255, 0.28); }
  button:active { transform: translateY(1px); }
  button:focus-visible, select:focus-visible, input[type=range]:focus-visible {
    outline: 2px solid var(--focus);
    outline-offset: 2px;
  }
  button.primary {
    background: rgba(64, 181, 127, 0.18);
    border-color: rgba(64, 181, 127, 0.65);
    color: #d8f8e8;
  }
  button.primary:hover { background: rgba(64, 181, 127, 0.28); border-color: var(--green); }
  button.running {
    background: rgba(232, 162, 58, 0.2);
    border-color: rgba(232, 162, 58, 0.7);
    color: #fef3c7;
  }
  button.running:hover { background: rgba(232, 162, 58, 0.3); border-color: var(--amber); }
  button.bump {
    background: rgba(217, 67, 74, 0.14);
    border-color: rgba(217, 67, 74, 0.55);
    color: #ffd6d8;
  }
  button.bump:hover { background: rgba(217, 67, 74, 0.24); border-color: var(--red); }
  .field {
    display: flex;
    flex-direction: column;
    gap: 6px;
    margin-top: 10px;
  }
  .field label {
    display: flex;
    justify-content: space-between;
    font-size: 12px;
    color: var(--muted);
    font-variant-numeric: tabular-nums;
  }
  select, input[type=range] {
    width: 100%;
    accent-color: var(--accent);
  }
  select {
    background: var(--card);
    color: var(--text);
    border: 1px solid var(--border-strong);
    border-radius: 9px;
    padding: 8px 10px;
    font-size: 12.5px;
    font-family: var(--mono);
  }
  .stats {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
  }
  .stat {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 9px 10px;
  }
  .stat .k { font-size: 11px; color: var(--muted); }
  .stat .v {
    margin-top: 3px;
    font-size: 18px;
    font-weight: 700;
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
  }
  .good { color: var(--green); }
  .warn { color: var(--amber); }
  .bad { color: var(--red); }
  #chartCanvas {
    width: 100%;
    height: 124px;
    display: block;
    background: #0b0c0e;
    border: 1px solid var(--border);
    border-radius: 10px;
  }
  .kv {
    display: grid;
    grid-template-columns: auto 1fr;
    gap: 6px 12px;
    font-size: 12px;
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
  }
  .kv .k { color: var(--muted); }
  .kv .v { text-align: right; color: var(--text); }
  .toast {
    position: absolute;
    top: 22px;
    left: 24px;
    padding: 6px 12px;
    border-radius: 999px;
    border: 1px solid rgba(232, 162, 58, 0.5);
    background: rgba(17, 18, 20, 0.92);
    backdrop-filter: blur(8px);
    color: #fef3c7;
    font-size: 12px;
    font-weight: 600;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.4);
    opacity: 0;
    pointer-events: none;
    transition: opacity 0.18s ease;
  }
  .toast.show { opacity: 1; }
  @media (prefers-reduced-motion: reduce) {
    button, .toast { transition: none; }
    button:active { transform: none; }
  }
</style>
</head>
<body>
<header>
  <div class="title-wrap">
    <span class="logo" aria-hidden="true"></span>
    <h1>Dobot Magician Tap Bench Simulator</h1>
    <span id="sourceBadge" class="pill">Default SimTablet</span>
  </div>
  <span id="coordReadout" class="pill">hover tablet to inspect mm</span>
</header>

<main class="layout">
  <section class="stage" aria-label="Interactive top-down bench simulation">
    <div id="toast" class="toast" role="status" aria-live="polite" aria-atomic="true">
      Tablet bumped!
    </div>
    <canvas
      id="benchCanvas"
      role="img"
      aria-label="Top-down Dobot Magician arm and tablet simulator"
    ></canvas>
    <div class="stage-bar">
      <div class="legend">
        <span><i class="dot" aria-hidden="true" style="background:#40b57f"></i>Target</span>
        <span><i class="dot" aria-hidden="true" style="background:#d9434a"></i>Click landing</span>
        <span>
          <i class="dot" aria-hidden="true" style="background:#e8a23a"></i>Error / physical shift
        </span>
        <span>
          <i class="dot" aria-hidden="true" style="background:#5bc0f8"></i>Commanded stylus
        </span>
      </div>
      <span>Click anywhere on the tablet to tap that target</span>
    </div>
  </section>

  <aside class="sidebar">
    <section class="card" aria-label="Simulation controls">
      <h2>Controls</h2>
      <div class="btn-grid">
        <button
          type="button"
          id="toggleBtn"
          class="primary"
          aria-pressed="false"
          title="Start or pause auto-tapping (Space)"
        >Start</button>
        <button type="button" id="stepBtn" title="Run one tap trial (N)">Step 1 Tap</button>
        <button
          type="button"
          id="bumpBtn"
          class="bump"
          title="Shift and rotate the simulated tablet (B)"
        >Bump Tablet</button>
        <button
          type="button"
          id="resetBtn"
          title="Reset trial history and corrector (R)"
        >Reset</button>
      </div>
      <div class="field">
        <label for="correctorSel"><span>Corrector</span><span id="jumpLabel"></span></label>
        <select id="correctorSel">
          <option value="affine">affine (RLS + bump reset)</option>
          <option value="offset">offset (mean EMA)</option>
          <option value="none">none (baseline)</option>
        </select>
      </div>
      <div class="field">
        <label for="speedRange"><span>Speed</span><span id="speedVal">1.5x</span></label>
        <input id="speedRange" type="range" min="0.5" max="4.0" step="0.25" value="1.5" />
      </div>
    </section>

    <section class="card" aria-label="Live simulation statistics">
      <h2>Live Stats</h2>
      <div class="stats">
        <div class="stat"><div class="k">Trial #</div><div id="statTrial" class="v">0</div></div>
        <div class="stat"><div class="k">Last Error</div><div id="statErr" class="v">-</div></div>
        <div class="stat">
          <div class="k">Rolling Mean (10)</div><div id="statMean" class="v">-</div>
        </div>
        <div class="stat"><div class="k">Bumps</div><div id="statBumps" class="v">0</div></div>
      </div>
      <div style="margin-top:10px">
        <canvas
          id="chartCanvas"
          role="img"
          aria-label="Recent tap error history in millimetres"
        ></canvas>
      </div>
    </section>

    <section class="card" aria-label="Tablet model parameters">
      <h2>Tablet Model</h2>
      <div id="modelKv" class="kv"></div>
    </section>
  </aside>
</main>

<script>
(() => {
  const benchCanvas = document.getElementById("benchCanvas");
  const ctx = benchCanvas.getContext("2d");
  const chartCanvas = document.getElementById("chartCanvas");
  const chartCtx = chartCanvas.getContext("2d");

  const toggleBtn = document.getElementById("toggleBtn");
  const stepBtn = document.getElementById("stepBtn");
  const bumpBtn = document.getElementById("bumpBtn");
  const resetBtn = document.getElementById("resetBtn");
  const correctorSel = document.getElementById("correctorSel");
  const speedRange = document.getElementById("speedRange");
  const speedVal = document.getElementById("speedVal");
  const sourceBadge = document.getElementById("sourceBadge");
  const coordReadout = document.getElementById("coordReadout");
  const jumpLabel = document.getElementById("jumpLabel");
  const statTrial = document.getElementById("statTrial");
  const statErr = document.getElementById("statErr");
  const statMean = document.getElementById("statMean");
  const statBumps = document.getElementById("statBumps");
  const modelKv = document.getElementById("modelKv");
  const toastEl = document.getElementById("toast");

  let state = null;
  let running = false;
  let inFlight = false;
  let generation = 0;
  let autoTimer = null;
  let toastTimer = null;
  let hoverMm = null;
  let queuedTarget = null;

  const anim = {
    armFrom: [220, 0],
    armTo: [220, 0],
    armNow: [220, 0],
    moveStart: 0,
    moveMs: 360,
    moving: false,
    pendingTarget: null,
    pulseStart: 0,
    pulseMs: 420,
    pulsePos: null,
    pulseMissed: false,
    onDone: null,
  };

  function speedFactor() {
    return parseFloat(speedRange.value) || 1.5;
  }

  function prefersReducedMotion() {
    return Boolean(
      window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches
    );
  }

  function showToast(msg) {
    toastEl.textContent = msg;
    toastEl.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toastEl.classList.remove("show"), 1300);
  }

  async function api(method, path, body) {
    const opts = { method, headers: { "Content-Type": "application/json" } };
    if (body !== undefined) opts.body = JSON.stringify(body);
    const res = await fetch(path, opts);
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || ("HTTP " + res.status));
    return data;
  }

  function worldView() {
    const w = benchCanvas.clientWidth;
    const h = benchCanvas.clientHeight;
    // Arm mm bounds: x in [-45, 335], y in [-175, 175].
    // Screen right = -y, screen up = +x (Dobot base at bottom-center, tablet on top).
    const pad = 22;
    const spanX = 380;
    const spanY = 350;
    const scale = Math.min((w - 2 * pad) / spanY, (h - 2 * pad) / spanX);
    const ox = w / 2;
    const oy = h - pad - 45 * scale;
    return { w, h, scale, ox, oy };
  }

  function mmToCanvas(pt, view) {
    return [view.ox - pt[1] * view.scale, view.oy - pt[0] * view.scale];
  }

  function canvasToMm(cx, cy, view) {
    return [(view.oy - cy) / view.scale, (view.ox - cx) / view.scale];
  }

  function solve2LinkIK(target, l1, l2) {
    const x = target[0], y = target[1];
    const rRaw = Math.hypot(x, y);
    const rMin = Math.abs(l1 - l2) + 2;
    const rMax = l1 + l2 - 1;
    const r = Math.max(rMin, Math.min(rMax, rRaw));
    const ux = rRaw > 1e-6 ? x / rRaw : 1;
    const uy = rRaw > 1e-6 ? y / rRaw : 0;
    const tx = ux * r, ty = uy * r;
    const cosQ2 = Math.max(-1, Math.min(1, (r * r - l1 * l1 - l2 * l2) / (2 * l1 * l2)));
    const q2 = -Math.acos(cosQ2);
    const q1 = Math.atan2(ty, tx) - Math.atan2(l2 * Math.sin(q2), l1 + l2 * Math.cos(q2));
    return {
      elbow: [l1 * Math.cos(q1), l1 * Math.sin(q1)],
      tip: [tx, ty],
    };
  }

  function pointInNominalTablet(pt) {
    if (!state) return false;
    const c = state.tablet.nominal_corners_mm;
    const xs = c.map((p) => p[0]);
    const ys = c.map((p) => p[1]);
    return (
      pt[0] >= Math.min(...xs) && pt[0] <= Math.max(...xs) &&
      pt[1] >= Math.min(...ys) && pt[1] <= Math.max(...ys)
    );
  }

  function errClass(val) {
    if (val === null || val === undefined) return "";
    if (val < 1.0) return "good";
    if (val < 3.0) return "warn";
    return "bad";
  }

  function fmtMm(val) {
    return val === null || val === undefined ? "-" : val.toFixed(2) + " mm";
  }

  function renderStats(s) {
    correctorSel.value = s.corrector;
    jumpLabel.textContent =
      s.corrector === "affine" ? "jump " + s.jump_mm.toFixed(1) + " mm" : "";
    const missTxt = s.missed_count ? (" (" + s.missed_count + " miss)") : "";
    statTrial.textContent = s.trial_count + missTxt;
    statErr.textContent =
      s.last_step && s.last_step.missed ? "MISS" : fmtMm(s.last_error_mm);
    statErr.className =
      "v " + (s.last_step && s.last_step.missed ? "bad" : errClass(s.last_error_mm));
    statMean.textContent = fmtMm(s.rolling_mean_mm);
    statMean.className = "v " + errClass(s.rolling_mean_mm);
    statBumps.textContent = String(s.bump_count);

    if (s.fitted_config) {
      const name = (s.fitted_config.source_csv || "CSV").split(/[\\/]/).pop();
      sourceBadge.textContent = "Fitted from " + name + " (n=" + s.fitted_config.n_trials + ")";
      sourceBadge.className = "pill fitted";
    } else {
      sourceBadge.textContent = "Default SimTablet";
      sourceBadge.className = "pill";
    }

    const t = s.tablet;
    const rows = [
      ["Offset", "(" + t.offset_mm[0].toFixed(2) + ", " + t.offset_mm[1].toFixed(2) + ") mm"],
      ["Rotation", t.rotation_deg.toFixed(2) + " deg"],
      ["Scale", t.scale.toFixed(4)],
      ["Noise (1-sigma)", t.noise_mm.toFixed(2) + " mm"],
      ["Nonlinearity", t.nonlinearity_mm.toFixed(2) + " mm"],
    ];
    if (s.fitted_config) {
      rows.push(["Fit RMS", s.fitted_config.residual_rms_mm.toFixed(2) + " mm"]);
    }
    modelKv.innerHTML = rows
      .map(([k, v]) => '<div class="k">' + k + '</div><div class="v">' + v + "</div>")
      .join("");
    drawChart(s);
  }

  function resizeCanvas(canvas, context) {
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(1, Math.round(canvas.clientWidth * dpr));
    const h = Math.max(1, Math.round(canvas.clientHeight * dpr));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    context.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  function drawChart(s) {
    resizeCanvas(chartCanvas, chartCtx);
    const w = chartCanvas.clientWidth;
    const h = chartCanvas.clientHeight;
    chartCtx.clearRect(0, 0, w, h);

    const pad = { l: 42, r: 10, t: 12, b: 18 };
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;
    const pts = s.history.slice(-80);
    const errs = pts.filter((p) => !p.missed && p.error_mm !== null).map((p) => p.error_mm);
    const yMax = Math.max(4.0, Math.ceil(Math.max(1.0, ...errs) * 1.15));

    const yToPx = (v) => pad.t + ph * (1 - Math.min(v, yMax) / yMax);
    const xToPx = (i) =>
      pts.length <= 1 ? pad.l + pw / 2 : pad.l + (i / (pts.length - 1)) * pw;

    // Sub-1 mm on-target floor wash + dashed 1 mm guide line
    const y1 = yToPx(1.0);
    chartCtx.fillStyle = "rgba(64, 181, 127, 0.085)";
    chartCtx.beginPath();
    chartCtx.moveTo(pad.l, y1);
    chartCtx.lineTo(pad.l + pw, y1);
    chartCtx.lineTo(pad.l + pw, pad.t + ph);
    chartCtx.lineTo(pad.l, pad.t + ph);
    chartCtx.closePath();
    chartCtx.fill();

    chartCtx.strokeStyle = "rgba(64, 181, 127, 0.55)";
    chartCtx.setLineDash([4, 4]);
    chartCtx.beginPath();
    chartCtx.moveTo(pad.l, y1);
    chartCtx.lineTo(pad.l + pw, y1);
    chartCtx.stroke();
    chartCtx.setLineDash([]);

    chartCtx.save();
    chartCtx.fillStyle = "#9ca2ad";
    chartCtx.font = "10px ui-monospace, Consolas, monospace";
    chartCtx.textAlign = "right";
    chartCtx.fillText(yMax.toFixed(0) + " mm", pad.l - 6, pad.t + 8);
    chartCtx.fillText("1 mm", pad.l - 6, y1 + 3);
    chartCtx.fillText("0", pad.l - 6, pad.t + ph + 2);
    chartCtx.restore();

    if (pts.length === 0) {
      chartCtx.fillStyle = "#7c818c";
      chartCtx.font = "11px Inter, system-ui, sans-serif";
      chartCtx.fillText("No taps yet", pad.l + 10, pad.t + ph / 2);
      return;
    }

    // Bump markers
    pts.forEach((p, i) => {
      if (!p.bumped_before) return;
      const x = xToPx(i);
      chartCtx.strokeStyle = "rgba(217, 67, 74, 0.75)";
      chartCtx.setLineDash([3, 3]);
      chartCtx.beginPath();
      chartCtx.moveTo(x, pad.t);
      chartCtx.lineTo(x, pad.t + ph);
      chartCtx.stroke();
      chartCtx.setLineDash([]);
    });

    // Error polyline
    chartCtx.strokeStyle = "#7c84f6";
    chartCtx.lineWidth = 1.8;
    chartCtx.beginPath();
    let started = false;
    pts.forEach((p, i) => {
      if (p.missed || p.error_mm === null) {
        started = false;
        return;
      }
      const x = xToPx(i), y = yToPx(p.error_mm);
      if (!started) {
        chartCtx.moveTo(x, y);
        started = true;
      } else {
        chartCtx.lineTo(x, y);
      }
    });
    chartCtx.stroke();

    // Dots
    pts.forEach((p, i) => {
      const x = xToPx(i);
      if (p.missed || p.error_mm === null) {
        chartCtx.fillStyle = "#d9434a";
        chartCtx.fillRect(x - 2.5, pad.t + 1, 5, 5);
        return;
      }
      const y = yToPx(p.error_mm);
      chartCtx.fillStyle = p.error_mm < 1.0 ? "#40b57f" : p.error_mm < 3.0 ? "#e8a23a" : "#d9434a";
      chartCtx.beginPath();
      chartCtx.arc(x, y, 2.4, 0, Math.PI * 2);
      chartCtx.fill();
    });
  }

  function drawPolygon(pointsMm, view) {
    ctx.beginPath();
    pointsMm.forEach((pt, idx) => {
      const [x, y] = mmToCanvas(pt, view);
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.closePath();
  }

  function drawScene(now) {
    resizeCanvas(benchCanvas, ctx);
    const view = worldView();
    ctx.clearRect(0, 0, view.w, view.h);
    if (!state) return;

    // Update arm animation
    if (anim.moving) {
      const rawT = anim.moveMs <= 0 ? 1 : Math.min(1, (now - anim.moveStart) / anim.moveMs);
      const t = rawT < 0.5 ? 4 * rawT * rawT * rawT : 1 - Math.pow(-2 * rawT + 2, 3) / 2;
      anim.armNow = [
        anim.armFrom[0] + (anim.armTo[0] - anim.armFrom[0]) * t,
        anim.armFrom[1] + (anim.armTo[1] - anim.armFrom[1]) * t,
      ];
      if (rawT >= 1) {
        anim.moving = false;
        anim.pendingTarget = null;
        const cb = anim.onDone;
        anim.onDone = null;
        if (cb) cb();
      }
    }

    const ws = state.workspace;
    const [bx, by] = mmToCanvas([0, 0], view);

    // Subtle workspace radial grid
    ctx.save();
    ctx.strokeStyle = "rgba(148, 163, 184, 0.14)";
    ctx.lineWidth = 1;
    ctx.setLineDash([5, 5]);
    ctx.beginPath();
    ctx.arc(bx, by, ws.max_reach * view.scale, Math.PI, Math.PI * 2);
    ctx.stroke();

    // Workspace rectangle
    const wsCorners = [
      [ws.x[1], ws.y[1]],
      [ws.x[1], ws.y[0]],
      [ws.x[0], ws.y[0]],
      [ws.x[0], ws.y[1]],
    ];
    drawPolygon(wsCorners, view);
    ctx.strokeStyle = "rgba(56, 189, 248, 0.22)";
    ctx.stroke();
    ctx.restore();

    // Label workspace (centered so it never clips off the right edge on narrow viewports)
    const [, wly] = mmToCanvas([ws.x[1] + 7, 0], view);
    ctx.save();
    ctx.fillStyle = "rgba(156, 162, 173, 0.85)";
    ctx.font = "11px ui-monospace, Consolas, monospace";
    ctx.textAlign = "center";
    ctx.fillText("Dobot workspace [150..300] x [-150..150] mm, R <= 310 mm", view.ox, wly);
    ctx.restore();

    // Physical shifted tablet ghost outline
    drawPolygon(state.tablet.actual_corners_mm, view);
    ctx.save();
    ctx.fillStyle = "rgba(232, 162, 58, 0.06)";
    ctx.fill();
    ctx.strokeStyle = "rgba(232, 162, 58, 0.5)";
    ctx.lineWidth = 1.4;
    ctx.setLineDash([6, 4]);
    ctx.stroke();
    ctx.restore();

    // Nominal flat tablet rectangle
    const nom = state.tablet.nominal_corners_mm;
    const [tlx, tly] = mmToCanvas(nom[0], view);
    const [brx, bry] = mmToCanvas(nom[2], view);
    const tabW = brx - tlx;
    const tabH = bry - tly;

    ctx.save();
    ctx.fillStyle = "#16181d";
    ctx.strokeStyle = "#323640";
    ctx.lineWidth = 6;
    ctx.beginPath();
    ctx.roundRect(tlx - 7, tly - 7, tabW + 14, tabH + 14, 12);
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = "#0e1014";
    ctx.strokeStyle = "#484d59";
    ctx.lineWidth = 1.5;
    ctx.fillRect(tlx, tly, tabW, tabH);
    ctx.strokeRect(tlx, tly, tabW, tabH);

    // Subtle 20 mm grid on tablet
    ctx.strokeStyle = "rgba(255, 255, 255, 0.055)";
    ctx.lineWidth = 1;
    for (let x = 160; x <= 280; x += 20) {
      const [gx0, gy0] = mmToCanvas([x, 109], view);
      const [gx1, gy1] = mmToCanvas([x, -109], view);
      ctx.beginPath();
      ctx.moveTo(gx0, gy0);
      ctx.lineTo(gx1, gy1);
      ctx.stroke();
    }
    for (let y = -100; y <= 100; y += 20) {
      const [gx0, gy0] = mmToCanvas([152, y], view);
      const [gx1, gy1] = mmToCanvas([288, y], view);
      ctx.beginPath();
      ctx.moveTo(gx0, gy0);
      ctx.lineTo(gx1, gy1);
      ctx.stroke();
    }
    ctx.restore();

    // Previous red click landing dots
    const hist = state.history;
    const shown = hist.slice(-60);
    shown.forEach((step, idx) => {
      if (step.missed || !step.touch_mm) return;
      const isLast = !anim.moving && idx === shown.length - 1;
      const alpha = isLast ? 0.95 : 0.16 + 0.45 * (idx / Math.max(1, shown.length));
      const [tx, ty] = mmToCanvas(step.touch_mm, view);
      ctx.fillStyle = "rgba(217, 67, 74, " + alpha.toFixed(2) + ")";
      ctx.beginPath();
      ctx.arc(tx, ty, isLast ? 5.2 : 3.2, 0, Math.PI * 2);
      ctx.fill();
    });

    // Latest tap: green target ring, error line, red dot
    const activeTarget = anim.moving
      ? anim.pendingTarget
      : state.last_step && state.last_step.target_mm;
    if (activeTarget) {
      const [gx, gy] = mmToCanvas(activeTarget, view);
      ctx.save();
      ctx.strokeStyle = "#40b57f";
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      ctx.arc(gx, gy, 10, 0, Math.PI * 2);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(gx - 14, gy);
      ctx.lineTo(gx + 14, gy);
      ctx.moveTo(gx, gy - 14);
      ctx.lineTo(gx, gy + 14);
      ctx.strokeStyle = "rgba(64, 181, 127, 0.55)";
      ctx.lineWidth = 1.1;
      ctx.stroke();
      ctx.restore();
    }

    if (!anim.moving && state.last_step) {
      const ls = state.last_step;
      if (!ls.missed && ls.touch_mm) {
        const [gx, gy] = mmToCanvas(ls.target_mm, view);
        const [rx, ry] = mmToCanvas(ls.touch_mm, view);
        ctx.save();
        ctx.strokeStyle = "#e8a23a";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(gx, gy);
        ctx.lineTo(rx, ry);
        ctx.stroke();
        ctx.fillStyle = "#fef3c7";
        ctx.font = "11px ui-monospace, Consolas, monospace";
        ctx.fillText(ls.error_mm.toFixed(2) + " mm", (gx + rx) / 2 + 8, (gy + ry) / 2 - 6);
        ctx.restore();
      } else if (ls.missed) {
        const [mx, my] = mmToCanvas(ls.command_mm, view);
        ctx.save();
        ctx.strokeStyle = "#d9434a";
        ctx.lineWidth = 2.4;
        ctx.beginPath();
        ctx.moveTo(mx - 7, my - 7);
        ctx.lineTo(mx + 7, my + 7);
        ctx.moveTo(mx + 7, my - 7);
        ctx.lineTo(mx - 7, my + 7);
        ctx.stroke();
        ctx.fillStyle = "#fca5a5";
        ctx.font = "11px ui-monospace, Consolas, monospace";
        ctx.fillText("MISS (" + ls.miss_reason + ")", mx + 10, my + 4);
        ctx.restore();
      }
    }

    // Hover crosshair on tablet
    if (hoverMm && pointInNominalTablet(hoverMm)) {
      const [hx, hy] = mmToCanvas(hoverMm, view);
      ctx.save();
      ctx.strokeStyle = "rgba(91, 192, 248, 0.5)";
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.arc(hx, hy, 7, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    }

    // Click pulse ripple
    if (anim.pulsePos) {
      const pt = (now - anim.pulseStart) / anim.pulseMs;
      if (pt >= 0 && pt < 1) {
        const [px, py] = mmToCanvas(anim.pulsePos, view);
        ctx.save();
        ctx.strokeStyle = anim.pulseMissed
          ? "rgba(217, 67, 74, " + (1 - pt).toFixed(2) + ")"
          : "rgba(91, 192, 248, " + (1 - pt).toFixed(2) + ")";
        ctx.lineWidth = 2.5;
        ctx.beginPath();
        ctx.arc(px, py, 6 + pt * 26, 0, Math.PI * 2);
        ctx.stroke();
        ctx.restore();
      }
    }

    // Schematic 2-link arm (not Dobot geometry, see ARM_L1_MM in sim_bench_view.py)
    const ik = solve2LinkIK(anim.armNow, state.arm.l1_mm, state.arm.l2_mm);
    const [ex, ey] = mmToCanvas(ik.elbow, view);
    const [tx, ty] = mmToCanvas(ik.tip, view);

    // Base housing
    ctx.save();
    ctx.fillStyle = "#1e293b";
    ctx.strokeStyle = "#64748b";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.roundRect(bx - 34, by - 24, 68, 48, 12);
    ctx.fill();
    ctx.stroke();

    // Base turret ring
    ctx.fillStyle = "#0f172a";
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(bx, by, 17, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    // Link 1 (base -> elbow)
    ctx.lineCap = "round";
    ctx.strokeStyle = "#475569";
    ctx.lineWidth = 14;
    ctx.beginPath();
    ctx.moveTo(bx, by);
    ctx.lineTo(ex, ey);
    ctx.stroke();
    ctx.strokeStyle = "#cbd5e1";
    ctx.lineWidth = 6;
    ctx.beginPath();
    ctx.moveTo(bx, by);
    ctx.lineTo(ex, ey);
    ctx.stroke();

    // Link 2 (elbow -> stylus)
    ctx.strokeStyle = "#334155";
    ctx.lineWidth = 11;
    ctx.beginPath();
    ctx.moveTo(ex, ey);
    ctx.lineTo(tx, ty);
    ctx.stroke();
    ctx.strokeStyle = "#e2e8f0";
    ctx.lineWidth = 4.5;
    ctx.beginPath();
    ctx.moveTo(ex, ey);
    ctx.lineTo(tx, ty);
    ctx.stroke();

    // Shoulder & elbow hubs
    for (const [jx, jy, rad] of [[bx, by, 8], [ex, ey, 9]]) {
      ctx.fillStyle = "#0f172a";
      ctx.strokeStyle = "#94a3b8";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(jx, jy, rad, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }

    // Stylus tip (pulses slightly when clicking)
    let tipR = 6.5;
    if (anim.pulsePos) {
      const pt = (now - anim.pulseStart) / anim.pulseMs;
      if (pt >= 0 && pt < 0.45) {
        tipR = 6.5 + 3.5 * Math.sin((pt / 0.45) * Math.PI);
      }
    }
    ctx.fillStyle = "#5bc0f8";
    ctx.strokeStyle = "#0c4a6e";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(tx, ty, tipR, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    // Base label
    ctx.fillStyle = "#9ca2ad";
    ctx.font = "11px ui-monospace, Consolas, monospace";
    ctx.textAlign = "center";
    ctx.fillText("Dobot Base (0, 0)", bx, by + 38);
    ctx.restore();
  }

  function frameLoop(now) {
    drawScene(now);
    requestAnimationFrame(frameLoop);
  }

  function scheduleNextAuto() {
    clearTimeout(autoTimer);
    if (!running) return;
    const dwellMs = Math.max(90, Math.round(320 / speedFactor()));
    autoTimer = setTimeout(() => {
      if (running && !inFlight) runOneStep(null);
    }, dwellMs);
  }

  async function runOneStep(customTarget) {
    if (inFlight) return;
    inFlight = true;
    const gen = generation;
    try {
      const payload = customTarget ? { target_mm: customTarget } : {};
      const next = await api("POST", "/api/step", payload);
      if (gen !== generation) return;
      const step = next.last_step;
      anim.armFrom = [...anim.armNow];
      anim.armTo = [...next.arm.position_mm];
      anim.moveStart = performance.now();
      const reduced = prefersReducedMotion();
      anim.moveMs = reduced ? 0 : Math.max(85, Math.round(420 / speedFactor()));
      anim.pendingTarget = step ? step.target_mm : null;
      anim.moving = true;
      anim.onDone = () => {
        if (gen !== generation) return;
        if (state && state.bump_count > next.bump_count) {
          next.tablet = state.tablet;
          next.bump_count = state.bump_count;
          next.bump_trials = state.bump_trials;
        }
        state = next;
        renderStats(state);
        if (prefersReducedMotion()) {
          anim.pulsePos = null;
          anim.pulseMissed = false;
        } else {
          anim.pulseStart = performance.now();
          anim.pulsePos = step && !step.missed ? step.touch_mm : next.arm.position_mm;
          anim.pulseMissed = Boolean(step && step.missed);
        }
        if (step && step.missed) showToast("Tap missed (" + step.miss_reason + ")");
        inFlight = false;
        if (queuedTarget) {
          const nextCustom = queuedTarget;
          queuedTarget = null;
          runOneStep(nextCustom);
        } else if (running) {
          scheduleNextAuto();
        }
      };
    } catch (err) {
      inFlight = false;
      running = false;
      updateRunBtn();
      showToast("Error: " + err.message);
    }
  }

  function updateRunBtn() {
    toggleBtn.textContent = running ? "Pause" : "Start";
    toggleBtn.className = running ? "running" : "primary";
    toggleBtn.setAttribute("aria-pressed", String(running));
  }

  toggleBtn.addEventListener("click", () => {
    running = !running;
    updateRunBtn();
    if (running && !inFlight) runOneStep(null);
    if (!running) clearTimeout(autoTimer);
  });

  stepBtn.addEventListener("click", () => {
    running = false;
    clearTimeout(autoTimer);
    updateRunBtn();
    runOneStep(null);
  });

  bumpBtn.addEventListener("click", async () => {
    try {
      state = await api("POST", "/api/bump", {});
      renderStats(state);
      showToast("Tablet bumped! (+" + state.bump_count + ")");
    } catch (err) {
      showToast("Bump failed: " + err.message);
    }
  });

  // Resets run one at a time, in the order they were asked for: two quick corrector changes
  // can't finish out of order and leave the page on a different corrector than the server.
  let resetChain = Promise.resolve();
  function doReset(corrector) {
    resetChain = resetChain.then(() => resetNow(corrector));
    return resetChain;
  }

  async function resetNow(corrector) {
    running = false;
    clearTimeout(autoTimer);
    generation += 1;
    inFlight = false;
    queuedTarget = null;
    anim.moving = false;
    anim.pendingTarget = null;
    anim.pulsePos = null;
    updateRunBtn();
    try {
      state = await api("POST", "/api/reset", { corrector });
      anim.armNow = [...state.arm.position_mm];
      renderStats(state);
    } catch (err) {
      showToast("Reset failed: " + err.message);
    }
  }

  resetBtn.addEventListener("click", () => doReset(correctorSel.value));
  correctorSel.addEventListener("change", () => doReset(correctorSel.value));
  speedRange.addEventListener("input", () => {
    speedVal.textContent = speedFactor().toFixed(2).replace(/0$/, "") + "x";
  });

  document.addEventListener("keydown", (ev) => {
    const tag = ev.target && ev.target.tagName;
    if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
    if (ev.ctrlKey || ev.metaKey || ev.altKey) return;
    const k = ev.key.toLowerCase();
    if (k === " " && tag !== "BUTTON") { ev.preventDefault(); toggleBtn.click(); }
    else if (k === "n") stepBtn.click();
    else if (k === "b") bumpBtn.click();
    else if (k === "r") resetBtn.click();
  });

  benchCanvas.addEventListener("mousemove", (ev) => {
    const rect = benchCanvas.getBoundingClientRect();
    const view = worldView();
    hoverMm = canvasToMm(ev.clientX - rect.left, ev.clientY - rect.top, view);
    const inside = pointInNominalTablet(hoverMm);
    benchCanvas.style.cursor = inside ? "crosshair" : "default";
    coordReadout.textContent =
      "arm (" + hoverMm[0].toFixed(1) + ", " + hoverMm[1].toFixed(1) + ") mm" +
      (inside ? " [click to tap]" : "");
  });

  benchCanvas.addEventListener("mouseleave", () => {
    hoverMm = null;
    coordReadout.textContent = "hover tablet to inspect mm";
  });

  benchCanvas.addEventListener("click", (ev) => {
    const rect = benchCanvas.getBoundingClientRect();
    const pt = canvasToMm(ev.clientX - rect.left, ev.clientY - rect.top, worldView());
    if (!pointInNominalTablet(pt)) return;
    const target = [Number(pt[0].toFixed(2)), Number(pt[1].toFixed(2))];
    if (inFlight) {
      queuedTarget = target;
      return;
    }
    runOneStep(target);
  });

  api("GET", "/api/state")
    .then((initial) => {
      state = initial;
      anim.armNow = [...initial.arm.position_mm];
      renderStats(state);
      requestAnimationFrame(frameLoop);
    })
    .catch((err) => showToast("Init failed: " + err.message));
})();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    sys.exit(main())
