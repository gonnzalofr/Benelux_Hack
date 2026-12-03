"""The Dobot Magician over HTTP, so the arm can plug into the Jetson (docs/DOBOT_ON_JETSON.md).

    GET  /health                 {"ok": true, "connected": ..., "busy": ..., "tablet": ...}
    GET  /pose                   {"x", "y", "z", "r"}            (reads only, never moves)
    POST /home   {"confirm": true}                                (the firmware homing routine)
    POST /move   {"x", "y", "z"}  -> pose after the move          (workspace-checked)
    POST /tap    {"x", "y"}                                       (hover, press, lift)
    POST /stop                   halt, lift to hover, close the port. Always allowed.

One DobotArm (benelux_hack/dobot.py) for the life of the process: the same workspace box, z
floor, slow default speed and stop path as on the laptop. The serial port opens on the first
request that needs it and closes on /stop (the next request opens it again). One motion at a
time: a second request while the arm is busy gets 409. Every motion has a server-side deadline;
/stop and the deadline interrupt it at its next poll and run the stop path, as does any error
other than a refused target. SIGTERM (container stop) runs the stop path too.

Settings come from the environment (wendy.json `env`): DOBOT_PORT (e.g. /dev/ttyACM0),
DOBOT_TABLET_Z / DOBOT_PRESS_MM / DOBOT_HOVER_MM, DOBOT_SERVICE_PORT (default 8070),
DOBOT_REQUEST_TIMEOUT_S (default 60) and DOBOT_HOME_TIMEOUT_S (default 120).
"""

from __future__ import annotations

import json
import math
import os
import signal
import sys
import threading
import time
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from benelux_hack.dobot import DobotArm, DobotError, WorkspaceError

DEFAULT_PORT = 8070
DEFAULT_REQUEST_TIMEOUT_S = 60.0
DEFAULT_HOME_TIMEOUT_S = 120.0
MAX_BODY_BYTES = 4096


class BadRequest(ValueError):
    """The request body is missing a field or is not valid JSON (400)."""


class Busy(DobotError):
    """Another request is using the arm, or a stop is in progress (409)."""


class StopRequested(DobotError):
    """POST /stop (or shutdown) interrupted this motion (409)."""


class RequestTimeout(DobotError):
    """The motion took longer than the server-side deadline (504)."""


class DobotService:
    """Owns one DobotArm and serialises everything that talks to it over serial."""

    def __init__(
        self,
        arm: DobotArm,
        request_timeout_s: float = DEFAULT_REQUEST_TIMEOUT_S,
        home_timeout_s: float = DEFAULT_HOME_TIMEOUT_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.arm = arm
        self.request_timeout_s = request_timeout_s
        self.home_timeout_s = home_timeout_s
        self.clock = clock
        self._lock = threading.Lock()  # held for every serial exchange
        self._stop = threading.Event()  # set by /stop until it holds the lock
        self._deadline: float | None = None  # None: not interruptible (idle, or in the stop path)
        self._connected = False
        # DobotArm sleeps between pose polls: that is where a motion can be interrupted safely
        # (never inside a serial exchange, so pydobot's own lock is never left held).
        arm_sleep = arm.sleep

        def sleep(seconds: float) -> None:
            self._checkpoint()
            arm_sleep(seconds)

        arm.sleep = sleep

    # -- endpoints --------------------------------------------------------------------------

    def health(self) -> dict[str, Any]:
        tablet = self.arm.tablet
        return {
            "ok": True,
            "connected": self._connected,
            "busy": self._lock.locked(),
            "stopping": self._stop.is_set(),
            "tablet": None if tablet is None else {"surface_z": tablet.surface_z},
        }

    def pose(self) -> dict[str, float]:
        return self._run(lambda arm: _pose_json(arm.pose()), self.request_timeout_s)

    def home(self, body: dict[str, Any]) -> dict[str, float]:
        if body.get("confirm") is not True:
            raise BadRequest('homing moves every joint: send {"confirm": true}')
        return self._run(lambda arm: _pose_json(arm.home()), self.home_timeout_s)

    def move(self, body: dict[str, Any]) -> dict[str, float]:
        x, y, z = (_number(body, key) for key in ("x", "y", "z"))
        return self._run(lambda arm: _pose_json(arm.move_to(x, y, z)), self.request_timeout_s)

    def tap(self, body: dict[str, Any]) -> dict[str, Any]:
        x, y = (_number(body, key) for key in ("x", "y"))
        self._run(lambda arm: arm.tap(x, y), self.request_timeout_s)
        return {"tapped": [x, y]}

    def stop(self, wait_s: float | None = None) -> dict[str, Any]:
        """Interrupt any motion, then halt, lift to hover and close the port.

        If the running motion does not give the lock back within `wait_s` (stuck inside a serial
        exchange), the stop flag stays set: the motion aborts at its next poll and new motions are
        refused until a later /stop gets through. Use the power switch if it never does.
        """
        if wait_s is None:
            wait_s = self.arm.move_timeout_s + 5.0
        self._stop.set()
        if not self._lock.acquire(timeout=wait_s):
            raise DobotError(f"the arm did not stop within {wait_s:g} s: use the power switch")
        try:
            was_connected = self._close_arm()
        finally:
            self._stop.clear()
            self._lock.release()
        return {"stopped": True, "was_connected": was_connected}

    # -- internals --------------------------------------------------------------------------

    def _run(self, action: Callable[[DobotArm], Any], timeout_s: float) -> Any:
        """Run one arm action under the lock, with a deadline. On failure, run the stop path."""
        if self._stop.is_set():
            raise Busy("a stop is in progress")
        if not self._lock.acquire(blocking=False):
            raise Busy("the arm is busy with another request")
        try:
            if not self._connected:
                self.arm.__enter__()  # sets the slow speed, reads the pose; nothing moves
                self._connected = True
            self._deadline = self.clock() + timeout_s
            try:
                return action(self.arm)
            except WorkspaceError:
                raise  # refused before anything was sent
            except BaseException:
                self._deadline = None
                try:
                    self._close_arm()  # like leaving `with DobotArm(...)` on an error
                except Exception as stop_error:
                    print(f"dobot service: stop path failed ({stop_error!r})", file=sys.stderr)
                raise
            finally:
                self._deadline = None
        finally:
            self._lock.release()

    def _close_arm(self) -> bool:
        if not self._connected:
            return False
        self._connected = False
        self.arm.stop(halt=True)
        return True

    def _checkpoint(self) -> None:
        if self._deadline is None:
            return
        if self._stop.is_set():
            raise StopRequested("stopped by POST /stop")
        if self.clock() > self._deadline:
            raise RequestTimeout("the motion took longer than the server-side deadline")


def _number(body: dict[str, Any], key: str) -> float:
    value = body.get(key)
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise BadRequest(f"{key!r} must be a finite number (mm)")
    return float(value)


def _pose_json(pose: Any) -> dict[str, float]:
    return {"x": pose.x, "y": pose.y, "z": pose.z, "r": pose.r}


def status_for(error: BaseException) -> int:
    """The HTTP status for an exception raised by a DobotService endpoint."""
    if isinstance(error, BadRequest):
        return 400
    if isinstance(error, WorkspaceError):
        return 422
    if isinstance(error, RequestTimeout):
        return 504
    if isinstance(error, DobotError):
        return 409  # busy, stopped, unsafe start pose, no tablet height, ...
    return 503  # the serial port or the arm itself (OSError, no reply, missing pydobot)


def make_handler(service: DobotService) -> type[BaseHTTPRequestHandler]:
    routes: dict[tuple[str, str], Callable[[dict[str, Any]], dict[str, Any]]] = {
        ("GET", "/health"): lambda body: service.health(),
        ("GET", "/pose"): lambda body: service.pose(),
        ("POST", "/home"): service.home,
        ("POST", "/move"): service.move,
        ("POST", "/tap"): service.tap,
        ("POST", "/stop"): lambda body: service.stop(),
    }

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self) -> None:
            self._dispatch("GET")

        def do_POST(self) -> None:
            self._dispatch("POST")

        def _dispatch(self, method: str) -> None:
            route = routes.get((method, self.path.split("?", 1)[0]))
            if route is None:
                self._reply(404, {"error": f"no route {method} {self.path}"})
                return
            try:
                result = route(self._body() if method == "POST" else {})
            except Exception as error:
                kind = type(error).__name__
                self._reply(status_for(error), {"error": str(error) or kind, "type": kind})
                return
            self._reply(200, result)

        def _body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_BODY_BYTES:
                raise BadRequest("request body too large")
            raw = self.rfile.read(length) if length else b"{}"
            try:
                body = json.loads(raw or b"{}")
            except ValueError as error:
                raise BadRequest(f"body is not JSON: {error}") from error
            if not isinstance(body, dict):
                raise BadRequest("body must be a JSON object")
            return body

        def _reply(self, status: int, payload: dict[str, Any]) -> None:
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    return Handler


def make_server(service: DobotService, host: str, port: int) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), make_handler(service))
    server.daemon_threads = True
    return server


def _env_seconds(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    return float(raw) if raw else default


def main() -> int:
    arm = DobotArm.from_config()  # fails fast on a missing DOBOT_PORT or a bad tablet height
    service = DobotService(
        arm,
        request_timeout_s=_env_seconds("DOBOT_REQUEST_TIMEOUT_S", DEFAULT_REQUEST_TIMEOUT_S),
        home_timeout_s=_env_seconds("DOBOT_HOME_TIMEOUT_S", DEFAULT_HOME_TIMEOUT_S),
    )
    port = int(os.environ.get("DOBOT_SERVICE_PORT", "").strip() or DEFAULT_PORT)
    server = make_server(service, "0.0.0.0", port)

    def on_sigterm(signum: int, frame: Any) -> None:
        raise SystemExit(0)  # unwinds serve_forever() into the stop path below

    signal.signal(signal.SIGTERM, on_sigterm)
    tablet = "none (taps refused)" if arm.tablet is None else f"z {arm.tablet.surface_z} mm"
    print(f"dobot service on :{port}, arm on {arm.port}, tablet {tablet}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        try:
            service.stop()
        finally:
            server.server_close()
            print("dobot service stopped", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
