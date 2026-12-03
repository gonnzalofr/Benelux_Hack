"""The Dobot Magician over HTTP, so the arm can plug into the Jetson (docs/DOBOT_ON_JETSON.md).

    GET  /health                 {"ok", "connected", "busy", "stopping", "epoch", "fault", "tablet"}
    GET  /pose                   {"x", "y", "z", "r"}            (reads only, never moves)
    POST /check  {"x", "y"[, "z"]}                                (workspace check, no serial I/O)
    POST /home   {"confirm": true}                                (the firmware homing routine)
    POST /move   {"x", "y", "z"}  -> pose after the move          (workspace-checked)
    POST /tap    {"x", "y"}                                       (hover, press, lift)
    POST /stop   [{"reset_fault": true}]                          (halt, lift to hover, close port)

One DobotArm (benelux_hack/dobot.py) for the life of the process: the same workspace box, z
floor, slow default speed and stop path as on the laptop. The serial port opens on the first
request that needs it and closes on /stop (the next request opens it again). One motion at a
time: a second request while the arm is busy gets 409. Every motion has a server-side deadline;
/stop and the deadline interrupt it at its next poll and run the stop path, as does any error
other than a refused target. SIGTERM (container stop) runs the stop path too.

Safety & access control:
- Binds 127.0.0.1 by default (reached via an encrypted Wendy Cloud or SSH tunnel).
- Binding a non-loopback address (e.g. the USB link-local 169.254.x.x IP) requires
  DOBOT_API_TOKEN (Authorization: Bearer <token> checked on every route). Binding any address
  beyond loopback/link-local (such as 0.0.0.0 or a LAN IP) also requires TLS (DOBOT_TLS_CERT
  and DOBOT_TLS_KEY).
- Each /stop increments a monotonic stop epoch and records cancelled client sessions/sequences,
  so an abandoned request that arrives after /stop completes is refused (409) instead of moving.
- If the stop path fails to lift or close cleanly, a fault is latched: /health reports ok=false,
  /stop returns 503, and motions are refused until an operator inspects the arm and sends
  POST /stop with {"reset_fault": true}.

Settings come from the environment (wendy.json `env`): DOBOT_PORT (serial device path),
DOBOT_TABLET_Z / DOBOT_Z_MIN / DOBOT_PRESS_MM / DOBOT_HOVER_MM,
DOBOT_SERVICE_HOST (default 127.0.0.1), DOBOT_SERVICE_PORT (default 8070),
DOBOT_API_TOKEN, DOBOT_TLS_CERT / DOBOT_TLS_KEY, DOBOT_REQUEST_TIMEOUT_S (default 60)
and DOBOT_HOME_TIMEOUT_S (default 120).
"""

from __future__ import annotations

import hmac
import ipaddress
import json
import math
import os
import signal
import ssl
import sys
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from benelux_hack.dobot import DobotArm, DobotError, WorkspaceError, tap_waypoints

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8070
DEFAULT_REQUEST_TIMEOUT_S = 60.0
DEFAULT_HOME_TIMEOUT_S = 120.0
SOCKET_TIMEOUT_S = 15.0
MAX_BODY_BYTES = 4096
MAX_SESSION_LEN = 128
MAX_CANCELLED_SESSIONS = 256


class Unauthorized(ValueError):
    """Missing or invalid Authorization: Bearer token (401)."""


class BadRequest(ValueError):
    """The request body or headers are malformed or invalid (400)."""


class PayloadTooLarge(BadRequest):
    """The request body exceeds MAX_BODY_BYTES (413)."""


class Busy(DobotError):
    """Another request is using the arm, or a stop is in progress (409)."""


class StopRequested(DobotError):
    """POST /stop (or shutdown) interrupted or cancelled this request (409)."""


class StopIncomplete(DobotError):
    """The stop path could not confirm the arm halted/lifted cleanly (503)."""


class RequestTimeout(DobotError):
    """The motion took longer than the server-side deadline (504)."""


def _validate_positive_seconds(name: str, value: float) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return float(value)


def _classify_host(host: str) -> str:
    """Return 'loopback', 'link_local', or 'public' for a listen address."""
    cleaned = host.strip()
    if not cleaned:
        return "public"
    if cleaned.lower() == "localhost":
        return "loopback"
    try:
        ip = ipaddress.ip_address(cleaned)
    except ValueError:
        return "public"
    if ip.is_loopback:
        return "loopback"
    if ip.is_link_local:
        return "link_local"
    return "public"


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
        self.request_timeout_s = _validate_positive_seconds("request_timeout_s", request_timeout_s)
        self.home_timeout_s = _validate_positive_seconds("home_timeout_s", home_timeout_s)
        self.clock = clock
        self._lock = threading.Lock()  # held for every serial exchange
        self._state_lock = threading.Lock()  # short-lived lock for epoch, cancellations, fault
        self._stop = threading.Event()  # set by /stop until it holds the lock
        self._deadline: float | None = None  # None: not interruptible (idle, or in the stop path)
        self._connected = False
        self._epoch = 0
        self._pending_stops = 0
        self._cancelled_seq: OrderedDict[str, int] = OrderedDict()
        self._fault: str | None = None
        self._fault_id = 0
        self._shutting_down = False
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
        with self._state_lock:
            epoch = self._epoch
            fault = self._fault
            shutting_down = self._shutting_down
        return {
            "ok": fault is None and not shutting_down,
            "connected": self._connected,
            "busy": self._lock.locked(),
            "stopping": self._stop.is_set(),
            "epoch": epoch,
            "fault": fault,
            "tablet": None if tablet is None else {"surface_z": tablet.surface_z},
        }

    def check(self, body: dict[str, Any]) -> dict[str, Any]:
        """Validate workspace bounds (and tablet height for taps) without touching the arm."""
        if "z" in body:
            x, y, z = (_number(body, key) for key in ("x", "y", "z"))
            self.arm.check(x, y, z)
            return {"ok": True}
        x, y = (_number(body, key) for key in ("x", "y"))
        if self.arm.tablet is None:
            raise DobotError("no tablet height: measure it and set DOBOT_TABLET_Z (docs/DOBOT.md)")
        for point in tap_waypoints(x, y, self.arm.tablet):
            self.arm.check(*point)
        return {"ok": True}

    def pose(
        self,
        *,
        session: str | None = None,
        seq: int | None = None,
        epoch: int | None = None,
    ) -> dict[str, float]:
        return self._run(
            lambda arm: _pose_json(arm.pose()),
            self.request_timeout_s,
            session=session,
            seq=seq,
            epoch=epoch,
        )

    def home(
        self,
        body: dict[str, Any],
        *,
        session: str | None = None,
        seq: int | None = None,
        epoch: int | None = None,
    ) -> dict[str, float]:
        if body.get("confirm") is not True:
            raise BadRequest('homing moves every joint: send {"confirm": true}')
        return self._run(
            lambda arm: _pose_json(arm.home()),
            self.home_timeout_s,
            session=session,
            seq=seq,
            epoch=epoch,
        )

    def move(
        self,
        body: dict[str, Any],
        *,
        session: str | None = None,
        seq: int | None = None,
        epoch: int | None = None,
    ) -> dict[str, float]:
        x, y, z = (_number(body, key) for key in ("x", "y", "z"))
        return self._run(
            lambda arm: _pose_json(arm.move_to(x, y, z)),
            self.request_timeout_s,
            session=session,
            seq=seq,
            epoch=epoch,
        )

    def tap(
        self,
        body: dict[str, Any],
        *,
        session: str | None = None,
        seq: int | None = None,
        epoch: int | None = None,
    ) -> dict[str, Any]:
        x, y = (_number(body, key) for key in ("x", "y"))
        self._run(
            lambda arm: arm.tap(x, y),
            self.request_timeout_s,
            session=session,
            seq=seq,
            epoch=epoch,
        )
        return {"tapped": [x, y]}

    def stop(
        self,
        wait_s: float | None = None,
        *,
        session: str | None = None,
        cancel_seq: int | None = None,
        reset_fault: bool = False,
        shutting_down: bool = False,
    ) -> dict[str, Any]:
        """Interrupt any motion, then halt, lift to hover and close the port.

        Advances the stop epoch and records session cancellation immediately (before waiting for
        the lock) so any earlier request that arrives late is rejected instead of starting motion.
        If cleanup fails or a prior stop failed, raises StopIncomplete (503) until reconciled
        with ``reset_fault=True`` after physically inspecting the arm.
        """
        if wait_s is None:
            wait_s = self.arm.move_timeout_s + 5.0
        with self._state_lock:
            self._epoch += 1
            stop_epoch = self._epoch
            self._pending_stops += 1
            fault_id_before = self._fault_id
            if shutting_down:
                self._shutting_down = True
            if session is not None:
                limit = sys.maxsize if cancel_seq is None else cancel_seq
                prev = self._cancelled_seq.get(session, -1)
                self._cancelled_seq[session] = max(prev, limit)
                self._cancelled_seq.move_to_end(session)
                while len(self._cancelled_seq) > MAX_CANCELLED_SESSIONS:
                    self._cancelled_seq.popitem(last=False)
        self._stop.set()
        if not self._lock.acquire(timeout=wait_s):
            with self._state_lock:
                self._pending_stops = max(0, self._pending_stops - 1)
            self._latch_fault(f"arm did not stop within {wait_s:g} s")
            # Leave _stop set so new motions stay refused until a later /stop succeeds.
            raise DobotError(f"the arm did not stop within {wait_s:g} s: use the power switch")
        try:
            was_connected = self._close_arm()
            with self._state_lock:
                fault = self._fault
                # Only clear a pre-existing fault; never clear one caused during this stop.
                if fault is not None and reset_fault and self._fault_id == fault_id_before:
                    self._fault = None
                    fault_cleared = True
                else:
                    fault_cleared = False
        finally:
            with self._state_lock:
                self._pending_stops = max(0, self._pending_stops - 1)
                if self._pending_stops == 0:
                    self._stop.clear()
            self._lock.release()
        if fault is not None and not fault_cleared:
            raise StopIncomplete(
                f"arm stop incomplete ({fault}); inspect the arm physically, then send "
                'POST /stop with {"reset_fault": true} to clear'
            )
        result: dict[str, Any] = {
            "stopped": True,
            "was_connected": was_connected,
            "epoch": stop_epoch,
        }
        if fault_cleared:
            result["fault_cleared"] = True
        return result

    def shutdown(self, wait_s: float | None = None) -> dict[str, Any]:
        """Stop the arm permanently during process shutdown; refuses all further requests."""
        return self.stop(wait_s=wait_s, shutting_down=True)

    # -- internals --------------------------------------------------------------------------

    def _latch_fault(self, message: str) -> None:
        with self._state_lock:
            self._fault = message
            self._fault_id += 1

    def _check_admission(
        self,
        session: str | None,
        seq: int | None,
        epoch: int | None,
    ) -> None:
        with self._state_lock:
            if self._shutting_down:
                raise StopRequested("service is shutting down")
            if self._stop.is_set():
                raise Busy("a stop is in progress")
            if epoch is not None and epoch < self._epoch:
                raise StopRequested("request predates POST /stop")
            if session is not None and seq is not None:
                cancelled = self._cancelled_seq.get(session)
                if cancelled is not None and seq <= cancelled:
                    raise StopRequested("request was cancelled by POST /stop")
            if self._fault is not None:
                raise DobotError(
                    f"arm is in a fault state ({self._fault}); inspect the arm physically and "
                    'send POST /stop with {"reset_fault": true} to clear'
                )

    def _run(
        self,
        action: Callable[[DobotArm], Any],
        timeout_s: float,
        *,
        session: str | None = None,
        seq: int | None = None,
        epoch: int | None = None,
    ) -> Any:
        """Run one arm action under the lock, with a deadline. On failure, run the stop path."""
        self._check_admission(session, seq, epoch)
        if not self._lock.acquire(blocking=False):
            raise Busy("the arm is busy with another request")
        try:
            # Re-check under the lock so a /stop arriving just before acquire cannot be bypassed.
            self._check_admission(session, seq, epoch)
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
        if not self._connected and self.arm._device is None:
            return False
        try:
            self.arm.stop(halt=True)
        except Exception as error:
            self._latch_fault(f"stop path failed: {error}")
            raise
        finally:
            self._connected = self.arm._device is not None
        if self.arm.last_stop_error:
            self._latch_fault(self.arm.last_stop_error)
        return True

    def _checkpoint(self) -> None:
        if self._deadline is None:
            return
        if self._stop.is_set() or self._shutting_down:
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
    if isinstance(error, Unauthorized):
        return 401
    if isinstance(error, PayloadTooLarge):
        return 413
    if isinstance(error, BadRequest):
        return 400
    if isinstance(error, WorkspaceError):
        return 422
    if isinstance(error, RequestTimeout):
        return 504
    if isinstance(error, StopIncomplete):
        return 503
    if isinstance(error, DobotError):
        return 409  # busy, stopped, faulted, unsafe start pose, no tablet height, ...
    return 503  # the serial port or the arm itself (OSError, no reply, missing pydobot)


def make_handler(
    service: DobotService,
    *,
    auth_token: str | None = None,
) -> type[BaseHTTPRequestHandler]:
    token_bytes = auth_token.encode("utf-8") if auth_token else None

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = SOCKET_TIMEOUT_S

        def do_GET(self) -> None:
            self._dispatch("GET")

        def do_POST(self) -> None:
            self._dispatch("POST")

        def _check_auth(self) -> None:
            if token_bytes is None:
                return
            header = self.headers.get("Authorization") or ""
            scheme, sep, provided = header.partition(" ")
            if (
                not sep
                or scheme.lower() != "bearer"
                or not hmac.compare_digest(provided.encode("utf-8"), token_bytes)
            ):
                raise Unauthorized("missing or invalid Authorization: Bearer token")

        def _header_int(self, name: str) -> int | None:
            values = self.headers.get_all(name)
            if not values:
                return None
            if len(values) > 1:
                raise BadRequest(f"duplicate {name} header")
            raw = values[0].strip()
            if not raw or not raw.isascii() or not raw.isdigit():
                raise BadRequest(f"invalid {name} header")
            return int(raw)

        def _header_session(self) -> str | None:
            values = self.headers.get_all("X-Dobot-Session")
            if not values:
                return None
            if len(values) > 1:
                raise BadRequest("duplicate X-Dobot-Session header")
            raw = values[0].strip()
            if not raw or len(raw) > MAX_SESSION_LEN:
                raise BadRequest("invalid X-Dobot-Session header")
            return raw

        def _dispatch(self, method: str) -> None:
            path = self.path.split("?", 1)[0]
            try:
                self._check_auth()
                if (method, path) == ("GET", "/health"):
                    result = service.health()
                elif (method, path) == ("GET", "/pose"):
                    result = service.pose(
                        session=self._header_session(),
                        seq=self._header_int("X-Dobot-Seq"),
                        epoch=self._header_int("X-Dobot-Epoch"),
                    )
                elif (method, path) == ("POST", "/check"):
                    result = service.check(self._body())
                elif (method, path) == ("POST", "/home"):
                    result = service.home(
                        self._body(),
                        session=self._header_session(),
                        seq=self._header_int("X-Dobot-Seq"),
                        epoch=self._header_int("X-Dobot-Epoch"),
                    )
                elif (method, path) == ("POST", "/move"):
                    result = service.move(
                        self._body(),
                        session=self._header_session(),
                        seq=self._header_int("X-Dobot-Seq"),
                        epoch=self._header_int("X-Dobot-Epoch"),
                    )
                elif (method, path) == ("POST", "/tap"):
                    result = service.tap(
                        self._body(),
                        session=self._header_session(),
                        seq=self._header_int("X-Dobot-Seq"),
                        epoch=self._header_int("X-Dobot-Epoch"),
                    )
                elif (method, path) == ("POST", "/stop"):
                    body = self._body()
                    reset_fault = body.get("reset_fault", False)
                    if not isinstance(reset_fault, bool):
                        raise BadRequest("'reset_fault' must be a boolean")
                    result = service.stop(
                        session=self._header_session(),
                        cancel_seq=self._header_int("X-Dobot-Cancel-Seq"),
                        reset_fault=reset_fault,
                    )
                else:
                    self._reply(404, {"error": f"no route {method} {self.path}"}, close=True)
                    return
            except Exception as error:
                kind = type(error).__name__
                status = status_for(error)
                self._reply(status, {"error": str(error) or kind, "type": kind}, close=True)
                return
            self._reply(200, result)

        def _body(self) -> dict[str, Any]:
            if self.headers.get("Transfer-Encoding") is not None:
                raise BadRequest("Transfer-Encoding is not supported; send Content-Length")
            lengths = self.headers.get_all("Content-Length")
            if not lengths:
                length = 0
            elif len(lengths) > 1:
                raise BadRequest("duplicate Content-Length header")
            else:
                raw_length = lengths[0].strip()
                if not raw_length or not raw_length.isascii() or not raw_length.isdigit():
                    raise BadRequest("Content-Length must be a non-negative integer")
                length = int(raw_length)
            if length > MAX_BODY_BYTES:
                raise PayloadTooLarge(f"request body exceeds {MAX_BODY_BYTES} bytes")
            if length == 0:
                return {}
            try:
                raw = self.rfile.read(length)
            except TimeoutError as error:
                raise BadRequest("timed out reading request body") from error
            if len(raw) != length:
                raise BadRequest("incomplete request body")
            try:
                body = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, ValueError) as error:
                raise BadRequest(f"body is not JSON: {error}") from error
            if not isinstance(body, dict):
                raise BadRequest("body must be a JSON object")
            return body

        def _reply(self, status: int, payload: dict[str, Any], *, close: bool = False) -> None:
            data = json.dumps(payload).encode("utf-8")
            if close:
                self.close_connection = True
            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                if status == 401:
                    self.send_header("WWW-Authenticate", "Bearer")
                if close:
                    self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError, TimeoutError):
                return

    return Handler


def make_server(
    service: DobotService,
    host: str,
    port: int,
    *,
    auth_token: str | None = None,
    tls_cert: str | None = None,
    tls_key: str | None = None,
) -> ThreadingHTTPServer:
    cleaned_token = auth_token.strip() if isinstance(auth_token, str) and auth_token.strip() else ""
    if bool(tls_cert) != bool(tls_key):
        raise ValueError("tls_cert and tls_key must both be set to enable TLS")
    scope = _classify_host(host)
    if scope != "loopback" and not cleaned_token:
        raise ValueError(
            f"Refusing to bind non-loopback host {host!r} without DOBOT_API_TOKEN. "
            "Bind 127.0.0.1 (for Wendy/SSH tunnel) or set DOBOT_API_TOKEN."
        )
    if scope == "public" and not (tls_cert and tls_key):
        raise ValueError(
            f"Refusing to bind {host!r} without TLS (DOBOT_TLS_CERT and DOBOT_TLS_KEY). "
            "Bind 127.0.0.1 (tunnel) or the USB link-local 169.254.x.x IP instead."
        )
    server = ThreadingHTTPServer(
        (host, port), make_handler(service, auth_token=cleaned_token or None)
    )
    server.daemon_threads = True
    if tls_cert and tls_key:
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(certfile=tls_cert, keyfile=tls_key)
        server.socket = context.wrap_socket(server.socket, server_side=True)
    return server


def _env_seconds(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError as error:
        raise ValueError(f"{name}={raw!r} is not a number (seconds)") from error
    return _validate_positive_seconds(name, value)


def _env_port(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        port = int(raw)
    except ValueError as error:
        raise ValueError(f"{name}={raw!r} must be an integer") from error
    if not (1 <= port <= 65535):
        raise ValueError(f"{name}={port} must be between 1 and 65535")
    return port


def main() -> int:
    arm = DobotArm.from_config()  # fails fast on a missing DOBOT_PORT or a bad tablet height
    service = DobotService(
        arm,
        request_timeout_s=_env_seconds("DOBOT_REQUEST_TIMEOUT_S", DEFAULT_REQUEST_TIMEOUT_S),
        home_timeout_s=_env_seconds("DOBOT_HOME_TIMEOUT_S", DEFAULT_HOME_TIMEOUT_S),
    )
    host = os.environ.get("DOBOT_SERVICE_HOST", "").strip() or DEFAULT_HOST
    port = _env_port("DOBOT_SERVICE_PORT", DEFAULT_PORT)
    token = os.environ.get("DOBOT_API_TOKEN", "").strip() or None
    tls_cert = os.environ.get("DOBOT_TLS_CERT", "").strip() or None
    tls_key = os.environ.get("DOBOT_TLS_KEY", "").strip() or None
    server = make_server(service, host, port, auth_token=token, tls_cert=tls_cert, tls_key=tls_key)

    def on_sigterm(signum: int, frame: Any) -> None:
        raise SystemExit(0)  # unwinds serve_forever() into the stop path below

    signal.signal(signal.SIGTERM, on_sigterm)
    tablet = "none (taps refused)" if arm.tablet is None else f"z {arm.tablet.surface_z} mm"
    scheme = "https" if tls_cert else "http"
    auth = "token" if token else "none (loopback only)"
    print(
        f"dobot service on {scheme}://{host}:{port} (auth={auth}), "
        f"arm on {arm.port}, tablet {tablet}",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        try:
            service.shutdown()
        finally:
            server.server_close()
            print("dobot service stopped", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
