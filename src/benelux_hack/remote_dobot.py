"""A Dobot Magician plugged into the Jetson, driven from the laptop over HTTP.

    with RemoteDobotArm.from_config() as arm:   # DOBOT_URL, e.g. http://127.0.0.1:8070
        arm.tap(220.0, 10.0)

The same calls as `DobotArm` (tap, move_to, pose, home, check), sent to
jetson/dobot_service/app.py, which runs the real DobotArm with all its checks next to the arm. A
refused target raises WorkspaceError and anything else the arm refuses or fails raises DobotError,
as locally. Leaving the `with` block (normally, on error or on Ctrl+C) sends POST /stop with this
client's session fence: the service interrupts any running motion, cancels any abandoned request
from this session that arrives late, halts, lifts the stylus to hover height and closes its port.
See docs/DOBOT_ON_JETSON.md.

Each request runs in a helper thread while this thread waits in short steps, so Ctrl+C is not
held up by a blocking socket read (Windows does not interrupt those).
"""

from __future__ import annotations

import json
import math
import sys
import threading
import urllib.error
import urllib.request
import uuid
from typing import Any
from urllib.parse import urlsplit

from benelux_hack import config
from benelux_hack.dobot import DobotError, Pose, WorkspaceError
from benelux_hack.preflight import open_http

# Longer than the service's own deadlines (60 s per motion, 120 s for homing), so the service
# reports a slow motion itself instead of the client giving up first.
DEFAULT_TIMEOUT_S = 150.0
STOP_TIMEOUT_S = 60.0
POLL_S = 0.1
MAX_RESPONSE_BYTES = 65_536


def _validate_url(raw_url: str) -> str:
    cleaned = raw_url.strip().rstrip("/")
    parts = urlsplit(cleaned)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError(f"DOBOT_URL must use http:// or https:// with a host, got {raw_url!r}")
    if parts.username or parts.password:
        raise ValueError("DOBOT_URL must not contain credentials; use DOBOT_API_TOKEN instead")
    if parts.query or parts.fragment:
        raise ValueError(f"DOBOT_URL must not include a query or fragment, got {raw_url!r}")
    return cleaned


def _validate_timeout(timeout_s: float) -> float:
    if (
        isinstance(timeout_s, bool)
        or not isinstance(timeout_s, int | float)
        or not math.isfinite(timeout_s)
        or timeout_s <= 0
    ):
        raise ValueError(f"timeout_s must be a positive finite number, got {timeout_s!r}")
    return float(timeout_s)


def _finite_coord(value: Any, axis: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise WorkspaceError(f"{axis}={value!r} must be a finite number (mm)")
    return float(value)


class RemoteDobotArm:
    """Context manager around the Dobot service. Nothing moves until you call a motion method."""

    def __init__(
        self,
        url: str,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        token: str | None = None,
    ) -> None:
        self.url = _validate_url(url)
        self.timeout_s = _validate_timeout(timeout_s)
        self._token = token.strip() if isinstance(token, str) and token.strip() else None
        self._session_id = uuid.uuid4().hex
        self._seq = 0
        self._seq_lock = threading.Lock()
        self._epoch: int | None = None

    @classmethod
    def from_config(cls, **overrides: Any) -> RemoteDobotArm:
        """The service URL from DOBOT_URL and optional token from DOBOT_API_TOKEN."""
        if "url" not in overrides:
            overrides["url"] = config.require(
                "DOBOT_URL", "(the Dobot service on the Jetson, see docs/DOBOT_ON_JETSON.md)"
            )
        if "token" not in overrides:
            overrides["token"] = config.get("DOBOT_API_TOKEN")
        return cls(**overrides)

    def __enter__(self) -> RemoteDobotArm:
        info = self.health()  # fail fast if unreachable, unauthorized, or faulted
        if info.get("fault") or info.get("ok") is False:
            detail = info.get("fault") or "service reports ok=false"
            raise DobotError(
                f"Dobot service at {self.url} is in a fault state ({detail}); "
                'inspect the arm and send POST /stop with {"reset_fault": true} to clear'
            )
        epoch = info.get("epoch")
        if isinstance(epoch, int) and not isinstance(epoch, bool):
            self._epoch = epoch
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        try:
            self.stop()
        except Exception as stop_error:
            if exc_type is None:
                raise
            print(f"dobot: remote stop failed ({stop_error!r})", file=sys.stderr)
        return False

    # -- calls ------------------------------------------------------------------------------

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/health")

    def check(self, x: float, y: float, z: float) -> None:
        """Validate (x, y, z) against the service's workspace without opening the serial port."""
        coords = {
            "x": _finite_coord(x, "x"),
            "y": _finite_coord(y, "y"),
            "z": _finite_coord(z, "z"),
        }
        self._request("POST", "/check", coords)

    def check_tap(self, x: float, y: float) -> None:
        """Validate all tap waypoints for (x, y) on the service without opening the serial port."""
        coords = {"x": _finite_coord(x, "x"), "y": _finite_coord(y, "y")}
        self._request("POST", "/check", coords)

    def pose(self) -> Pose:
        return _to_pose(self._request("GET", "/pose", fenced=True))

    def home(self) -> Pose:
        """Run the Magician's homing routine (big, firmware-planned motion; not box-checked)."""
        return _to_pose(self._request("POST", "/home", {"confirm": True}, fenced=True))

    def move_to(self, x: float, y: float, z: float) -> Pose:
        coords = {
            "x": _finite_coord(x, "x"),
            "y": _finite_coord(y, "y"),
            "z": _finite_coord(z, "z"),
        }
        return _to_pose(self._request("POST", "/move", coords, fenced=True))

    def tap(self, x: float, y: float) -> None:
        coords = {"x": _finite_coord(x, "x"), "y": _finite_coord(y, "y")}
        self._request("POST", "/tap", coords, fenced=True)

    def stop(self, *, reset_fault: bool = False) -> None:
        """Interrupt any motion, cancel abandoned requests, lift to hover and close the port."""
        with self._seq_lock:
            cancel_seq = self._seq
        headers = {
            "X-Dobot-Session": self._session_id,
            "X-Dobot-Cancel-Seq": str(cancel_seq),
        }
        body: dict[str, Any] = {"reset_fault": True} if reset_fault else {}
        payload = self._request(
            "POST", "/stop", body, timeout_s=STOP_TIMEOUT_S, extra_headers=headers
        )
        epoch = payload.get("epoch")
        if isinstance(epoch, int) and not isinstance(epoch, bool):
            self._epoch = epoch

    # -- internals --------------------------------------------------------------------------

    def _next_seq(self) -> int:
        with self._seq_lock:
            self._seq += 1
            return self._seq

    def _request(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
        timeout_s: float = 0.0,
        *,
        fenced: bool = False,
        extra_headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        timeout_s = _validate_timeout(timeout_s) if timeout_s else self.timeout_s
        headers = {"Content-Type": "application/json"}
        if self._token is not None:
            headers["Authorization"] = f"Bearer {self._token}"
        if fenced:
            headers["X-Dobot-Session"] = self._session_id
            headers["X-Dobot-Seq"] = str(self._next_seq())
            if self._epoch is not None:
                headers["X-Dobot-Epoch"] = str(self._epoch)
        if extra_headers:
            headers.update(extra_headers)
        data = None if body is None else json.dumps(body, allow_nan=False).encode("utf-8")
        request = urllib.request.Request(self.url + path, data=data, method=method, headers=headers)
        outcome: dict[str, Any] = {}

        def send() -> None:
            try:
                with open_http(
                    request, timeout=timeout_s, has_auth=self._token is not None
                ) as response:
                    outcome["status"] = response.status
                    outcome["raw"] = response.read(MAX_RESPONSE_BYTES + 1)
            except urllib.error.HTTPError as error:
                try:
                    outcome["status"] = error.code
                    outcome["raw"] = error.read(MAX_RESPONSE_BYTES)
                finally:
                    error.close()
            except Exception as error:  # connection refused, timeout, ...
                outcome["error"] = error

        worker = threading.Thread(target=send, daemon=True)
        worker.start()
        while worker.is_alive():  # short joins, so Ctrl+C lands here (and __exit__ sends /stop)
            worker.join(POLL_S)
        if "error" in outcome:
            raise DobotError(f"Dobot service at {self.url} {method} {path}: {outcome['error']}")
        raw = outcome["raw"]
        if len(raw) > MAX_RESPONSE_BYTES:
            raise DobotError(
                f"Dobot service {method} {path}: response exceeds {MAX_RESPONSE_BYTES} bytes"
            )
        try:
            payload = json.loads(raw or b"{}")
        except ValueError:
            payload = {"error": raw[:200].decode(errors="replace")}
        if not isinstance(payload, dict):
            raise DobotError(f"Dobot service {method} {path}: expected JSON object")
        status = outcome["status"]
        if status == 422:
            raise WorkspaceError(payload.get("error", "target outside the workspace"))
        if status == 401:
            raise DobotError(
                f"Dobot service {method} {path} -> 401: {payload.get('error')} "
                "(check DOBOT_API_TOKEN)"
            )
        if status != 200:
            raise DobotError(f"Dobot service {method} {path} -> {status}: {payload.get('error')}")
        return payload


def _to_pose(payload: dict[str, Any]) -> Pose:
    values: list[float] = []
    for key in ("x", "y", "z", "r"):
        val = payload.get(key)
        if isinstance(val, bool) or not isinstance(val, int | float) or not math.isfinite(val):
            raise DobotError(f"Dobot service returned invalid pose field {key!r}: {payload!r}")
        values.append(float(val))
    return Pose(*values)
