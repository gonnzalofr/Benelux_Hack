"""A Dobot Magician plugged into the Jetson, driven from the laptop over HTTP.

    with RemoteDobotArm.from_config() as arm:   # DOBOT_URL, e.g. http://169.254.213.32:8070
        arm.tap(220.0, 10.0)

The same calls as `DobotArm` (tap, move_to, pose, home), sent to jetson/dobot_service/app.py,
which runs the real DobotArm with all its checks next to the arm. A refused target raises
WorkspaceError and anything else the arm refuses or fails raises DobotError, as locally. Leaving
the `with` block (normally, on error or on Ctrl+C) sends POST /stop: the service halts, lifts the
stylus to hover height and closes its port. See docs/DOBOT_ON_JETSON.md.

Each request runs in a helper thread while this thread waits in short steps, so Ctrl+C is not
held up by a blocking socket read (Windows does not interrupt those).
"""

from __future__ import annotations

import json
import sys
import threading
import urllib.error
import urllib.request
from typing import Any

from benelux_hack import config
from benelux_hack.dobot import DobotError, Pose, WorkspaceError

# Longer than the service's own deadlines (60 s per motion, 120 s for homing), so the service
# reports a slow motion itself instead of the client giving up first.
DEFAULT_TIMEOUT_S = 150.0
STOP_TIMEOUT_S = 60.0
POLL_S = 0.1


class RemoteDobotArm:
    """Context manager around the Dobot service. Nothing moves until you call a motion method."""

    def __init__(self, url: str, timeout_s: float = DEFAULT_TIMEOUT_S) -> None:
        self.url = url.rstrip("/")
        self.timeout_s = timeout_s

    @classmethod
    def from_config(cls, **overrides: Any) -> RemoteDobotArm:
        """The service URL from DOBOT_URL (.env or env var)."""
        if "url" not in overrides:
            overrides["url"] = config.require(
                "DOBOT_URL", "(the Dobot service on the Jetson, see docs/DOBOT_ON_JETSON.md)"
            )
        return cls(**overrides)

    def __enter__(self) -> RemoteDobotArm:
        self.health()  # fail fast if the service is not reachable; the arm does not move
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

    def pose(self) -> Pose:
        return _to_pose(self._request("GET", "/pose"))

    def home(self) -> Pose:
        """Run the Magician's homing routine (big, firmware-planned motion; not box-checked)."""
        return _to_pose(self._request("POST", "/home", {"confirm": True}))

    def move_to(self, x: float, y: float, z: float) -> Pose:
        return _to_pose(self._request("POST", "/move", {"x": x, "y": y, "z": z}))

    def tap(self, x: float, y: float) -> None:
        self._request("POST", "/tap", {"x": x, "y": y})

    def stop(self) -> None:
        """Interrupt any motion, lift the stylus to hover height, close the arm's port."""
        self._request("POST", "/stop", {}, timeout_s=STOP_TIMEOUT_S)

    # -- internals --------------------------------------------------------------------------

    def _request(
        self, method: str, path: str, body: dict[str, Any] | None = None, timeout_s: float = 0.0
    ) -> dict[str, Any]:
        timeout_s = timeout_s or self.timeout_s
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(
            self.url + path, data=data, method=method, headers={"Content-Type": "application/json"}
        )
        outcome: dict[str, Any] = {}

        def send() -> None:
            try:
                with urllib.request.urlopen(request, timeout=timeout_s) as response:
                    outcome["status"], outcome["raw"] = response.status, response.read()
            except urllib.error.HTTPError as error:
                outcome["status"], outcome["raw"] = error.code, error.read()
            except Exception as error:  # connection refused, timeout, ...
                outcome["error"] = error

        worker = threading.Thread(target=send, daemon=True)
        worker.start()
        while worker.is_alive():  # short joins, so Ctrl+C lands here (and __exit__ sends /stop)
            worker.join(POLL_S)
        if "error" in outcome:
            raise DobotError(f"Dobot service at {self.url} {method} {path}: {outcome['error']}")
        try:
            payload = json.loads(outcome["raw"] or b"{}")
        except ValueError:
            payload = {"error": outcome["raw"][:200].decode(errors="replace")}
        status = outcome["status"]
        if status == 422:
            raise WorkspaceError(payload.get("error", "target outside the workspace"))
        if status != 200:
            raise DobotError(f"Dobot service {method} {path} -> {status}: {payload.get('error')}")
        return payload


def _to_pose(payload: dict[str, Any]) -> Pose:
    return Pose(*(float(payload[key]) for key in ("x", "y", "z", "r")))
