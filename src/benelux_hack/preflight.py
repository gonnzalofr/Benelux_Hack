"""Shared read-only preflight checks for the Friday demo stack (Dobot / iPad / Jetson / VLM).

Standard library only (NumPy just to dry-load the optional neural weights). Nothing moves, no
serial port is opened, and nothing is written to disk. Used by `scripts/doctor.py`,
`scripts/demo_preflight.py` and `scripts/morning_setup.py`.
"""

from __future__ import annotations

import http.client
import importlib.metadata
import importlib.util
import io
import ipaddress
import json
import math
import os
import re
import shlex
import shutil
import socket
import time
import urllib.error
import urllib.request
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from benelux_hack import config
from benelux_hack.dobot import (
    DEFAULT_Z_MIN,
    HARD_Z_MIN_RANGE,
    MAX_PRESS_MM,
    TABLET_Z_RANGE,
    DobotArm,
    TabletSetup,
    dobot_z_min,
)

HTTP_TIMEOUT_S = 2.0
MAX_HTTP_BYTES = 65_536
MAX_ERROR_BYTES = 4096
READ_CHUNK_BYTES = 8192
# Captured at import time so open_http() honors test monkeypatches on urllib.request.urlopen.
_DEFAULT_URLOPEN = urllib.request.urlopen

DEFAULT_APP_PORT = 5000
SCREEN_STALE_AFTER_S = 10.0  # page polls /api/screen 4x/s; >10 s means tablet slept or disconnected
# Full-screen viewports: Safari fullscreen or the Home Screen web app (as in board.py).
FULLSCREEN_DISPLAYS = ("fullscreen", "standalone")
WENDY_AGENT_PORT = 50051
# Once the device is enrolled in Wendy Cloud its agent answers with mTLS on this port instead
# (`wendy device list` shows "port": 50052, "isMTLS": true), and 50051 is closed.
WENDY_AGENT_MTLS_PORT = 50052
JETSON_CONNECT_TIMEOUT_S = 3.0
VLM_TUNNEL_PORT = 8090  # GPU VLM SSH tunnel default (docs/GPU_VLM.md)
CAMERA_VIEW_PORT = 8080  # camera_view.py port that avoids the VLM tunnel (docs/DEMO_SCRIPT.md)

# Tonight's trained NeuralCorrector: NEURAL_WEIGHTS, else results/neural_best.npz.
DEFAULT_NEURAL_WEIGHTS_NAME = "neural_best.npz"
SIM_VM = "sim-l4"
SIM_VM_ZONE = "us-central1-a"
SIM_VM_RESULTS = "neural_runs"
SIM_VM_BEST_DIR = f"{SIM_VM_RESULTS}/overnight"

# Substrings of USB-serial bridge descriptions the Dobot Magician shows up as (CH340, CH9102,
# CP210x). A Bluetooth COM port is never the arm; a "USB Serial Device" may be the Jetson console.
USB_SERIAL_HINTS = ("ch34", "ch910", "cp210", "silicon labs", "wch")
SERIAL_KIND_LABELS = {
    "usb-serial": "likely Dobot (USB-serial bridge)",
    "bluetooth": "Bluetooth, not the arm",
    "other": "other serial device",
}


@dataclass(frozen=True)
class CheckResult:
    level: str  # "OK", "INFO", "WARN", "FAIL"
    message: str


@dataclass(frozen=True)
class DobotStatus:
    mode: str  # "remote", "local", or "none"
    healthy: bool
    remote_surface_z: float | None = None


class Reporter:
    """Collect and print check lines (`OK`, `INFO`, `WARN`, `FAIL`)."""

    def __init__(self, *, quiet: bool = False) -> None:
        self.quiet = quiet
        self.results: list[CheckResult] = []

    def report(self, level: str, message: str) -> None:
        self.results.append(CheckResult(level, message))
        if not self.quiet:
            print(f"{level:<4}  {message}")

    @property
    def failures(self) -> int:
        return sum(1 for r in self.results if r.level == "FAIL")

    @property
    def warnings(self) -> int:
        return sum(1 for r in self.results if r.level == "WARN")


class ProbeError(RuntimeError):
    """A read-only HTTP probe failed or returned unexpected data."""

    def __init__(self, detail: str, *, status: int | None = None) -> None:
        super().__init__(detail)
        self.status = status


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse 3xx redirects so credentialed probes never forward Authorization headers."""

    def http_error_302(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
    ) -> Any:
        location = headers.get("Location") or headers.get("URI") or ""
        try:
            fp.close()
        except OSError:
            pass
        target = f" to {location!r}" if location else ""
        raise ProbeError(
            f"unexpected HTTP {code} redirect{target} (refusing to forward credentials)",
            status=code,
        )

    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302


def validate_http_url(name: str, raw_url: str) -> str:
    """Validate an http(s) base URL (host and port; no credentials, query, or fragment)."""
    cleaned = raw_url.strip().rstrip("/")
    parts = urlsplit(cleaned)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError(f"{name} must use http:// or https:// with a host, got {raw_url!r}")
    if parts.username or parts.password:
        raise ValueError(f"{name} must not contain credentials in the URL")
    if parts.query or parts.fragment:
        raise ValueError(f"{name} must not include a query or fragment, got {raw_url!r}")
    try:
        port = parts.port
    except ValueError as error:
        raise ValueError(f"{name} has an invalid port in {raw_url!r}: {error}") from None
    if port is not None and not (1 <= port <= 65535):
        raise ValueError(f"{name} port must be between 1 and 65535, got {port}")
    return cleaned


def is_loopback_host(host: str) -> bool:
    """Return True for localhost or any loopback IP literal (127.0.0.0/8, ::1)."""
    cleaned = host.strip().rstrip(".").lower()
    if cleaned == "localhost":
        return True
    try:
        return ipaddress.ip_address(cleaned).is_loopback
    except ValueError:
        return False


_is_loopback_host = is_loopback_host


class _DeadlineRawIO(io.RawIOBase):
    """Wrap a socket.SocketIO so every recv is bounded by a shared monotonic deadline."""

    def __init__(self, raw: Any, sock: Any, deadline: float, total_timeout: float) -> None:
        self._raw = raw
        self._sock = sock
        self._deadline = deadline
        self._total_timeout = total_timeout

    def readable(self) -> bool:
        return True

    def readinto(self, b: Any) -> int:
        remaining = self._deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"timed out after {self._total_timeout:g} s")
        if self._sock is not None and hasattr(self._sock, "settimeout"):
            try:
                self._sock.settimeout(max(0.001, remaining))
            except OSError:
                pass
        return int(self._raw.readinto(b))

    def fileno(self) -> int:
        return int(self._raw.fileno())

    def close(self) -> None:
        try:
            self._raw.close()
        finally:
            super().close()


class _DeadlineResponse(http.client.HTTPResponse):
    """HTTPResponse whose status line, headers, and body reads all share one deadline."""

    def __init__(
        self,
        sock: Any,
        *args: Any,
        deadline: float,
        total_timeout: float,
        **kwargs: Any,
    ) -> None:
        super().__init__(sock, *args, **kwargs)
        if self.fp is not None and hasattr(self.fp, "detach"):
            raw = self.fp.detach()
            self.fp = io.BufferedReader(_DeadlineRawIO(raw, sock, deadline, total_timeout))


def _deadline_connection_class(
    base_conn: type[http.client.HTTPConnection],
    deadline: float,
    total_timeout: float,
) -> type[http.client.HTTPConnection]:
    class _Conn(base_conn):  # type: ignore[valid-type, misc]
        def _remaining(self) -> float:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"timed out after {total_timeout:g} s")
            return max(0.001, remaining)

        def connect(self) -> None:
            self.timeout = self._remaining()
            super().connect()

        def send(self, data: Any) -> None:
            remaining = self._remaining()
            if self.sock is not None:
                self.sock.settimeout(remaining)
            super().send(data)

        def response_class(self, sock: Any, *args: Any, **kwargs: Any) -> _DeadlineResponse:
            return _DeadlineResponse(
                sock, *args, deadline=deadline, total_timeout=total_timeout, **kwargs
            )

    return _Conn


def _deadline_handlers(deadline: float, total_timeout: float) -> tuple[Any, Any]:
    http_conn = _deadline_connection_class(http.client.HTTPConnection, deadline, total_timeout)
    https_conn = _deadline_connection_class(http.client.HTTPSConnection, deadline, total_timeout)

    class _DeadlineHTTPHandler(urllib.request.HTTPHandler):
        def http_open(self, req: urllib.request.Request) -> Any:
            return self.do_open(http_conn, req)

    class _DeadlineHTTPSHandler(urllib.request.HTTPSHandler):
        def https_open(self, req: urllib.request.Request) -> Any:
            return self.do_open(https_conn, req, context=self._context)

    return (_DeadlineHTTPHandler(), _DeadlineHTTPSHandler())


def build_http_opener(
    url: str,
    *,
    has_auth: bool = False,
    extra_handlers: Sequence[Any] = (),
) -> urllib.request.OpenerDirector:
    """Build a urllib opener sharing the direct-connection policy across preflight and clients.

    - Credentialed requests refuse redirects and bypass ambient HTTP proxies so tokens never leak.
    - Loopback requests bypass ambient HTTP proxies so local services always stay on loopback.
    - Ordinary unauthenticated remote requests retain default proxy behavior.
    """
    host = urlsplit(url).hostname or ""
    handlers: list[Any] = list(extra_handlers)
    if has_auth:
        handlers.append(_NoRedirectHandler())
        handlers.append(urllib.request.ProxyHandler({}))
    elif is_loopback_host(host):
        handlers.append(urllib.request.ProxyHandler({}))
    return urllib.request.build_opener(*handlers)


def open_http(
    request: urllib.request.Request,
    *,
    timeout: float,
    has_auth: bool = False,
) -> Any:
    """Open an HTTP request using the shared direct-connection/redirect policy."""
    if urllib.request.urlopen is not _DEFAULT_URLOPEN:
        return urllib.request.urlopen(request, timeout=timeout)
    return build_http_opener(request.full_url, has_auth=has_auth).open(request, timeout=timeout)


def _unwrap_response(response: Any) -> Any:
    if isinstance(response, urllib.error.HTTPError) and response.fp is not None:
        return response.fp
    return response


def _set_response_timeout(response: Any, remaining_s: float) -> None:
    target = _unwrap_response(response)
    raw_fp = getattr(target, "fp", None)
    sock = getattr(getattr(raw_fp, "raw", None), "_sock", None)
    if sock is not None and hasattr(sock, "settimeout"):
        try:
            sock.settimeout(max(0.001, remaining_s))
        except OSError:
            pass


def _read_bounded(response: Any, max_bytes: int, deadline: float, timeout: float) -> bytes:
    """Read up to `max_bytes` from `response` without exceeding total wall-clock `deadline`."""
    target = _unwrap_response(response)
    reader = getattr(target, "read1", target.read)
    chunks: list[bytes] = []
    total = 0
    while total < max_bytes:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise ProbeError(f"timed out after {timeout:g} s")
        _set_response_timeout(target, remaining)
        try:
            chunk = reader(min(READ_CHUNK_BYTES, max_bytes - total))
        except http.client.HTTPException as error:
            raise ProbeError(str(error)) from error
        if not chunk:
            break
        chunks.append(chunk)
        total += len(chunk)
    return b"".join(chunks)


def probe_http_json(
    url: str,
    *,
    timeout: float = HTTP_TIMEOUT_S,
    headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Read-only HTTP GET returning a parsed JSON object (bounded size and total deadline)."""
    req = urllib.request.Request(url, headers=headers or {}, method="GET")
    has_auth = any(k.lower() == "authorization" for k in (headers or {}))
    deadline = time.monotonic() + timeout
    opener = build_http_opener(
        url,
        has_auth=has_auth,
        extra_handlers=_deadline_handlers(deadline, timeout),
    )
    try:
        with opener.open(req, timeout=timeout) as reply:
            raw = _read_bounded(reply, MAX_HTTP_BYTES + 1, deadline, timeout)
    except ProbeError:
        raise
    except urllib.error.HTTPError as error:
        body = ""
        try:
            remaining = deadline - time.monotonic()
            if remaining > 0:
                body = (
                    _read_bounded(error, MAX_ERROR_BYTES, deadline, timeout)
                    .decode("utf-8", errors="replace")
                    .strip()
                )
        except (ProbeError, http.client.HTTPException, TimeoutError, OSError):
            body = ""
        finally:
            error.close()
        detail = f"HTTP {error.code}" + (f": {body[:160]}" if body else "")
        raise ProbeError(detail, status=error.code) from error
    except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as error:
        raise ProbeError(str(error)) from error

    if len(raw) > MAX_HTTP_BYTES:
        raise ProbeError(f"response exceeds {MAX_HTTP_BYTES} bytes")
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError) as error:
        raise ProbeError(f"invalid JSON ({error})") from error
    if not isinstance(payload, dict):
        raise ProbeError(f"expected JSON object, got {type(payload).__name__}")
    return payload


def probe_http_text(
    url: str,
    *,
    timeout: float = HTTP_TIMEOUT_S,
    max_bytes: int = MAX_HTTP_BYTES,
    headers: dict[str, str] | None = None,
) -> str:
    """Read-only HTTP GET returning up to `max_bytes` decoded as UTF-8 (bounded total deadline)."""
    req = urllib.request.Request(url, headers=headers or {}, method="GET")
    has_auth = any(k.lower() == "authorization" for k in (headers or {}))
    deadline = time.monotonic() + timeout
    opener = build_http_opener(
        url,
        has_auth=has_auth,
        extra_handlers=_deadline_handlers(deadline, timeout),
    )
    try:
        with opener.open(req, timeout=timeout) as reply:
            raw = _read_bounded(reply, max_bytes, deadline, timeout)
    except ProbeError:
        raise
    except urllib.error.HTTPError as error:
        error.close()
        raise ProbeError(f"HTTP {error.code}", status=error.code) from error
    except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as error:
        raise ProbeError(str(error)) from error
    return raw.decode("utf-8", errors="replace")


def finite_number(value: Any) -> float | None:
    """Parse a finite float from int/float/str (rejecting booleans and huge ints), else None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        try:
            num = float(value)
        except OverflowError:
            return None
        return num if math.isfinite(num) else None
    if isinstance(value, str) and value.strip():
        try:
            num = float(value.strip())
        except (ValueError, OverflowError):
            return None
        return num if math.isfinite(num) else None
    return None


def parse_finite_float(name: str, raw: str) -> float:
    num = finite_number(raw)
    if num is None:
        raise ValueError(f"{name}={raw!r} is not a finite number")
    return num


def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def list_serial_ports() -> dict[str, str] | None:
    """Return {device: description} for available serial ports, or None if pyserial is missing."""
    try:
        from serial.tools import list_ports
    except ImportError:
        return None
    return {port.device: port.description for port in list_ports.comports()}


def resolve_app_url(explicit: str | None = None) -> str:
    """Resolve explicit URL, else APP_URL, else `http://127.0.0.1:<APP_PORT or 5000>`."""
    if explicit is not None:
        return validate_http_url("--app-url", explicit)
    env_url = config.get("APP_URL")
    if env_url is not None:
        return validate_http_url("APP_URL", env_url)
    raw_port = config.get("APP_PORT")
    if raw_port is None:
        return "http://127.0.0.1:5000"
    try:
        port = int(raw_port)
    except ValueError:
        raise ValueError(f"APP_PORT={raw_port!r} must be an integer") from None
    if not (1 <= port <= 65535):
        raise ValueError(f"APP_PORT={port} must be between 1 and 65535")
    return f"http://127.0.0.1:{port}"


def check_dobot_connection(
    rep: Reporter,
    present_ports: dict[str, str] | None,
    *,
    timeout: float = HTTP_TIMEOUT_S,
    require_configured: bool = False,
    check_pydobot: bool = False,
) -> DobotStatus:
    """Check DOBOT_URL (HTTP /health) or DOBOT_PORT. Returns backend mode and health status."""
    dobot_url_raw = config.get("DOBOT_URL")
    dobot_port = config.get("DOBOT_PORT")

    if dobot_url_raw is not None:
        try:
            dobot_url = validate_http_url("DOBOT_URL", dobot_url_raw)
        except ValueError as error:
            rep.report("FAIL", str(error))
            return DobotStatus("remote", healthy=False)
        headers: dict[str, str] = {}
        token = config.get("DOBOT_API_TOKEN")
        if token:
            headers["Authorization"] = f"Bearer {token}"
            parts = urlsplit(dobot_url)
            if parts.scheme == "http" and not _is_loopback_host(parts.hostname or ""):
                rep.report(
                    "WARN",
                    f"DOBOT_URL={dobot_url} sends DOBOT_API_TOKEN over cleartext HTTP; "
                    "use https:// or an encrypted tunnel (Wendy Cloud / SSH) for remote "
                    "deployments",
                )
        remote_surface_z: float | None = None
        healthy = False
        try:
            health = probe_http_json(f"{dobot_url}/health", timeout=timeout, headers=headers)
        except ProbeError as error:
            if error.status == 401:
                rep.report(
                    "FAIL",
                    f"DOBOT_URL={dobot_url} /health -> 401 Unauthorized (check DOBOT_API_TOKEN)",
                )
            else:
                rep.report("FAIL", f"DOBOT_URL={dobot_url} /health unreachable ({error})")
        else:
            fault = health.get("fault")
            if fault or health.get("ok") is not True:
                reason = fault or f"ok={health.get('ok')!r}"
                rep.report("FAIL", f"DOBOT_URL={dobot_url} /health reports fault: {reason}")
            else:
                healthy = True
                tablet = health.get("tablet")
                if isinstance(tablet, dict):
                    remote_surface_z = finite_number(tablet.get("surface_z"))
                tablet_desc = (
                    f"z={remote_surface_z:g} mm" if remote_surface_z is not None else "unset"
                )
                rep.report(
                    "OK",
                    f"DOBOT_URL={dobot_url} /health OK "
                    f"(connected={health.get('connected')}, busy={health.get('busy')}, "
                    f"tablet={tablet_desc})",
                )
                if health.get("busy"):
                    rep.report("WARN", "Dobot service is currently busy with another request")
        if dobot_port:
            rep.report("INFO", f"DOBOT_PORT={dobot_port} also set (DOBOT_URL takes precedence)")
        return DobotStatus("remote", healthy=healthy, remote_surface_z=remote_surface_z)

    if dobot_port is not None:
        healthy = True
        if present_ports is None:
            healthy = False
            rep.report("FAIL", f"DOBOT_PORT={dobot_port} is set, but pyserial is not installed")
        elif dobot_port in present_ports:
            rep.report("OK", f"DOBOT_PORT={dobot_port} is connected ({present_ports[dobot_port]})")
        else:
            healthy = False
            rep.report(
                "FAIL",
                f"DOBOT_PORT={dobot_port} is not connected (unplugged, or the port changed)",
            )
            report_serial_port_hints(rep, present_ports)
        if check_pydobot and package_version("pydobot") is None:
            healthy = False
            rep.report("FAIL", "pydobot not installed: pip install --no-deps pydobot")
        return DobotStatus("local", healthy=healthy)

    level = "FAIL" if require_configured else "WARN"
    rep.report(
        level,
        "neither DOBOT_PORT nor DOBOT_URL is set: configure one in .env before hardware runs "
        "(docs/DOBOT.md)",
    )
    report_serial_port_hints(rep, present_ports)
    return DobotStatus("none", healthy=False)


def check_dobot_tablet_z(
    rep: Reporter,
    *,
    status: DobotStatus | None = None,
    require_present: bool = False,
) -> float | None:
    """Validate tablet height for the active backend (Jetson service in remote mode, else local).

    In local mode, delegates directly to `dobot_z_min()` and `DobotArm.from_config()` so preflight
    enforces the exact same `DOBOT_Z_MIN`, tablet height, press/hover, and workspace bounds as the
    arm driver. Returns active surface z (mm) if valid, else None.
    """
    if status is None:
        mode = "remote" if config.get("DOBOT_URL") else "local"
        status = DobotStatus(mode=mode, healthy=mode != "remote")

    if status.mode == "remote":
        if config.get("DOBOT_TABLET_Z") is not None or config.get("DOBOT_Z_MIN") is not None:
            rep.report(
                "INFO",
                "local DOBOT_TABLET_Z / DOBOT_Z_MIN are ignored while DOBOT_URL is active "
                "(the Jetson service uses its own tablet setup)",
            )
        if not status.healthy:
            return None
        if status.remote_surface_z is None:
            rep.report(
                "FAIL" if require_present else "WARN",
                "remote Dobot service reports tablet=null (no tablet height configured on the "
                "Jetson; set DOBOT_TABLET_Z and redeploy, docs/DOBOT_ON_JETSON.md)",
            )
            return None
        # The Jetson service may configure DOBOT_Z_MIN down to HARD_Z_MIN_RANGE[0] (-140 mm).
        hard_floor = HARD_Z_MIN_RANGE[0]
        try:
            TabletSetup(surface_z=status.remote_surface_z, z_min=hard_floor)
        except ValueError as error:
            rep.report("FAIL", f"remote Dobot surface_z invalid: {error}")
            return None
        rep.report(
            "OK",
            f"remote Dobot surface_z={status.remote_surface_z:g} mm "
            f"(within [{hard_floor:g}, {TABLET_Z_RANGE[1]:g}])",
        )
        return status.remote_surface_z

    z_floor = DEFAULT_Z_MIN
    if config.get("DOBOT_Z_MIN") is not None:
        try:
            z_floor = dobot_z_min()
        except ValueError as error:
            rep.report("FAIL", str(error))
            return None
        rep.report("INFO", f"DOBOT_Z_MIN={z_floor:g} mm")

    raw_press = config.get("DOBOT_PRESS_MM")
    press_mm = finite_number(raw_press) if raw_press is not None else TabletSetup.press_mm
    valid_press = press_mm is not None and 0.0 <= press_mm <= MAX_PRESS_MM
    active_press = press_mm if (valid_press and press_mm is not None) else TabletSetup.press_mm

    missing_msg = (
        "DOBOT_TABLET_Z not set: probe or measure tablet glass height before tapping "
        "(docs/DOBOT.md)"
    )
    raw_tablet_z = config.get("DOBOT_TABLET_Z")
    if raw_tablet_z is None:
        rep.report("FAIL" if require_present else "WARN", missing_msg)
        report_tablet_z_fix(rep, press_mm=active_press, active_z_min=z_floor)
        return None

    # Reuse the driver's read-only config validation so preflight matches DobotArm.from_config().
    try:
        arm = DobotArm.from_config(port="preflight-check")
    except ValueError as error:
        rep.report("FAIL", str(error))
        tablet_z = finite_number(raw_tablet_z)
        if (
            tablet_z is not None
            and valid_press
            and press_mm is not None
            and tablet_z <= TABLET_Z_RANGE[1]
            and (tablet_z - press_mm) < z_floor
        ):
            tap_z = tablet_z - press_mm
            if tablet_z < z_floor:
                rep.report(
                    "INFO",
                    f"Cause: DOBOT_TABLET_Z={tablet_z:g} mm is below the z floor {z_floor:g} mm "
                    "(a tall stylus holder puts the glass lower than the active floor)",
                )
            else:
                rep.report(
                    "INFO",
                    f"Cause: tap z {tap_z:g} mm (DOBOT_TABLET_Z={tablet_z:g} mm minus "
                    f"{press_mm:g} mm press) is below the z floor {z_floor:g} mm",
                )
            report_tablet_z_fix(
                rep,
                surface_z=tablet_z,
                press_mm=press_mm,
                active_z_min=z_floor,
            )
        return None

    tablet = arm.tablet
    if tablet is None:
        rep.report("FAIL" if require_present else "WARN", missing_msg)
        report_tablet_z_fix(
            rep,
            press_mm=press_mm if (valid_press and press_mm is not None) else TabletSetup.press_mm,
            active_z_min=z_floor,
        )
        return None

    rep.report(
        "OK",
        f"DOBOT_TABLET_Z={tablet.surface_z:g} mm (tap_z={tablet.tap_z:g}, "
        f"hover_z={tablet.hover_z:g}, z floor {arm.workspace.z[0]:g})",
    )
    return tablet.surface_z


def check_vlm_health(rep: Reporter, *, timeout: float = HTTP_TIMEOUT_S) -> None:
    """Probe optional VLM_URL /health if configured (non-fatal if unreachable)."""
    raw_vlm = config.get("VLM_URL")
    if raw_vlm is None:
        rep.report("INFO", "VLM_URL not set (optional GPU VLM service, docs/GPU_VLM.md)")
        return
    try:
        vlm_url = validate_http_url("VLM_URL", raw_vlm)
    except ValueError as error:
        rep.report("FAIL", str(error))
        return
    try:
        health = probe_http_json(f"{vlm_url}/health", timeout=timeout)
    except ProbeError as error:
        rep.report(
            "WARN",
            f"VLM_URL={vlm_url} /health unreachable ({error}) — Demo v1 does not require VLM",
        )
        return
    if health.get("ok") is not True:
        rep.report("WARN", f"VLM_URL={vlm_url} /health returned ok={health.get('ok')!r}")
        return
    rep.report(
        "OK",
        f"VLM_URL={vlm_url} /health OK "
        f"(backend={health.get('backend')}, model={health.get('model')}, "
        f"device={health.get('device')})",
    )


# -- Serial port and tablet height troubleshooting ---------------------------------------------


def classify_serial_port(description: str) -> str:
    """Return "usb-serial" (CH340 / CH9102 / CP210x: likely the Dobot), "bluetooth" or "other"."""
    desc = description.lower()
    if "bluetooth" in desc:
        return "bluetooth"
    if any(hint in desc for hint in USB_SERIAL_HINTS):
        return "usb-serial"
    return "other"


def format_serial_ports(present_ports: dict[str, str]) -> str:
    """One line listing every port with its kind, e.g. `COM7 (USB-SERIAL CH340) [likely Dobot]`."""
    if not present_ports:
        return "none"
    return ", ".join(
        f"{device} ({desc}) [{SERIAL_KIND_LABELS[classify_serial_port(desc)]}]"
        for device, desc in sorted(present_ports.items())
    )


def report_serial_port_hints(rep: Reporter, present_ports: dict[str, str] | None) -> None:
    """Report the detected serial ports and the exact `.env` line for the likely Dobot port."""
    if present_ports is None:
        rep.report("INFO", 'Fix: pip install "pyserial>=3.5" so the serial ports can be listed')
        return
    if not present_ports:
        rep.report(
            "INFO",
            "no serial ports detected. Cause: USB cable unplugged, Dobot powered off, or the "
            "CH340/CP210x driver missing. Fix: plug in the USB cable, switch the Dobot on, re-run",
        )
        return
    rep.report("INFO", f"detected serial ports: {format_serial_ports(present_ports)}")
    likely = [
        device
        for device, desc in sorted(present_ports.items())
        if classify_serial_port(desc) == "usb-serial"
    ]
    if len(likely) == 1:
        rep.report("INFO", f"Fix: set this line in .env: DOBOT_PORT={likely[0]}")
    elif likely:
        rep.report(
            "INFO",
            f"Fix: set DOBOT_PORT to one of {', '.join(likely)} in .env (unplug the Dobot and "
            "re-run: the port that disappears is the arm)",
        )
    else:
        rep.report(
            "INFO",
            "Fix: no CH340/CH9102/CP210x port found. Plug in the Dobot's USB cable (a Bluetooth "
            "COM port is never the arm), re-run, then set DOBOT_PORT=<that port> in .env",
        )


Z_MIN_MARGIN_MM = 5.0


def recommended_z_min(
    surface_z: float,
    *,
    press_mm: float = TabletSetup.press_mm,
    active_z_min: float = DEFAULT_Z_MIN,
) -> float | None:
    """Compute a `DOBOT_Z_MIN` inside `HARD_Z_MIN_RANGE` covering `surface_z - press_mm`, or None.

    Returns None when the required tap depth falls below `HARD_Z_MIN_RANGE[0]` (cannot be solved by
    lowering `DOBOT_Z_MIN`) or when the inputs are invalid.
    """
    if not (
        math.isfinite(surface_z)
        and math.isfinite(press_mm)
        and 0.0 <= press_mm <= MAX_PRESS_MM
        and math.isfinite(active_z_min)
    ):
        return None
    hard_low, hard_high = HARD_Z_MIN_RANGE
    tap_z = surface_z - press_mm
    if tap_z < hard_low:
        return None
    if tap_z >= active_z_min:
        return active_z_min if hard_low <= active_z_min <= hard_high else None
    candidate = max(hard_low, math.floor((tap_z - Z_MIN_MARGIN_MM) / 5.0) * 5.0)
    if not (hard_low <= candidate <= hard_high and candidate <= tap_z):
        return None
    return candidate


def tablet_z_floor_advice(
    *,
    surface_z: float | None = None,
    press_mm: float = TabletSetup.press_mm,
    active_z_min: float = DEFAULT_Z_MIN,
) -> str:
    """Actionable `DOBOT_Z_MIN` guidance from `surface_z`, `press_mm`, and `HARD_Z_MIN_RANGE`."""
    hard_low, hard_high = HARD_Z_MIN_RANGE
    if surface_z is not None:
        tap_z = surface_z - press_mm
        rec = recommended_z_min(surface_z, press_mm=press_mm, active_z_min=active_z_min)
        if rec is None:
            return (
                f"measured z {surface_z:g} mm (tap z {tap_z:g} mm with {press_mm:g} mm press) "
                f"needs a z floor below the hard limit {hard_low:g} mm: re-measure the tablet "
                "height and adjust the pen holder or end-effector setup"
            )
        if tap_z < active_z_min:
            return (
                f"add DOBOT_Z_MIN={rec:g} to .env (covers surface z {surface_z:g} mm minus "
                f"{press_mm:g} mm press clearance inside [{hard_low:g}, {hard_high:g}] mm)"
            )
    return (
        f"if saved z minus {press_mm:g} mm press clearance is below {active_z_min:g} mm "
        f"(tall pen holder): set DOBOT_Z_MIN in .env below saved z - {press_mm:g} mm "
        f"(down to {hard_low:g} mm); if below {hard_low:g} mm, re-measure the tablet and adjust "
        "the pen holder or end-effector setup"
    )


def tablet_z_fix_steps(
    *,
    surface_z: float | None = None,
    press_mm: float = TabletSetup.press_mm,
    active_z_min: float = DEFAULT_Z_MIN,
) -> list[str]:
    """The exact red-dot anchor + probe sequence that measures DOBOT_TABLET_Z (docs/DOBOT.md)."""
    return [
        "python scripts/ipad_screen.py centre   (red centre dot on the iPad)",
        "hold the unlock button, put the stylus ~0.5-1 mm above the red dot (paper thickness, "
        "not touching), release, then: "
        "python scripts/tablet_probe.py --save-anchor   (read-only, saves the pose)",
        "python scripts/ipad_screen.py app   (centre mode ignores touches with HTTP 423, so "
        "switch back before probing)",
        tablet_z_floor_advice(surface_z=surface_z, press_mm=press_mm, active_z_min=active_z_min),
        "python scripts/tablet_probe.py --anchor-file   (prints the probe plan; nothing moves)",
        "python scripts/tablet_probe.py --anchor-file --max-travel 8 --yes   (5-point probe; "
        "the start is 5 mm above the saved pose)",
        "copy the printed DOBOT_TABLET_Z=... line into .env",
    ]


def report_tablet_z_fix(
    rep: Reporter,
    *,
    surface_z: float | None = None,
    press_mm: float = TabletSetup.press_mm,
    active_z_min: float = DEFAULT_Z_MIN,
) -> None:
    steps = tablet_z_fix_steps(surface_z=surface_z, press_mm=press_mm, active_z_min=active_z_min)
    for number, step in enumerate(steps, start=1):
        rep.report("INFO", f"Fix {number}: {step}")


# -- LAN address, iPad URL and the tablet screen ------------------------------------------------


def _usable_lan_ip(raw: str) -> bool:
    try:
        ip = ipaddress.ip_address(raw)
    except ValueError:
        return False
    return ip.version == 4 and not (ip.is_loopback or ip.is_link_local or ip.is_unspecified)


def detect_lan_ipv4() -> str | None:
    """Best-effort LAN IPv4 of this laptop (the iPad's route to it), else None.

    Connecting a UDP socket only picks the outgoing interface for the default route; no packet
    is sent. Link-local addresses (169.254.x, e.g. the Jetson's USB network) are skipped.
    """
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("192.0.2.1", 9))  # TEST-NET-1: follows the default route, never sent
            candidate = sock.getsockname()[0]
        if _usable_lan_ip(candidate):
            return candidate
    except OSError:
        pass
    try:
        addresses = socket.gethostbyname_ex(socket.gethostname())[2]
    except OSError:
        return None
    return next((addr for addr in addresses if _usable_lan_ip(addr)), None)


def app_port() -> int:
    """APP_PORT (default 5000), the port `app/server.py` listens on for the iPad."""
    raw = config.get("APP_PORT")
    if raw is None:
        return DEFAULT_APP_PORT
    try:
        port = int(raw)
    except ValueError:
        raise ValueError(f"APP_PORT={raw!r} must be an integer") from None
    if not (1 <= port <= 65535):
        raise ValueError(f"APP_PORT={port} must be between 1 and 65535")
    return port


def ipad_url(lan_ip: str | None = None, port: int | None = None) -> str:
    """The URL the iPad opens: `http://<LAN-IP>:<APP_PORT>/` (placeholder if no LAN IP)."""
    try:
        resolved_port = app_port() if port is None else port
    except ValueError:
        resolved_port = DEFAULT_APP_PORT
    return f"http://{lan_ip or '<LAN-IP>'}:{resolved_port}/"


def port_listening(port: int, host: str = "127.0.0.1", timeout: float = 0.3) -> bool:
    """True if something accepts TCP connections on `host:port` (connect only, no data sent)."""
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def screen_freshness(
    shown: dict[str, Any],
    *,
    max_age_s: float = SCREEN_STALE_AFTER_S,
    now: datetime | None = None,
    url_hint: str = "the tablet page",
) -> tuple[bool, str | None]:
    """Return `(is_fresh, failure_reason)` for the iPad's last `/api/screen` report."""
    raw_at = shown.get("at")
    if not isinstance(raw_at, str) or not raw_at.strip():
        return (
            False,
            "tablet /api/screen report has no timestamp ('at' missing). "
            f"Fix: reopen {url_hint} on the iPad and tap once for fullscreen",
        )
    try:
        reported_at = datetime.fromisoformat(raw_at.strip())
    except ValueError:
        return (
            False,
            f"tablet /api/screen report has invalid timestamp {raw_at!r}. "
            f"Fix: reopen {url_hint} on the iPad",
        )
    if now is None:
        current = (
            datetime.now(reported_at.tzinfo) if reported_at.tzinfo is not None else datetime.now()
        )
    elif reported_at.tzinfo is not None and now.tzinfo is None:
        current = now.astimezone(reported_at.tzinfo)
    elif reported_at.tzinfo is None and now.tzinfo is not None:
        current = now.replace(tzinfo=None)
    else:
        current = now
    age_s = (current - reported_at).total_seconds()
    if age_s > max_age_s:
        return (
            False,
            f"tablet screen report is stale ({age_s:.1f} s old, limit {max_age_s:g} s). "
            "Cause: iPad asleep or locked, Safari tab in the background, or the iPad on another "
            "Wi-Fi. Fix: wake the iPad (Settings > Display > Auto-Lock: Never), reopen "
            f"{url_hint} and tap once for fullscreen",
        )
    return True, None


def check_app_and_screen(
    rep: Reporter,
    *,
    app_url: str | None = None,
    timeout: float = HTTP_TIMEOUT_S,
    max_screen_age_s: float = SCREEN_STALE_AFTER_S,
    now: datetime | None = None,
    level: str = "FAIL",
    lan_ip: str | None = None,
) -> str | None:
    """Verify `app/server.py` (`/api/current`) and a fresh fullscreen `app` report on `/api/screen`.

    `level` is used for every problem ("FAIL" for the demo gate, "WARN" for the doctor). Each
    problem names its cause and a one-line fix. Returns the resolved app URL if valid, else None.
    """
    try:
        base_url = resolve_app_url(app_url)
    except ValueError as error:
        rep.report("FAIL", str(error))
        return None
    url_for_ipad = ipad_url(lan_ip or detect_lan_ipv4())

    try:
        current = probe_http_json(f"{base_url}/api/current", timeout=timeout)
    except ProbeError as error:
        rep.report(
            level,
            f"tablet app not reachable at {base_url} ({error}). Fix: python app/server.py, then "
            f"open {url_for_ipad} on the iPad",
        )
        return base_url
    if "trial_id" not in current:
        rep.report(level, f"{base_url}/api/current returned unexpected JSON (missing trial_id)")
        return base_url
    rep.report(
        "OK",
        f"tablet app /api/current OK at {base_url} "
        f"(trial_id={current.get('trial_id')}, run_id={current.get('run_id')})",
    )

    try:
        screen = probe_http_json(f"{base_url}/api/screen", timeout=timeout)
    except ProbeError as error:
        rep.report(level, f"tablet app /api/screen failed ({error})")
        return base_url

    server_mode = screen.get("mode")
    if server_mode != "app":
        rep.report(
            level,
            f"app server screen mode is {server_mode!r}, expected 'app'. "
            "Fix: python scripts/ipad_screen.py app",
        )

    shown = screen.get("shown")
    if not isinstance(shown, dict):
        rep.report(
            level,
            "no tablet page reported /api/screen yet (shown is null). Cause: the iPad has not "
            f"opened the app. Fix: open {url_for_ipad} in Safari on the iPad and tap once for "
            "fullscreen",
        )
        return base_url

    shown_mode = shown.get("mode")
    display = shown.get("display")
    screen_ok = True
    if shown_mode != "app":
        screen_ok = False
        rep.report(
            level,
            f"tablet reports shown.mode={shown_mode!r}, expected 'app'. "
            "Fix: python scripts/ipad_screen.py app",
        )
    if display not in FULLSCREEN_DISPLAYS:
        screen_ok = False
        rep.report(
            level,
            f"tablet reports shown.display={display!r}, expected 'fullscreen' or 'standalone'. "
            "Cause: Safari's address bar shifts the viewport ~14 mm. Fix: tap the iPad page once "
            "for fullscreen (or open it from the Home Screen)",
        )
    is_fresh, stale_reason = screen_freshness(
        shown, max_age_s=max_screen_age_s, now=now, url_hint=url_for_ipad
    )
    if not is_fresh and stale_reason is not None:
        screen_ok = False
        rep.report(level, stale_reason)

    if screen_ok and server_mode == "app":
        rep.report(
            "OK",
            f"tablet screen OK: mode=app, display={display}, "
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
    return base_url


# -- Non-overwriting result paths ----------------------------------------------------------------


def display_path(path: Path) -> str:
    """`path` relative to the repo root with forward slashes (works in PowerShell and bash)."""
    try:
        return path.resolve().relative_to(config.REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def run_stamp(now: datetime | None = None) -> str:
    return (now or datetime.now()).strftime("%Y%m%d_%H%M")


def non_overwriting_path(path: Path) -> Path:
    """`path` if it does not exist yet, else the first free `<stem>_2<suffix>`, `_3`, ..."""
    if not path.exists():
        return path
    for n in range(2, 1000):
        candidate = path.with_name(f"{path.stem}_{n}{path.suffix}")
        if not candidate.exists():
            return candidate
    raise FileExistsError(f"no free file name next to {path}")


def trials_csv_path(mode: str, results_dir: Path, now: datetime | None = None) -> Path:
    """A fresh `trials_<mode>_<YYYYMMDD_HHMM>.csv` in `results_dir`; never an existing file."""
    return non_overwriting_path(results_dir / f"trials_{mode}_{run_stamp(now)}.csv")


# -- Tonight's trained neural model ------------------------------------------------------------


@dataclass(frozen=True)
class NeuralWeights:
    path: Path
    context_len: int
    step: int | None = None
    composite_mm: float | None = None


def resolve_neural_weights_path(results_dir: Path | None = None) -> tuple[Path, bool]:
    """Return `(path, from_env)`: NEURAL_WEIGHTS (relative to the repo), else the default file."""
    raw = config.get("NEURAL_WEIGHTS")
    if raw is not None:
        path = Path(raw).expanduser()
        return (path if path.is_absolute() else config.REPO_ROOT / path), True
    return (results_dir or config.REPO_ROOT / "results") / DEFAULT_NEURAL_WEIGHTS_NAME, False


def quote_shell_arg(value: str, *, windows: bool | None = None) -> str:
    """Quote a CLI argument safely for the documented shells (PowerShell and POSIX sh)."""
    if value and re.fullmatch(r"[A-Za-z0-9._:/-]+", value):
        return value
    # When no expansion characters appear, double quotes work across PowerShell, bash/zsh, and cmd.
    if value and re.fullmatch(r"[A-Za-z0-9._:/\\ \-\[\]()+]+", value) and not value.endswith("\\"):
        return f'"{value}"'
    is_win = (os.name == "nt") if windows is None else windows
    if is_win:
        return "'" + value.replace("'", "''") + "'"
    return shlex.quote(value)


def neural_fetch_commands(local_path: Path) -> list[str]:
    """gcloud commands that copy tonight's `best.npz` (+ summary) from sim-l4 to `local_path`."""
    project = config.get("CLOUDSDK_CORE_PROJECT") or "<PROJECT_ID>"
    flags = f"--zone={SIM_VM_ZONE} --project={project}"
    summary_path = local_path.with_name(f"{local_path.stem}_summary.json")
    local_dest = quote_shell_arg(display_path(local_path))
    summary_dest = quote_shell_arg(display_path(summary_path))
    return [
        f"gcloud compute ssh {SIM_VM} {flags} -- ls -t /home/*/{SIM_VM_RESULTS}/*/best.npz"
        "   # newest first: use that exact path instead of neural_runs/overnight/ if it differs",
        f"gcloud compute scp {SIM_VM}:{SIM_VM_BEST_DIR}/best.npz {local_dest} {flags}",
        f"gcloud compute scp {SIM_VM}:{SIM_VM_BEST_DIR}/best_summary.json {summary_dest} {flags}",
    ]


def _read_weights_summary(weights: Path) -> tuple[dict[str, Any] | None, Path | None, str | None]:
    """Find `<stem>_summary.json` or `best_summary.json` next to the weights and parse it.

    Returns `(summary, path, error)`; all None when there is no summary file.
    """
    for candidate in (
        weights.with_name(f"{weights.stem}_summary.json"),
        weights.with_name("best_summary.json"),
    ):
        if not candidate.is_file():
            continue
        try:
            return _load_json_object(candidate), candidate, None
        except (OSError, ValueError) as error:
            return None, candidate, str(error)
    return None, None, None


def check_neural_weights(
    rep: Reporter,
    *,
    results_dir: Path | None = None,
    path: Path | None = None,
) -> NeuralWeights | None:
    """Dry-load tonight's `.npz` weights (shapes, finite values, one forward pass).

    Problems are WARN with the exact fetch command: the classical `--corrector affine` baseline
    never needs these weights. Returns the validated weights, else None.
    """
    from_env = False
    if path is None:
        path, from_env = resolve_neural_weights_path(results_dir)
    shown = display_path(path)
    source = f"NEURAL_WEIGHTS={shown}" if from_env else shown

    def report_fetch(problem: str) -> None:
        rep.report(
            "WARN",
            f"{problem}; the classical baseline (--corrector affine) is unaffected. "
            f"Fix: fetch best.npz from {SIM_VM} (powers off at 09:00):",
        )
        for command in neural_fetch_commands(path):
            rep.report("INFO", f"  {command}")

    if not path.is_file():
        report_fetch(f"tonight's neural weights not found at {source}")
        return None
    if path.suffix.lower() != ".npz":
        rep.report(
            "WARN",
            f"{source} is not a .npz file: only the portable NumPy export is dry-loaded here "
            "(best.pt needs torch). Fix: point NEURAL_WEIGHTS at best.npz",
        )
        return None
    try:
        from benelux_hack.neural_corrector import NeuralCorrector

        corrector = NeuralCorrector.from_npz(path)
        corrector.command(corrector.centre)  # one forward pass on an empty context
    except ImportError as error:
        rep.report("WARN", f"cannot dry-load {source} ({error}). Fix: pip install numpy")
        return None
    except (
        OSError,
        ValueError,
        KeyError,
        EOFError,
        TypeError,
        OverflowError,
        zipfile.BadZipFile,
    ) as error:
        report_fetch(
            f"{source} failed to load ({type(error).__name__}: {error}). Cause: corrupt or "
            "partial copy, or an incompatible export"
        )
        return None

    size_kb: float | None = None
    try:
        size_kb = path.stat().st_size / 1024
    except FileNotFoundError:
        report_fetch(f"tonight's neural weights are no longer present at {source}")
        return None
    except OSError:
        size_kb = None

    summary, summary_path, summary_error = _read_weights_summary(path)
    step: int | None = None
    composite: float | None = None
    if summary_error is not None and summary_path is not None:
        rep.report("WARN", f"{display_path(summary_path)} is unreadable ({summary_error})")
    elif summary is not None:
        raw_step = summary.get("step")
        step = raw_step if isinstance(raw_step, int) and not isinstance(raw_step, bool) else None
        composite = finite_number(summary.get("composite_mean_mm"))
    details = [f"context_len={corrector.context_len}"]
    if size_kb is not None:
        details.append(f"{size_kb:.0f} KB")
    if step is not None:
        details.append(f"step={step}")
    if composite is not None:
        details.append(f"sim composite mean={composite:.3f} mm")
    rep.report("OK", f"neural weights load: {source} ({', '.join(details)})")
    if summary is None and summary_error is None:
        rep.report(
            "INFO",
            f"no {path.stem}_summary.json or best_summary.json next to {shown} "
            "(training step and sim score unknown)",
        )
    return NeuralWeights(
        path=path, context_len=corrector.context_len, step=step, composite_mm=composite
    )


# -- Cameras and the Jetson ----------------------------------------------------------------------


def module_available(name: str) -> bool:
    """True if `name` can be imported (checked without importing it)."""
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _load_json_object(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"expected JSON object, got {type(data).__name__}")
    return data


def _check_camera_specs(rep: Reporter) -> list[str]:
    """Validate CAMERAS; return the valid specs (webcam indices or `wendy:` specs)."""
    from benelux_hack.wendy_camera import is_wendy_spec, parse_spec

    raw = config.get("CAMERAS")
    if raw is None:
        rep.report(
            "INFO",
            "CAMERAS not set (optional for the tap bench). For the C920s on the Jetson set "
            "CAMERAS=wendy:0,wendy:1 in .env (list them: python scripts/camera_calibrate.py list)",
        )
        return []
    valid: list[str] = []
    bad: list[str] = []
    for part in (p.strip() for p in raw.split(",")):
        if not part:
            continue
        if is_wendy_spec(part):
            try:
                parse_spec(part)
            except ValueError:
                bad.append(part)
                continue
        elif not (part.isascii() and part.isdigit()):
            bad.append(part)
            continue
        valid.append(part)
    if bad:
        rep.report(
            "WARN",
            f"CAMERAS={raw} has invalid entries {bad}. Fix: webcam indices (1,2) or Jetson "
            "cameras (wendy:0,wendy:1); list them with python scripts/camera_calibrate.py list",
        )
    if valid:
        on_jetson = sum(1 for spec in valid if is_wendy_spec(spec))
        rep.report(
            "OK",
            f"CAMERAS={','.join(valid)} ({on_jetson} on the Jetson, "
            f"{len(valid) - on_jetson} on this laptop)",
        )
    return valid


def _check_port_collisions(rep: Reporter, *, timeout: float) -> None:
    """Spot a non-VLM program on the VLM tunnel's port (camera_view.py used to default to it)."""
    if port_listening(VLM_TUNNEL_PORT):
        try:
            health = probe_http_json(f"http://127.0.0.1:{VLM_TUNNEL_PORT}/health", timeout=timeout)
        except ProbeError:
            health = None
        if health is not None and ("model" in health or "backend" in health):
            rep.report(
                "INFO",
                f"port {VLM_TUNNEL_PORT} is the VLM tunnel: run camera_view.py with "
                f"--port {CAMERA_VIEW_PORT} so they do not collide",
            )
        else:
            rep.report(
                "WARN",
                f"port {VLM_TUNNEL_PORT} is taken by something that is not the VLM server. "
                "Cause: camera_view.py on 8090 blocks the VLM tunnel. Fix: stop it "
                f"(netstat -ano | findstr {VLM_TUNNEL_PORT}) and restart it with "
                f"--port {CAMERA_VIEW_PORT}",
            )
    if port_listening(CAMERA_VIEW_PORT):
        rep.report(
            "INFO",
            f"port {CAMERA_VIEW_PORT} is in use (camera_view.py?): only one program may stream "
            "the Jetson cameras at a time; stop it before camera_calibrate.py or camera_latency.py",
        )


def _check_board_json(rep: Reporter, results_dir: Path, missing_level: str) -> None:
    from benelux_hack.board import spec_from_record, viewport_problem

    board_path = results_dir / "board.json"
    if not board_path.is_file():
        rep.report(
            missing_level,
            f"board.json not found in {display_path(results_dir)} (camera calibration board). "
            "Fix: with the iPad page open, python scripts/ipad_screen.py board, then "
            "python scripts/ipad_screen.py app",
        )
        return
    try:
        data = _load_json_object(board_path)
        spec = spec_from_record(data)
        square_mm = spec.square_mm
        if not (
            spec.screen_px[0] > 0
            and spec.screen_px[1] > 0
            and math.isfinite(square_mm)
            and square_mm > 0
        ):
            raise ValueError("board dimensions must be positive and finite")
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        IndexError,
        OverflowError,
        ZeroDivisionError,
    ) as error:
        rep.report(
            "WARN",
            f"board.json is unreadable or invalid ({error}). Fix: python scripts/ipad_screen.py "
            "board to save it again",
        )
        return
    problem = viewport_problem(data)
    if problem is not None:
        rep.report("WARN", f"board.json: {problem}")
        return
    rep.report(
        "OK",
        f"board.json: {spec.screen_px[0]}x{spec.screen_px[1]} px, square {square_mm:.2f} mm, "
        "full screen",
    )


def check_camera_frame(rep: Reporter, results_dir: Path) -> None:
    """Optional `results/camera_frame.json` (camera to tablet frame): a readable JSON object."""
    frame_path = results_dir / "camera_frame.json"
    if not frame_path.is_file():
        rep.report("INFO", "camera_frame.json not found (optional camera to tablet frame)")
        return
    try:
        data = _load_json_object(frame_path)
    except (OSError, ValueError) as error:
        rep.report(
            "WARN",
            f"camera_frame.json is unreadable or invalid JSON ({error}). Fix: redo the camera "
            "calibration (docs/CAMERAS.md) or move the file aside",
        )
        return
    stamp = data.get("saved_at") or data.get("timestamp")
    suffix = f", at {stamp}" if stamp else ""
    rep.report("OK", f"camera_frame.json: keys={sorted(data)[:6]}{suffix}")


def check_cameras_and_jetson(
    rep: Reporter,
    *,
    results_dir: Path | None = None,
    timeout: float = HTTP_TIMEOUT_S,
    include_camera_frame: bool = True,
) -> None:
    """Cameras and Jetson: CAMERAS, cv2, PyAV, wendy CLI, WENDY_DEVICE, ports, board.json.

    Never FAILs (cameras are optional for the tap bench); every problem names a cause and a fix.
    """
    from benelux_hack.wendy_camera import is_wendy_spec, spec_slug

    results = results_dir or config.REPO_ROOT / "results"
    cams = _check_camera_specs(rep)
    jetson_cams = [spec for spec in cams if is_wendy_spec(spec)]
    cam_level = "WARN" if cams else "INFO"
    jetson_level = "WARN" if jetson_cams else "INFO"

    if module_available("cv2"):
        rep.report("OK", "OpenCV (cv2) importable")
    else:
        rep.report(cam_level, "OpenCV (cv2) missing. Fix: pip install opencv-python")
    av_ver = package_version("av")
    if av_ver is not None:
        rep.report("OK", f"PyAV {av_ver} (Jetson cameras, low latency)")
    else:
        rep.report(
            "WARN" if jetson_cams or config.get("WENDY_DEVICE") else "INFO",
            "PyAV missing. Fix: pip install av (Jetson cameras lag ~0.2 s more without it)",
        )

    if shutil.which("wendy"):
        rep.report("OK", "wendy CLI on PATH")
    else:
        rep.report(
            jetson_level,
            "wendy CLI not on PATH (needed for wendy:N cameras and Jetson deploys). "
            "Fix: install it (docs/JETSON.md) and open a new terminal",
        )

    host = config.get("WENDY_DEVICE")
    if host is None:
        if jetson_cams:
            rep.report(
                "WARN",
                "CAMERAS uses wendy:N but WENDY_DEVICE is not set. Fix: run `wendy device list` "
                "and set WENDY_DEVICE=<hostname> in .env",
            )
        else:
            rep.report("INFO", "WENDY_DEVICE not set (only needed for Jetson / WendyOS)")
    elif any(
        port_listening(port, host=host, timeout=JETSON_CONNECT_TIMEOUT_S)
        for port in (WENDY_AGENT_PORT, WENDY_AGENT_MTLS_PORT)
    ):
        rep.report("OK", f"Jetson agent reachable at {host}")
    else:
        rep.report(
            "WARN",
            f"Jetson {host} not reachable on port {WENDY_AGENT_PORT} or "
            f"{WENDY_AGENT_MTLS_PORT}. Cause: USB-C cable "
            "unplugged, the Jetson still booting (~1 min), or laptop and Jetson on different "
            "networks. Fix: reseat the USB cable, wait, then `wendy device list` (or "
            "`wendy discover`) and update WENDY_DEVICE",
        )

    if jetson_cams:
        rep.report(
            "INFO",
            "one camera consumer at a time: stop camera_view.py before camera_calibrate.py or "
            "camera_latency.py (a second reader of a Jetson camera gets no frames)",
        )
    _check_port_collisions(rep, timeout=timeout)

    _check_board_json(rep, results, cam_level)
    if cams:
        missing = [
            spec
            for spec in cams
            if not (results / "cameras" / f"cam{spec_slug(spec)}_pose.json").is_file()
        ]
        if missing:
            rep.report(
                "INFO",
                f"no saved camera pose for {', '.join(missing)}. "
                f"Fix: python scripts/camera_calibrate.py pose --cam {missing[0]}",
            )
        else:
            rep.report("OK", f"camera poses saved for {', '.join(cams)}")
    if include_camera_frame:
        check_camera_frame(rep, results)
