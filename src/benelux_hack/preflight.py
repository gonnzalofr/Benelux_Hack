"""Shared read-only preflight checks for the Friday demo stack (Dobot / iPad / Jetson / VLM).

Standard library only. Nothing moves, no serial port is opened, and nothing is written to disk.
Used by `scripts/doctor.py` and `scripts/demo_preflight.py`.
"""

from __future__ import annotations

import http.client
import importlib.metadata
import io
import ipaddress
import json
import math
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

from benelux_hack import config
from benelux_hack.dobot import TABLET_Z_RANGE, DobotArm, TabletSetup

HTTP_TIMEOUT_S = 2.0
MAX_HTTP_BYTES = 65_536
MAX_ERROR_BYTES = 4096
READ_CHUNK_BYTES = 8192
# Captured at import time so open_http() honors test monkeypatches on urllib.request.urlopen.
_DEFAULT_URLOPEN = urllib.request.urlopen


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
    return DobotStatus("none", healthy=False)


def check_dobot_tablet_z(
    rep: Reporter,
    *,
    status: DobotStatus | None = None,
    require_present: bool = False,
) -> float | None:
    """Validate tablet height for the active backend (Jetson service in remote mode, else local).

    In local mode, reuses `DobotArm.from_config()` validation (workspace floor, press/hover bounds)
    and also enforces any stricter optional `DOBOT_Z_MIN` floor. Returns active surface z (mm) if
    valid, else None.
    """
    _, z_max = TABLET_Z_RANGE
    custom_min: float | None = None
    raw_z_min = config.get("DOBOT_Z_MIN")
    if raw_z_min is not None:
        try:
            custom_min = parse_finite_float("DOBOT_Z_MIN", raw_z_min)
        except ValueError as error:
            rep.report("FAIL", str(error))
            return None
        if custom_min >= z_max:
            rep.report("FAIL", f"DOBOT_Z_MIN={custom_min:g} mm must be below {z_max:g} mm")
            return None
        rep.report("INFO", f"DOBOT_Z_MIN={custom_min:g} mm")

    if status is None:
        mode = "remote" if config.get("DOBOT_URL") else "local"
        status = DobotStatus(mode=mode, healthy=mode != "remote")

    if status.mode == "remote":
        if config.get("DOBOT_TABLET_Z") is not None:
            rep.report(
                "INFO",
                "local DOBOT_TABLET_Z is ignored while DOBOT_URL is active "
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
        try:
            TabletSetup(surface_z=status.remote_surface_z)
        except ValueError as error:
            rep.report("FAIL", f"remote Dobot surface_z invalid: {error}")
            return None
        if custom_min is not None and status.remote_surface_z < custom_min:
            rep.report(
                "FAIL",
                f"remote Dobot surface_z={status.remote_surface_z:g} mm is below "
                f"DOBOT_Z_MIN={custom_min:g} mm",
            )
            return None
        rep.report(
            "OK",
            f"remote Dobot surface_z={status.remote_surface_z:g} mm "
            f"(within [{TABLET_Z_RANGE[0]:g}, {z_max:g}])",
        )
        return status.remote_surface_z

    if config.get("DOBOT_TABLET_Z") is None:
        rep.report(
            "FAIL" if require_present else "WARN",
            "DOBOT_TABLET_Z not set: probe or measure tablet glass height before tapping "
            "(docs/DOBOT.md)",
        )
        return None

    # Reuse the driver's read-only config validation so preflight matches DobotArm.from_config().
    try:
        arm = DobotArm.from_config(port="preflight-check")
    except ValueError as error:
        rep.report("FAIL", str(error))
        return None

    tablet = arm.tablet
    if tablet is None:
        rep.report(
            "FAIL" if require_present else "WARN",
            "DOBOT_TABLET_Z not set: probe or measure tablet glass height before tapping "
            "(docs/DOBOT.md)",
        )
        return None

    effective_floor = (
        max(arm.workspace.z[0], custom_min) if custom_min is not None else arm.workspace.z[0]
    )
    if tablet.surface_z < effective_floor:
        rep.report(
            "FAIL",
            f"DOBOT_TABLET_Z={tablet.surface_z:g} mm is below z floor {effective_floor:g} mm",
        )
        return None
    if tablet.tap_z < effective_floor:
        rep.report(
            "FAIL",
            f"DOBOT_TABLET_Z ({tablet.surface_z:g}) - DOBOT_PRESS_MM ({tablet.press_mm:g}) = "
            f"{tablet.tap_z:g} mm is below z floor {effective_floor:g} mm",
        )
        return None

    rep.report(
        "OK",
        f"DOBOT_TABLET_Z={tablet.surface_z:g} mm (tap_z={tablet.tap_z:g}, "
        f"hover_z={tablet.hover_z:g}, z floor {effective_floor:g})",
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
