"""Shared read-only preflight checks for the Friday demo stack (Dobot / iPad / Jetson / VLM).

Standard library only. Nothing moves, no serial port is opened, and nothing is written to disk.
Used by `scripts/doctor.py` and `scripts/demo_preflight.py`.
"""

from __future__ import annotations

import importlib.metadata
import json
import math
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

from benelux_hack import config
from benelux_hack.dobot import (
    MAX_HOVER_MM,
    MAX_PRESS_MM,
    MIN_HOVER_MM,
    TABLET_Z_RANGE,
    Workspace,
)

HTTP_TIMEOUT_S = 2.0
MAX_HTTP_BYTES = 65_536
MAX_ERROR_BYTES = 4096


@dataclass(frozen=True)
class CheckResult:
    level: str  # "OK", "INFO", "WARN", "FAIL"
    message: str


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


def validate_http_url(name: str, raw_url: str) -> str:
    """Validate an http(s) base URL (host required; no credentials, query, or fragment)."""
    cleaned = raw_url.strip().rstrip("/")
    parts = urlsplit(cleaned)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError(f"{name} must use http:// or https:// with a host, got {raw_url!r}")
    if parts.username or parts.password:
        raise ValueError(f"{name} must not contain credentials in the URL")
    if parts.query or parts.fragment:
        raise ValueError(f"{name} must not include a query or fragment, got {raw_url!r}")
    return cleaned


def probe_http_json(
    url: str,
    *,
    timeout: float = HTTP_TIMEOUT_S,
    headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Read-only HTTP GET returning a parsed JSON object (bounded size and timeout)."""
    req = urllib.request.Request(url, headers=headers or {}, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as reply:
            raw = reply.read(MAX_HTTP_BYTES + 1)
    except urllib.error.HTTPError as error:
        try:
            body = error.read(MAX_ERROR_BYTES).decode("utf-8", errors="replace").strip()
        finally:
            error.close()
        detail = f"HTTP {error.code}" + (f": {body[:160]}" if body else "")
        raise ProbeError(detail, status=error.code) from error
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        raise ProbeError(str(error)) from error

    if len(raw) > MAX_HTTP_BYTES:
        raise ProbeError(f"response exceeds {MAX_HTTP_BYTES} bytes")
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ProbeError(f"invalid JSON ({error})") from error
    if not isinstance(payload, dict):
        raise ProbeError(f"expected JSON object, got {type(payload).__name__}")
    return payload


def finite_number(value: Any) -> float | None:
    """Parse a finite float from int/float/str (rejecting booleans), else None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        num = float(value)
        return num if math.isfinite(num) else None
    if isinstance(value, str) and value.strip():
        try:
            num = float(value.strip())
        except ValueError:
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
) -> float | None:
    """Check DOBOT_URL (HTTP /health) or DOBOT_PORT. Returns remote `surface_z` if reported."""
    dobot_url_raw = config.get("DOBOT_URL")
    dobot_port = config.get("DOBOT_PORT")
    remote_surface_z: float | None = None

    if dobot_url_raw is not None:
        try:
            dobot_url = validate_http_url("DOBOT_URL", dobot_url_raw)
        except ValueError as error:
            rep.report("FAIL", str(error))
            return None
        headers: dict[str, str] = {}
        token = config.get("DOBOT_API_TOKEN")
        if token:
            headers["Authorization"] = f"Bearer {token}"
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
            if fault or health.get("ok") is False:
                rep.report(
                    "FAIL",
                    f"DOBOT_URL={dobot_url} /health reports fault: {fault or 'ok=false'}",
                )
            else:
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
    elif dobot_port is not None:
        if present_ports is None:
            rep.report("FAIL", f"DOBOT_PORT={dobot_port} is set, but pyserial is not installed")
        elif dobot_port in present_ports:
            rep.report("OK", f"DOBOT_PORT={dobot_port} is connected ({present_ports[dobot_port]})")
        else:
            rep.report(
                "FAIL",
                f"DOBOT_PORT={dobot_port} is not connected (unplugged, or the port changed)",
            )
        if check_pydobot and package_version("pydobot") is None:
            rep.report("FAIL", "pydobot not installed: pip install --no-deps pydobot")
    else:
        level = "FAIL" if require_configured else "WARN"
        rep.report(
            level,
            "neither DOBOT_PORT nor DOBOT_URL is set: configure one in .env before hardware runs "
            "(docs/DOBOT.md)",
        )
    return remote_surface_z


def check_dobot_tablet_z(
    rep: Reporter,
    *,
    remote_surface_z: float | None = None,
    require_present: bool = False,
) -> float | None:
    """Validate DOBOT_TABLET_Z (present, finite, within safe range respecting optional DOBOT_Z_MIN).

    Returns the active surface z (mm) if valid, else None.
    """
    z_min, z_max = TABLET_Z_RANGE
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
        z_min = custom_min
        rep.report("INFO", f"DOBOT_Z_MIN={z_min:g} mm (safe tablet z range [{z_min:g}, {z_max:g}])")

    raw_z = config.get("DOBOT_TABLET_Z")
    if raw_z is None:
        if remote_surface_z is not None:
            if z_min <= remote_surface_z <= z_max:
                rep.report(
                    "OK",
                    f"DOBOT_TABLET_Z unset locally; remote Dobot service reports "
                    f"surface_z={remote_surface_z:g} mm (within [{z_min:g}, {z_max:g}])",
                )
                return remote_surface_z
            rep.report(
                "FAIL",
                f"remote Dobot surface_z={remote_surface_z:g} mm is outside [{z_min:g}, {z_max:g}]",
            )
            return None
        rep.report(
            "FAIL" if require_present else "WARN",
            "DOBOT_TABLET_Z not set: probe or measure tablet glass height before tapping "
            "(docs/DOBOT.md)",
        )
        return None

    try:
        surface_z = parse_finite_float("DOBOT_TABLET_Z", raw_z)
    except ValueError as error:
        rep.report("FAIL", f"{error} (mm)")
        return None
    if not z_min <= surface_z <= z_max:
        rep.report(
            "FAIL",
            f"DOBOT_TABLET_Z={surface_z:g} mm is outside [{z_min:g}, {z_max:g}] "
            "(re-measure or adjust DOBOT_Z_MIN)",
        )
        return None

    press_mm = 1.0
    raw_press = config.get("DOBOT_PRESS_MM")
    if raw_press is not None:
        try:
            press_mm = parse_finite_float("DOBOT_PRESS_MM", raw_press)
        except ValueError as error:
            rep.report("FAIL", f"{error} (mm)")
            return None
        if not 0.0 <= press_mm <= MAX_PRESS_MM:
            rep.report("FAIL", f"DOBOT_PRESS_MM={press_mm:g} mm is outside [0, {MAX_PRESS_MM:g}]")
            return None

    hover_mm = 15.0
    raw_hover = config.get("DOBOT_HOVER_MM")
    if raw_hover is not None:
        try:
            hover_mm = parse_finite_float("DOBOT_HOVER_MM", raw_hover)
        except ValueError as error:
            rep.report("FAIL", f"{error} (mm)")
            return None
        if not MIN_HOVER_MM <= hover_mm <= MAX_HOVER_MM:
            rep.report(
                "FAIL",
                f"DOBOT_HOVER_MM={hover_mm:g} mm is outside [{MIN_HOVER_MM:g}, {MAX_HOVER_MM:g}]",
            )
            return None

    tap_z = surface_z - press_mm
    hover_z = surface_z + hover_mm
    z_top = Workspace().z[1]
    if tap_z < z_min:
        rep.report(
            "FAIL",
            f"DOBOT_TABLET_Z ({surface_z:g}) - DOBOT_PRESS_MM ({press_mm:g}) = {tap_z:g} mm "
            f"is below z floor {z_min:g} mm",
        )
        return None
    if hover_z > z_top:
        rep.report(
            "FAIL",
            f"DOBOT_TABLET_Z ({surface_z:g}) + DOBOT_HOVER_MM ({hover_mm:g}) = {hover_z:g} mm "
            f"exceeds workspace top {z_top:g} mm",
        )
        return None

    rep.report(
        "OK",
        f"DOBOT_TABLET_Z={surface_z:g} mm (tap_z={tap_z:g}, hover_z={hover_z:g}, "
        f"safe range [{z_min:g}, {z_max:g}])",
    )
    return surface_z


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
