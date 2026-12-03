"""Jetson / WendyOS camera backend using native `wendy device camera` CLI + `ffmpeg`.

Streams USB/CSI cameras plugged into a Jetson Orin Nano running WendyOS over USB-C (or LAN)
without Docker, BuildKit, or container deploys. `WendyCameraCapture` is a drop-in
`cv2.VideoCapture`-compatible wrapper that decodes `wendy device camera view --stdout` via
`ffmpeg` into raw BGR24 frames on a background thread and always serves the latest frame.

Nothing machine-specific is hard-coded: the Jetson target comes from `--device`, `WENDY_DEVICE`
in `.env` (via `benelux_hack.config`), or `wendy discover --json`.
"""

from __future__ import annotations

import collections
import json
import re
import shutil
import subprocess
import sys
import threading
import time
import weakref
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, BinaryIO

from benelux_hack import config

if TYPE_CHECKING:
    import numpy as np

DEFAULT_WIDTH = 1920
DEFAULT_HEIGHT = 1080
DEFAULT_FPS = 30
DEFAULT_FOCUS = 50
FOCUS_MIN = 0
FOCUS_MAX = 250
FOCUS_STEP = 5

# Standard OpenCV cv2.CAP_PROP_* numeric constants (kept local so cv2 is optional).
CAP_PROP_FRAME_WIDTH = 3
CAP_PROP_FRAME_HEIGHT = 4
CAP_PROP_FPS = 5
CAP_PROP_FOCUS = 28
CAP_PROP_AUTOFOCUS = 39

_COMMAND_TIMEOUT_S = 15.0
_STDERR_RESOLUTION_GRACE_S = 0.25
_TERMINATE_TIMEOUT_S = 2.0
_THREAD_JOIN_TIMEOUT_S = 2.0

_DIMENSIONS_RE = re.compile(r"(?:^|[\s,])([1-9]\d{1,4})x([1-9]\d{1,4})(?=[\s,\[\](),]|$)")
_STREAM_VIDEO_RE = re.compile(r"Stream\s+#\d+:\d+(?:\([^)]*\))?:\s+Video:", re.IGNORECASE)
_OUTPUT_HEADER_RE = re.compile(r"^\s*Output\s+#\d+\b", re.IGNORECASE)
_INPUT_HEADER_RE = re.compile(r"^\s*Input\s+#\d+\b", re.IGNORECASE)


class WendyCameraError(RuntimeError):
    """Raised when WendyOS device discovery, camera control, or streaming fails."""


@dataclass(frozen=True)
class WendyCameraInfo:
    """Metadata for a camera reported by `wendy device camera list --json`."""

    id: int
    name: str
    transport: str
    path: str
    stable_id: str | None = None


def clamp_focus(focus: int | float) -> int:
    """Round `focus` to the Logitech C920 step of 5 and clamp to V4L2 `[0, 250]`."""
    rounded = int(FOCUS_STEP * round(float(focus) / FOCUS_STEP))
    return max(FOCUS_MIN, min(FOCUS_MAX, rounded))


def _configured_device(device: str | None = None) -> str | None:
    if device is not None:
        cleaned = device.strip()
        if cleaned:
            return cleaned
    return config.get("WENDY_DEVICE")


def _run_wendy(
    cmd: list[str],
    *,
    runner: Callable[..., Any] = subprocess.run,
    timeout_s: float = _COMMAND_TIMEOUT_S,
) -> subprocess.CompletedProcess[str]:
    try:
        proc = runner(cmd, capture_output=True, text=True, check=False, timeout=timeout_s)
    except FileNotFoundError as exc:
        raise WendyCameraError(
            f"{cmd[0]!r} CLI not found on PATH. Install the Wendy CLI and try again."
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise WendyCameraError(f"Command timed out after {timeout_s:g}s: {' '.join(cmd)}") from exc
    except OSError as exc:
        raise WendyCameraError(f"Failed to run {' '.join(cmd)}: {exc}") from exc

    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        suffix = f": {detail}" if detail else ""
        raise WendyCameraError(
            f"Command exited with status {proc.returncode} ({' '.join(cmd)}){suffix}"
        )
    return proc


def _parse_json_output(raw: str, context: str) -> Any:
    text = raw.strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        snippet = text[:200]
        raise WendyCameraError(
            f"Could not parse JSON from {context}: {exc} (output: {snippet!r})"
        ) from exc


def _extract_host(entry: dict[str, Any]) -> str | None:
    for key in (
        "hostname",
        "host",
        "ipAddress",
        "ip_address",
        "address",
        "displayName",
        "display_name",
        "name",
    ):
        value = entry.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _entry_identity_keys(entry: dict[str, Any]) -> set[str]:
    keys: set[str] = set()
    for field in ("hostname", "host", "ipAddress", "ip_address", "address", "deviceId", "uuid"):
        raw = entry.get(field)
        if not isinstance(raw, str) or not raw.strip():
            continue
        norm = raw.strip().lower().rstrip(".")
        keys.add(norm)
        # Strip trailing :port from IPv4/hostname:port addresses for deduplication.
        if norm.count(":") == 1:
            host_only, port = norm.rsplit(":", 1)
            if port.isdigit() and host_only:
                keys.add(host_only)
    return keys


def _is_local_target(entry: dict[str, Any]) -> bool:
    if entry.get("isLocal") is True or entry.get("is_local") is True:
        return True
    provider = entry.get("provider")
    return isinstance(provider, str) and provider.strip().lower() == "local"


def _is_wendy_flag(entry: dict[str, Any]) -> bool | None:
    if "isWendyDevice" in entry:
        return bool(entry["isWendyDevice"])
    if "is_wendy_device" in entry:
        return bool(entry["is_wendy_device"])
    return None


def resolve_wendy_device(
    device: str | None = None,
    *,
    runner: Callable[..., Any] = subprocess.run,
    wendy_bin: str = "wendy",
) -> str:
    """Resolve the target WendyOS host from explicit arg, `WENDY_DEVICE`, or `wendy discover`.

    Priority:
      1. Explicit `device` argument.
      2. `WENDY_DEVICE` from the environment or `.env` (via `benelux_hack.config`).
      3. Single WendyOS device discovered via `wendy discover --json`
         (`usbDevices` / `ethernetDevices` / `lanDevices`).
    """
    configured = _configured_device(device)
    if configured:
        return configured

    proc = _run_wendy([wendy_bin, "discover", "--json"], runner=runner)
    data = _parse_json_output(proc.stdout, "wendy discover --json")

    entries: list[dict[str, Any]] = []
    if isinstance(data, list):
        entries = [item for item in data if isinstance(item, dict)]
    elif isinstance(data, dict):
        for bucket in ("usbDevices", "ethernetDevices", "lanDevices"):
            bucket_items = data.get(bucket)
            if isinstance(bucket_items, list):
                entries.extend(item for item in bucket_items if isinstance(item, dict))

    eligible: list[dict[str, Any]] = []
    for entry in entries:
        if _is_local_target(entry):
            continue
        if _is_wendy_flag(entry) is False:
            continue
        if _extract_host(entry) is None:
            continue
        eligible.append(entry)

    explicit_wendy = [entry for entry in eligible if _is_wendy_flag(entry) is True]
    candidates = explicit_wendy if explicit_wendy else eligible

    # Deduplicate the same physical Jetson if seen on both USB and LAN transports.
    unique_hosts: list[str] = []
    seen_groups: list[set[str]] = []
    for entry in candidates:
        host = _extract_host(entry)
        assert host is not None
        id_keys = _entry_identity_keys(entry) or {host.lower().rstrip(".")}
        matched_idx = next(
            (idx for idx, existing in enumerate(seen_groups) if existing & id_keys),
            None,
        )
        if matched_idx is None:
            unique_hosts.append(host)
            seen_groups.append(set(id_keys))
        else:
            seen_groups[matched_idx].update(id_keys)
            # Prefer a hostname if the earlier entry only had a raw address.
            hostname = entry.get("hostname")
            if isinstance(hostname, str) and hostname.strip():
                unique_hosts[matched_idx] = hostname.strip()

    if not unique_hosts:
        raise WendyCameraError(
            "No WendyOS device found via `wendy discover --json`. Plug the Jetson into the "
            "laptop over USB-C, run `wendy discover`, and set WENDY_DEVICE=<hostname> in .env "
            "(or pass --device <host>)."
        )
    if len(unique_hosts) > 1:
        listing = ", ".join(unique_hosts)
        raise WendyCameraError(
            f"Multiple WendyOS devices discovered ({listing}). Set WENDY_DEVICE=<hostname> in "
            ".env or pass --device <host> to pick one."
        )
    return unique_hosts[0]


def list_wendy_cameras(
    device: str | None = None,
    *,
    runner: Callable[..., Any] = subprocess.run,
    wendy_bin: str = "wendy",
) -> list[WendyCameraInfo]:
    """List cameras attached to a WendyOS device via `wendy device camera list --json`."""
    host = _configured_device(device)
    cmd = [wendy_bin, "device", "camera", "list", "--json"]
    if host:
        cmd.extend(["--device", host])

    proc = _run_wendy(cmd, runner=runner)
    data = _parse_json_output(proc.stdout, "wendy device camera list --json")
    if data is None:
        return []

    raw_items: Any
    if isinstance(data, list):
        raw_items = data
    elif isinstance(data, dict):
        raw_items = None
        for key in ("cameras", "devices", "items"):
            if key in data:
                raw_items = data[key]
                break
        if raw_items is None:
            if any(key in data for key in ("cameras", "devices", "items")):
                return []
            raise WendyCameraError(
                f"Unexpected JSON shape from `wendy device camera list --json`: keys={list(data)}"
            )
    else:
        raise WendyCameraError(
            f"Unexpected JSON type from `wendy device camera list --json`: {type(data).__name__}"
        )

    if not isinstance(raw_items, list):
        raise WendyCameraError(
            f"Expected camera list in `wendy device camera list --json`, got "
            f"{type(raw_items).__name__}"
        )

    cameras: list[WendyCameraInfo] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        raw_id = item.get("id")
        if raw_id is None:
            raw_id = item.get("device_id", item.get("deviceId"))
        if raw_id is None:
            raise WendyCameraError(f"Camera entry missing numeric 'id': {item!r}")
        try:
            cam_id = int(raw_id)
        except (TypeError, ValueError) as exc:
            raise WendyCameraError(f"Invalid camera id {raw_id!r} in entry: {item!r}") from exc

        name = str(
            item.get("name")
            or item.get("display_name")
            or item.get("displayName")
            or f"camera-{cam_id}"
        )
        transport = str(item.get("transport") or item.get("type") or item.get("kind") or "")
        path = str(
            item.get("path")
            or item.get("device_path")
            or item.get("devicePath")
            or item.get("address")
            or item.get("topic")
            or ""
        )
        raw_stable = item.get("stable_id") if "stable_id" in item else item.get("stableId")
        stable_id = str(raw_stable).strip() or None if raw_stable is not None else None
        cameras.append(
            WendyCameraInfo(
                id=cam_id,
                name=name,
                transport=transport,
                path=path,
                stable_id=stable_id,
            )
        )
    return cameras


def list_wendy_controls(
    cam_id: int,
    device: str | None = None,
    *,
    runner: Callable[..., Any] = subprocess.run,
    wendy_bin: str = "wendy",
) -> list[dict[str, Any]]:
    """Return tunable V4L2 controls from `wendy device camera controls <cam_id> --json`."""
    host = _configured_device(device)
    cmd = [wendy_bin, "device", "camera", "controls", str(int(cam_id)), "--json"]
    if host:
        cmd.extend(["--device", host])

    proc = _run_wendy(cmd, runner=runner)
    data = _parse_json_output(proc.stdout, f"wendy device camera controls {cam_id} --json")
    if data is None:
        return []
    if isinstance(data, list):
        return [item for item in data if isinstance(item, dict)]
    if isinstance(data, dict):
        for key in ("controls", "items"):
            if key in data:
                raw = data[key]
                if raw is None:
                    return []
                if isinstance(raw, list):
                    return [item for item in raw if isinstance(item, dict)]
        raise WendyCameraError(
            f"Unexpected JSON shape from `wendy device camera controls`: keys={list(data)}"
        )
    raise WendyCameraError(
        f"Unexpected JSON type from `wendy device camera controls`: {type(data).__name__}"
    )


def set_wendy_focus(
    cam_id: int,
    focus: int,
    device: str | None = None,
    *,
    persist: bool = False,
    runner: Callable[..., Any] = subprocess.run,
    wendy_bin: str = "wendy",
) -> int:
    """Disable autofocus and set manual focus (rounded to step of 5, clamped to `[0, 250]`)."""
    applied = clamp_focus(focus)
    host = _configured_device(device)
    cmd = [
        wendy_bin,
        "device",
        "camera",
        "set-control",
        str(int(cam_id)),
        "focus_automatic_continuous=0",
        f"focus_absolute={applied}",
    ]
    if not persist:
        cmd.append("--no-persist")
    if host:
        cmd.extend(["--device", host])

    _run_wendy(cmd, runner=runner)
    return applied


def parse_camera_spec(spec: str) -> tuple[str, int | str]:
    """Parse a camera selector string into `(kind, identifier)`.

    Supported formats:
      - `"0"`, `"1"`, `"local:0"` -> `("local", 0)` / `("local", 1)`
      - `"wendy:0"`, `"jetson:0"` -> `("wendy", 0)`
      - `"wendy:by-path:..."`, `"jetson:by-id:..."` -> `("wendy_stable", "by-path:...")`
    """
    raw = spec.strip()
    if not raw:
        raise ValueError("Camera spec cannot be empty")

    if raw.isdigit():
        return ("local", int(raw))

    if ":" not in raw:
        raise ValueError(
            f"Invalid camera spec {spec!r}: expected an integer like '0', 'wendy:0', "
            "'jetson:0', or 'wendy:by-path:...'"
        )

    prefix, _, rest = raw.partition(":")
    prefix_lower = prefix.strip().lower()
    target = rest.strip()
    if not target:
        raise ValueError(f"Missing camera identifier in spec {spec!r}")

    if prefix_lower == "local":
        if not target.isdigit():
            raise ValueError(f"Local camera id must be a non-negative integer, got {spec!r}")
        return ("local", int(target))

    if prefix_lower in ("wendy", "jetson"):
        if target.isdigit():
            return ("wendy", int(target))
        if target.startswith("-") and target[1:].isdigit():
            raise ValueError(f"Wendy camera id must be non-negative, got {spec!r}")
        return ("wendy_stable", target)

    raise ValueError(
        f"Unknown camera spec prefix {prefix!r} in {spec!r}: use 'local:', 'wendy:', or 'jetson:'"
    )


def parse_ffmpeg_resolution(stderr_text: str) -> tuple[int, int] | None:
    """Extract decoded video `(width, height)` from `ffmpeg` stderr text.

    Prefers the `Output #0` rawvideo stream dimensions when present, falling back to any
    `Stream #...: Video:` line. Ignores non-video lines and hex codec tags like `0x18524742`.
    """
    in_output_section = False
    output_res: tuple[int, int] | None = None
    any_video_res: tuple[int, int] | None = None

    for line in stderr_text.splitlines():
        if _OUTPUT_HEADER_RE.match(line):
            in_output_section = True
            match = _DIMENSIONS_RE.search(line)
            if match:
                output_res = (int(match.group(1)), int(match.group(2)))
            continue
        if _INPUT_HEADER_RE.match(line):
            in_output_section = False
            continue
        if _STREAM_VIDEO_RE.search(line):
            match = _DIMENSIONS_RE.search(line)
            if match:
                dims = (int(match.group(1)), int(match.group(2)))
                if in_output_section:
                    output_res = dims
                elif any_video_res is None:
                    any_video_res = dims

    return output_res or any_video_res


def _stop_process(proc: subprocess.Popen[Any] | None) -> None:
    if proc is None:
        return
    try:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=_TERMINATE_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                proc.kill()
                try:
                    proc.wait(timeout=_TERMINATE_TIMEOUT_S)
                except subprocess.TimeoutExpired:
                    pass
    except OSError:
        pass


def _close_process_streams(proc: subprocess.Popen[Any] | None) -> None:
    if proc is None:
        return
    for stream in (proc.stdin, proc.stdout, proc.stderr):
        if stream is not None:
            try:
                stream.close()
            except (OSError, ValueError):
                pass


def _cleanup_processes(procs: list[subprocess.Popen[Any] | None]) -> None:
    for proc in procs:
        _stop_process(proc)
    for proc in procs:
        _close_process_streams(proc)


def _read_exact(stream: BinaryIO, pending: bytearray, n: int) -> bytearray | None:
    """Read exactly `n` bytes into a new writable `bytearray`, consuming `pending` first."""
    if len(pending) >= n:
        buf = bytearray(pending[:n])
        del pending[:n]
        return buf

    buf = bytearray(n)
    offset = len(pending)
    if offset:
        buf[:offset] = pending
        pending.clear()

    mv = memoryview(buf)
    while offset < n:
        readinto = getattr(stream, "readinto", None)
        if readinto is not None:
            nread = readinto(mv[offset:])
            if not nread:
                return None
            offset += nread
        else:
            chunk = stream.read(n - offset)
            if not chunk:
                return None
            end = offset + len(chunk)
            mv[offset:end] = chunk
            offset = end
    return buf


class WendyCameraCapture:
    """Drop-in `cv2.VideoCapture`-compatible reader for a WendyOS Jetson camera.

    Pipes `wendy device camera view --stdout --non-interactive` into `ffmpeg` decoding to raw
    `bgr24` frames. A background reader thread continuously drains `ffmpeg.stdout` and keeps only
    the latest frame so `read()` never falls behind live video.
    """

    def __init__(
        self,
        cam_id: int | None = None,
        stable_id: str | None = None,
        width: int = DEFAULT_WIDTH,
        height: int = DEFAULT_HEIGHT,
        fps: int = DEFAULT_FPS,
        focus: int | None = DEFAULT_FOCUS,
        device: str | None = None,
        allow_resolution: bool = False,
        startup_timeout_s: float = 15.0,
        wendy_bin: str = "wendy",
        ffmpeg_bin: str = "ffmpeg",
        *,
        runner: Callable[..., Any] = subprocess.run,
        wendy_cmd: Sequence[str] | None = None,
        ffmpeg_cmd: Sequence[str] | None = None,
    ) -> None:
        if wendy_cmd is None:
            if cam_id is None and stable_id is None:
                raise ValueError("Pass either cam_id or stable_id")
            if cam_id is not None and stable_id is not None:
                raise ValueError("Pass only one of cam_id or stable_id")
        if width <= 0 or height <= 0:
            raise ValueError(f"width and height must be positive, got {width}x{height}")
        if fps < 0:
            raise ValueError(f"fps must be non-negative, got {fps}")
        if startup_timeout_s <= 0:
            raise ValueError(f"startup_timeout_s must be positive, got {startup_timeout_s}")

        self._cam_id = int(cam_id) if cam_id is not None else None
        self._stable_id = stable_id.strip() if stable_id is not None else None
        self._requested_width = int(width)
        self._requested_height = int(height)
        self._actual_width = int(width)
        self._actual_height = int(height)
        self._fps = int(fps)
        self._allow_resolution = bool(allow_resolution)
        self._startup_timeout_s = float(startup_timeout_s)
        self._wendy_bin = wendy_bin
        self._ffmpeg_bin = ffmpeg_bin
        self._runner = runner
        self._focus: int | None = None
        self._autofocus: int = -1

        self._cond = threading.Condition()
        self._resolution_ready = threading.Event()
        self._detected_resolution: tuple[int, int] | None = None
        self._latest_frame: np.ndarray | None = None
        self._frame_seq = 0
        self._last_read_seq = 0
        self._eof = False
        self._closed = False
        self._error: WendyCameraError | None = None
        self._wendy_stderr: collections.deque[str] = collections.deque(maxlen=100)
        self._ffmpeg_stderr: collections.deque[str] = collections.deque(maxlen=100)

        self._wendy_proc: subprocess.Popen[bytes] | None = None
        self._ffmpeg_proc: subprocess.Popen[bytes] | None = None
        self._tracked_procs: list[subprocess.Popen[Any] | None] = []
        self._finalizer: weakref.finalize | None = None
        self._threads: list[threading.Thread] = []

        # 1. Verify binaries exist before spawning anything.
        if wendy_cmd is None and shutil.which(wendy_bin) is None:
            raise WendyCameraError(f"{wendy_bin!r} not found on PATH. Install the Wendy CLI first.")
        if ffmpeg_cmd is None and shutil.which(ffmpeg_bin) is None:
            raise WendyCameraError(
                f"{ffmpeg_bin!r} not found on PATH. Install ffmpeg (or activate the lerobot env)."
            )

        # Resolve target device (skip discovery when a custom test wendy_cmd is injected).
        if wendy_cmd is None:
            self._device: str | None = resolve_wendy_device(
                device, runner=runner, wendy_bin=wendy_bin
            )
        else:
            self._device = _configured_device(device)

        # 2. Apply manual focus when a numeric camera id is known; warn rather than crash.
        if focus is not None and self._cam_id is not None:
            try:
                self._focus = set_wendy_focus(
                    self._cam_id,
                    focus,
                    device=self._device,
                    persist=False,
                    runner=self._runner,
                    wendy_bin=self._wendy_bin,
                )
                self._autofocus = 0
            except WendyCameraError as exc:
                print(
                    f"warning: could not set focus={focus} on Wendy camera {self._cam_id}: {exc}",
                    file=sys.stderr,
                )

        # 3-6. Launch pipeline and wait for first verified frame.
        try:
            self._start_pipeline(
                wendy_cmd=list(wendy_cmd) if wendy_cmd is not None else self._build_wendy_cmd(),
                ffmpeg_cmd=list(ffmpeg_cmd) if ffmpeg_cmd is not None else self._build_ffmpeg_cmd(),
            )
            self._wait_for_startup()
        except BaseException:
            self.release()
            raise

    @property
    def cam_id(self) -> int | None:
        return self._cam_id

    @property
    def stable_id(self) -> str | None:
        return self._stable_id

    @property
    def device(self) -> str | None:
        return self._device

    @property
    def actual_width(self) -> int:
        return self._actual_width

    @property
    def actual_height(self) -> int:
        return self._actual_height

    @property
    def resolution(self) -> tuple[int, int]:
        return (self._actual_width, self._actual_height)

    @property
    def focus(self) -> int | None:
        return self._focus

    def _build_wendy_cmd(self) -> list[str]:
        cmd = [self._wendy_bin, "device", "camera", "view"]
        if self._device:
            cmd.extend(["--device", self._device])
        if self._cam_id is not None:
            cmd.extend(["--id", str(self._cam_id)])
        elif self._stable_id is not None:
            cmd.extend(["--stable-id", self._stable_id])
        cmd.extend(["--width", str(self._requested_width)])
        cmd.extend(["--height", str(self._requested_height)])
        if self._fps > 0:
            cmd.extend(["--fps", str(self._fps)])
        cmd.extend(["--stdout", "--non-interactive"])
        return cmd

    def _build_ffmpeg_cmd(self) -> list[str]:
        return [
            self._ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "info",
            "-fflags",
            "nobuffer",
            "-flags",
            "low_delay",
            "-i",
            "pipe:0",
            "-an",
            "-sn",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "pipe:1",
        ]

    def _start_pipeline(self, *, wendy_cmd: list[str], ffmpeg_cmd: list[str]) -> None:
        try:
            self._wendy_proc = subprocess.Popen(
                wendy_cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        except OSError as exc:
            raise WendyCameraError(
                f"Failed to start wendy stream ({' '.join(wendy_cmd)}): {exc}"
            ) from exc

        self._tracked_procs.append(self._wendy_proc)
        self._finalizer = weakref.finalize(self, _cleanup_processes, self._tracked_procs)

        try:
            self._ffmpeg_proc = subprocess.Popen(
                ffmpeg_cmd,
                stdin=self._wendy_proc.stdout,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        except OSError as exc:
            raise WendyCameraError(
                f"Failed to start ffmpeg decoder ({' '.join(ffmpeg_cmd)}): {exc}"
            ) from exc
        finally:
            # Close parent's copy of wendy.stdout so EOF / SIGPIPE propagates cleanly to wendy.
            if self._wendy_proc.stdout is not None:
                try:
                    self._wendy_proc.stdout.close()
                except OSError:
                    pass

        self._tracked_procs.append(self._ffmpeg_proc)

        wendy_stderr_thread = threading.Thread(
            target=self._drain_wendy_stderr,
            name="wendy-camera-stderr",
            daemon=True,
        )
        ffmpeg_stderr_thread = threading.Thread(
            target=self._parse_ffmpeg_stderr,
            name="wendy-ffmpeg-stderr",
            daemon=True,
        )
        reader_thread = threading.Thread(
            target=self._read_frames_loop,
            name="wendy-frame-reader",
            daemon=True,
        )
        self._threads = [wendy_stderr_thread, ffmpeg_stderr_thread, reader_thread]
        for thread in self._threads:
            thread.start()

    def _drain_wendy_stderr(self) -> None:
        proc = self._wendy_proc
        if proc is None or proc.stderr is None:
            return
        try:
            for raw_line in iter(proc.stderr.readline, b""):
                line = raw_line.decode("utf-8", errors="replace").rstrip()
                if line:
                    self._wendy_stderr.append(line)
        except (OSError, ValueError):
            pass

    def _parse_ffmpeg_stderr(self) -> None:
        proc = self._ffmpeg_proc
        if proc is None or proc.stderr is None:
            self._resolution_ready.set()
            return

        collected: list[str] = []
        try:
            for raw_line in iter(proc.stderr.readline, b""):
                line = raw_line.decode("utf-8", errors="replace").rstrip()
                if not line:
                    continue
                self._ffmpeg_stderr.append(line)
                collected.append(line)
                dims = parse_ffmpeg_resolution("\n".join(collected))
                if dims is not None:
                    with self._cond:
                        self._detected_resolution = dims
                        if not self._allow_resolution and dims != (
                            self._requested_width,
                            self._requested_height,
                        ):
                            self._error = self._resolution_error(dims)
                            self._cond.notify_all()
                    self._resolution_ready.set()
        except (OSError, ValueError):
            pass
        finally:
            self._resolution_ready.set()

    def _resolution_error(self, actual: tuple[int, int]) -> WendyCameraError:
        aw, ah = actual
        label = (
            f"camera {self._cam_id}" if self._cam_id is not None else f"camera {self._stable_id!r}"
        )
        return WendyCameraError(
            f"Wendy {label} streams {aw}x{ah}, not the requested "
            f"{self._requested_width}x{self._requested_height}. Put each C920 on its own USB-A "
            "port on the Jetson (not a shared hub), or pass allow_resolution=True / "
            "--allow-resolution and calibrate at that size."
        )

    def _diagnostics_suffix(self) -> str:
        parts: list[str] = []
        if self._wendy_stderr:
            parts.append("wendy stderr: " + " | ".join(list(self._wendy_stderr)[-5:]))
        if self._ffmpeg_stderr:
            parts.append("ffmpeg stderr: " + " | ".join(list(self._ffmpeg_stderr)[-5:]))
        return f" ({'; '.join(parts)})" if parts else ""

    def _read_frames_loop(self) -> None:
        import numpy as np

        proc = self._ffmpeg_proc
        if proc is None or proc.stdout is None:
            with self._cond:
                self._eof = True
                self._cond.notify_all()
            return

        stream = proc.stdout
        try:
            # Wait for the first decoded bytes before committing to a fallback resolution.
            read1 = getattr(stream, "read1", None)
            first_chunk = read1(65536) if read1 is not None else stream.read(1)
            if not first_chunk:
                with self._cond:
                    self._eof = True
                    self._cond.notify_all()
                return

            if not self._resolution_ready.is_set():
                self._resolution_ready.wait(timeout=_STDERR_RESOLUTION_GRACE_S)

            with self._cond:
                if self._closed or self._error is not None:
                    self._cond.notify_all()
                    return
                actual = self._detected_resolution or (
                    self._requested_width,
                    self._requested_height,
                )
                if actual != (self._requested_width, self._requested_height):
                    if not self._allow_resolution:
                        self._error = self._resolution_error(actual)
                        self._cond.notify_all()
                        return
                    print(f"warning: {self._resolution_error(actual)}", file=sys.stderr)
                self._actual_width, self._actual_height = actual

            width, height = self._actual_width, self._actual_height
            frame_bytes = width * height * 3
            pending = bytearray(first_chunk)

            while True:
                with self._cond:
                    if self._closed or self._error is not None:
                        return
                raw = _read_exact(stream, pending, frame_bytes)
                if raw is None:
                    return
                frame = np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 3))
                with self._cond:
                    if self._closed or self._error is not None:
                        return
                    self._latest_frame = frame
                    self._frame_seq += 1
                    self._cond.notify_all()
        except (OSError, ValueError):
            pass
        finally:
            with self._cond:
                self._eof = True
                self._cond.notify_all()

    def _wait_for_startup(self) -> None:
        deadline = time.monotonic() + self._startup_timeout_s
        with self._cond:
            while (
                not self._closed and self._error is None and self._frame_seq == 0 and not self._eof
            ):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise WendyCameraError(
                        f"Timed out after {self._startup_timeout_s:g}s waiting for the first "
                        f"frame from Wendy camera{self._diagnostics_suffix()}"
                    )
                self._cond.wait(timeout=remaining)

            if self._error is not None:
                raise self._error

            if self._frame_seq == 0:
                if self._error is not None:
                    raise self._error
                ended_early = True
            else:
                ended_early = False

        if ended_early:
            # Join stderr drain threads briefly so error diagnostics are populated.
            for thread in self._threads[:2]:
                if thread.is_alive():
                    thread.join(timeout=0.25)
            with self._cond:
                if self._error is not None:
                    raise self._error
            raise WendyCameraError(
                f"Wendy camera stream ended before delivering any frames"
                f"{self._diagnostics_suffix()}"
            )

    def isOpened(self) -> bool:
        """Return True while the stream is open and can still deliver frames."""
        with self._cond:
            if self._closed or self._error is not None:
                return False
            return (not self._eof) or (self._frame_seq > self._last_read_seq)

    def read(self, timeout_s: float = 5.0) -> tuple[bool, np.ndarray | None]:
        """Return `(True, bgr_frame)` for the latest fresh frame, or `(False, None)`."""
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        with self._cond:
            while (
                not self._closed
                and self._error is None
                and self._frame_seq <= self._last_read_seq
                and not self._eof
            ):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return (False, None)
                self._cond.wait(timeout=remaining)

            if self._closed or self._error is not None:
                return (False, None)

            if self._frame_seq > self._last_read_seq and self._latest_frame is not None:
                self._last_read_seq = self._frame_seq
                frame = self._latest_frame
                self._latest_frame = None
                return (True, frame)

            return (False, None)

    def get(self, prop: int) -> float:
        """Return OpenCV-compatible capture property values."""
        if prop == CAP_PROP_FRAME_WIDTH:
            return float(self._actual_width)
        if prop == CAP_PROP_FRAME_HEIGHT:
            return float(self._actual_height)
        if prop == CAP_PROP_FPS:
            return float(self._fps)
        if prop == CAP_PROP_FOCUS:
            return float(self._focus) if self._focus is not None else -1.0
        if prop == CAP_PROP_AUTOFOCUS:
            return float(self._autofocus)
        return 0.0

    def set(self, prop: int, value: float) -> bool:
        """Apply supported OpenCV-compatible capture properties (focus / autofocus)."""
        if prop == CAP_PROP_FOCUS:
            if self._cam_id is None:
                return False
            try:
                applied = set_wendy_focus(
                    self._cam_id,
                    int(round(value)),
                    device=self._device,
                    persist=False,
                    runner=self._runner,
                    wendy_bin=self._wendy_bin,
                )
            except WendyCameraError as exc:
                print(
                    f"warning: could not set focus={value:g} on Wendy camera {self._cam_id}: {exc}",
                    file=sys.stderr,
                )
                return False
            self._focus = applied
            self._autofocus = 0
            return True

        if prop == CAP_PROP_AUTOFOCUS:
            if self._cam_id is None:
                return False
            mode = 1 if int(round(value)) else 0
            if mode == 0 and self._autofocus == 0:
                return True
            cmd = [
                self._wendy_bin,
                "device",
                "camera",
                "set-control",
                str(self._cam_id),
                f"focus_automatic_continuous={mode}",
                "--no-persist",
            ]
            if self._device:
                cmd.extend(["--device", self._device])
            try:
                _run_wendy(cmd, runner=self._runner)
            except WendyCameraError as exc:
                print(
                    f"warning: could not set autofocus={mode} on Wendy camera {self._cam_id}: "
                    f"{exc}",
                    file=sys.stderr,
                )
                return False
            self._autofocus = mode
            return True

        return False

    def release(self) -> None:
        """Stop both `ffmpeg` and `wendy` subprocesses and join reader threads cleanly."""
        with self._cond:
            already_closed = self._closed
            self._closed = True
            self._latest_frame = None
            self._cond.notify_all()

        if already_closed and not self._tracked_procs:
            return

        if self._finalizer is not None:
            self._finalizer.detach()
            self._finalizer = None

        procs = list(self._tracked_procs)
        self._tracked_procs.clear()
        for proc in procs:
            _stop_process(proc)
        self._wendy_proc = None
        self._ffmpeg_proc = None

        current = threading.current_thread()
        for thread in self._threads:
            if thread is not current and thread.is_alive():
                thread.join(timeout=_THREAD_JOIN_TIMEOUT_S)
        for proc in procs:
            _close_process_streams(proc)
        for thread in self._threads:
            if thread is not current and thread.is_alive():
                thread.join(timeout=0.5)
        self._threads.clear()

    def __enter__(self) -> WendyCameraCapture:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.release()
