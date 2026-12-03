"""A camera plugged into the Jetson (WendyOS), read on the laptop through the `wendy` CLI.

`WendyCamera` looks like a cv2.VideoCapture (`read()`, `release()`, `isOpened()`), so
`cameras.grab()` and scripts/camera_calibrate.py use it unchanged. Pick it with a camera spec
`wendy:0` (the Wendy camera id) or `wendy:<stable-id>` (from `wendy device camera list --json`,
survives re-plugging), e.g. `--cam wendy:0` or `CAMERAS=wendy:0,wendy:1` in .env.

Two ways to get the pictures, both from `wendy device camera view --stdout`:
- raw (`--raw`): uncompressed frames, decoded here (YUYV, UYVY, GREY, Y16). Best for sub-pixel
  corners, but Wendy caps a raw frame at 4 MiB - 64 KiB, so 1920x1080 YUYV (4.1 MB) never fits;
  it works up to 1280x720, and only when Wendy captures the camera raw (not MJPEG).
- encoded (H.264 or VP8/WebM): piped into an `ffmpeg` subprocess that decodes it to BGR. The
  default at 1080p. Compression softens fine detail slightly; see docs/CAMERAS.md.

A reader thread keeps only the latest frame, so `read()` returns a fresh one (it waits for a
frame newer than the last it returned). `frame_time` is when that frame reached the laptop
(time.time()): the raw stream carries no capture timestamp. Both subprocesses are killed on
`release()`, at interpreter exit and when the reader stops.

Device: always WENDY_DEVICE from .env (or `device=`), passed explicitly with `--device`.
"""

from __future__ import annotations

import atexit
import json
import re
import shutil
import subprocess
import sys
import threading
import time
import weakref
from collections import deque
from dataclasses import dataclass

from benelux_hack import config

PREFIX = "wendy:"
RAW_MAX_BYTES = 4 * 1024 * 1024 - 64 * 1024  # Wendy's limit for one raw frame
BYTES_PER_PIXEL = {"YUYV": 2, "UYVY": 2, "GREY": 1, "Y16 ": 2}
LAYOUT_RE = re.compile(
    r"raw frames: (\d+)x(\d+) (.{4}), (\d+) bytes per line, (\d+) bytes per frame"
)
FFMPEG_SIZE_RE = re.compile(r"Video: rawvideo.*?, (\d{2,5})x(\d{2,5})")
START_TIMEOUT = 20.0  # s until the first frame (Wendy connects, the camera starts, ffmpeg probes)
READ_TIMEOUT = 5.0  # s read() waits for a new frame once streaming


def is_wendy_spec(spec: object) -> bool:
    return isinstance(spec, str) and spec.strip().lower().startswith(PREFIX)


@dataclass(frozen=True)
class WendySelector:
    """Which Jetson camera: a Wendy camera id (int) or a stable id (str)."""

    camera_id: int | None = None
    stable_id: str | None = None

    def view_args(self) -> list[str]:
        if self.camera_id is not None:
            return ["--id", str(self.camera_id)]
        return ["--stable-id", str(self.stable_id)]

    def __str__(self) -> str:
        return f"{PREFIX}{self.camera_id if self.camera_id is not None else self.stable_id}"


def parse_spec(spec: str) -> WendySelector:
    """`wendy:0` -> camera id 0; `wendy:by-id:usb-...` -> that stable id."""
    if not is_wendy_spec(spec):
        raise ValueError(f"not a Wendy camera spec: {spec!r} (use e.g. wendy:0)")
    rest = spec.strip()[len(PREFIX) :].strip()
    if not rest:
        raise ValueError(f"no camera after {PREFIX!r} in {spec!r}: use e.g. wendy:0")
    if rest.isdigit():
        return WendySelector(camera_id=int(rest))
    return WendySelector(stable_id=rest)


def spec_slug(spec: object) -> str:
    """A file-name-safe label: 1 -> '1', 'wendy:0' -> 'wendy0', stable ids -> 'wendy-<safe>'."""
    if not is_wendy_spec(spec):
        return str(spec)
    sel = parse_spec(str(spec))
    if sel.camera_id is not None:
        return f"wendy{sel.camera_id}"
    return "wendy-" + re.sub(r"[^A-Za-z0-9_.-]+", "_", str(sel.stable_id))


@dataclass(frozen=True)
class RawLayout:
    width: int
    height: int
    fourcc: str
    stride: int
    size: int


def parse_layout(line: str) -> RawLayout | None:
    """The layout Wendy prints on stderr for `--raw`, checked; None if `line` is not one."""
    match = LAYOUT_RE.search(line)
    if not match:
        return None
    width, height, fourcc, stride, size = match.groups()
    width, height, stride, size = int(width), int(height), int(stride), int(size)
    if fourcc not in BYTES_PER_PIXEL:
        raise ValueError(f"raw format {fourcc!r} not supported (YUYV, UYVY, GREY, Y16)")
    if width < 1 or height < 1 or stride < width * BYTES_PER_PIXEL[fourcc]:
        raise ValueError(f"bad raw layout: {line.strip()}")
    if size != stride * height or not 0 < size <= RAW_MAX_BYTES:
        raise ValueError(f"bad raw frame size: {line.strip()}")
    return RawLayout(width, height, fourcc, stride, size)


def decode_raw(buf: bytes, layout: RawLayout):
    """One raw frame (row stride may include padding) -> BGR uint8 image."""
    import cv2
    import numpy as np

    rows = np.frombuffer(buf, dtype=np.uint8, count=layout.size).reshape(
        layout.height, layout.stride
    )
    active = rows[:, : layout.width * BYTES_PER_PIXEL[layout.fourcc]]
    if layout.fourcc == "GREY":
        return cv2.cvtColor(np.ascontiguousarray(active), cv2.COLOR_GRAY2BGR)
    if layout.fourcc == "Y16 ":
        y16 = np.ascontiguousarray(active).view("<u2").reshape(layout.height, layout.width)
        return cv2.cvtColor((y16 >> 8).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    packed = np.ascontiguousarray(active).reshape(layout.height, layout.width, 2)
    code = cv2.COLOR_YUV2BGR_YUYV if layout.fourcc == "YUYV" else cv2.COLOR_YUV2BGR_UYVY
    return cv2.cvtColor(packed, code)


def wendy_exe() -> str:
    exe = shutil.which("wendy")
    if not exe:
        raise SystemExit("The `wendy` CLI is not on PATH: install it (docs/JETSON.md)")
    return exe


def wendy_device(device: str | None = None) -> str:
    device = device or config.get("WENDY_DEVICE")
    if not device:
        raise SystemExit("No Jetson given: set WENDY_DEVICE=<hostname or IP> in .env")
    return device


def run_wendy(args: list[str], device: str | None = None, timeout: float = 30.0) -> str:
    """Run a short `wendy` command against our device only; returns stdout, exits on failure."""
    command = [wendy_exe(), *args, "--device", wendy_device(device)]
    try:
        done = subprocess.run(
            command, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout
        )
    except subprocess.TimeoutExpired:
        raise SystemExit(f"`{' '.join(args)}` timed out after {timeout:g} s") from None
    if done.returncode != 0:
        detail = (done.stderr.strip() or done.stdout.strip())[-500:]
        raise SystemExit(f"`wendy {' '.join(args)}` failed: {detail}")
    return done.stdout


def list_cameras(device: str | None = None) -> list[dict]:
    """`wendy device camera list --json` of our Jetson."""
    out = run_wendy(["--json", "device", "camera", "list"], device)
    cameras = json.loads(out or "[]")
    if isinstance(cameras, dict):  # tolerate {"cameras": [...]}
        cameras = cameras.get("cameras", [])
    return cameras


def camera_rows(cameras: list[dict]) -> list[tuple[str, str, str]]:
    """(spec, stable spec, description) per camera. The id is the JSON `id` when present,
    else the list position (which is how `camera view --id` numbers them)."""
    rows = []
    for position, cam in enumerate(cameras):
        cid = cam.get("id", cam.get("device_id", position))
        stable = cam.get("stable_id")
        name = f"{cam.get('name', '?')} {cam.get('path', '')}".strip()
        if cam.get("online") is False:
            name += " (offline)"
        rows.append((f"{PREFIX}{cid}", f"{PREFIX}{stable}" if stable else "-", name))
    return rows


_LIVE: weakref.WeakSet = weakref.WeakSet()


@atexit.register
def _release_all() -> None:
    for cam in list(_LIVE):
        cam.release()


def _kill(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.kill()
    try:
        proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
        pass


class WendyCamera:
    """Latest frame of one Jetson camera, cv2.VideoCapture-style. See the module docstring.

    `raw`: True forces raw, False forces encoded, None tries raw when the size can fit and
    falls back to encoded. `view_command` replaces the `wendy ... view` command (tests).
    """

    def __init__(
        self,
        spec: str | WendySelector,
        width: int = 1920,
        height: int = 1080,
        fps: int = 0,
        device: str | None = None,
        raw: bool | None = None,
        view_command: list[str] | None = None,
        start_timeout: float = START_TIMEOUT,
    ):
        self.selector = parse_spec(spec) if isinstance(spec, str) else spec
        self.width, self.height, self.fps = width, height, fps
        self._fake = view_command
        self.device = None if view_command else wendy_device(device)
        self.mode = ""  # "raw" or "encoded" once streaming
        self.layout: RawLayout | None = None
        self.frame_time = 0.0  # time.time() the latest frame arrived
        self.frames = 0  # frames received
        self._frame = None
        self._seq = self._returned = 0
        self._cond = threading.Condition()
        self._procs: list[subprocess.Popen] = []
        self._log: deque[str] = deque(maxlen=40)
        self._stop = threading.Event()
        self._error: str | None = None
        self._gen = 0  # bumped when a raw attempt is abandoned, so its threads go quiet
        _LIVE.add(self)
        try:
            self._start(raw, start_timeout)
        except BaseException:
            self.release()
            raise

    # cv2.VideoCapture surface -------------------------------------------------------------
    def isOpened(self) -> bool:  # noqa: N802 (OpenCV naming)
        return not self._stop.is_set() and bool(self._procs) and self._error is None

    def read(self, timeout: float = READ_TIMEOUT):
        """(True, newest BGR frame not returned before) or (False, None) after `timeout` s."""
        deadline = time.monotonic() + timeout
        with self._cond:
            while self._seq == self._returned and self._error is None:
                left = deadline - time.monotonic()
                if left <= 0 or self._stop.is_set():
                    return False, None
                self._cond.wait(left)
            if self._seq == self._returned:
                return False, None
            self._returned = self._seq
            return True, self._frame

    def release(self) -> None:
        self._stop.set()
        for proc in self._procs:
            _kill(proc)
            for stream in (proc.stdout, proc.stderr):
                if stream:
                    try:
                        stream.close()
                    except OSError:
                        pass
        with self._cond:
            self._cond.notify_all()
        _LIVE.discard(self)

    def get(self, prop: int) -> float:
        """Width, height, fps as cv2 reports them; 0 for anything else."""
        import cv2

        shape = self._frame.shape if self._frame is not None else (self.height, self.width)
        return float(
            {
                cv2.CAP_PROP_FRAME_WIDTH: shape[1],
                cv2.CAP_PROP_FRAME_HEIGHT: shape[0],
                cv2.CAP_PROP_FPS: self.fps,
            }.get(prop, 0)
        )

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()

    # focus --------------------------------------------------------------------------------
    def set_focus(self, focus: int) -> int:
        """Autofocus off and focus_absolute = `focus` on the Jetson camera (persists there)."""
        if self._fake is None:
            controls = ["focus_automatic_continuous=0", f"focus_absolute={int(focus)}"]
            camera_id = self.camera_id()
            run_wendy(["device", "camera", "set-control", str(camera_id), *controls], self.device)
        return int(focus)

    def camera_id(self) -> int:
        """The numeric id set-control needs; a stable id is looked up in the camera list."""
        if self.selector.camera_id is not None:
            return self.selector.camera_id
        for spec, stable, _ in camera_rows(list_cameras(self.device)):
            if stable == str(self.selector):
                return int(spec[len(PREFIX) :])
        raise SystemExit(f"{self.selector} is not in `wendy device camera list` any more")

    # streaming ----------------------------------------------------------------------------
    def _command(self, raw: bool) -> list[str]:
        if self._fake is not None:
            return list(self._fake)
        command = [wendy_exe(), "device", "camera", "view", *self.selector.view_args()]
        command += ["--width", str(self.width), "--height", str(self.height)]
        if self.fps:
            command += ["--fps", str(self.fps)]
        command += ["--stdout", "--non-interactive", "--device", self.device]
        return command + (["--raw"] if raw else [])

    def _start(self, raw: bool | None, timeout: float) -> None:
        fits = self.width * self.height * 2 <= RAW_MAX_BYTES
        if raw or (raw is None and fits):
            try:
                self._start_raw(timeout)
                return
            except RuntimeError as error:
                if raw:
                    raise SystemExit(f"{self.selector}: raw stream failed: {error}") from None
                print(f"{self.selector}: no raw frames ({error}); using encoded", file=sys.stderr)
                self._reset()
        self._start_encoded(timeout)

    def _reset(self) -> None:
        for proc in self._procs:
            _kill(proc)
        with self._cond:
            self._gen += 1
            self._procs, self._error, self.layout = [], None, None

    def _popen(self, command, **kw) -> subprocess.Popen:
        proc = subprocess.Popen(command, bufsize=0, **kw)  # shares our console: Ctrl+C too
        self._procs.append(proc)
        return proc

    def _pump_stderr(self, stream, on_line) -> None:
        for raw_line in iter(stream.readline, b""):
            line = raw_line.decode("utf-8", "replace").rstrip()
            self._log.append(line)
            on_line(line)

    def _thread(self, target, *args) -> None:
        threading.Thread(target=target, args=args, daemon=True).start()

    def _fail(self, message: str, gen: int) -> None:
        with self._cond:
            if gen == self._gen and self._error is None and not self._stop.is_set():
                self._error = message
            self._cond.notify_all()

    def _publish(self, frame) -> None:
        with self._cond:
            self._frame = frame
            self.frame_time = time.time()
            self.frames += 1
            self._seq += 1
            self._cond.notify_all()

    def _wait_first(self, timeout: float) -> None:
        deadline = time.monotonic() + timeout
        with self._cond:
            while self._seq == 0 and self._error is None:
                left = deadline - time.monotonic()
                if left <= 0:
                    break
                self._cond.wait(min(left, 0.2))
        if self._seq == 0:
            tail = " | ".join(line for line in self._log if line)[-600:]
            reason = self._error or f"no frame within {timeout:g} s"
            raise RuntimeError(f"{reason}. {tail}".strip())

    def _start_raw(self, timeout: float) -> None:
        gen = self._gen
        proc = self._popen(
            self._command(raw=True),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        got_layout = threading.Event()

        def on_line(line: str) -> None:
            try:
                layout = parse_layout(line)
            except ValueError as error:
                self._fail(str(error), gen)
                got_layout.set()
                return
            if layout and self.layout is None:
                self.layout = layout
                got_layout.set()

        def stderr_reader() -> None:
            self._pump_stderr(proc.stderr, on_line)
            got_layout.set()  # stderr closed: the process ended
            self._fail("wendy exited", gen)

        def frame_reader() -> None:
            got_layout.wait()
            layout = self.layout
            if layout is None:
                return
            fd = proc.stdout
            try:
                while not self._stop.is_set():
                    buf = bytearray()
                    while len(buf) < layout.size:
                        chunk = fd.read(layout.size - len(buf))
                        if not chunk:
                            raise EOFError(f"stream ended with {len(buf)} of {layout.size} bytes")
                        buf.extend(chunk)
                    self._publish(decode_raw(bytes(buf), layout))
            except (OSError, ValueError, EOFError) as error:
                self._fail(f"raw stream stopped: {error}", gen)

        self._thread(stderr_reader)
        self._thread(frame_reader)
        self._wait_first(timeout)
        self.mode = "raw"

    def _start_encoded(self, timeout: float) -> None:
        gen = self._gen
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise SystemExit("ffmpeg is not on PATH: it decodes the Jetson's video stream")
        wendy = self._popen(
            self._command(raw=False),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        decoder = self._popen(
            [ffmpeg, "-hide_banner", "-nostats", "-loglevel", "info"]
            + ["-fflags", "nobuffer", "-flags", "low_delay", "-i", "pipe:0"]
            + ["-an", "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"],
            stdin=wendy.stdout,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        wendy.stdout.close()  # ffmpeg owns the pipe now; it sees EOF when wendy ends
        size: list[tuple[int, int]] = []
        got_size = threading.Event()

        def on_ffmpeg_line(line: str) -> None:
            match = FFMPEG_SIZE_RE.search(line)
            if match and not size:
                size.append((int(match.group(1)), int(match.group(2))))
                got_size.set()

        def ffmpeg_stderr() -> None:
            self._pump_stderr(decoder.stderr, on_ffmpeg_line)
            got_size.set()
            self._fail("ffmpeg exited", gen)

        def wendy_stderr() -> None:
            self._pump_stderr(wendy.stderr, lambda line: None)

        def frame_reader() -> None:
            import numpy as np

            got_size.wait()
            if not size:
                return
            w, h = size[0]
            n = w * h * 3
            fd = decoder.stdout
            try:
                while not self._stop.is_set():
                    buf = bytearray()
                    while len(buf) < n:
                        chunk = fd.read(n - len(buf))
                        if not chunk:
                            raise EOFError("decoder output ended")
                        buf.extend(chunk)
                    self._publish(np.frombuffer(bytes(buf), np.uint8).reshape(h, w, 3))
            except (OSError, ValueError, EOFError) as error:
                self._fail(f"encoded stream stopped: {error}", gen)

        self._thread(ffmpeg_stderr)
        self._thread(wendy_stderr)
        self._thread(frame_reader)
        try:
            self._wait_first(timeout)
        except RuntimeError as error:
            raise SystemExit(f"{self.selector}: no video from the Jetson: {error}") from None
        self.mode = "encoded"
