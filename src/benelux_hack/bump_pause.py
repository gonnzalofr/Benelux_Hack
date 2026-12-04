"""Safe live bump pause: stop the tap bench between trials so a judge can move the iPad.

The live chart's "Pause for Bump" button (scripts/live_chart.py, POST /api/pause) and the tap
bench (scripts/run_tap_bench.py) share one small JSON file, by default `.bench_pause.json` next to
`results/trials.csv`:

    idle             no file: no tap bench is running
    running          the bench taps as normal (written by the bench when it starts)
    pause_requested  the operator clicked Pause; the bench finishes the current tap first
    paused_safe      the bench is between taps, sends no motion, and read the arm's pose: the
                     stylus is at or above hover height. Safe to move the iPad.
    paused_unverified  the bench is between taps and sends no motion, but could not confirm the
                     stylus is up (pose read failed, stylus below hover, or no hover height known
                     on this laptop). Do not touch: check the arm by eye or press Ctrl+C.

Only the bench writes the paused_* states, and only after its own read-only check, so the page can
never claim "safe" by itself. The page may only ask to pause (from running) or resume. The bench
waits in short sleeps, so Ctrl+C stops it at once; it acquires an exclusive OS lock on a sidecar
`.lock` file before resetting the pause file (so a second bench run cannot clobber or resume an
active paused bench, while a file left by a crashed run is still recovered once the OS releases its
lock) and removes the pause file when it exits. Standard library only.
"""

from __future__ import annotations

import contextlib
import errno
import json
import os
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

if os.name == "nt":
    import msvcrt
else:
    import fcntl

IDLE = "idle"
RUNNING = "running"
PAUSE_REQUESTED = "pause_requested"
PAUSED_SAFE = "paused_safe"
PAUSED_UNVERIFIED = "paused_unverified"
FILE_STATES = (RUNNING, PAUSE_REQUESTED, PAUSED_SAFE, PAUSED_UNVERIFIED)
PAUSED_STATES = (PAUSED_SAFE, PAUSED_UNVERIFIED)

DEFAULT_NAME = ".bench_pause.json"
MAX_FILE_BYTES = 4096  # the file holds a state and one line of text: anything bigger is not ours
MAX_MESSAGE_CHARS = 300
POLL_S = 0.1  # while paused: short sleeps keep Ctrl+C immediate
_REPLACE_TRIES = 20  # Windows: os.replace fails while another process has the file open
_LOCK_CONTENDED_ERRNOS = frozenset(
    code
    for code in (
        getattr(errno, "EACCES", None),
        getattr(errno, "EAGAIN", None),
        getattr(errno, "EWOULDBLOCK", None),
        getattr(errno, "EDEADLK", None),
    )
    if code is not None
)
_ACTIVE_LOCKS_GUARD = threading.Lock()
_ACTIVE_LOCKS: set[str] = set()


class PauseLockError(RuntimeError):
    """Another active tap bench already owns this pause file."""


def default_path(log: Path) -> Path:
    """The pause file next to the tap log (`results/trials.csv` -> `results/.bench_pause.json`)."""
    return Path(log).parent / DEFAULT_NAME


def lock_path(path: Path) -> Path:
    """Sidecar lock file next to the pause file (`results/.bench_pause.json.lock`)."""
    p = Path(path)
    return p.with_name(f"{p.name}.lock")


def _lock_key(path: Path) -> str:
    return os.path.normcase(os.path.realpath(path))


def _try_lock_fd(fd: int) -> None:
    """Acquire a non-blocking exclusive OS lock on `fd` (byte 0 on Windows, whole file on POSIX)."""
    if os.name == "nt":
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
    else:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)


def _unlock_fd(fd: int) -> None:
    if os.name == "nt":
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    else:
        fcntl.flock(fd, fcntl.LOCK_UN)


@dataclass(frozen=True)
class PauseStatus:
    state: str
    message: str = ""
    updated: float | None = None

    def to_json(self) -> dict[str, Any]:
        return {"state": self.state, "message": self.message, "updated": self.updated}


def read_status(path: Path) -> PauseStatus:
    """The pause state in `path`; IDLE if there is no file. Raises ValueError if it is not ours."""
    for attempt in range(_REPLACE_TRIES):
        try:
            with Path(path).open("rb") as file:
                raw = file.read(MAX_FILE_BYTES + 1)
            break
        except FileNotFoundError:
            return PauseStatus(IDLE)
        except PermissionError:  # Windows: a writer is replacing it right now
            if attempt == _REPLACE_TRIES - 1:
                raise
            time.sleep(0.01)
    if len(raw) > MAX_FILE_BYTES:
        raise ValueError(f"pause file is larger than {MAX_FILE_BYTES} bytes")
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"pause file is not JSON: {error}") from None
    if not isinstance(data, dict) or data.get("state") not in FILE_STATES:
        raise ValueError("pause file has no valid 'state'")
    message = data.get("message", "")
    updated = data.get("updated")
    if not isinstance(message, str):
        message = ""
    if isinstance(updated, bool) or not isinstance(updated, (int, float)):
        updated = None
    return PauseStatus(data["state"], message[:MAX_MESSAGE_CHARS], updated)


def write_status(path: Path, state: str, message: str = "") -> PauseStatus:
    """Atomically replace `path` with `state` (a temp file in the same folder, then os.replace)."""
    if state not in FILE_STATES:
        raise ValueError(f"unknown pause state {state!r}")
    status = PauseStatus(state, message[:MAX_MESSAGE_CHARS], round(time.time(), 3))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f"{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            json.dump(status.to_json(), file)
        for attempt in range(_REPLACE_TRIES):
            try:
                os.replace(tmp, path)
                break
            except PermissionError:  # Windows: a reader has the file open for a moment
                if attempt == _REPLACE_TRIES - 1:
                    raise
                time.sleep(0.01)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return status


def request(path: Path, action: str) -> PauseStatus:
    """The page's side: "pause" asks a running bench to pause, "resume" lets it tap again.

    Raises LookupError if no bench is running and ValueError for an unknown action. Pausing an
    already paused (or pausing) bench changes nothing.
    """
    if action not in ("pause", "resume"):
        raise ValueError('action must be "pause" or "resume"')
    try:
        current = read_status(path)
    except ValueError:
        current = None  # unreadable: the bench treats it as a pause request; let resume reset it
    if current is not None and current.state == IDLE:
        raise LookupError("no tap bench is running (start scripts/run_tap_bench.py)")
    if action == "pause":
        if current is not None and current.state != RUNNING:
            return current
        return write_status(path, PAUSE_REQUESTED, "pausing after the current tap")
    return write_status(path, RUNNING, "resumed from the chart")


def verify_parked(arm: Any, *, simulated: bool = False) -> tuple[bool, str]:
    """Read-only check that the stylus is up: `(True, why)` only if it is at/above hover height.

    Never moves the arm. Any doubt (no arm, no tablet height on this laptop, a failed pose read,
    the stylus below hover) returns False with the reason.
    """
    if simulated:
        return True, "simulator: no real arm"
    if arm is None:
        return False, "no arm to check"
    tablet = getattr(arm, "tablet", None)
    if tablet is None:
        return False, (
            "hover height unknown on this laptop (Dobot on the Jetson, or DOBOT_TABLET_Z unset)"
        )
    tolerance = float(getattr(arm, "tolerance_mm", 1.0))
    try:
        pose = arm.pose()
        hover_z = tablet.hover_z_at(pose.x, pose.y, tolerance)
    except Exception as error:  # a read failed: say so, never guess "safe"
        return False, f"could not read the arm's pose ({type(error).__name__}: {error})"
    if pose.z >= hover_z - tolerance:
        return True, f"stylus at z={pose.z:.1f} mm, hover {hover_z:.1f} mm"
    return False, f"stylus at z={pose.z:.1f} mm is below hover {hover_z:.1f} mm"


class PauseControl:
    """The bench's side of the pause file. Use as a context manager around the trials."""

    def __init__(
        self,
        path: Path,
        *,
        poll_s: float = POLL_S,
        sleep: Callable[[float], None] = time.sleep,
        log: Callable[[str], None] = print,
    ) -> None:
        self.path = Path(path)
        self.poll_s = poll_s
        self.sleep = sleep
        self.log = log
        self.pauses = 0
        self._lock_fd: int | None = None
        self._lock_key: str | None = None
        self._published = False

    @property
    def active(self) -> bool:
        """True while this controller holds exclusive ownership of the pause file."""
        return self._lock_fd is not None

    @property
    def published(self) -> bool:
        """True once RUNNING has been written so the chart shows the Pause button."""
        return self._published

    def publish_running(self) -> None:
        """Write RUNNING to the pause file so the live chart offers the Pause button."""
        write_status(self.path, RUNNING, "tap bench started")  # replaces any stale file
        self._published = True

    @contextlib.contextmanager
    def hold_lock(self) -> Iterator[PauseControl]:
        """Acquire exclusive ownership without offering Pause yet (e.g. during calibration).

        Any stale pause file from a crashed run is removed so the chart stays idle until
        `publish_running()` is called when pausable trials start.
        """
        self._acquire_lock()
        try:
            self.path.unlink(missing_ok=True)
            self._published = False
        except BaseException:
            self._release_lock()
            raise
        try:
            yield self
        finally:
            self.__exit__(None, None, None)

    def _acquire_lock(self) -> None:
        if self._lock_fd is not None:
            raise PauseLockError(f"pause controller for {self.path} is already active")
        lpath = lock_path(self.path)
        lpath.parent.mkdir(parents=True, exist_ok=True)
        key = _lock_key(lpath)
        with _ACTIVE_LOCKS_GUARD:
            if key in _ACTIVE_LOCKS:
                raise PauseLockError(
                    f"another tap bench already owns {self.path}; "
                    "pass --pause-file <other> or --no-pause-control"
                )
            _ACTIVE_LOCKS.add(key)
        fd: int | None = None
        try:
            fd = os.open(lpath, os.O_CREAT | os.O_RDWR, 0o600)
            try:
                _try_lock_fd(fd)
            except OSError as error:
                if error.errno in _LOCK_CONTENDED_ERRNOS:
                    raise PauseLockError(
                        f"another tap bench already owns {self.path}; "
                        "pass --pause-file <other> or --no-pause-control"
                    ) from None
                raise
        except BaseException:
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
            with _ACTIVE_LOCKS_GUARD:
                _ACTIVE_LOCKS.discard(key)
            raise
        self._lock_fd = fd
        self._lock_key = key

    def _release_lock(self) -> None:
        fd = self._lock_fd
        key = self._lock_key
        self._lock_fd = None
        self._lock_key = None
        try:
            if fd is not None:
                try:
                    _unlock_fd(fd)
                except OSError:
                    pass
                finally:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
        finally:
            if key is not None:
                with _ACTIVE_LOCKS_GUARD:
                    _ACTIVE_LOCKS.discard(key)

    def __enter__(self) -> PauseControl:
        self._acquire_lock()
        try:
            self.publish_running()
        except BaseException:
            self._release_lock()
            raise
        return self

    def __exit__(self, *exc: object) -> None:
        self._published = False
        try:
            try:
                self.path.unlink(missing_ok=True)
            except OSError as error:  # never hide the real exit reason behind a cleanup failure
                self.log(f"warning: could not remove the pause file {self.path}: {error}")
        finally:
            self._release_lock()

    def _read(self) -> PauseStatus:
        try:
            status = read_status(self.path)
        except (OSError, ValueError) as error:
            # Fail safe: an unreadable file stops the next tap until someone clicks Resume.
            self.log(f"warning: pause file unreadable ({error}); pausing until Resume")
            return PauseStatus(PAUSE_REQUESTED)
        return status

    def wait_if_paused(self, arm: Any = None, *, simulated: bool = False) -> bool:
        """Call between trials. Returns at once while running; on a pause request, checks the
        stylus is up (read-only), writes paused_safe or paused_unverified, then waits until resumed.
        Sends no motion. Ctrl+C (KeyboardInterrupt) propagates within `poll_s`. Returns True if it
        paused.
        """
        written: str | None = None  # the paused_* state this call wrote, after its own check
        while True:
            status = self._read()
            if status.state == IDLE:  # the file was removed under us: put it back as it was
                if written is None:
                    write_status(self.path, RUNNING, "pause file restored")
                    return False
                status = write_status(self.path, PAUSE_REQUESTED, "pause file restored")
            if status.state == RUNNING:
                if written is not None:
                    self.log("Resumed: tapping again.")
                return written is not None
            if status.state != written:  # a new request, or a paused_* we did not check ourselves
                if written is None:
                    self.pauses += 1
                safe, why = verify_parked(arm, simulated=simulated)
                written = PAUSED_SAFE if safe else PAUSED_UNVERIFIED
                write_status(self.path, written, why)
                if safe:
                    self.log(
                        f"PAUSED AT HOVER ({why}): safe to move the iPad. "
                        "Click Resume on the chart; Ctrl+C stops."
                    )
                else:
                    self.log(
                        f"warning: PAUSED BUT NOT VERIFIED SAFE: {why}. Do not touch the iPad: "
                        "check the stylus is up by eye, or press Ctrl+C."
                    )
            self.sleep(self.poll_s)
