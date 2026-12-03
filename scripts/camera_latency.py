"""Measure each camera's end-to-end latency with the clock marker of scripts/latency_page.py.

    python scripts/camera_latency.py --cams wendy:0,wendy:1 --seconds 10

The tablet shows the clock through the app's one URL (http://LAPTOP-IP:5000/, app/server.py):
this script switches it to `latency` and back to the tap app at the end. Without the app
server it warns and uses whatever the tablet shows, e.g. the standalone
`python scripts/latency_page.py` (http://LAPTOP-IP:8061/).

All cameras stream at once (as in the real bench), each read in its own thread. For every frame:
`read()` duration, and, if the clock marker is found, latency = laptop time right after `read()`
returned minus the time the marker's id stands for (src/benelux_hack/latency.py; good to about
+-50 ms per frame plus the tablet's 60 Hz refresh, the median is much better). For a Jetson
camera it also reports `arrival`: the same latency at WendyCamera.frame_time, when the frame
reached the laptop, so `latency - arrival` is time the frame waited on the laptop.
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from benelux_hack.cameras import camera_indices, default_focus, open_camera  # noqa: E402
from benelux_hack.latency import DICTIONARY, latency_ms, percentile  # noqa: E402
from benelux_hack.screen import try_set_screen  # noqa: E402


@dataclass
class Stats:
    cam: object
    frames: int = 0
    failed_reads: int = 0
    no_marker: int = 0
    seconds: float = 0.0
    read_ms: list[float] = field(default_factory=list)
    latency: list[float] = field(default_factory=list)
    arrival: list[float] = field(default_factory=list)
    error: str | None = None


def detector() -> cv2.aruco.ArucoDetector:
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, DICTIONARY))
    return cv2.aruco.ArucoDetector(d, cv2.aruco.DetectorParameters())


def measure(cap, stats: Stats, seconds: float, start: threading.Barrier) -> None:
    try:
        _measure(cap, stats, seconds, start)
    except Exception as error:  # report it with the others instead of a thread traceback
        stats.error = f"{type(error).__name__}: {error}"


def _measure(cap, stats: Stats, seconds: float, start: threading.Barrier) -> None:
    det = detector()
    start.wait()
    t_start = time.monotonic()
    while time.monotonic() - t_start < seconds:
        t0 = time.perf_counter()
        if hasattr(cap, "read_timed"):
            ok, frame, arrival_s = cap.read_timed()
        else:
            ok, frame = cap.read()
            arrival_s = 0.0
        t1 = time.perf_counter()
        now_ms = time.time() * 1000
        stats.read_ms.append((t1 - t0) * 1000)
        if not ok or frame is None:
            stats.failed_reads += 1
            continue
        stats.frames += 1
        arrival_ms = arrival_s * 1000
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        _, ids, _ = det.detectMarkers(gray)
        if ids is None or len(ids) != 1:  # none, or two ids straddling a slot change
            stats.no_marker += 1
            continue
        seen = int(ids[0][0])
        stats.latency.append(latency_ms(seen, now_ms))
        if arrival_ms:
            stats.arrival.append(latency_ms(seen, arrival_ms))
    stats.seconds = time.monotonic() - t_start


def summary(name: str, values: list[float]) -> str:
    if not values:
        return f"{name:>8}: -"
    return (
        f"{name:>8}: median {percentile(values, 50):6.0f}  p90 {percentile(values, 90):6.0f}  "
        f"min {min(values):6.0f}  max {max(values):6.0f} ms"
    )


def report(s: Stats) -> None:
    print(f"\ncamera {s.cam}")
    if s.error:
        print(f"  failed: {s.error}")
        return
    fps = s.frames / s.seconds if s.seconds else 0.0
    print(
        f"  {s.frames} frames in {s.seconds:.1f} s = {fps:.1f} fps; marker in "
        f"{len(s.latency)}, not in {s.no_marker}; failed reads {s.failed_reads}"
    )
    print(" " + summary("latency", s.latency))
    if s.arrival:
        print(" " + summary("arrival", s.arrival))
    print(" " + summary("read()", s.read_ms))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--cams", help="cameras, e.g. 1,2 or wendy:0,wendy:1 (default CAMERAS)")
    p.add_argument("--seconds", type=float, default=10.0)
    p.add_argument("--focus", type=int, default=None, help="default CAMERA_FOCUS or 50")
    p.add_argument("--allow-resolution", action="store_true")
    args = p.parse_args()

    if args.seconds <= 0:
        p.error("--seconds must be > 0")
    cams = camera_indices(args.cams)
    focus = default_focus() if args.focus is None else args.focus
    caps = []
    switched = False
    try:
        switched = try_set_screen("latency")
        if switched:
            time.sleep(1.0)  # the page syncs its clock to the laptop before the first marker
        for cam in cams:
            caps.append(open_camera(cam, focus, args.allow_resolution))
        stats = [Stats(cam) for cam in cams]
        start = threading.Barrier(len(caps))
        threads = [
            threading.Thread(target=measure, args=(cap, s, args.seconds, start), daemon=True)
            for cap, s in zip(caps, stats, strict=True)
        ]
        print(f"measuring {len(caps)} camera(s) for {args.seconds:g} s", file=sys.stderr)
        for t in threads:
            t.start()
        for t, s in zip(threads, stats, strict=True):
            t.join(args.seconds + 30)
            if t.is_alive():
                s.error = "reader thread hung"
        for s in stats:
            report(s)
        if not any(s.latency for s in stats):
            print(
                "\nNo marker seen: is http://LAPTOP-IP:5000/ open full screen on the tablet "
                "(showing the clock), in view and in focus?"
            )
    finally:
        for cap in caps:
            cap.release()
        if switched:
            try_set_screen("app", wait=0)


if __name__ == "__main__":
    main()
