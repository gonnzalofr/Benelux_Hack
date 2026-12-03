"""Live camera view: every camera's picture with overlays, and the 3D field built in real time.

    python scripts/camera_view.py --sim --open               # two virtual cameras, no hardware
    python scripts/camera_view.py --cams wendy:0,wendy:2     # the C920s on the Jetson
    python scripts/camera_view.py --cams 0                    # a webcam on this laptop
    python scripts/camera_view.py --results ../Benelux_Hack/results   # another checkout's files

http://127.0.0.1:8090/ shows each camera (detected ChArUco corners, the screen outline and axes
from the live pose, object markers and where their 3D position reprojects) next to a 3D view of
the field: the tablet, the board, every camera's frustum and the patch of table it sees, and
the objects with markers 90-99, triangulated from all cameras that see them.

Cameras can be anywhere and can be moved: a camera re-solves its pose whenever it sees enough of
the board on the tablet. When it cannot (the tablet shows the tap app, the arm is in the way) it
holds its last pose, or the one `camera_calibrate.py pose` saved, and the page says so.

Read-only: it never moves an arm and never changes a camera setting (no focus or exposure set),
so it cannot spoil a calibration. Do not run it during `camera_calibrate.py views`: two programs
reading the same Jetson camera halve each other's frame rate. Lens models and saved poses are
read from <results>/cameras/cam<slug>_intrinsics.json / _pose.json (camera_calibrate.py names);
without intrinsics a nominal C920 lens is assumed and the page flags it.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from benelux_hack import config  # noqa: E402
from benelux_hack.board import BoardSpec, ppi_to_mm_per_px, spec_from_record  # noqa: E402
from benelux_hack.camera_scene import (  # noqa: E402
    Scene,
    load_json_or_none,
    nominal_intrinsics,
    process_frame,
    scaled_intrinsics,
)
from benelux_hack.cameras import camera_indices, camera_slug  # noqa: E402
from benelux_hack.vision import (  # noqa: E402
    CameraPose,
    Intrinsics,
    board_image,
    look_at,
    render_screen,
)

PAGE = config.REPO_ROOT / "viz" / "camera_view.html"
DEFAULT_PORT = 8090
PREVIEW_WIDTH = 960  # JPEG width sent to the page; overlays use full-resolution pixels
IPAD_11_PX = (2360, 1640)


# -- camera sources ------------------------------------------------------------------------------


def open_source(cam, device: str | None):
    """A cv2.VideoCapture-like reader that changes no camera setting (read-only viewer)."""
    if isinstance(cam, str):
        from benelux_hack.wendy_camera import WendyCamera

        return WendyCamera(cam, 1920, 1080, device=device)
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    cap = cv2.VideoCapture(cam, backend)
    if not cap.isOpened():
        raise RuntimeError(f"camera {cam} did not open (plugged in? used by another program?)")
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    return cap


class SimField:
    """What the virtual cameras look at: the board on the tablet, or the tap app, and one block.

    Cycles like a real session: the board shows for `board_s`, then the tablet shows the tap
    app (white) for `app_s`, so the cameras have to hold their poses. A 30 mm block with marker
    90 on top circles over the screen at `height_mm`.
    """

    def __init__(self, spec: BoardSpec, height_mm: float = 20.0, board_s=40.0, app_s=10.0):
        self.spec, self.height = spec, height_mm
        self.board_s, self.app_s = board_s, app_s
        self.board = cv2.cvtColor(board_image(spec), cv2.COLOR_GRAY2BGR)
        self.app = np.full_like(self.board, 235)
        cv2.circle(self.app, (spec.screen_px[0] // 2, spec.screen_px[1] // 2), 60, (60, 60, 220), 8)
        self.t0 = time.time()
        side = int(round(30.0 / spec.mm_per_px))
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
        marker = cv2.aruco.generateImageMarker(dictionary, 90, int(side * 0.8), borderBits=1)
        tile = np.full((side, side), 255, np.uint8)
        off = (side - marker.shape[0]) // 2
        tile[off : off + marker.shape[0], off : off + marker.shape[1]] = marker
        self.tile = cv2.cvtColor(tile, cv2.COLOR_GRAY2BGR)

    def showing_board(self, t: float) -> bool:
        return (t - self.t0) % (self.board_s + self.app_s) < self.board_s

    def block_centre_mm(self, t: float) -> tuple[float, float]:
        w, h = self.spec.px_to_mm(*self.spec.screen_px)
        a = 2 * math.pi * (t - self.t0) / 30.0
        return (w / 2 + 45 * math.cos(a), h / 2 + 25 * math.sin(a))

    def render(self, intr: Intrinsics, pose: CameraPose, t: float) -> np.ndarray:
        screen = self.board if self.showing_board(t) else self.app
        img = render_screen(screen, self.spec, intr, pose, supersample=1)
        inside = render_screen(np.full_like(screen, 255), self.spec, intr, pose, supersample=1)
        img = np.where(inside > 0, img, np.uint8(70))  # grey table around the tablet
        # the block's top face: the z = -height plane, drawn with a shifted pose
        top = np.zeros_like(screen)
        cx, cy = self.block_centre_mm(t)
        side = self.tile.shape[0]
        u = int(round(cx / self.spec.mm_per_px)) - side // 2
        v = int(round(cy / self.spec.mm_per_px)) - side // 2
        top[v : v + side, u : u + side] = self.tile
        mask = np.zeros_like(screen)
        mask[v : v + side, u : u + side] = 255
        lifted = CameraPose(pose.R, pose.t - self.height * pose.R[:, 2])
        top_img = render_screen(top, self.spec, intr, lifted, supersample=1)
        top_mask = render_screen(mask, self.spec, intr, lifted, supersample=1)
        img = np.where(top_mask > 127, top_img, img)
        noise = np.random.default_rng().normal(0, 2.0, img.shape)
        return np.clip(img + noise, 0, 255).astype(np.uint8)


class SimCamera:
    """A virtual C920 (pinhole) looking at `SimField`; `path(t)` gives its centre over time."""

    def __init__(self, field: SimField, intr: Intrinsics, path, fps: float = 8.0):
        self.field, self.intr, self.path, self.period = field, intr, path, 1.0 / fps
        self.next = time.time()

    def pose(self, t: float) -> CameraPose:
        w, h = self.field.spec.px_to_mm(*self.field.spec.screen_px)
        return look_at(self.path(t), (w / 2, h / 2, 0.0))

    def read(self):
        delay = self.next - time.time()
        if delay > 0:
            time.sleep(delay)
        self.next = max(self.next + self.period, time.time())
        t = time.time()
        return True, self.field.render(self.intr, self.pose(t), t)

    def release(self) -> None:
        pass


def sim_cameras(spec: BoardSpec, size: tuple[int, int]) -> dict[str, SimCamera]:
    """Layout C's first camera fixed; the second one keeps moving round the tablet."""
    field = SimField(spec)
    w, h = spec.px_to_mm(*spec.screen_px)
    intr = nominal_intrinsics(size)

    def fixed(t):  # beyond the top edge, 200 mm left of centre, 330 mm up (layout C)
        return (w / 2 - 200, h / 2 - 330, -330.0)

    def orbit(t):  # sweeps from the far side round to the side over a minute and back
        a = math.radians(-90 + 70 * math.sin(2 * math.pi * t / 60.0))
        return (w / 2 + 420 * math.cos(a), h / 2 + 420 * math.sin(a), -340.0)

    return {
        "sim A (fixed)": SimCamera(field, intr, fixed),
        "sim B (moving)": SimCamera(field, intr, orbit),
    }


# -- workers and server --------------------------------------------------------------------------


class Hub:
    """The scene plus the latest JPEG of every camera, behind one lock."""

    def __init__(self, scene: Scene) -> None:
        self.scene = scene
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.jpegs: dict[str, tuple[int, bytes]] = {}
        self.names: list[str] = []
        self.stop = threading.Event()

    def scene_json(self) -> bytes:
        with self.lock:
            data = self.scene.to_dict()
        data["camera_order"] = self.names
        return json.dumps(data, allow_nan=False, default=_json_default).encode()

    def publish(self, name: str, frame: np.ndarray) -> None:
        scale = PREVIEW_WIDTH / frame.shape[1]
        small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if ok:
            with self.cond:
                seq = self.jpegs.get(name, (0, b""))[0] + 1
                self.jpegs[name] = (seq, buf.tobytes())
                self.cond.notify_all()


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    raise TypeError(f"not JSON serialisable: {type(value)}")


def camera_worker(hub: Hub, name: str, cap) -> None:
    track = hub.scene.tracks[name]
    while not hub.stop.is_set():
        try:
            ok, frame = cap.read()
        except (Exception, SystemExit) as error:  # the wendy code raises SystemExit: keep going
            ok, frame = False, None
            with hub.lock:
                hub.scene.camera_error(name, f"read failed: {error}")
        if not ok or frame is None:
            with hub.lock:
                hub.scene.camera_error(name, "no frame")
            time.sleep(0.3)
            continue
        size = (frame.shape[1], frame.shape[0])
        if tuple(track.intr.image_size) != size:
            with hub.lock:
                old = track.intr.image_size
                track.intr = scaled_intrinsics(track.intr, size)
                hub.scene.log(
                    f"{name}: frames are {size[0]}x{size[1]}, lens model scaled from "
                    f"{old[0]}x{old[1]}",
                    "warn",
                )
        result = process_frame(frame, track.intr, hub.scene.spec)
        hub.publish(name, frame)
        with hub.lock:
            hub.scene.update(name, result)
    cap.release()


def make_server(host: str, port: int, hub: Hub, page: Path = PAGE) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 (http.server naming)
            path = urlsplit(self.path).path
            if path in ("/", "/index.html"):
                self._send(page.read_bytes(), "text/html; charset=utf-8")
            elif path == "/api/scene":
                self._send(hub.scene_json(), "application/json")
            elif path.startswith("/cam/") and path.endswith((".jpg", ".mjpg")):
                stem = path[len("/cam/") :].rsplit(".", 1)[0]
                if not stem.isdigit() or int(stem) >= len(hub.names):
                    self.send_error(HTTPStatus.NOT_FOUND, "no such camera")
                    return
                name = hub.names[int(stem)]
                if path.endswith(".mjpg"):
                    self._stream(name)
                else:
                    with hub.lock:
                        jpeg = hub.jpegs.get(name, (0, b""))[1]
                    if not jpeg:
                        self.send_error(HTTPStatus.SERVICE_UNAVAILABLE, "no frame yet")
                        return
                    self._send(jpeg, "image/jpeg")
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

        def _send(self, body: bytes, content_type: str) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _stream(self, name: str) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            seen = 0
            try:
                while not hub.stop.is_set():
                    with hub.cond:
                        hub.cond.wait_for(
                            lambda last=seen: (
                                hub.jpegs.get(name, (0, b""))[0] != last or hub.stop.is_set()
                            ),
                            timeout=5.0,
                        )
                        seen, jpeg = hub.jpegs.get(name, (0, b""))
                    if not jpeg:
                        continue
                    head = f"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpeg)}"
                    self.wfile.write(head.encode() + b"\r\n\r\n" + jpeg + b"\r\n")
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

        def log_message(self, format: str, *args: object) -> None:
            pass  # the page polls several times a second

    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    return server


# -- setup ---------------------------------------------------------------------------------------


def board_spec(results: Path) -> BoardSpec:
    """The board as board_server.py drew it (results/board.json), else a full-screen iPad 11."""
    record = load_json_or_none(lambda p: json.loads(p.read_text()), results / "board.json")
    if record is not None:
        return spec_from_record(record)
    ppi = float(config.get("TABLET_PPI") or 264)
    return BoardSpec(IPAD_11_PX, ppi_to_mm_per_px(ppi))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--cams", help="e.g. wendy:0,wendy:2 or 0 (default: CAMERAS in .env)")
    source.add_argument("--sim", action="store_true", help="two virtual cameras, no hardware")
    parser.add_argument("--results", type=Path, default=config.REPO_ROOT / "results")
    parser.add_argument("--device", help="Jetson for wendy:N cameras (default WENDY_DEVICE)")
    parser.add_argument("--height", type=float, default=20.0, help="object height (mm), 1 camera")
    parser.add_argument("--sim-size", default="1280x720", help="virtual camera resolution")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--open", action="store_true", help="open the page in the browser")
    args = parser.parse_args(argv)

    spec = board_spec(args.results)
    scene = Scene(spec, args.height)
    hub = Hub(scene)
    sources: dict[str, object] = {}
    if args.sim:
        w, h = (int(v) for v in args.sim_size.lower().split("x"))
        for name, cam in sim_cameras(spec, (w, h)).items():
            scene.add_camera(name, cam.intr, "calibrated")  # the virtual lens is known exactly
            sources[name] = cam
    else:
        for cam in camera_indices(args.cams):
            slug = camera_slug(cam)
            folder = args.results / "cameras"
            intr = load_json_or_none(Intrinsics.load, folder / f"cam{slug}_intrinsics.json")
            pose = load_json_or_none(CameraPose.load, folder / f"cam{slug}_pose.json")
            name = f"cam {cam}"
            scene.add_camera(
                name,
                intr if intr is not None else nominal_intrinsics((1920, 1080)),
                "calibrated" if intr is not None else "guess",
                pose,
            )
            print(f"Opening {name} ...")
            try:
                sources[name] = open_source(cam, args.device or config.get("WENDY_DEVICE"))
            except (RuntimeError, OSError, SystemExit) as error:
                scene.camera_error(name, f"did not open: {error}")
                print(f"  {name}: {error}", file=sys.stderr)
    hub.names = list(scene.tracks)
    threads = [
        threading.Thread(target=camera_worker, args=(hub, name, cap), daemon=True)
        for name, cap in sources.items()
    ]
    for thread in threads:
        thread.start()

    server = make_server(args.host, args.port, hub)
    url = f"http://localhost:{server.server_address[1]}/"
    print(
        f"Camera view: {url}  ({len(sources)} camera(s), board {spec.screen_px[0]}x"
        f"{spec.screen_px[1]} px)  Ctrl+C to stop."
    )
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        hub.stop.set()
        with hub.cond:
            hub.cond.notify_all()
        server.server_close()
        for thread in threads:
            thread.join(timeout=2.0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
