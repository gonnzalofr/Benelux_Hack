"""Live camera view: every camera's picture with overlays, and the 3D field built in real time.

    python scripts/camera_view.py --sim --open               # two virtual cameras, no hardware
    python scripts/camera_view.py --cams wendy:0,wendy:2     # the C920s on the Jetson
    python scripts/camera_view.py --cams 0                    # a webcam on this laptop
    python scripts/camera_view.py --results ../Benelux_Hack/results   # another checkout's files

http://127.0.0.1:8080/ shows each camera (detected ChArUco corners, the screen outline and axes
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
import shutil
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
from benelux_hack.bench import TabletFrame  # noqa: E402
from benelux_hack.board import (  # noqa: E402
    BoardSpec,
    check_tablet_frame_scale,
    ppi_to_mm_per_px,
    spec_from_record,
)
from benelux_hack.camera_scene import (  # noqa: E402
    ArmFrame,
    FrameDetector,
    Scene,
    load_json_or_none,
    nominal_arm_frame,
    nominal_intrinsics,
)
from benelux_hack.cameras import camera_indices, camera_slug  # noqa: E402
from benelux_hack.preflight import is_loopback_host as _is_loopback_host  # noqa: E402
from benelux_hack.vision import (  # noqa: E402
    CameraPose,
    Intrinsics,
    board_image,
    look_at,
    render_screen,
)

PAGE = config.REPO_ROOT / "viz" / "camera_view.html"
DEFAULT_PORT = 8080  # avoids colliding with VLM tunnel port 8090 (preflight.CAMERA_VIEW_PORT)
PREVIEW_WIDTH = 960  # JPEG width sent to the page; overlays use full-resolution pixels
IPAD_11_PX = (2360, 1640)
MAX_POST_BYTES = 65536


# -- camera sources ------------------------------------------------------------------------------


def display_name(cam) -> str:
    """Short label: a C920's serial ("C920 E1EB123F"), else the spec as given."""
    text = str(cam)
    if "C920_" in text:
        return "C920 " + text.split("C920_", 1)[1].split("-", 1)[0]
    return f"webcam {cam}" if isinstance(cam, int) else text


def open_source(cam, device: str | None, size: tuple[int, int] = (1920, 1080)):
    """A cv2.VideoCapture-like reader that changes no camera setting (read-only viewer)."""
    if isinstance(cam, str):
        from benelux_hack.wendy_camera import WendyCamera

        return WendyCamera(cam, size[0], size[1], device=device)
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    cap = cv2.VideoCapture(cam, backend)
    if not cap.isOpened():
        raise RuntimeError(f"camera {cam} did not open (plugged in? used by another program?)")
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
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

RECONNECT_S = 8.0  # a camera that delivers nothing for this long is closed and opened again


class Hub:
    """The scene, the latest frame and JPEG of every camera, and the result files."""

    def __init__(self, scene: Scene, results: Path, slugs: dict[str, str]) -> None:
        self.scene = scene
        self.results = results
        self.slugs = slugs  # camera name -> file slug ("" for virtual cameras: never saved)
        self.lock = threading.Lock()  # the scene
        self.cond = threading.Condition()  # the frames and JPEGs
        self.jpegs: dict[str, tuple[int, bytes]] = {}
        self.frames: dict[str, np.ndarray] = {}
        self._frame_seq: dict[str, int] = {}
        self._jpeg_frame_seq: dict[str, int] = {}
        self.viewers: dict[str, int] = {}
        self.names: list[str] = []
        self.stop = threading.Event()

    def scene_json(self) -> bytes:
        with self.lock:
            data = self.scene.to_dict()
        data["camera_order"] = self.names
        data["saving"] = {n: bool(s) for n, s in self.slugs.items()}
        return json.dumps(_sanitize_json(data), allow_nan=False).encode()

    def publish(self, name: str, frame: np.ndarray) -> None:
        """Keep the frame for snapshots; encode a preview JPEG only while someone watches."""
        with self.cond:
            self.frames[name] = frame
            fseq = self._frame_seq.get(name, 0) + 1
            self._frame_seq[name] = fseq
            if not self.viewers.get(name):
                return
        jpeg = _encode_preview(frame)
        if jpeg:
            with self.cond:
                seq = self.jpegs.get(name, (0, b""))[0] + 1
                self.jpegs[name] = (seq, jpeg)
                self._jpeg_frame_seq[name] = fseq
                self.cond.notify_all()

    def latest_jpeg(self, name: str) -> bytes | None:
        """Latest preview JPEG for `name`, encoding on demand if no MJPEG viewer is active."""
        with self.cond:
            fseq = self._frame_seq.get(name, 0)
            cached = self.jpegs.get(name, (0, b""))[1]
            if cached and self._jpeg_frame_seq.get(name) == fseq:
                return cached
            frame = self.frames.get(name)
        if frame is None:
            return None
        jpeg = _encode_preview(frame)
        if jpeg:
            with self.cond:
                if self._frame_seq.get(name) == fseq:
                    seq = self.jpegs.get(name, (0, b""))[0] + 1
                    self.jpegs[name] = (seq, jpeg)
                    self._jpeg_frame_seq[name] = fseq
        return jpeg

    def save_pose(self, name: str) -> dict:
        """Average the last good views into the camera's calibration pose file (old one kept)."""
        slug = self.slugs.get(name)
        if not slug:
            raise ValueError("virtual cameras are not saved")
        path = self.results / "cameras" / f"cam{slug}_pose.json"

        def write(pose: CameraPose) -> None:
            if path.exists():
                shutil.copy2(path, path.with_name(f"cam{slug}_pose.prev.json"))
            pose.save(path)

        with self.lock:
            pose, spread = self.scene.save_pose(name, writer=write)
        return {"path": str(path), "rms": pose.rms, "spread_mm": spread, "n": pose.n_points}

    def snapshot(self) -> dict:
        """Every camera's last full-resolution frame and the scene, in one new folder."""
        root = self.results / "camera_view"
        root.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("snap_%Y%m%d_%H%M%S")
        folder = None
        for suffix in range(1000):
            candidate = root / (stamp if suffix == 0 else f"{stamp}_{suffix:02d}")
            try:
                candidate.mkdir(exist_ok=False)
                folder = candidate
                break
            except FileExistsError:
                continue
        if folder is None:
            raise OSError(f"could not create unique snapshot folder under {root}")
        with self.cond:
            frames = dict(self.frames)
        for k, name in enumerate(self.names):
            if name in frames:
                cv2.imwrite(str(folder / f"cam{k}.png"), frames[name])
        (folder / "scene.json").write_bytes(self.scene_json())
        with self.lock:
            self.scene.log(f"snapshot saved: {folder}")
        return {"path": str(folder)}


def _encode_preview(frame: np.ndarray) -> bytes | None:
    if frame.size == 0 or frame.shape[0] <= 0 or frame.shape[1] <= 0:
        return None
    try:
        if frame.shape[1] > PREVIEW_WIDTH:
            scale = PREVIEW_WIDTH / frame.shape[1]
            small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        else:
            small = frame
        ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 75])
        return buf.tobytes() if ok else None
    except cv2.error:
        return None


def _sanitize_json(value):
    """Recursively convert numpy types to Python and non-finite floats to None for strict JSON."""
    if isinstance(value, dict):
        return {str(k): _sanitize_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json(v) for v in value]
    if isinstance(value, np.ndarray):
        return _sanitize_json(value.tolist())
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        v = float(value)
        return v if math.isfinite(v) else None
    return value


def _safe_release(cap) -> None:
    try:
        cap.release()
    except Exception:
        pass


def camera_worker(hub: Hub, name: str, opener) -> None:
    """Read, process and publish one camera until stopped; reopen it if it goes silent."""
    track = hub.scene.tracks[name]
    cap, last_ok = None, time.time()
    try:
        detector = FrameDetector(hub.scene.spec)  # one per thread: OpenCV detectors are not shared
        while not hub.stop.is_set():
            if cap is None:
                try:
                    cap = opener()
                    last_ok = time.time()
                except (Exception, SystemExit) as error:  # the wendy code raises SystemExit
                    with hub.lock:
                        hub.scene.camera_error(name, f"did not open: {error}")
                    hub.stop.wait(RECONNECT_S)
                    continue
            try:
                ok, frame = cap.read()
            except (Exception, SystemExit) as error:
                ok, frame = False, None
                with hub.lock:
                    hub.scene.camera_error(name, f"read failed: {error}")
            at = getattr(cap, "frame_time", 0.0) or time.time()  # when it reached the laptop
            if not ok or frame is None:
                if time.time() - last_ok > RECONNECT_S:
                    with hub.lock:
                        hub.scene.camera_error(name, "no frames: reconnecting")
                    _safe_release(cap)
                    cap = None
                else:
                    with hub.lock:
                        hub.scene.camera_error(name, "no frame")
                    hub.stop.wait(0.3)
                continue
            last_ok = time.time()
            try:
                size = (frame.shape[1], frame.shape[0])
                with hub.lock:
                    if tuple(track.intr.image_size) != size:
                        hub.scene.adapt_intrinsics(name, size)
                    intr = track.intr
                hub.publish(name, frame)  # the preview first, so detection never delays it
                result = detector.process(frame, intr, at)
                with hub.lock:
                    hub.scene.update(name, result)
            except Exception as error:
                with hub.lock:
                    hub.scene.camera_error(name, f"frame error: {error}")
                hub.stop.wait(0.3)
    except Exception as error:
        with hub.lock:
            hub.scene.camera_error(name, f"worker stopped: {error}")
    finally:
        if cap is not None:
            _safe_release(cap)


def make_server(host: str, port: int, hub: Hub, page: Path = PAGE) -> ThreadingHTTPServer:
    loopback_bound = _is_loopback_host(host)

    class Handler(BaseHTTPRequestHandler):
        timeout = 10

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
                    jpeg = hub.latest_jpeg(name)
                    if not jpeg:
                        self.send_error(HTTPStatus.SERVICE_UNAVAILABLE, "no frame yet")
                        return
                    self._send(jpeg, "image/jpeg")
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802
            path = urlsplit(self.path).path
            if path not in ("/api/snapshot", "/api/lock", "/api/save_pose"):
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
            if ctype != "application/json":
                self._send_json(
                    {"ok": False, "message": "Content-Type must be application/json"},
                    HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
                )
                return
            host_hdr = (self.headers.get("Host") or "").strip().lower()
            if loopback_bound:
                try:
                    host_parts = urlsplit(f"//{host_hdr}")
                    host_port = host_parts.port
                except ValueError:
                    self._send_json(
                        {"ok": False, "message": "invalid Host header"},
                        HTTPStatus.BAD_REQUEST,
                    )
                    return
                if (
                    not host_hdr
                    or host_hdr.endswith(":")
                    or host_parts.netloc != host_hdr
                    or host_parts.username is not None
                    or host_parts.password is not None
                    or host_parts.path
                    or host_parts.query
                    or host_parts.fragment
                    or (host_port is not None and not (1 <= host_port <= 65535))
                ):
                    self._send_json(
                        {"ok": False, "message": "invalid Host header"},
                        HTTPStatus.FORBIDDEN,
                    )
                    return
                if not _is_loopback_host(host_parts.hostname or ""):
                    self._send_json(
                        {"ok": False, "message": "Host must be localhost"},
                        HTTPStatus.FORBIDDEN,
                    )
                    return
            origin = self.headers.get("Origin")
            if origin is not None:
                try:
                    origin_netloc = urlsplit(origin).netloc.lower()
                except ValueError:
                    self._send_json(
                        {"ok": False, "message": "invalid Origin header"},
                        HTTPStatus.BAD_REQUEST,
                    )
                    return
                if origin_netloc != host_hdr:
                    self._send_json(
                        {"ok": False, "message": "cross-origin POST refused"},
                        HTTPStatus.FORBIDDEN,
                    )
                    return
            raw_len = self.headers.get("Content-Length")
            if raw_len is None:
                length = 0
            elif not (raw_len.isascii() and raw_len.isdigit()):
                self._send_json(
                    {"ok": False, "message": "invalid Content-Length"}, HTTPStatus.BAD_REQUEST
                )
                return
            else:
                length = int(raw_len)
            if length > MAX_POST_BYTES:
                self._send_json(
                    {
                        "ok": False,
                        "message": f"request body too large (max {MAX_POST_BYTES} bytes)",
                    },
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                )
                return
            try:
                raw = self.rfile.read(length) if length else b""
                body = json.loads(raw) if raw else {}
                if not isinstance(body, dict):
                    raise ValueError("JSON body must be an object")
                if path == "/api/snapshot":
                    reply = hub.snapshot()
                else:
                    name = body.get("camera")
                    if not isinstance(name, str) or name not in hub.scene.tracks:
                        raise ValueError(f"no camera {name!r}")
                    if path == "/api/lock":
                        locked = bool(body.get("locked"))
                        with hub.lock:
                            hub.scene.set_lock(name, locked)
                        reply = {"locked": locked}
                    else:
                        reply = hub.save_pose(name)
                self._send_json({"ok": True, **reply})
            except (ValueError, OSError) as error:
                self._send_json({"ok": False, "message": str(error)}, HTTPStatus.BAD_REQUEST)

        def _send_json(self, payload: dict, status: HTTPStatus = HTTPStatus.OK) -> None:
            body = json.dumps(_sanitize_json(payload), allow_nan=False).encode()
            self._send(body, "application/json", status)

        def _send(self, body: bytes, content_type: str, status=HTTPStatus.OK) -> None:
            self.send_response(status)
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
            with hub.cond:
                hub.viewers[name] = hub.viewers.get(name, 0) + 1
            seen = 0
            try:
                # Each part ends with the next boundary: browsers show a part only once they see
                # the boundary after it, so sending it late would hold every frame back by one.
                self.wfile.write(b"--frame\r\n")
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
                    head = f"Content-Type: image/jpeg\r\nContent-Length: {len(jpeg)}\r\n\r\n"
                    self.wfile.write(head.encode() + jpeg + b"\r\n--frame\r\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError):
                pass
            finally:
                with hub.cond:
                    hub.viewers[name] -= 1

        def log_message(self, format: str, *args: object) -> None:
            pass  # the page polls several times a second

    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    return server


# -- setup ---------------------------------------------------------------------------------------


def board_spec(results: Path) -> BoardSpec:
    """The board as board_server.py drew it (results/board.json), else a full-screen iPad 11."""
    path = results / "board.json"
    spec = load_json_or_none(lambda p: spec_from_record(json.loads(p.read_text())), path)
    if spec is not None:
        return spec
    if path.exists():
        print(f"warning: ignoring malformed {path}", file=sys.stderr)
    ppi = float(config.get("TABLET_PPI") or 264)
    return BoardSpec(IPAD_11_PX, ppi_to_mm_per_px(ppi))


def arm_frame(spec: BoardSpec, results: Path) -> ArmFrame:
    """Where the Dobot is: the 4-corner fit (results/tablet_frame.json) if it is there and its
    scale matches the board, else the documented nominal placement."""
    frame = load_json_or_none(TabletFrame.load, results / "tablet_frame.json")
    if frame is not None:
        try:
            check_tablet_frame_scale(spec, frame)
            return ArmFrame(spec, frame, "tablet_frame.json (4-corner fit)")
        except ValueError as error:
            print(f"warning: ignoring results/tablet_frame.json: {error}", file=sys.stderr)
    return nominal_arm_frame(spec)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--cams", help="e.g. wendy:0,wendy:2 or 0 (default: CAMERAS in .env)")
    source.add_argument("--sim", action="store_true", help="two virtual cameras, no hardware")
    parser.add_argument("--results", type=Path, default=config.REPO_ROOT / "results")
    parser.add_argument("--device", help="Jetson for wendy:N cameras (default WENDY_DEVICE)")
    parser.add_argument("--height", type=float, default=20.0, help="object height (mm), 1 camera")
    parser.add_argument(
        "--size",
        default="1920x1080",
        help="capture size; 1280x720 is faster with less delay (calibrate at 1920x1080)",
    )
    parser.add_argument("--sim-size", default="1280x720", help="virtual camera resolution")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--open", action="store_true", help="open the page in the browser")
    args = parser.parse_args(argv)

    spec = board_spec(args.results)
    scene = Scene(spec, args.height, arm_frame(spec, args.results))
    openers: dict[str, object] = {}
    slugs: dict[str, str] = {}
    if args.sim:
        w, h = (int(v) for v in args.sim_size.lower().split("x"))
        for name, cam in sim_cameras(spec, (w, h)).items():
            scene.add_camera(name, cam.intr, "calibrated")  # the virtual lens is known exactly
            openers[name], slugs[name] = (lambda cam=cam: cam), ""
    else:
        device = args.device or config.get("WENDY_DEVICE")
        size = tuple(int(v) for v in args.size.lower().split("x"))
        for cam in camera_indices(args.cams):
            slug = camera_slug(cam)
            folder = args.results / "cameras"
            intr = load_json_or_none(Intrinsics.load, folder / f"cam{slug}_intrinsics.json")
            pose = load_json_or_none(CameraPose.load, folder / f"cam{slug}_pose.json")
            name = display_name(cam)
            scene.add_camera(
                name,
                intr if intr is not None else nominal_intrinsics((1920, 1080)),
                "calibrated" if intr is not None else "guess",
                pose,
                slug,
            )
            openers[name], slugs[name] = (lambda cam=cam: open_source(cam, device, size)), slug
    hub = Hub(scene, args.results, slugs)
    hub.names = list(scene.tracks)
    threads = [
        threading.Thread(target=camera_worker, args=(hub, name, opener), daemon=True)
        for name, opener in openers.items()
    ]
    for thread in threads:
        thread.start()

    if not _is_loopback_host(args.host):
        print(
            f"warning: binding to non-loopback host {args.host!r} without authentication "
            "(camera feeds and pose-saving endpoints are exposed on the network)",
            file=sys.stderr,
        )
    server = make_server(args.host, args.port, hub)
    port = server.server_address[1]
    host_for_url = f"[{args.host}]" if ":" in args.host else (args.host or "127.0.0.1")
    url = f"http://{host_for_url}:{port}/"
    print(
        f"Camera view: {url}  ({len(openers)} camera(s), board {spec.screen_px[0]}x"
        f"{spec.screen_px[1]} px, arm frame: {scene.arm.source})  Ctrl+C to stop."
    )
    if args.open:
        open_url = f"http://127.0.0.1:{port}/" if args.host in ("", "0.0.0.0", "::") else url
        webbrowser.open(open_url)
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
            thread.join(timeout=3.0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
