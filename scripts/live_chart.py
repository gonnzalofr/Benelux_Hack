"""Live accuracy chart: serve chart/index.html and the tap log so a browser can plot it live.

    python scripts/live_chart.py                        # http://127.0.0.1:8050/
    python scripts/live_chart.py --csv results/other.csv --port 8051
    python scripts/live_chart.py --host 0.0.0.0         # opt-in: reachable from other devices

Standard library only. The page polls /trials.csv about twice a second and redraws; the CSV is
re-read on every request, so it follows the tap bench as it writes (docs/LIVE_CHART.md).
It also serves the tablet app's own log (/taps.csv), its object list (/objects.json) and the
object pictures (/images/<file>), so the page can show which object each trial was about.
/api/pause backs the page's "Pause for Bump" button: GET reads the tap bench's pause state, POST
{"action": "pause" | "resume"} changes it, from this laptop only (benelux_hack.bump_pause).
The port comes from --port, else CHART_PORT in the environment or .env, else 8050.
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import sys
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from benelux_hack import bump_pause, config  # noqa: E402
from benelux_hack.bench import DEFAULT_LOG  # noqa: E402

PAGE = config.REPO_ROOT / "chart" / "index.html"
APP_DIR = config.REPO_ROOT / "app"
TAPS_LOG = config.REPO_ROOT / "results" / "taps.csv"  # written by app/server.py
DEFAULT_PORT = 8050
IMAGE_TYPES = {
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}
MAX_POST_BYTES = 256  # {"action": "resume"} is 20 bytes
LOOPBACK_HOSTS = ("localhost", "127.0.0.1", "::1")


def _is_loopback(address: str) -> bool:
    try:
        return ipaddress.ip_address(address.split("%", 1)[0]).is_loopback
    except ValueError:
        return False


def make_server(
    host: str,
    port: int,
    csv_path: Path,
    page: Path = PAGE,
    taps_path: Path = TAPS_LOG,
    app_dir: Path = APP_DIR,
    pause_path: Path | None = None,
) -> ThreadingHTTPServer:
    """An HTTP server for the chart page (/), the tap log (/trials.csv) and, from the tablet app,
    its log (/taps.csv), object list (/objects.json) and pictures (/images/<file>), plus the tap
    bench's pause state (/api/pause, the file next to `csv_path` unless `pause_path` is given).
    Port 0 picks one."""
    images = app_dir / "static" / "images"
    pause_file = pause_path or bump_pause.default_path(csv_path)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 (http.server naming)
            path = urlsplit(self.path).path
            if path in ("/", "/index.html"):
                self._send_file(page, "text/html; charset=utf-8")
            elif path == "/trials.csv":
                self._send_file(csv_path, "text/csv; charset=utf-8")
            elif path == "/taps.csv":
                self._send_file(taps_path, "text/csv; charset=utf-8")
            elif path == "/objects.json":
                self._send_file(app_dir / "objects.json", "application/json")
            elif path == "/api/pause":
                try:
                    status = bump_pause.read_status(pause_file)
                except (OSError, ValueError) as error:
                    self._send_json(
                        {"ok": False, "message": f"pause file unreadable: {error}"},
                        HTTPStatus.CONFLICT,
                    )
                    return
                control = _is_loopback(self.client_address[0])
                self._send_json({"ok": True, "control": control, **status.to_json()})
            elif path.startswith("/images/"):
                # Only a plain file name with a picture extension: no folders, no "..", no drive.
                name = path.removeprefix("/images/")
                kind = IMAGE_TYPES.get(Path(name).suffix.lower())
                if kind is None or any(c in name for c in "/\\:") or name.startswith("."):
                    self.send_error(HTTPStatus.NOT_FOUND, "Not an object picture")
                    return
                self._send_file(images / name, kind)
            else:
                self.send_error(
                    HTTPStatus.NOT_FOUND,
                    "Not found: the chart serves /, /trials.csv, /taps.csv, /objects.json, "
                    "/images/<file> and /api/pause",
                )

        def do_POST(self) -> None:  # noqa: N802
            if urlsplit(self.path).path != "/api/pause":
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            refusal = self._refuse_post()
            if refusal is not None:
                self._send_json({"ok": False, "message": refusal[1]}, refusal[0])
                return
            length = int(self.headers["Content-Length"])
            try:
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict):
                    raise ValueError("JSON body must be an object")
                status = bump_pause.request(pause_file, body.get("action"))
            except LookupError as error:
                self._send_json({"ok": False, "message": str(error)}, HTTPStatus.CONFLICT)
                return
            except (ValueError, OSError) as error:
                self._send_json({"ok": False, "message": str(error)}, HTTPStatus.BAD_REQUEST)
                return
            self._send_json({"ok": True, "control": True, **status.to_json()})

        def _refuse_post(self) -> tuple[HTTPStatus, str] | None:
            """Only this laptop's own chart page may pause or resume the arm: loopback client,
            loopback Host (no DNS rebinding), same Origin, JSON, a small body."""
            if not _is_loopback(self.client_address[0]):
                return HTTPStatus.FORBIDDEN, "pause and resume only from the chart laptop"
            host = (self.headers.get("Host") or "").strip().lower()
            if urlsplit(f"//{host}").hostname not in LOOPBACK_HOSTS:
                return HTTPStatus.FORBIDDEN, "Host must be localhost"
            origin = self.headers.get("Origin")
            if origin is not None and urlsplit(origin).netloc.lower() != host:
                return HTTPStatus.FORBIDDEN, "cross-origin POST refused"
            ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
            if ctype != "application/json":
                return HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "Content-Type must be application/json"
            raw_len = self.headers.get("Content-Length") or ""
            if not (raw_len.isascii() and raw_len.isdigit()):  # "²" is a digit to isdigit()
                return HTTPStatus.LENGTH_REQUIRED, "Content-Length required"
            if int(raw_len) > MAX_POST_BYTES:
                return HTTPStatus.REQUEST_ENTITY_TOO_LARGE, f"body over {MAX_POST_BYTES} bytes"
            return None

        def _send_json(self, payload: dict, status: HTTPStatus = HTTPStatus.OK) -> None:
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_file(self, path: Path, content_type: str) -> None:
            try:
                body = path.read_bytes()
            except FileNotFoundError:
                self.send_error(HTTPStatus.NOT_FOUND, f"{path.name} does not exist yet")
                return
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            pass  # the page polls twice a second: one log line per request would flood the terminal

    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    return server


def default_port() -> int:
    value = config.get("CHART_PORT")
    if value is None:
        return DEFAULT_PORT
    try:
        port = int(value)
    except ValueError:
        raise SystemExit(f"CHART_PORT must be a number, got {value!r}") from None
    if not (1 <= port <= 65535):
        raise SystemExit(f"CHART_PORT must be between 1 and 65535, got {port}")
    return port


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--csv", type=Path, default=DEFAULT_LOG, help="tap log to plot")
    parser.add_argument(
        "--taps", type=Path, default=TAPS_LOG, help="the tablet app's log, for object names"
    )
    parser.add_argument("--port", type=int, help=f"default: CHART_PORT or {DEFAULT_PORT}")
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="address to listen on; 0.0.0.0 lets other devices on the network open the chart",
    )
    parser.add_argument("--open", action="store_true", help="open the chart in the browser")
    parser.add_argument(
        "--pause-file",
        type=Path,
        default=None,
        help="the tap bench's pause state (default: next to --csv, as run_tap_bench.py uses)",
    )
    args = parser.parse_args(argv)

    port = args.port if args.port is not None else default_port()
    pause_path = args.pause_file.resolve() if args.pause_file is not None else None
    server = make_server(
        args.host,
        port,
        args.csv.resolve(),
        taps_path=args.taps.resolve(),
        pause_path=pause_path,
    )
    url = f"http://{'localhost' if args.host in ('127.0.0.1', '0.0.0.0') else args.host}:"
    url += str(server.server_address[1]) + "/"
    print(f"Live chart: {url}  (plotting {args.csv})")
    if args.host == "0.0.0.0":
        print("Listening on every network interface: other devices use this laptop's IP.")
    if not args.csv.exists():
        print("The CSV does not exist yet; the page waits for it (start the tap bench).")
    print("Ctrl+C to stop.")
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
