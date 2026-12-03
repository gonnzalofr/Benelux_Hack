"""Live accuracy chart: serve chart/index.html and the tap log so a browser can plot it live.

    python scripts/live_chart.py                        # http://127.0.0.1:8050/
    python scripts/live_chart.py --csv results/other.csv --port 8051
    python scripts/live_chart.py --host 0.0.0.0         # opt-in: reachable from other devices

Standard library only. The page polls /trials.csv about twice a second and redraws; the CSV is
re-read on every request, so it follows the tap bench as it writes (docs/LIVE_CHART.md).
It also serves the tablet app's own log (/taps.csv), its object list (/objects.json) and the
object pictures (/images/<file>), so the page can show which object each trial was about.
The port comes from --port, else CHART_PORT in the environment or .env, else 8050.
"""

from __future__ import annotations

import argparse
import sys
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from benelux_hack import config  # noqa: E402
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


def make_server(
    host: str,
    port: int,
    csv_path: Path,
    page: Path = PAGE,
    taps_path: Path = TAPS_LOG,
    app_dir: Path = APP_DIR,
) -> ThreadingHTTPServer:
    """An HTTP server for the chart page (/), the tap log (/trials.csv) and, from the tablet app,
    its log (/taps.csv), object list (/objects.json) and pictures (/images/<file>). Port 0 picks
    one."""
    images = app_dir / "static" / "images"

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
                    "Not found: the chart serves /, /trials.csv, /taps.csv, /objects.json "
                    "and /images/<file>",
                )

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
        return int(value)
    except ValueError:
        raise SystemExit(f"CHART_PORT must be a number, got {value!r}") from None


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
    args = parser.parse_args(argv)

    port = args.port if args.port is not None else default_port()
    server = make_server(args.host, port, args.csv.resolve(), taps_path=args.taps.resolve())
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
