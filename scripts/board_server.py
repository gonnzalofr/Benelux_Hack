"""Show the ChArUco calibration board full screen on the tablet, pixel-exact.

    python scripts/board_server.py            # then open http://LAPTOP-IP:8060/ on the tablet

The page measures the tablet's viewport in physical pixels and asks for a board image of exactly
that size, so every square is a whole number of screen pixels (src/benelux_hack/board.py). Tap the
page once to go full screen. The pixel pitch comes from TABLET_PPI (env or .env; 264 for most
iPads). The last spec shown is saved to results/board.json for the calibration scripts.
"""

from __future__ import annotations

import argparse
import json
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from benelux_hack import config  # noqa: E402
from benelux_hack.board import DICTIONARY, BoardSpec, ppi_to_mm_per_px  # noqa: E402

SPEC_FILE = config.REPO_ROOT / "results" / "board.json"
DEFAULT_PORT = 8060

PAGE = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,user-scalable=no">
<meta name="apple-mobile-web-app-capable" content="yes">
<title>Calibration board</title>
<style>html,body{margin:0;height:100%;background:#fff;overflow:hidden;touch-action:none}
img{position:fixed;left:0;top:0;image-rendering:pixelated}
#hint{position:fixed;bottom:8px;left:8px;font:14px system-ui;color:#888}</style></head>
<body><img id="b" alt="ChArUco board"><div id="hint">Tap once for full screen</div><script>
function show(){
  const dpr = window.devicePixelRatio || 1;
  const w = Math.round(innerWidth * dpr), h = Math.round(innerHeight * dpr);
  const img = document.getElementById("b");
  img.style.width = innerWidth + "px"; img.style.height = innerHeight + "px";
  img.src = `/board.png?w=${w}&h=${h}&t=${Date.now()}`;
}
addEventListener("resize", () => setTimeout(show, 300));
document.body.addEventListener("click", () => {
  const el = document.documentElement;
  (el.requestFullscreen || el.webkitRequestFullscreen || (() => {})).call(el);
  document.getElementById("hint").hidden = true;
});
show();
</script></body></html>"""


def board_png(spec: BoardSpec) -> bytes:
    """The full-viewport image: white, with the board at spec.origin_px."""
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, DICTIONARY))
    board = cv2.aruco.CharucoBoard(spec.squares, spec.square_mm, spec.marker_mm, dictionary)
    drawn = board.generateImage(spec.board_px, marginSize=0, borderBits=1)
    canvas = np.full((spec.screen_px[1], spec.screen_px[0]), 255, np.uint8)
    x, y = spec.origin_px
    canvas[y : y + drawn.shape[0], x : x + drawn.shape[1]] = drawn
    ok, png = cv2.imencode(".png", canvas)
    if not ok:
        raise RuntimeError("could not encode the board image")
    return png.tobytes()


def make_server(host: str, port: int, mm_per_px: float) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 (http.server naming)
            url = urlsplit(self.path)
            if url.path == "/":
                self._send(PAGE.encode(), "text/html; charset=utf-8")
            elif url.path == "/board.png":
                q = parse_qs(url.query)
                try:
                    w, h = int(q["w"][0]), int(q["h"][0])
                except (KeyError, ValueError):
                    self.send_error(HTTPStatus.BAD_REQUEST, "need ?w=<px>&h=<px>")
                    return
                spec = BoardSpec((w, h), mm_per_px)
                SPEC_FILE.parent.mkdir(parents=True, exist_ok=True)
                SPEC_FILE.write_text(json.dumps({"screen_px": [w, h], "mm_per_px": mm_per_px}))
                print(f"board for a {w}x{h} px viewport, square {spec.square_mm:.2f} mm")
                self._send(board_png(spec), "image/png")
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

        def _send(self, body: bytes, content_type: str) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            pass

    return ThreadingHTTPServer((host, port), Handler)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=int(config.get("BOARD_PORT") or DEFAULT_PORT))
    parser.add_argument("--ppi", type=float, default=float(config.get("TABLET_PPI") or 264))
    parser.add_argument(
        "--host", default="0.0.0.0", help="0.0.0.0 so the tablet on the same Wi-Fi can open it"
    )
    args = parser.parse_args()
    server = make_server(args.host, args.port, ppi_to_mm_per_px(args.ppi))
    print(f"Board page on port {args.port}: open http://LAPTOP-IP:{args.port}/ on the tablet")
    print(f"Pixel pitch {ppi_to_mm_per_px(args.ppi):.4f} mm ({args.ppi:g} ppi). Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
