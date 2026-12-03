"""Show the ChArUco calibration board full screen on the tablet, pixel-exact.

    python scripts/board_server.py            # then open http://LAPTOP-IP:8060/ on the tablet

The page measures the tablet's viewport in physical pixels and asks for a board image of exactly
that size, so every square is a whole number of screen pixels (src/benelux_hack/board.py). The
pixel pitch comes from TABLET_PPI (env or .env; 264 for most iPads).

Tap the page once on the tablet: it goes full screen and from then on saves the viewport it
really uses (CSS and physical px, devicePixelRatio, full screen or not) to results/board.json.
Opening the page elsewhere (the laptop) without tapping shows the board but saves nothing. The
tablet app must run in the same viewport (full screen too), or the camera results land ~14 mm
off in y: see docs/CAMERAS.md. The page shows the square size in mm: check one with a ruler.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from benelux_hack import config  # noqa: E402
from benelux_hack.board import BoardSpec, ppi_to_mm_per_px  # noqa: E402
from benelux_hack.vision import board_image  # noqa: E402

SPEC_FILE = config.REPO_ROOT / "results" / "board.json"
DEFAULT_PORT = 8060

PAGE = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,user-scalable=no">
<meta name="apple-mobile-web-app-capable" content="yes">
<title>Calibration board</title>
<style>html,body{margin:0;height:100%;background:#fff;overflow:hidden;touch-action:none}
img{position:fixed;left:0;top:0;image-rendering:pixelated}
#hint{position:fixed;bottom:4px;left:8px;font:13px system-ui;color:#c00;background:#fff}</style>
</head><body><img id="b" alt="ChArUco board"><div id="hint">loading</div><script>
const img = document.getElementById("b"), hint = document.getElementById("hint");
let armed = false;  // set by a tap: this device is the one showing the board, so save
let hideTimer = null;
function display() {
  if (document.fullscreenElement || document.webkitFullscreenElement) return "fullscreen";
  if (navigator.standalone === true || matchMedia("(display-mode: standalone)").matches)
    return "standalone";
  return "browser";
}
async function show() {
  const dpr = window.devicePixelRatio || 1, cw = innerWidth, ch = innerHeight;
  const w = Math.round(cw * dpr), h = Math.round(ch * dpr), mode = display();
  const q = new URLSearchParams({w, h, css_w: cw, css_h: ch, dpr, display: mode,
                                 save: armed ? 1 : 0, t: Date.now()});
  const r = await fetch("/board.png?" + q);
  const square = r.headers.get("X-Square-Mm");
  img.src = URL.createObjectURL(await r.blob());
  img.style.width = cw + "px"; img.style.height = ch + "px";
  const full = mode !== "browser";
  hint.textContent = `${cw}x${ch} CSS px x ${dpr} = ${w}x${h} px, ${mode}, square ${square} mm`
    + (armed ? " - saved" : " - tap to go full screen and save")
    + (full ? "" : " - NOT FULL SCREEN");
  hint.style.color = full && armed ? "#888" : "#c00";
  hint.hidden = false;
  clearTimeout(hideTimer);
  if (full && armed) hideTimer = setTimeout(() => { hint.hidden = true; }, 5000);
}
addEventListener("resize", () => setTimeout(show, 300));
document.addEventListener("fullscreenchange", () => setTimeout(show, 300));
document.addEventListener("webkitfullscreenchange", () => setTimeout(show, 300));
document.body.addEventListener("click", () => {
  if (armed && display() !== "browser") { hint.hidden = !hint.hidden; return; }
  armed = true;
  const el = document.documentElement, req = el.requestFullscreen || el.webkitRequestFullscreen;
  try { const p = req && req.call(el); if (p && p.catch) p.catch(() => {}); } catch (e) {}
  show();  // saves now (maybe not full screen yet); fullscreenchange saves again once it is
});
show();
</script></body></html>"""


def board_png(spec: BoardSpec) -> bytes:
    """The full-viewport image the tablet shows (white, board at spec.origin_px)."""
    ok, png = cv2.imencode(".png", board_image(spec))
    if not ok:
        raise RuntimeError("could not encode the board image")
    return png.tobytes()


def board_record(spec: BoardSpec, query: dict[str, list[str]], client: str) -> dict:
    """What results/board.json holds: the spec plus the viewport the page really used."""

    def num(key: str) -> float | None:
        try:
            return float(query[key][0])
        except (KeyError, ValueError):
            return None

    display = query.get("display", ["unknown"])[0]
    return {
        "screen_px": list(spec.screen_px),
        "mm_per_px": spec.mm_per_px,
        "squares": list(spec.squares),
        "margin_px": spec.margin_px,
        "marker_ratio": spec.marker_ratio,
        "square_mm": round(spec.square_mm, 4),
        "css_px": [num("css_w"), num("css_h")],
        "device_pixel_ratio": num("dpr"),
        "display": display,  # "fullscreen", "standalone" (home-screen app) or "browser"
        "fullscreen": display in ("fullscreen", "standalone"),
        "client": client,
        "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


def make_server(
    host: str, port: int, mm_per_px: float, spec_file: Path = SPEC_FILE
) -> ThreadingHTTPServer:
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
                if q.get("save") == ["1"]:
                    self._save(board_record(spec, q, self.client_address[0]))
                self._send(board_png(spec), "image/png", {"X-Square-Mm": f"{spec.square_mm:.2f}"})
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

        def _save(self, record: dict) -> None:
            try:
                old = json.loads(spec_file.read_text())
            except (OSError, ValueError):
                old = {}
            if old.get("client") not in (None, record["client"]):
                print(f"note: board.json was from {old['client']}, now from {record['client']}")
            spec_file.parent.mkdir(parents=True, exist_ok=True)
            spec_file.write_text(json.dumps(record, indent=2))
            w, h = record["screen_px"]
            mode = "full screen" if record["fullscreen"] else "NOT FULL SCREEN"
            print(
                f"saved: {w}x{h} px (dpr {record['device_pixel_ratio']}), {mode}, "
                f"square {record['square_mm']:.2f} mm, from {record['client']}"
            )

        def _send(self, body: bytes, content_type: str, headers: dict | None = None) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for key, value in (headers or {}).items():
                self.send_header(key, value)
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
    print("Tap the page once on the tablet: full screen, then it saves results/board.json.")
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
