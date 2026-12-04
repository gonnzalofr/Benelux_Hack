"""Show a clock marker full screen on the tablet, for scripts/camera_latency.py.

    python scripts/latency_page.py        # then open http://LAPTOP-IP:8061/ on the tablet

The page shows ArUco marker `floor(laptop_time_ms / 100) % 50` (DICT_4X4_50, see
src/benelux_hack/latency.py), redrawn every animation frame. It syncs to this laptop's clock: it
fetches /time several times, keeps the offset from the request with the shortest round trip, and
then runs on performance.now(); it re-syncs every 10 s. The corner text shows that round trip:
the marker is good to about half of it. Tap once for full screen.

Port: LATENCY_PORT (env or .env), default 8061; binds 0.0.0.0 so the tablet can reach it.
"""

from __future__ import annotations

import json
import sys
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from benelux_hack import config  # noqa: E402
from benelux_hack.latency import DICTIONARY, N_IDS, SLOT_MS, marker_bits  # noqa: E402

DEFAULT_PORT = 8061

PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,user-scalable=no">
<meta name="apple-mobile-web-app-capable" content="yes">
<title>Latency clock</title>
<style>
:root { color-scheme: light; --font: Inter, "Segoe UI", system-ui, -apple-system, sans-serif; }
html, body {
  margin: 0; height: 100%; background: #fff; overflow: hidden; touch-action: none;
  font-family: var(--font); -webkit-font-smoothing: antialiased;
}
canvas { position: fixed; left: 0; top: 0; }
#info {
  position: fixed;
  bottom: max(8px, env(safe-area-inset-bottom));
  left: max(10px, env(safe-area-inset-left));
  display: inline-flex; align-items: center; gap: 7px;
  padding: 4px 10px; border-radius: 999px;
  background: rgba(255, 255, 255, .92);
  border: 1px solid rgba(15, 23, 42, .12);
  color: #334155; font-size: 12.5px; font-weight: 500;
  font-variant-numeric: tabular-nums; pointer-events: none;
}
#info::before {
  content: ""; width: 7px; height: 7px; border-radius: 50%; background: #d97706; flex: none;
}
#info[data-state="ok"]::before { background: #16a34a; }
#info[data-state="err"]::before { background: #dc2626; }
body:focus-visible { outline: 2px solid #2563eb; outline-offset: -4px; }
@media (prefers-reduced-motion: reduce) {
  * { transition: none !important; animation: none !important; }
}
</style>
</head><body>
<canvas id="c" role="img" aria-label="Time-coded ArUco latency clock marker"></canvas>
<div id="info" role="status" aria-live="polite" aria-atomic="true" data-state="syncing">
  Syncing clock…
</div><script>
const SLOT = __SLOT__, N = __N__, BITS = __BITS__;
const canvas = document.getElementById("c"), ctx = canvas.getContext("2d");
const info = document.getElementById("info");
let offset = null, rtt = null, shown = -1;  // offset: laptop ms - performance.now()

async function sync(samples) {
  let best = null;
  for (let i = 0; i < samples; i++) {
    const t0 = performance.now();
    const r = await fetch("/time?n=" + Math.random(), {cache: "no-store"});
    const server = (await r.json()).ms;
    const t1 = performance.now();
    if (best === null || t1 - t0 < best.rtt)
      best = {rtt: t1 - t0, offset: server - (t0 + t1) / 2};
  }
  offset = best.offset; rtt = best.rtt;
}

function layout() {
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(innerWidth * dpr); canvas.height = Math.round(innerHeight * dpr);
  canvas.style.width = innerWidth + "px"; canvas.style.height = innerHeight + "px";
  shown = -1;
}

function draw(id) {
  const bits = BITS[id], n = bits.length, W = canvas.width, H = canvas.height;
  const cell = Math.floor(Math.min(W, H) / (n + 2));  // one white cell of quiet zone each side
  const x0 = Math.floor((W - cell * n) / 2), y0 = Math.floor((H - cell * n) / 2);
  ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, W, H);
  ctx.fillStyle = "#000";
  for (let r = 0; r < n; r++)
    for (let c = 0; c < n; c++)
      if (!bits[r][c]) ctx.fillRect(x0 + c * cell, y0 + r * cell, cell, cell);
}

function frame() {
  if (offset !== null) {
    const now = performance.now() + offset;
    const id = ((Math.floor(now / SLOT) % N) + N) % N;
    if (id !== shown) {
      draw(id); shown = id;
      info.dataset.state = "ok";
      info.textContent = "ID " + String(id).padStart(2, "0") + " · RTT " + rtt.toFixed(1)
        + " ms · tap for fullscreen";
    }
  }
  requestAnimationFrame(frame);
}

document.body.addEventListener("click", () => {
  const el = document.documentElement;
  (el.requestFullscreen || el.webkitRequestFullscreen || (() => {})).call(el);
  if (navigator.wakeLock) navigator.wakeLock.request("screen").catch(() => {});
});
addEventListener("resize", layout);
layout();
sync(12).then(() => {
  requestAnimationFrame(frame);
  setInterval(() => sync(6).catch(() => {}), 10000);
}).catch(e => { info.dataset.state = "err"; info.textContent = "Sync failed: " + e; });
</script></body></html>
"""


def page() -> str:
    return (
        PAGE.replace("__SLOT__", str(SLOT_MS))
        .replace("__N__", str(N_IDS))
        .replace("__BITS__", json.dumps(marker_bits(DICTIONARY), separators=(",", ":")))
    )


class Handler(BaseHTTPRequestHandler):
    timeout = 10

    def do_GET(self):  # noqa: N802 (http.server naming)
        path = urlsplit(self.path).path
        if path == "/time":
            self._send(json.dumps({"ms": time.time() * 1000}), "application/json")
        elif path == "/":
            self._send(self.server.page, "text/html; charset=utf-8")
        else:
            self.send_error(HTTPStatus.NOT_FOUND)

    def _send(self, body: str, content_type: str) -> None:
        data = body.encode()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, fmt, *args):  # /time is polled: keep the console quiet
        if not self.path.startswith("/time"):
            super().log_message(fmt, *args)


def default_port() -> int:
    raw = config.get("LATENCY_PORT")
    if raw is None:
        return DEFAULT_PORT
    try:
        port = int(raw)
    except ValueError:
        raise SystemExit(f"LATENCY_PORT must be a number, got {raw!r}") from None
    if not (1 <= port <= 65535):
        raise SystemExit(f"LATENCY_PORT must be between 1 and 65535, got {port}")
    return port


def main() -> None:
    port = default_port()
    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    server.daemon_threads = True
    server.page = page()
    print(f"latency clock on http://0.0.0.0:{port}/ - open http://LAPTOP-IP:{port}/ on the tablet")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
