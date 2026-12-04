"""Screen modes of the tablet app (app/API.md "Screen mode"): one URL shows app, board, clock."""

import importlib.util
import json
import threading
import time
from pathlib import Path

import pytest

pytest.importorskip("flask")

ROOT = Path(__file__).resolve().parents[1]
SERVER = ROOT / "app" / "server.py"
CLI = ROOT / "scripts" / "ipad_screen.py"


@pytest.fixture
def server(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("task_b_server_screen", SERVER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "TAPS_FILE", tmp_path / "taps.csv")
    monkeypatch.setattr(module, "CALIBRATION_FILE", tmp_path / "calibration.csv")
    monkeypatch.setattr(module, "BOARD_FILE", tmp_path / "board.json")
    monkeypatch.setenv("TABLET_PPI", "264")
    return module


def test_screen_starts_in_app_mode(server):
    from benelux_hack.screen import MODES

    state = server.app.test_client().get("/api/screen").get_json()
    assert state["mode"] == "app" and state["version"] == 0
    assert state["modes"] == ["app", "board", "latency", "blank", "centre", "probe"]
    assert list(MODES) == state["modes"]


def test_switching_modes_bumps_the_version(server):
    client = server.app.test_client()
    for i, mode in enumerate(["board", "latency", "blank", "centre", "board", "app"], start=1):
        reply = client.post("/api/screen", json={"mode": mode})
        assert reply.status_code == 200 and reply.get_json()["version"] == i
        assert client.get("/api/screen").get_json()["mode"] == mode


def test_unknown_mode_is_refused(server):
    client = server.app.test_client()
    for body in ({"mode": "disco"}, {"mode": "dot"}, {}, None):
        assert client.post("/api/screen", json=body).status_code == 400
    state = client.get("/api/screen").get_json()
    assert state["mode"] == "app" and state["version"] == 0


def test_page_reports_what_it_shows(server):
    client = server.app.test_client()
    client.post("/api/screen", json={"mode": "board"})
    client.get("/api/screen?shown=1&mode=board&display=fullscreen&w=1180&h=820")
    shown = client.get("/api/screen").get_json()["shown"]
    assert shown["version"] == 1 and shown["mode"] == "board"
    assert shown["display"] == "fullscreen" and shown["css_px"] == [1180, 820]

    client.post("/api/screen", json={"mode": "centre"})
    client.get("/api/screen?shown=2&mode=centre&display=fullscreen&w=1180&h=820")
    shown = client.get("/api/screen").get_json()["shown"]
    assert shown["version"] == 2 and shown["mode"] == "centre"
    assert shown["display"] == "fullscreen" and shown["css_px"] == [1180, 820]


@pytest.mark.parametrize("mode", ["board", "latency", "blank", "centre"])
def test_taps_are_not_recorded_outside_app_mode(server, mode):
    client = server.app.test_client()
    trial = client.post("/api/next").get_json()
    client.post("/api/screen", json={"mode": mode})
    tap = {"trial_id": trial["trial_id"], "touch": {"x": 0.5, "y": 0.5}}
    reply = client.post("/api/tap", json=tap)
    body = reply.get_json()
    assert reply.status_code == 423 and body["ignored"] is True and body["screen"] == mode
    assert not server.TAPS_FILE.exists()
    # Back in app mode the same trial still takes its one tap.
    client.post("/api/screen", json={"mode": "app"})
    assert client.post("/api/tap", json=tap).status_code == 200
    assert len(client.get("/api/taps").get_json()) == 1


def test_shell_page_loads_the_screen_script(server):
    import re

    client = server.app.test_client()
    page = client.get("/").get_data(as_text=True)
    assert 'id="screenLayer"' in page and 'id="centreView"' in page
    assert "/static/screen.js" in page
    assert client.get("/static/screen.js").status_code == 200
    # Centre view draws 50%/50% crosshairs and the #e00 r=9 red centre dot.
    assert 'y1="50%"' in page and 'x1="50%"' in page
    assert 'cx="50%" cy="50%" r="9" fill="#e00"' in page
    # Screen layer sits strictly above the app controls/settings panel.
    layer_css = re.search(r"#screenLayer\s*\{[^}]*z-index:\s*(\d+)", page)
    assert layer_css and int(layer_css.group(1)) >= 100
    assert not re.search(r"#(?:controls|panel)\s*\{[^}]*z-index:", page)


def test_time_is_the_laptop_clock(server):
    before = time.time() * 1000
    ms = server.app.test_client().get("/time").get_json()["ms"]
    assert before - 1 <= ms <= time.time() * 1000 + 1


def test_board_png_needs_a_size(server):
    client = server.app.test_client()
    assert client.get("/board.png").status_code == 400
    assert client.get("/board.png?w=0&h=10").status_code == 400
    assert client.get("/board.png?w=99999&h=10").status_code == 400


def test_board_png_writes_board_json_only_when_asked(server):
    pytest.importorskip("cv2")
    from benelux_hack.board import spec_from_record

    client = server.app.test_client()
    q = "w=2360&h=1640&css_w=1180&css_h=820&dpr=2&display=fullscreen"
    reply = client.get(f"/board.png?{q}")
    assert reply.status_code == 200 and reply.mimetype == "image/png"
    assert reply.data[:8] == b"\x89PNG\r\n\x1a\n"
    assert not server.BOARD_FILE.exists()  # a laptop tab looking at it saves nothing

    reply = client.get(f"/board.png?{q}&save=1")
    record = json.loads(server.BOARD_FILE.read_text())
    assert record["screen_px"] == [2360, 1640] and record["fullscreen"] is True
    assert record["css_px"] == [1180, 820] and record["device_pixel_ratio"] == 2
    assert record["display"] == "fullscreen"
    spec = spec_from_record(record)
    assert reply.headers["X-Square-Mm"] == f"{spec.square_mm:.2f}"
    assert record["mm_per_px"] == pytest.approx(25.4 / 264)


def test_board_png_records_a_windowed_board(server):
    pytest.importorskip("cv2")
    client = server.app.test_client()
    client.get("/board.png?w=2360&h=1500&css_w=1180&css_h=750&dpr=2&display=browser&save=1")
    assert json.loads(server.BOARD_FILE.read_text())["fullscreen"] is False


def test_latency_markers_match_the_standalone_page(server):
    pytest.importorskip("cv2")
    from benelux_hack.latency import N_IDS, SLOT_MS, marker_bits

    data = server.app.test_client().get("/api/latency_markers").get_json()
    assert data["slot_ms"] == SLOT_MS and data["n"] == N_IDS
    assert data["bits"] == marker_bits()


def test_set_screen_helper_against_a_live_server(server):
    from werkzeug.serving import make_server

    from benelux_hack.screen import ScreenError, get_screen, set_screen

    http = make_server("127.0.0.1", 0, server.app, threaded=True)
    thread = threading.Thread(target=http.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{http.server_port}"
    try:
        state = set_screen("latency", server=url)
        assert state["mode"] == "latency" and get_screen(url)["mode"] == "latency"
        state = set_screen("centre", server=url)
        assert state["mode"] == "centre" and get_screen(url)["mode"] == "centre"
        # No page polling: waiting for the iPad times out with confirmed False.
        assert set_screen("board", server=url, wait=0.3)["confirmed"] is False
        with pytest.raises(ScreenError):
            set_screen("disco", server=url)
        with pytest.raises(ScreenError):
            set_screen("dot", server=url)
    finally:
        http.shutdown()
    with pytest.raises(ScreenError, match="not reachable"):
        set_screen("app", server=url, timeout=0.5)


def test_ipad_screen_cli_accepts_centre_and_rejects_dot(server, capsys):
    from werkzeug.serving import make_server

    from benelux_hack.screen import get_screen

    spec = importlib.util.spec_from_file_location("ipad_screen_cli", CLI)
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)

    http = make_server("127.0.0.1", 0, server.app, threaded=True)
    thread = threading.Thread(target=http.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{http.server_port}"
    try:
        assert cli.main(["centre", "--server", url, "--wait", "0"]) == 0
        out = capsys.readouterr().out
        assert "screen mode centre set" in out
        assert get_screen(url)["mode"] == "centre"
        with pytest.raises(SystemExit) as exc:
            cli.main(["dot", "--server", url, "--wait", "0"])
        assert exc.value.code == 2
        assert "centre" in capsys.readouterr().err
    finally:
        http.shutdown()


def test_set_screen_preserves_switch_when_confirm_get_fails(monkeypatch):
    from benelux_hack import screen as sc

    monkeypatch.setattr(
        sc,
        "_request",
        lambda url, body, timeout: {"ok": True, "mode": body["mode"], "version": 4},
    )

    def fail_get(server=None, timeout=2.0):
        raise sc.ScreenError("transient read error")

    monkeypatch.setattr(sc, "get_screen", fail_get)
    state = sc.set_screen("board", server="http://127.0.0.1:5000", wait=0.15)
    assert state["mode"] == "board" and state["version"] == 4
    assert state["confirmed"] is False
    assert sc.try_set_screen("board", wait=0.15, server="http://127.0.0.1:5000") is True

    def fail_post(url, body, timeout):
        raise sc.ScreenError("connection refused")

    monkeypatch.setattr(sc, "_request", fail_post)
    with pytest.raises(sc.ScreenError):
        sc.set_screen("board", server="http://127.0.0.1:5000", wait=0.15)
    assert sc.try_set_screen("board", wait=0.15, server="http://127.0.0.1:5000") is False


def test_board_png_rejects_too_small_and_excessive_area(server):
    client = server.app.test_client()
    assert client.get("/board.png?w=100&h=100").status_code == 400
    assert client.get("/board.png?w=8000&h=8000").status_code == 400


def _run_node(script: str) -> dict:
    import shutil
    import subprocess

    node = shutil.which("node")
    if not node:
        pytest.skip("needs node")
    done = subprocess.run(
        [node, "-e", script],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert done.returncode == 0, f"node failed:\nSTDOUT:\n{done.stdout}\nSTDERR:\n{done.stderr}"
    return json.loads(done.stdout)


def test_screen_js_discards_stale_board_response():
    screen_js = (ROOT / "app" / "static" / "screen.js").as_posix()
    script = f"""
const fs = require("fs");
const vm = require("vm");
const code = fs.readFileSync({json.dumps(screen_js)}, "utf8");

function defer() {{
  let resolve, reject;
  const promise = new Promise((res, rej) => {{ resolve = res; reject = rej; }});
  return {{ promise, resolve, reject }};
}}

const els = {{
  screenLayer: {{ hidden: true, className: "", addEventListener() {{}} }},
  boardView: {{ hidden: true }},
  clockView: {{ hidden: true }},
  centreView: {{ hidden: true }},
  probeView: {{ hidden: true }},
  boardImg: {{ src: "", style: {{}} }},
  boardHint: {{ textContent: "", style: {{}}, hidden: false }},
  clock: {{
    width: 0, height: 0, style: {{}},
    getContext: () => ({{ fillStyle: "", fillRect() {{}} }}),
  }},
  clockInfo: {{ textContent: "" }},
}};
const listeners = {{}};
const boardReqs = [];
const revoked = [];
let blobSeq = 0;

const sandbox = {{
  document: {{
    getElementById: (id) => els[id],
    addEventListener: (ev, fn) => {{ (listeners[ev] ||= []).push(fn); }},
    querySelectorAll: () => [],
  }},
  window: {{
    devicePixelRatio: 2,
    addEventListener: (ev, fn) => {{ (listeners[ev] ||= []).push(fn); }},
  }},
  innerWidth: 1000,
  innerHeight: 800,
  fullscreenAsked: true,
  displayMode: () => "fullscreen",
  enterFullscreen: () => {{}},
  showViewport: () => {{}},
  URLSearchParams,
  URL: {{
    createObjectURL: (blob) => `blob:${{blob.id}}`,
    revokeObjectURL: (u) => revoked.push(u),
  }},
  Date: {{ now: () => 12345 }},
  performance: {{ now: () => 1000 }},
  navigator: {{}},
  setTimeout: (fn) => {{ fn(); return 1; }},
  clearTimeout: () => {{}},
  setInterval: () => 1,
  clearInterval: () => {{}},
  requestAnimationFrame: () => 1,
  cancelAnimationFrame: () => {{}},
  fetch: (url) => {{
    if (url.startsWith("/api/screen")) {{
      return Promise.resolve({{
        ok: true,
        status: 200,
        json: () => Promise.resolve({{ mode: "board", version: 1 }}),
      }});
    }}
    if (url.startsWith("/board.png")) {{
      const d = defer();
      const bd = defer();
      boardReqs.push({{ url, d, bd, id: ++blobSeq }});
      return d.promise;
    }}
    throw new Error("unexpected fetch: " + url);
  }},
}};
sandbox.globalThis = sandbox;
vm.runInNewContext(code, sandbox);

(async () => {{
  await new Promise((r) => setImmediate(r));
  // Resize triggers a second board fetch while the first is still in flight.
  sandbox.innerWidth = 1200;
  sandbox.innerHeight = 900;
  for (const fn of listeners.resize || []) fn();
  await new Promise((r) => setImmediate(r));

  const [r1, r2] = boardReqs;
  // Newer request (r2) completes FIRST.
  r2.d.resolve({{
    ok: true, status: 200, headers: {{ get: () => "20.00" }}, blob: () => r2.bd.promise,
  }});
  r2.bd.resolve({{ id: 2 }});
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));

  // Stale request (r1) resolves AFTER r2.
  r1.d.resolve({{
    ok: true, status: 200, headers: {{ get: () => "15.00" }}, blob: () => r1.bd.promise,
  }});
  r1.bd.resolve({{ id: 1 }});
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));

  console.log(JSON.stringify({{
    count: boardReqs.length,
    src: els.boardImg.src,
    width: els.boardImg.style.width,
    height: els.boardImg.style.height,
  }}));
}})();
"""
    res = _run_node(script)
    assert res["count"] == 2
    assert res["src"] == "blob:2"
    assert res["width"] == "1200px" and res["height"] == "900px"


def test_screen_js_confirms_version_only_after_board_ready_and_retries():
    screen_js = (ROOT / "app" / "static" / "screen.js").as_posix()
    script = f"""
const fs = require("fs");
const vm = require("vm");
const code = fs.readFileSync({json.dumps(screen_js)}, "utf8");

function defer() {{
  let resolve, reject;
  const promise = new Promise((res, rej) => {{ resolve = res; reject = rej; }});
  return {{ promise, resolve, reject }};
}}

const els = {{
  screenLayer: {{ hidden: true, className: "", addEventListener() {{}} }},
  boardView: {{ hidden: true }},
  clockView: {{ hidden: true }},
  centreView: {{ hidden: true }},
  probeView: {{ hidden: true }},
  boardImg: {{ src: "", style: {{}} }},
  boardHint: {{ textContent: "", style: {{}}, hidden: false }},
  clock: {{
    width: 0, height: 0, style: {{}},
    getContext: () => ({{ fillStyle: "", fillRect() {{}} }}),
  }},
  clockInfo: {{ textContent: "" }},
}};
let pollFn = null;
const screenPolls = [];
const boardReqs = [];

const sandbox = {{
  document: {{
    getElementById: (id) => els[id], addEventListener() {{}}, querySelectorAll: () => [],
  }},
  window: {{ devicePixelRatio: 2, addEventListener() {{}} }},
  innerWidth: 1000,
  innerHeight: 800,
  fullscreenAsked: true,
  displayMode: () => "fullscreen",
  enterFullscreen: () => {{}},
  showViewport: () => {{}},
  URLSearchParams,
  URL: {{ createObjectURL: (b) => `blob:${{b.id}}`, revokeObjectURL() {{}} }},
  Date: {{ now: () => 12345 }},
  performance: {{ now: () => 1000 }},
  navigator: {{}},
  setTimeout: () => 1,
  clearTimeout: () => {{}},
  setInterval: (fn) => {{ pollFn = fn; return 1; }},
  clearInterval: () => {{}},
  requestAnimationFrame: () => 1,
  cancelAnimationFrame: () => {{}},
  fetch: (url) => {{
    if (url.startsWith("/api/screen")) {{
      const q = new URLSearchParams(url.split("?")[1] || "");
      screenPolls.push({{ shown: Number(q.get("shown")), mode: q.get("mode") }});
      return Promise.resolve({{
        ok: true, status: 200,
        json: () => Promise.resolve({{ mode: "board", version: 1 }}),
      }});
    }}
    if (url.startsWith("/board.png")) {{
      const d = defer();
      boardReqs.push(d);
      return d.promise;
    }}
    throw new Error("unexpected fetch: " + url);
  }},
}};
sandbox.globalThis = sandbox;
vm.runInNewContext(code, sandbox);

const flush = async () => {{
  for (let i = 0; i < 6; i++) await new Promise((r) => setImmediate(r));
}};

(async () => {{
  await flush();
  // Board fetch #1 is pending: a poll now MUST NOT confirm version 1 yet.
  await pollFn();
  await flush();
  const shownWhilePending = screenPolls[screenPolls.length - 1].shown;
  const reqsWhilePending = boardReqs.length;

  // Fail board fetch #1: next poll must still not confirm and must retry.
  boardReqs[0].resolve({{
    ok: false, status: 500, json: () => Promise.resolve({{ message: "boom" }}),
  }});
  await flush();
  await pollFn();
  await flush();
  const shownAfterFail = screenPolls[screenPolls.length - 1].shown;
  const reqsAfterRetry = boardReqs.length;

  // Succeed board fetch #2: next poll MUST confirm version 1.
  boardReqs[1].resolve({{
    ok: true, status: 200,
    headers: {{ get: () => "20.00" }},
    blob: () => Promise.resolve({{ id: 2 }}),
  }});
  await flush();
  await pollFn();
  await flush();
  const shownAfterReady = screenPolls[screenPolls.length - 1];

  console.log(JSON.stringify({{
    shownWhilePending,
    reqsWhilePending,
    shownAfterFail,
    reqsAfterRetry,
    shownAfterReady,
  }}));
}})();
"""
    res = _run_node(script)
    assert res["shownWhilePending"] == -1
    assert res["reqsWhilePending"] == 1
    assert res["shownAfterFail"] == -1
    assert res["reqsAfterRetry"] == 2
    assert res["shownAfterReady"] == {"shown": 1, "mode": "board"}


def test_screen_js_confirms_version_only_after_clock_ready_and_retries():
    screen_js = (ROOT / "app" / "static" / "screen.js").as_posix()
    script = f"""
const fs = require("fs");
const vm = require("vm");
const code = fs.readFileSync({json.dumps(screen_js)}, "utf8");

let drawCalls = 0;
const els = {{
  screenLayer: {{ hidden: true, className: "", addEventListener() {{}} }},
  boardView: {{ hidden: true }},
  clockView: {{ hidden: true }},
  centreView: {{ hidden: true }},
  probeView: {{ hidden: true }},
  boardImg: {{ src: "", style: {{}} }},
  boardHint: {{ textContent: "", style: {{}}, hidden: false }},
  clock: {{
    width: 0, height: 0, style: {{}},
    getContext: () => ({{ fillStyle: "", fillRect: () => {{ drawCalls++; }} }}),
  }},
  clockInfo: {{ textContent: "" }},
}};
let pollFn = null;
const screenPolls = [];
let markerAttempts = 0;

const sandbox = {{
  document: {{
    getElementById: (id) => els[id], addEventListener() {{}}, querySelectorAll: () => [],
  }},
  window: {{ devicePixelRatio: 1, addEventListener() {{}} }},
  innerWidth: 600,
  innerHeight: 400,
  fullscreenAsked: true,
  displayMode: () => "fullscreen",
  enterFullscreen: () => {{}},
  showViewport: () => {{}},
  URLSearchParams,
  URL: {{ createObjectURL: () => "blob:1", revokeObjectURL() {{}} }},
  Date: {{ now: () => 12345 }},
  performance: {{ now: () => 1000 }},
  navigator: {{}},
  setTimeout: () => 1,
  clearTimeout: () => {{}},
  setInterval: (fn, ms) => {{ if (ms === 250) pollFn = fn; return 1; }},
  clearInterval: () => {{}},
  requestAnimationFrame: () => 1,
  cancelAnimationFrame: () => {{}},
  fetch: (url) => {{
    if (url.startsWith("/api/screen")) {{
      const q = new URLSearchParams(url.split("?")[1] || "");
      screenPolls.push({{ shown: Number(q.get("shown")), mode: q.get("mode") }});
      return Promise.resolve({{
        ok: true, status: 200,
        json: () => Promise.resolve({{ mode: "latency", version: 2 }}),
      }});
    }}
    if (url.startsWith("/api/latency_markers")) {{
      markerAttempts++;
      if (markerAttempts === 1) {{
        return Promise.resolve({{
          ok: false, status: 500,
          json: () => Promise.resolve({{ ok: false, message: "needs OpenCV" }}),
        }});
      }}
      const bits = Array.from({{ length: 50 }}, () => [[0, 1], [1, 0]]);
      return Promise.resolve({{
        ok: true, status: 200,
        json: () => Promise.resolve({{ slot_ms: 100, n: 50, bits }}),
      }});
    }}
    if (url.startsWith("/time")) {{
      return Promise.resolve({{
        ok: true, status: 200,
        json: () => Promise.resolve({{ ms: 1764000000150 }}),
      }});
    }}
    throw new Error("unexpected fetch: " + url);
  }},
}};
sandbox.globalThis = sandbox;
vm.runInNewContext(code, sandbox);

const flush = async () => {{
  for (let i = 0; i < 20; i++) await new Promise((r) => setImmediate(r));
}};

(async () => {{
  await flush();
  // First attempt failed: poll must NOT confirm version 2 and must retry.
  await pollFn();
  await flush();
  const shownAfterFail = screenPolls[screenPolls.length - 1].shown;

  // Second attempt succeeded and drew the first marker: next poll MUST confirm version 2.
  await pollFn();
  await flush();
  const shownAfterReady = screenPolls[screenPolls.length - 1];

  console.log(JSON.stringify({{
    markerAttempts,
    drawCalls,
    shownAfterFail,
    shownAfterReady,
  }}));
}})();
"""
    res = _run_node(script)
    assert res["markerAttempts"] == 2
    assert res["drawCalls"] > 0
    assert res["shownAfterFail"] == -1
    assert res["shownAfterReady"] == {"shown": 2, "mode": "latency"}


def test_screen_js_switches_to_centre_and_confirms_immediately():
    screen_js = (ROOT / "app" / "static" / "screen.js").as_posix()
    script = f"""
const fs = require("fs");
const vm = require("vm");
const code = fs.readFileSync({json.dumps(screen_js)}, "utf8");

const els = {{
  screenLayer: {{ hidden: true, className: "", addEventListener() {{}} }},
  boardView: {{ hidden: true }},
  clockView: {{ hidden: true }},
  centreView: {{ hidden: true }},
  probeView: {{ hidden: true }},
  boardImg: {{ src: "", style: {{}} }},
  boardHint: {{ textContent: "", style: {{}}, hidden: false }},
  clock: {{
    width: 0, height: 0, style: {{}},
    getContext: () => ({{ fillStyle: "", fillRect() {{}} }}),
  }},
  clockInfo: {{ textContent: "" }},
}};
let pollFn = null;
const screenPolls = [];
let serverState = {{ mode: "centre", version: 1 }};

const sandbox = {{
  document: {{
    getElementById: (id) => els[id], addEventListener() {{}}, querySelectorAll: () => [],
  }},
  window: {{ devicePixelRatio: 2, addEventListener() {{}} }},
  innerWidth: 1180,
  innerHeight: 820,
  fullscreenAsked: true,
  displayMode: () => "fullscreen",
  enterFullscreen: () => {{}},
  showViewport: () => {{}},
  URLSearchParams,
  URL: {{ createObjectURL: () => "blob:1", revokeObjectURL() {{}} }},
  Date: {{ now: () => 12345 }},
  performance: {{ now: () => 1000 }},
  navigator: {{}},
  setTimeout: () => 1,
  clearTimeout: () => {{}},
  setInterval: (fn, ms) => {{ if (ms === 250) pollFn = fn; return 1; }},
  clearInterval: () => {{}},
  requestAnimationFrame: () => 1,
  cancelAnimationFrame: () => {{}},
  fetch: (url) => {{
    if (url.startsWith("/api/screen")) {{
      const q = new URLSearchParams(url.split("?")[1] || "");
      screenPolls.push({{ shown: Number(q.get("shown")), mode: q.get("mode") }});
      return Promise.resolve({{
        ok: true, status: 200,
        json: () => Promise.resolve(serverState),
      }});
    }}
    throw new Error("unexpected fetch: " + url);
  }},
}};
sandbox.globalThis = sandbox;
vm.runInNewContext(code, sandbox);

const flush = async () => {{
  for (let i = 0; i < 6; i++) await new Promise((r) => setImmediate(r));
}};

(async () => {{
  await flush();
  const inCentre = {{
    layerHidden: els.screenLayer.hidden,
    layerClass: els.screenLayer.className,
    boardHidden: els.boardView.hidden,
    clockHidden: els.clockView.hidden,
    centreHidden: els.centreView.hidden,
    currentMode: sandbox.window.currentScreenMode(),
  }};

  await pollFn();
  await flush();
  const confirmedCentre = screenPolls[screenPolls.length - 1];

  serverState = {{ mode: "app", version: 2 }};
  await pollFn();
  await flush();
  const backInApp = {{
    layerHidden: els.screenLayer.hidden,
    centreHidden: els.centreView.hidden,
    currentMode: sandbox.window.currentScreenMode(),
  }};
  await pollFn();
  await flush();
  const confirmedApp = screenPolls[screenPolls.length - 1];

  console.log(JSON.stringify({{ inCentre, confirmedCentre, backInApp, confirmedApp }}));
}})();
"""
    res = _run_node(script)
    assert res["inCentre"] == {
        "layerHidden": False,
        "layerClass": "centre",
        "boardHidden": True,
        "clockHidden": True,
        "centreHidden": False,
        "currentMode": "centre",
    }
    assert res["confirmedCentre"] == {"shown": 1, "mode": "centre"}
    assert res["backInApp"] == {
        "layerHidden": True,
        "centreHidden": True,
        "currentMode": "app",
    }
    assert res["confirmedApp"] == {"shown": 2, "mode": "app"}


# -- "probe" mode: the calm height-calibration screen (scripts/tablet_probe.py) ------------------


def test_probe_mode_records_taps_like_app_mode(server):
    client = server.app.test_client()
    client.post("/api/screen", json={"mode": "probe"})
    trial = client.post("/api/next").get_json()
    tap = {"trial_id": trial["trial_id"], "touch": {"x": 0.5, "y": 0.5}}
    assert client.post("/api/tap", json=tap).status_code == 200
    # Still one tap per trial: a bounce on the glass is not a second contact.
    assert client.post("/api/tap", json=tap).status_code == 409
    rows = client.get("/api/taps").get_json()
    assert [r["trial_id"] for r in rows] == [str(trial["trial_id"])]
    # Leaving for a mode that takes no taps still refuses them.
    client.post("/api/screen", json={"mode": "blank"})
    later = client.post("/api/next").get_json()
    refused = client.post("/api/tap", json={**tap, "trial_id": later["trial_id"]})
    assert refused.status_code == 423


def test_page_reports_whether_it_sends_touches(server):
    client = server.app.test_client()
    client.post("/api/screen", json={"mode": "probe"})
    # A page loaded before probe mode existed sends no `touch`: it must read as False.
    client.get("/api/screen?shown=1&mode=probe&display=fullscreen&w=1180&h=820")
    assert client.get("/api/screen").get_json()["shown"]["touch"] is False
    client.get("/api/screen?shown=1&mode=probe&display=fullscreen&w=1180&h=820&touch=1")
    shown = client.get("/api/screen").get_json()["shown"]
    assert shown["touch"] is True and shown["mode"] == "probe"
    client.get("/api/screen?shown=1&mode=blank&display=fullscreen&w=1180&h=820&touch=0")
    assert client.get("/api/screen").get_json()["shown"]["touch"] is False


def test_shell_page_has_a_static_probe_screen(server):
    page = server.app.test_client().get("/").get_data(as_text=True)
    # Black and silent: the probe view has no text; touches on it are red dots.
    assert '<div id="probeView" hidden></div>' in page
    assert "#screenLayer.probe { background: #000; }" in page
    assert "#screenLayer.probe .touch" in page and "#ff2b2b" in page
    assert "#screenLayer.probe" in page
    # The page decides by screen.js's list of touch modes, not by "app" alone.
    assert "window.screenTakesTouches" in page


class _LiveServer:
    """The Flask app on a free port, plus an optional fake tablet page polling /api/screen."""

    def __init__(self, server):
        from werkzeug.serving import make_server

        self.http = make_server("127.0.0.1", 0, server.app, threaded=True)
        self.url = f"http://127.0.0.1:{self.http.server_port}"
        self.stop = threading.Event()
        self.threads = [threading.Thread(target=self.http.serve_forever, daemon=True)]
        self.threads[0].start()

    def page(self, touch_param):
        """A tablet page that shows whatever mode the server asks for, like screen.js."""
        import urllib.request

        def loop():
            shown, mode = -1, "app"
            while not self.stop.is_set():
                query = f"shown={shown}&mode={mode}&display=fullscreen&w=1180&h=820{touch_param}"
                with urllib.request.urlopen(f"{self.url}/api/screen?{query}", timeout=2) as reply:
                    state = json.loads(reply.read())
                shown, mode = state["version"], state["mode"]
                time.sleep(0.02)

        thread = threading.Thread(target=loop, daemon=True)
        thread.start()
        self.threads.append(thread)

    def close(self):
        self.stop.set()
        for thread in self.threads[1:]:
            thread.join(timeout=3)
        self.http.shutdown()


def test_show_probe_screen_needs_a_page_that_confirms_touches(server, capsys):
    from benelux_hack.screen import get_screen, show_probe_screen

    # Nobody polls (iPad asleep, page closed): not confirmed, so back to the app screen.
    live = _LiveServer(server)
    try:
        assert show_probe_screen(live.url, wait=0.3) is False
        assert get_screen(live.url)["mode"] == "app"
    finally:
        live.close()
    assert "Staying on the app" in capsys.readouterr().err


def test_show_probe_screen_refuses_a_page_that_was_not_reloaded(server):
    from benelux_hack.screen import get_screen, show_probe_screen

    # An old page confirms "probe" but would drop every touch there: never probe on it.
    live = _LiveServer(server)
    live.page(touch_param="")
    try:
        assert show_probe_screen(live.url, wait=2.0) is False
        assert get_screen(live.url)["mode"] == "app"
    finally:
        live.close()


def test_show_probe_screen_and_app_touches_work_together(server):
    """The whole chain on the probe screen: switch, one trial per pass, touch seen, no stale."""
    import urllib.request

    from benelux_hack.bench_app import AppClient
    from benelux_hack.screen import get_screen, show_probe_screen
    from benelux_hack.tablet_probe import AppTouches

    live = _LiveServer(server)
    live.page(touch_param="&touch=1")

    def page_tap(trial_id, x, y):
        body = json.dumps({"trial_id": trial_id, "touch": {"x": x, "y": y}}).encode()
        request = urllib.request.Request(
            f"{live.url}/api/tap", data=body, headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(request, timeout=2) as reply:
            return json.loads(reply.read())

    try:
        assert show_probe_screen(live.url, wait=2.0) is True
        assert get_screen(live.url)["mode"] == "probe"
        touches = AppTouches(AppClient(live.url))
        first, run_id = touches.begin()
        assert touches.poll() == []
        page_tap(first, 0.25, 0.75)
        (touch,) = touches.poll()
        assert touch.trial_id == first and touch.point == (0.25, 0.75) and touch.run_id == run_id
        # Next pass: the earlier touch is never reported again as contact for the new trial.
        second, _ = touches.begin()
        assert second == first + 1 and touches.poll() == []
        page_tap(second, 0.5, 0.5)
        assert [t.trial_id for t in touches.poll()] == [second]
    finally:
        live.close()


def test_ipad_screen_cli_accepts_probe(server, capsys):
    from benelux_hack.screen import get_screen

    spec = importlib.util.spec_from_file_location("ipad_screen_cli_probe", CLI)
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    live = _LiveServer(server)
    try:
        assert cli.main(["probe", "--server", live.url, "--wait", "0"]) == 0
        assert get_screen(live.url)["mode"] == "probe"
    finally:
        live.close()


def test_screen_js_probe_mode_shows_a_static_screen_and_forwards_touches():
    screen_js = (ROOT / "app" / "static" / "screen.js").as_posix()
    script = f"""
const fs = require("fs");
const vm = require("vm");
const code = fs.readFileSync({json.dumps(screen_js)}, "utf8");

const layerListeners = {{}};
const els = {{
  screenLayer: {{
    hidden: true, className: "",
    addEventListener: (ev, fn) => {{ (layerListeners[ev] ||= []).push(fn); }},
  }},
  boardView: {{ hidden: true }},
  clockView: {{ hidden: true }},
  centreView: {{ hidden: true }},
  probeView: {{ hidden: true }},
  boardImg: {{ src: "", style: {{}} }},
  boardHint: {{ textContent: "", style: {{}}, hidden: false }},
  clock: {{ width: 0, height: 0, style: {{}}, getContext: () => ({{ fillRect() {{}} }}) }},
  clockInfo: {{ textContent: "" }},
}};
let pollFn = null;
const screenPolls = [];
const forwarded = [];
let removedDots = 0;
let serverState = {{ mode: "probe", version: 1 }};

const sandbox = {{
  document: {{
    getElementById: (id) => els[id], addEventListener() {{}},
    querySelectorAll: () => [{{ remove: () => {{ removedDots += 1; }} }}],
  }},
  window: {{ devicePixelRatio: 2, addEventListener() {{}} }},
  innerWidth: 1180,
  innerHeight: 820,
  fullscreenAsked: true,
  displayMode: () => "fullscreen",
  enterFullscreen: () => {{}},
  showViewport: () => {{}},
  onTouch: (ev) => forwarded.push(ev.id),
  URLSearchParams,
  URL: {{ createObjectURL: () => "blob:1", revokeObjectURL() {{}} }},
  Date: {{ now: () => 12345 }},
  performance: {{ now: () => 1000 }},
  navigator: {{}},
  setTimeout: () => 1,
  clearTimeout: () => {{}},
  setInterval: (fn, ms) => {{ if (ms === 250) pollFn = fn; return 1; }},
  clearInterval: () => {{}},
  requestAnimationFrame: () => 1,
  cancelAnimationFrame: () => {{}},
  fetch: (url) => {{
    if (url.startsWith("/api/screen")) {{
      const q = new URLSearchParams(url.split("?")[1] || "");
      screenPolls.push(
        {{ shown: Number(q.get("shown")), mode: q.get("mode"), touch: q.get("touch") }});
      return Promise.resolve(
        {{ ok: true, status: 200, json: () => Promise.resolve(serverState) }});
    }}
    throw new Error("unexpected fetch: " + url);
  }},
}};
sandbox.globalThis = sandbox;
vm.runInNewContext(code, sandbox);

const flush = async () => {{
  for (let i = 0; i < 6; i++) await new Promise((r) => setImmediate(r));
}};
const touchLayer = (id) => (layerListeners.pointerdown || []).forEach((fn) => fn({{ id }}));

(async () => {{
  await flush();
  const firstPoll = screenPolls[0];
  const inProbe = {{
    layerHidden: els.screenLayer.hidden,
    layerClass: els.screenLayer.className,
    probeHidden: els.probeView.hidden,
    centreHidden: els.centreView.hidden,
    takesTouches: sandbox.window.screenTakesTouches(),
  }};
  touchLayer("stylus-on-probe-screen");
  await pollFn();
  await flush();
  const confirmedProbe = screenPolls[screenPolls.length - 1];

  serverState = {{ mode: "centre", version: 2 }};
  await pollFn();
  await flush();
  touchLayer("finger-on-centre-screen");
  await pollFn();
  await flush();
  const inCentre = {{
    probeHidden: els.probeView.hidden,
    takesTouches: sandbox.window.screenTakesTouches(),
    poll: screenPolls[screenPolls.length - 1],
  }};

  serverState = {{ mode: "app", version: 3 }};
  await pollFn();
  await flush();
  const backInApp = {{
    layerHidden: els.screenLayer.hidden,
    probeHidden: els.probeView.hidden,
    takesTouches: sandbox.window.screenTakesTouches(),
  }};
  console.log(JSON.stringify(
    {{ firstPoll, inProbe, confirmedProbe, inCentre, backInApp, forwarded, removedDots }}));
}})();
"""
    res = _run_node(script)
    assert res["firstPoll"] == {"shown": -1, "mode": "app", "touch": "1"}
    assert res["inProbe"] == {
        "layerHidden": False,
        "layerClass": "probe",
        "probeHidden": False,
        "centreHidden": True,
        "takesTouches": True,
    }
    assert res["confirmedProbe"] == {"shown": 1, "mode": "probe", "touch": "1"}
    assert res["inCentre"] == {
        "probeHidden": True,
        "takesTouches": False,
        "poll": {"shown": 2, "mode": "centre", "touch": "0"},
    }
    assert res["backInApp"] == {"layerHidden": True, "probeHidden": True, "takesTouches": True}
    # Only the touch on the probe screen went to the app's onTouch().
    assert res["forwarded"] == ["stylus-on-probe-screen"]
    assert res["removedDots"] == 3  # old red dots are cleared on every screen switch


# -- calibration steps on the probe screen (app/API.md) ------------------------------------------


def _calib(step, steps=5, kind="height", **extra):
    return {"kind": kind, "step": step, "steps": steps, **extra}


def test_probe_screen_shows_calibration_steps_and_their_touches(server):
    client = server.app.test_client()
    marker = {"x": 0.28, "y": 0.88}
    reply = client.post("/api/screen", json={"mode": "probe", "calib": _calib(1, marker=marker)})
    state = reply.get_json()
    assert reply.status_code == 200 and state["mode"] == "probe" and state["version"] == 1
    assert state["calib"]["step"] == 1 and state["calib"]["marker"] == marker
    assert state["calib"]["points"] == []
    assert state["calib"]["mm_per_px"] == pytest.approx(25.4 / 264, abs=1e-6)

    # A touch for this step is saved as usual AND drawn for the step (the latest one per step).
    trial = client.post("/api/next").get_json()
    tap = {"trial_id": trial["trial_id"], "touch": {"x": 0.3, "y": 0.87}}
    assert client.post("/api/tap", json=tap).status_code == 200
    (point,) = client.get("/api/screen").get_json()["calib"]["points"]
    assert point == {"step": 1, "marker": marker, "touch": {"x": 0.3, "y": 0.87}}
    second = client.post("/api/next").get_json()
    client.post("/api/tap", json={"trial_id": second["trial_id"], "touch": {"x": 0.29, "y": 0.88}})
    (point,) = client.get("/api/screen").get_json()["calib"]["points"]
    assert point["touch"] == {"x": 0.29, "y": 0.88}
    assert len(client.get("/api/taps").get_json()) == 2  # both still saved as taps

    # The next step: only the calib info changes (no screen switch, no re-confirm), and the
    # earlier touches stay so the page can draw them faded.
    before = client.get("/api/screen").get_json()
    reply = client.post("/api/screen", json={"calib": _calib(2)})
    after = reply.get_json()
    assert reply.status_code == 200 and "ignored" not in after
    assert after["version"] == before["version"] == 1
    assert after["calib_version"] > before["calib_version"]
    assert after["calib"]["step"] == 2 and after["calib"]["marker"] is None
    assert [p["step"] for p in after["calib"]["points"]] == [1]

    # Step 1 again (a new run) or another calibration starts a fresh picture...
    for fresh in (_calib(1), _calib(2, steps=4, kind="corners")):
        client.post("/api/screen", json={"calib": _calib(3)})
        third = client.post("/api/next").get_json()
        client.post("/api/tap", json={"trial_id": third["trial_id"], "touch": {"x": 0.5, "y": 0.5}})
        assert client.get("/api/screen").get_json()["calib"]["points"]
        assert client.post("/api/screen", json={"calib": fresh}).get_json()["calib"]["points"] == []
    # ...and so does any screen switch; {"calib": null} clears it.
    client.post("/api/screen", json={"calib": _calib(1)})
    assert client.post("/api/screen", json={"calib": None}).get_json()["calib"] is None
    client.post("/api/screen", json={"calib": _calib(1)})
    assert client.post("/api/screen", json={"mode": "probe"}).get_json()["calib"] is None
    assert client.post("/api/screen", json={"mode": "app"}).get_json()["calib"] is None


def test_calib_info_is_ignored_outside_the_probe_screen(server):
    client = server.app.test_client()
    for mode in ("app", "board"):
        client.post("/api/screen", json={"mode": mode})
        before = client.get("/api/screen").get_json()
        reply = client.post("/api/screen", json={"calib": _calib(1)})
        body = reply.get_json()
        assert reply.status_code == 200 and body["ok"] is True and body["ignored"] is True
        assert body["calib"] is None and body["version"] == before["version"]
        assert body["calib_version"] == before["calib_version"]
    # Sending calib with another mode is a mistake in the script: refused, nothing changes.
    reply = client.post("/api/screen", json={"mode": "centre", "calib": _calib(1)})
    assert reply.status_code == 400 and client.get("/api/screen").get_json()["mode"] == "board"
    # Taps on the app screen never become calibration points.
    client.post("/api/screen", json={"mode": "app"})
    trial = client.post("/api/next").get_json()
    client.post("/api/tap", json={"trial_id": trial["trial_id"], "touch": {"x": 0.5, "y": 0.5}})
    assert client.get("/api/screen").get_json()["calib"] is None


@pytest.mark.parametrize(
    "calib",
    [
        "step 2",
        [1, 5],
        {"step": 1, "steps": 5},  # no kind
        _calib(1, kind="tilt"),
        _calib(0),
        _calib(6),
        _calib(1, steps=0),
        _calib(1, steps=21),
        _calib(True),
        _calib(1.0),
        _calib("1"),
        _calib(1, marker={"x": 0.5}),
        _calib(1, marker={"x": 0.5, "y": 0.5, "z": 1}),
        _calib(1, marker={"x": 1.2, "y": 0.5}),
        _calib(1, marker={"x": -0.1, "y": 0.5}),
        _calib(1, marker={"x": "0.5", "y": 0.5}),
        _calib(1, marker={"x": True, "y": 0.5}),
        _calib(1, marker=[0.5, 0.5]),
        _calib(1, label="x" * 61),
        _calib(1, hint="x" * 141),
        _calib(1, title="line\nbreak"),
        _calib(1, title=5),
        _calib(1, colour="red"),
    ],
)
def test_calib_info_is_checked_strictly(server, calib):
    client = server.app.test_client()
    client.post("/api/screen", json={"mode": "probe", "calib": _calib(1)})
    before = client.get("/api/screen").get_json()
    for body in ({"calib": calib}, {"mode": "probe", "calib": calib}):
        reply = client.post("/api/screen", json=body)
        assert reply.status_code == 400 and reply.get_json()["ok"] is False
    assert client.get("/api/screen").get_json() == before


def test_marker_nan_and_inf_are_refused(server):
    client = server.app.test_client()
    client.post("/api/screen", json={"mode": "probe"})
    for bad in ("NaN", "Infinity"):
        data = '{"calib": {"kind": "height", "step": 1, "steps": 5, "marker": {"x": %s, "y": 0.5}}}'
        reply = client.post(
            "/api/screen", data=data % bad, headers={"Content-Type": "application/json"}
        )
        assert reply.status_code == 400
    assert client.get("/api/screen").get_json()["calib"] is None


def test_calib_texts_are_kept_and_a_bad_tablet_ppi_gives_pixels(server, monkeypatch):
    client = server.app.test_client()
    words = {"title": " Height check ", "label": "Height calibration — point 2 of 5", "hint": ""}
    state = client.post(
        "/api/screen", json={"mode": "probe", "calib": _calib(2, **words)}
    ).get_json()
    assert state["calib"]["title"] == "Height check"
    assert state["calib"]["label"] == "Height calibration — point 2 of 5"
    assert state["calib"]["hint"] is None
    monkeypatch.setenv("TABLET_PPI", "lots")
    assert client.get("/api/screen").get_json()["calib"]["mm_per_px"] is None


def test_shell_page_has_the_calibration_view(server):
    page = server.app.test_client().get("/").get_data(as_text=True)
    assert '<div id="calibView" hidden><svg id="calibSvg" aria-hidden="true"></svg></div>' in page
    assert "#screenLayer.calib .touch" in page  # one touch dot only: the one the server drew


def test_show_calibration_step_helper_never_raises(server, capsys):
    from benelux_hack import screen
    from benelux_hack.screen import get_screen, show_calibration_step

    live = _LiveServer(server)
    try:
        # The tablet shows the app: the step is ignored (False), nothing changes, no warning.
        assert show_calibration_step("corners", 1, 4, (0.04, 0.06), server=live.url) is False
        assert get_screen(live.url)["calib"] is None
        screen.set_screen("probe", server=live.url)
        assert show_calibration_step("corners", 1, 4, (0.04, 0.06), server=live.url) is True
        calib = get_screen(live.url)["calib"]
        assert calib["kind"] == "corners" and calib["marker"] == {"x": 0.04, "y": 0.06}
        # A point off the screen (or not a number) is simply not marked.
        for bad in ((1.4, 0.5), (float("nan"), 0.5), ("left", "top"), (0.5,)):
            assert show_calibration_step("height", 2, 5, bad, server=live.url) is True
            assert get_screen(live.url)["calib"]["marker"] is None
        # Refused by the server (bad step): False and a warning, never an exception.
        assert show_calibration_step("height", 9, 5, server=live.url) is False
    finally:
        live.close()
    assert "calibration screen not updated" in capsys.readouterr().err
    # Server gone: False again, with at most one warning per server.
    gone = live.url
    screen._calib_warned.discard(gone)
    assert show_calibration_step("height", 1, 5, server=gone, timeout=0.5) is False
    assert show_calibration_step("height", 2, 5, server=gone, timeout=0.5) is False
    assert capsys.readouterr().err.count("calibration screen not updated") == 1


def test_screen_js_draws_the_calibration_targets_without_a_screen_switch():
    import re

    screen_js = (ROOT / "app" / "static" / "screen.js").as_posix()
    script = f"""
const fs = require("fs");
const vm = require("vm");
const code = fs.readFileSync({json.dumps(screen_js)}, "utf8");

const el = (extra) => Object.assign({{ hidden: true, textContent: "", innerHTML: "", style: {{}},
  attrs: {{}}, setAttribute(k, v) {{ this.attrs[k] = v; }} }}, extra || {{}});
const els = {{
  screenLayer: el({{ addEventListener() {{}}, className: "" }}),
  boardView: el(), clockView: el(), centreView: el(), probeView: el(),
  calibView: el(), calibSvg: el(),
}};
let pollFn = null;
let removedDots = 0;
const plan = [{{ x: 0.25, y: 0.25 }}, {{ x: 0.75, y: 0.25 }}, {{ x: 0.75, y: 0.75 }},
              {{ x: 0.25, y: 0.75 }}];
let serverState = {{ mode: "probe", version: 1, calib_version: 1, calib: {{
  kind: "corners", step: 2, steps: 4, targets: plan, approx: false, marker: plan[1],
  mm_per_px: 0.1, title: "<b>T</b>",
  points: [{{ step: 1, marker: plan[0], touch: {{ x: 0.26, y: 0.25 }} }}] }} }};
const sandbox = {{
  document: {{ getElementById: (id) => els[id], addEventListener() {{}},
    querySelectorAll: () => [{{ remove: () => {{ removedDots += 1; }} }}] }},
  window: {{ devicePixelRatio: 2, addEventListener() {{}} }},
  innerWidth: 1000, innerHeight: 800, fullscreenAsked: true,
  displayMode: () => "fullscreen", enterFullscreen() {{}}, showViewport() {{}}, onTouch() {{}},
  URLSearchParams, navigator: {{}}, performance: {{ now: () => 0 }}, Date: {{ now: () => 0 }},
  setTimeout: () => 1, clearTimeout() {{}}, clearInterval() {{}},
  setInterval: (fn, ms) => {{ if (ms === 250) pollFn = fn; return 1; }},
  requestAnimationFrame: () => 1, cancelAnimationFrame() {{}},
  fetch: () => Promise.resolve({{ ok: true, json: () => Promise.resolve(serverState) }}),
}};
sandbox.globalThis = sandbox;
vm.runInNewContext(code, sandbox);
const flush = async () => {{
  for (let i = 0; i < 6; i++) await new Promise((r) => setImmediate(r));
}};
const look = () => ({{
  layerClass: els.screenLayer.className, probeHidden: els.probeView.hidden,
  calibHidden: els.calibView.hidden, svg: els.calibSvg.innerHTML,
  viewBox: els.calibSvg.attrs.viewBox, removedDots,
}});
(async () => {{
  await flush();
  const first = look();
  // The arm touches corners 2 to 4: same version, new calib_version -> only the drawing.
  const touches = [{{ x: 0.76, y: 0.25 }}, {{ x: 0.75, y: 0.76 }}, {{ x: 0.24, y: 0.75 }}];
  serverState = {{ ...serverState, calib_version: 2, calib: {{ ...serverState.calib, step: 4,
    marker: plan[3], points: [...serverState.calib.points,
      ...touches.map((t, i) => ({{ step: i + 2, marker: plan[i + 1], touch: t }}))] }} }};
  await pollFn(); await flush();
  const done = look();
  // An older server: no calib at all -> the plain black probe screen.
  serverState = {{ mode: "probe", version: 2 }};
  await pollFn(); await flush();
  const plain = look();
  console.log(JSON.stringify({{ first, done, plain }}));
}})();
"""
    res = _run_node(script)
    first, done, plain = res["first"], res["done"], res["plain"]
    assert first["layerClass"] == "probe calib"
    assert first["probeHidden"] is True and first["calibHidden"] is False
    assert first["viewBox"] == "0 0 1000 800"
    svg = first["svg"]
    # The whole plan from the start, white only: two rings each; one active, one done, two next.
    assert svg.count('r="22"') == 4 and svg.count('r="10"') == 4
    assert svg.count("target active breathe") == 1 and svg.count("target done") == 1
    assert svg.count("target next") == 2
    # One red dot per touch, and nothing else in colour, no text, no grid, no lines to targets.
    assert svg.count('class="hit"') == 1 and svg.count("#ff2b2b") == 1
    assert "<text" not in svg and "<path" not in svg and "<b>" not in svg
    assert "crispEdges" not in svg
    colours = set(re.findall(r'(?:stroke|fill)="(#[0-9a-fA-F]+)"', svg))
    assert colours == {"#fff", "#ff2b2b"}
    # All 4 touched: 4 done targets and 4 red dots, drawn without clearing the layer.
    assert done["svg"].count("target done") == 4 and done["svg"].count('class="hit"') == 4
    assert "breathe" not in done["svg"] and done["removedDots"] == first["removedDots"]
    assert plain["layerClass"] == "probe"
    assert plain["probeHidden"] is False and plain["calibHidden"] is True


def test_calib_targets_are_the_whole_plan(server):
    client = server.app.test_client()
    plan = [{"x": 0.1, "y": 0.1}, {"x": 0.9, "y": 0.1}, {"x": 0.9, "y": 0.9}, {"x": 0.1, "y": 0.9}]
    body = {"mode": "probe", "calib": _calib(1, steps=4, kind="corners", targets=plan)}
    state = client.post("/api/screen", json=body).get_json()["calib"]
    assert state["targets"] == plan and state["approx"] is False
    assert state["marker"] == plan[0]  # this step's spot comes from the plan
    trial = client.post("/api/next").get_json()
    client.post("/api/tap", json={"trial_id": trial["trial_id"], "touch": {"x": 0.11, "y": 0.1}})
    state = client.post(
        "/api/screen", json={"calib": _calib(2, steps=4, kind="corners", targets=plan)}
    ).get_json()["calib"]
    assert state["marker"] == plan[1] and [p["marker"] for p in state["points"]] == [plan[0]]
    # Another plan is another calibration: a fresh picture.
    moved = [{"x": p["x"], "y": 0.5} for p in plan]
    fresh = {"calib": _calib(3, steps=4, kind="corners", targets=moved, approx=True)}
    state = client.post("/api/screen", json=fresh).get_json()["calib"]
    assert state["points"] == [] and state["approx"] is True


@pytest.mark.parametrize(
    "calib",
    [
        _calib(1, steps=2, targets=[{"x": 0.5, "y": 0.5}]),  # one spot per step
        _calib(1, steps=11, targets=[{"x": 0.5, "y": 0.5}] * 11),  # at most 10 targets
        _calib(1, steps=2, targets=[{"x": 0.5, "y": 0.5}, {"x": 1.5, "y": 0.5}]),
        _calib(1, steps=1, targets=[[0.5, 0.5]]),
        _calib(1, steps=1, targets={"x": 0.5, "y": 0.5}),
        _calib(1, approx="yes"),
        _calib(1, approx=1),
    ],
)
def test_calib_targets_are_checked_strictly(server, calib):
    client = server.app.test_client()
    client.post("/api/screen", json={"mode": "probe"})
    reply = client.post("/api/screen", json={"calib": calib})
    assert reply.status_code == 400 and client.get("/api/screen").get_json()["calib"] is None


def test_show_calibration_step_sends_the_plan(server):
    from benelux_hack.screen import get_screen, set_screen, show_calibration_step

    live = _LiveServer(server)
    try:
        set_screen("probe", server=live.url)
        plan = [(0.1, 0.1), (0.9, 0.1), (0.9, 0.9)]
        assert show_calibration_step("height", 2, 3, targets=plan, approx=True, server=live.url)
        calib = get_screen(live.url)["calib"]
        assert calib["targets"] == [{"x": x, "y": y} for x, y in plan] and calib["approx"]
        assert calib["marker"] == {"x": 0.9, "y": 0.1}
        # A plan with a spot off the screen (or the wrong length) is not sent: no targets.
        for bad in ([(0.1, 0.1), (1.2, 0.1), (0.9, 0.9)], [(0.1, 0.1)]):
            assert show_calibration_step("height", 2, 3, targets=bad, server=live.url)
            assert get_screen(live.url)["calib"]["targets"] is None
    finally:
        live.close()


def test_post_screen_rejects_non_object_and_malformed_json_with_400(server):
    client = server.app.test_client()
    for raw_body, content_type in (
        (b"[1]", "application/json"),
        (b'"board"', "application/json"),
        (b"123", "application/json"),
        (b"{bad", "application/json"),
        (b"\xff\xfe", "application/json"),
        (b"not json", "text/plain"),
    ):
        reply = client.post("/api/screen", data=raw_body, content_type=content_type)
        assert reply.status_code == 400, (raw_body, content_type)
        assert reply.get_json()["ok"] is False
    state = client.get("/api/screen").get_json()
    assert state["mode"] == "app" and state["version"] == 0


def test_get_screen_validates_shown_params_and_rejects_nonfinite_css_px(server):
    client = server.app.test_client()
    client.post("/api/screen", json={"mode": "board"})
    ok = client.get("/api/screen?shown=1&mode=board&display=fullscreen&w=1180&h=820")
    assert ok.status_code == 200

    bad_queries = (
        "shown=2&mode=board&display=fullscreen&w=nan&h=820",
        "shown=2&mode=board&display=fullscreen&w=1180&h=inf",
        "shown=2&mode=board&display=fullscreen&w=-10&h=820",
        "shown=2&mode=board&display=fullscreen&w=0&h=820",
        "shown=2&mode=board&display=fullscreen&w=abc&h=820",
        "shown=abc&mode=board&display=fullscreen&w=1180&h=820",
        "shown=-2&mode=board&display=fullscreen&w=1180&h=820",
        "shown=10000000000&mode=board&display=fullscreen&w=1180&h=820",
        "shown=2&mode=disco&display=fullscreen&w=1180&h=820",
        "shown=2&mode=board&display=popup&w=1180&h=820",
    )
    for query in bad_queries:
        res = client.get(f"/api/screen?{query}")
        assert res.status_code == 400, query
        assert res.get_json()["ok"] is False

    # Previous valid `shown` state must remain intact and strictly JSON-serializable.
    shown = client.get("/api/screen").get_json()["shown"]
    assert shown["version"] == 1
    assert shown["mode"] == "board"
    assert shown["css_px"] == [1180, 820]

    # Omitting w/h with valid shown=-1 is still accepted.
    init_res = client.get("/api/screen?shown=-1&mode=app&display=browser")
    assert init_res.status_code == 200
    assert init_res.get_json()["shown"]["css_px"] == [None, None]


def test_get_latency_markers_initializes_once_under_concurrency(server, monkeypatch):
    import benelux_hack.latency as latency_mod

    started = threading.Event()
    release = threading.Event()
    calls = 0
    calls_lock = threading.Lock()

    def slow_marker_bits(_dictionary):
        nonlocal calls
        with calls_lock:
            calls += 1
        started.set()
        release.wait(timeout=2.0)
        return [[[0, 1], [1, 0]]]

    monkeypatch.setattr(latency_mod, "marker_bits", slow_marker_bits)

    replies: list[tuple[int, dict]] = []
    replies_lock = threading.Lock()

    def fetch():
        with server.app.test_client() as c:
            r = c.get("/api/latency_markers")
            with replies_lock:
                replies.append((r.status_code, r.get_json()))

    t1 = threading.Thread(target=fetch)
    t2 = threading.Thread(target=fetch)
    t1.start()
    assert started.wait(timeout=2.0)
    t2.start()
    time.sleep(0.05)
    release.set()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)

    assert len(replies) == 2
    assert all(code == 200 for code, _ in replies)
    assert replies[0][1] == replies[1][1]
    assert calls == 1
