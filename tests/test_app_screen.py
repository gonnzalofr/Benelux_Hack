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
    assert state["modes"] == ["app", "board", "latency", "blank", "centre"]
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
  document: {{ getElementById: (id) => els[id], addEventListener() {{}} }},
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
  document: {{ getElementById: (id) => els[id], addEventListener() {{}} }},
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
  document: {{ getElementById: (id) => els[id], addEventListener() {{}} }},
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
