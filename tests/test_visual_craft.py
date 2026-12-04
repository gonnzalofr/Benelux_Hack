"""Behavioral & visual-craft tests for offline demo web surfaces.

Covers `chart/index.html`, `viz/camera_view.html`, `scripts/sim_bench_view.py`, and
`scripts/latency_page.py` without touching PR #59 files (`app/*`).
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = REPO_ROOT / "scripts"


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(f"vc_{name}", SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[f"vc_{name}"] = module
    spec.loader.exec_module(module)
    return module


def _extract_script(html: str, label: str) -> str:
    match = re.search(r"<script[^>]*>(.*?)</script>", html, re.S)
    assert match, f"no inline <script> found in {label}"
    return match.group(1)


def _node_or_skip() -> str:
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    return node


def _surface_pages() -> list[tuple[str, str]]:
    sim_view = _load_script("sim_bench_view")
    latency_page = _load_script("latency_page")
    latency_html = (
        latency_page.PAGE.replace("__SLOT__", "100")
        .replace("__N__", "50")
        .replace("__BITS__", json.dumps([[[0, 1], [1, 0]]] * 50))
    )
    return [
        ("chart/index.html", (REPO_ROOT / "chart" / "index.html").read_text(encoding="utf-8")),
        (
            "viz/camera_view.html",
            (REPO_ROOT / "viz" / "camera_view.html").read_text(encoding="utf-8"),
        ),
        ("scripts/sim_bench_view.py", sim_view.PAGE_HTML),
        ("scripts/latency_page.py", latency_html),
    ]


def test_visual_surfaces_are_offline_safe_and_pass_node_check():
    node = _node_or_skip()
    external_asset = re.compile(
        r"""(?:<link\b[^>]*href\s*=\s*["']https?://|<script\b[^>]*src\s*=\s*["']https?://|@import\s+(?:url\()?["']?https?://)""",
        re.I,
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        for idx, (name, html) in enumerate(_surface_pages()):
            assert not external_asset.search(html), f"external CDN asset found in {name}"
            script = _extract_script(html, name)
            js_path = Path(tmpdir) / f"surface_{idx}.js"
            js_path.write_text(script, encoding="utf-8")
            proc = subprocess.run(
                [node, "--check", str(js_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode == 0, f"node --check failed for {name}: {proc.stderr}"


def test_chart_bump_recovery_phases_viewport_clamp_keyboard_and_a11y():
    node = _node_or_skip()
    html = (REPO_ROOT / "chart" / "index.html").read_text(encoding="utf-8")
    script = _extract_script(html, "chart/index.html")

    # Accessible landmarks, focus-visible, tabular-nums on hero/metrics, and HF Space hooks.
    assert "VitruvianHackathon/tap-bench-results" in html
    assert "/resolve/main/trials.csv" in html
    assert "const BUMP_JUMP_MM = Number.isFinite(rawBump) && rawBump > 0 ? rawBump : 2.0;" in html
    assert ":focus-visible" in html
    assert 'role="status"' in html
    assert 'aria-live="polite"' in html
    assert 'id="plot"' in html and 'tabindex="0"' in html
    # The reliability card's tap count is `.total b` (the card's other numbers are the .rel table).
    for selector in (".big", ".better", ".total b", ".flag", ".tip"):
        block = re.search(rf"{re.escape(selector)}[^{{]*\{{[^}}]*tabular-nums", html)
        assert block, f"{selector} missing font-variant-numeric: tabular-nums"

    runner = r"""
const vm = require("vm");
const vars = {
  "--font": "Inter", "--grid": "#1d1e21", "--text-3": "#7c818c", "--good": "#40b57f",
  "--bad": "#d9434a", "--dot": "#5d6270", "--accent": "#7c84f6", "--surface": "#111214",
  "--warn": "#e8a23a", "--border-strong": "rgba(255,255,255,.16)", "--text": "#f7f8f8",
};
const ops = { arcs: [], fills: [], strokes: [], gradients: [] };
let curPath = [];
const fakeCtx = {
  strokeStyle: "", fillStyle: "", lineWidth: 1, lineJoin: "", lineCap: "",
  globalAlpha: 1, font: "", textAlign: "", textBaseline: "", shadowColor: "", shadowBlur: 0,
  setTransform() {},
  clearRect() { ops.arcs = []; ops.fills = []; ops.strokes = []; ops.gradients = []; },
  beginPath() { curPath = []; },
  moveTo(x, y) { curPath.push(["M", x, y]); },
  lineTo(x, y) { curPath.push(["L", x, y]); },
  closePath() { curPath.push(["Z"]); },
  arc(x, y, r) {
    ops.arcs.push({ x, y, r, fillStyle: this.fillStyle, strokeStyle: this.strokeStyle });
  },
  setLineDash() {},
  fill(p) {
    const style = typeof this.fillStyle === "object" && this.fillStyle
      ? this.fillStyle.__stops
      : this.fillStyle;
    ops.fills.push({ path: p ? "Path2D" : curPath.slice(), fillStyle: style });
  },
  stroke(p) {
    ops.strokes.push({
      path: p ? "Path2D" : curPath.slice(),
      strokeStyle: this.strokeStyle,
    });
  },
  fillText() {},
  save() {},
  restore() {},
  createLinearGradient(x0, y0, x1, y1) {
    const grad = { coords: [x0, y0, x1, y1], __stops: [] };
    grad.addColorStop = (off, col) => grad.__stops.push([off, col]);
    ops.gradients.push(grad);
    return grad;
  },
};
class FakePath2D {
  constructor() {}
  moveTo() {}
  lineTo() {}
  closePath() {}
}
const makeEl = () => ({
  hidden: false, disabled: false, textContent: "", className: "", title: "", style: {},
  firstChild: { textContent: "" },
  children: [],
  listeners: {},
  clientWidth: 360, clientHeight: 320, width: 360, height: 320,
  offsetWidth: 260, offsetHeight: 34,
  getBoundingClientRect: () => ({ left: 0, top: 0, width: 360, height: 320 }),
  classList: { remove() {}, add() {} },
  addEventListener(type, fn) { (this.listeners[type] ||= []).push(fn); },
  append(...kids) { this.children.push(...kids); },
  replaceChildren(...kids) { this.children = kids; },
  getAttribute: () => null,
  setAttribute() {},
  getContext: () => fakeCtx,
});
const els = {};
const ctx = vm.createContext({
  window: { devicePixelRatio: 1, addEventListener() {} },
  document: {
    documentElement: {},
    getElementById: (id) => (els[id] ||= makeEl()),
    createElement: makeEl,
  },
  getComputedStyle: () => ({ getPropertyValue: (name) => vars[name] || "" }),
  location: { search: "", hostname: "127.0.0.1" },
  URLSearchParams,
  Path2D: FakePath2D,
  fetch: async () => ({ ok: false, status: 404 }),
  setTimeout: () => 0,
  clearTimeout: () => 0,
  AbortController,
  Number, Math, Set, Map, Date, Object, Array, JSON, Error,
  __els: els,
  __ops: ops,
});
vm.runInContext(process.env.CHART_SCRIPT, ctx);
const res = vm.runInContext(`(() => {
  // 10 settled pre-bump taps, bump at index 10 (5.5 mm), recovery by index 15 (mean 0.90 < 1.0).
  const vals = [0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5, 5.5, 2.2, 0.8, 0.6, 0.5, 0.4, 0.4];
  const csv = "trial_id,error_mm\\n" + vals.map((v, i) => (i + 1) + "," + v).join("\\n");
  ({ errors, raw, ids, times } = parseCsv(csv));
  updateStats(false);
  hover = 1;
  draw();
  const flagLeft = parseFloat(__els.flags.children[0].style.left);
  const tipLeft = parseFloat(__els.tip.style.left);
  const hasTargetWash = __ops.fills.some(
    (f) => JSON.stringify(f.fillStyle).includes("64, 181, 127"),
  );
  const hasBumpPhaseBand = __ops.fills.some(
    (f) => JSON.stringify(f.fillStyle).includes("217, 67, 74"),
  );
  const hasBumpSpikeArc = __ops.arcs.some(
    (a) => a.fillStyle === "#d9434a" || a.strokeStyle === "#d9434a",
  );
  const hasRecoveryArc = __ops.arcs.some((a) => a.fillStyle === "#40b57f");

  // Keyboard navigation on #plot canvas.
  const fireKey = (key) => {
    let prevented = false;
    for (const fn of __els.plot.listeners.keydown || []) {
      fn({ key, preventDefault() { prevented = true; } });
    }
    return prevented;
  };
  hover = null;
  const pRight = fireKey("ArrowRight");
  const afterFirstRight = hover;
  fireKey("ArrowRight");
  const afterSecondRight = hover;
  fireKey("ArrowLeft");
  const afterLeft = hover;
  const pEsc = fireKey("Escape");
  const afterEsc = hover;

  return {
    flagLeft, tipLeft, hasTargetWash, hasBumpPhaseBand, hasBumpSpikeArc, hasRecoveryArc,
    pRight, afterFirstRight, afterSecondRight, afterLeft, pEsc, afterEsc,
  };
})()`, ctx);
process.stdout.write(JSON.stringify(res));
"""
    proc = subprocess.run(
        [node, "-e", runner],
        env={**os.environ, "CHART_SCRIPT": script},
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.returncode == 0, f"node failed: {proc.stderr}"
    res = json.loads(proc.stdout)

    assert res["hasTargetWash"] is True, "expected subtle emerald <1mm target zone wash"
    assert res["hasBumpPhaseBand"] is True, "expected bump-to-recovery phase shading band"
    assert res["hasBumpSpikeArc"] is True, "expected crimson bump spike highlight marker"
    assert res["hasRecoveryArc"] is True, "expected emerald recovery milestone node"
    assert 4 <= res["flagLeft"] <= 360 - 260 - 4, f"flag clipped off narrow viewport: {res}"
    assert 4 <= res["tipLeft"] <= 360 - 260 - 4, f"tooltip clipped off narrow viewport: {res}"
    assert res["pRight"] is True
    assert res["afterFirstRight"] == 0
    assert res["afterSecondRight"] == 1
    assert res["afterLeft"] == 0
    assert res["pEsc"] is True
    assert res["afterEsc"] is None


def test_camera_view_active_view_sync_demo_aria_and_a11y():
    node = _node_or_skip()
    html = (REPO_ROOT / "viz" / "camera_view.html").read_text(encoding="utf-8")
    script = _extract_script(html, "viz/camera_view.html")

    # Semantic header, focus-visible, reduced motion, live regions, scrollable table wrapper.
    assert '<header class="topbar">' in html
    assert ":focus-visible" in html
    assert "prefers-reduced-motion: reduce" in html
    assert 'role="status"' in html
    assert 'aria-live="polite"' in html
    assert 'class="table-wrap"' in html
    assert "&#39;" in html
    assert 'class="${esc(e.level)}"' in html
    assert "${esc(label)}</text>" in html

    runner = r"""
const vm = require("vm");
const makeClassList = () => {
  const set = new Set();
  return {
    add: (c) => set.add(c),
    remove: (c) => set.delete(c),
    toggle: (c, force) => {
      if (force === undefined) {
        if (set.has(c)) { set.delete(c); return false; }
        set.add(c); return true;
      }
      if (force) set.add(c); else set.delete(c);
      return Boolean(force);
    },
    contains: (c) => set.has(c),
  };
};
const makeEl = (extra = {}) => {
  const attrs = {};
  const el = {
    innerHTML: "", textContent: "", style: {}, dataset: {}, checked: true, value: "0",
    width: 800, height: 500, listeners: {},
    classList: makeClassList(),
    setAttribute(k, v) { attrs[k] = String(v); },
    getAttribute(k) { return attrs[k] ?? null; },
    addEventListener(t, fn) { (this.listeners[t] ||= []).push(fn); },
    getBoundingClientRect: () => ({ width: 800, height: 500, left: 0, top: 0 }),
    setPointerCapture() {},
    appendChild() {},
    querySelector: () => makeEl(),
    getContext: () => ({
      setTransform() {}, clearRect() {}, strokeRect() {}, beginPath() {}, moveTo() {},
      lineTo() {}, closePath() {}, fill() {}, stroke() {}, setLineDash() {}, arc() {},
      strokeText() {}, fillText() {},
    }),
    ...extra,
  };
  return el;
};
const viewBtns = [
  makeEl({ dataset: { view: "persp" } }),
  makeEl({ dataset: { view: "top" } }),
  makeEl({ dataset: { view: "front" } }),
  makeEl({ dataset: { view: "cam0" } }),
];
const controls = makeEl({
  querySelectorAll: (sel) => (sel.includes("data-view") ? viewBtns : []),
});
const els = {
  scene: makeEl(),
  demo: makeEl(),
  snap: makeEl(),
  pills: makeEl(),
  camviews: makeEl(),
  armsrc: makeEl(),
  cams: makeEl(),
  place: makeEl(),
  objects: makeEl(),
  log: makeEl(),
  toast: makeEl(),
  "k-centre": makeEl(),
  "k-on": makeEl({ checked: false }),
  "k-x": makeEl({ value: "" }),
  "k-y": makeEl({ value: "" }),
  "k-h": makeEl({ value: "0" }),
  "t-err": makeEl({ checked: true }),
  "t-foot": makeEl({ checked: true }),
  "t-rays": makeEl({ checked: true }),
  "t-trail": makeEl({ checked: false }),
};
const body = { classList: makeClassList() };
const ctx = vm.createContext({
  window: { devicePixelRatio: 1, addEventListener() {} },
  document: {
    body,
    getElementById: (id) => (els[id] ||= makeEl()),
    querySelector: (sel) => (sel === ".controls" ? controls : makeEl()),
    querySelectorAll: (sel) => (sel.includes("data-view") ? viewBtns : []),
    createElement: () => makeEl(),
    addEventListener() {},
  },
  fetch: async () => new Promise(() => {}),
  setTimeout: () => 0,
  clearTimeout: () => 0,
  confirm: () => false,
  Math, Date, Map, Set, Array, Object, Number, String, JSON, isFinite, parseFloat, parseInt,
  __els: els, __viewBtns: viewBtns, __body: body,
});
vm.runInContext(process.env.CAM_SCRIPT, ctx);
const res = vm.runInContext(`(() => {
  S = {
    screen_mm: [227, 158],
    board_corners_mm: [[0, 0, 0]],
    arm: {
      source: "nominal", reach: [[0, 0]],
      box: [[0, 0], [1, 0], [1, 1], [0, 1]],
      base: [0, 0], forward: [1, 0],
    },
    cameras: [{
      name: "left", locked: false, can_save: false, fps: 30,
      intrinsics: {
        source: "calibrated", size: [1280, 720],
        K: [[800, 0, 640], [0, 800, 360], [0, 0, 1]],
      },
      pose: {
        source: "live", moving: false, age_s: 0.1, rms: 0.2,
        center: [0, 0, -400], R: [[1,0,0],[0,1,0],[0,0,1]],
        footprint: [[0,0],[10,0],[10,10],[0,10]], trail: [],
        overlay: { screen: [], axes: [], objects: {} },
      },
      frame: null,
    }],
    objects: [],
    events: [],
    saving: { left: false },
    placement: null,
  };
  const state = () => __viewBtns.map((b) => ({
    view: b.dataset.view,
    on: b.classList.contains("on"),
    pressed: b.getAttribute("aria-pressed"),
  }));
  setView("top");
  const afterTop = state();
  setView("cam0");
  const afterCam = state();
  for (const fn of __els.scene.listeners.pointerdown || []) {
    fn({ clientX: 10, clientY: 10, shiftKey: false, button: 0, pointerId: 1 });
  }
  const afterDrag = state();
  __els.demo.onclick();
  const demoOn = {
    body: __body.classList.contains("demo"),
    on: __els.demo.classList.contains("on"),
    pressed: __els.demo.getAttribute("aria-pressed"),
  };
  __els.demo.onclick();
  const demoOff = {
    body: __body.classList.contains("demo"),
    on: __els.demo.classList.contains("on"),
    pressed: __els.demo.getAttribute("aria-pressed"),
  };
  return { afterTop, afterCam, afterDrag, demoOn, demoOff };
})()`, ctx);
process.stdout.write(JSON.stringify(res));
"""
    proc = subprocess.run(
        [node, "-e", runner],
        env={**os.environ, "CAM_SCRIPT": script},
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.returncode == 0, f"node failed: {proc.stderr}"
    res = json.loads(proc.stdout)

    assert [b["view"] for b in res["afterTop"] if b["on"] and b["pressed"] == "true"] == ["top"]
    assert all(b["pressed"] == "false" for b in res["afterTop"] if b["view"] != "top")
    assert [b["view"] for b in res["afterCam"] if b["on"] and b["pressed"] == "true"] == ["cam0"]
    assert not any(b["on"] for b in res["afterDrag"])
    assert all(b["pressed"] == "false" for b in res["afterDrag"])
    assert res["demoOn"] == {"body": True, "on": True, "pressed": "true"}
    assert res["demoOff"] == {"body": False, "on": False, "pressed": "false"}


def test_sim_bench_view_chart_mm_units_reduced_motion_and_a11y():
    node = _node_or_skip()
    sim_view = _load_script("sim_bench_view")
    html = sim_view.PAGE_HTML
    script = _extract_script(html, "scripts/sim_bench_view.py")

    assert ":focus-visible" in html
    assert "prefers-reduced-motion: reduce" in html
    assert "tabular-nums" in html
    assert 'role="status"' in html
    assert 'aria-live="polite"' in html
    assert 'id="toggleBtn"' in html and 'type="button"' in html and "aria-pressed" in html
    assert "clamp(" in html

    runner = r"""
const vm = require("vm");
function runScenario(reducedMotion) {
  const chartTexts = [];
  const chartFills = [];
  const makeCtx = (recordTexts) => ({
    strokeStyle: "", fillStyle: "", lineWidth: 1, lineCap: "", font: "", textAlign: "",
    setTransform() {}, clearRect() {}, beginPath() {}, moveTo() {}, lineTo() {}, closePath() {},
    arc() {}, roundRect() {}, fillRect() {}, strokeRect() {}, setLineDash() {},
    save() {}, restore() {},
    fill() { if (recordTexts) chartFills.push(this.fillStyle); },
    stroke() {},
    fillText(t) { if (recordTexts) chartTexts.push(String(t)); },
  });
  const makeEl = (id) => {
    const attrs = {};
    const c = makeCtx(id === "chartCanvas");
    return {
      id, textContent: "", innerHTML: "", className: "", value: "1.5",
      style: {}, listeners: {},
      clientWidth: 320, clientHeight: 120, width: 320, height: 120,
      classList: { add() {}, remove() {} },
      setAttribute(k, v) { attrs[k] = String(v); },
      getAttribute(k) { return attrs[k] ?? null; },
      addEventListener(t, fn) { (this.listeners[t] ||= []).push(fn); },
      getBoundingClientRect: () => ({ left: 0, top: 0, width: 640, height: 500 }),
      getContext: () => c,
    };
  };
  const els = {};
  const sampleState = {
    trial_count: 2, missed_count: 0, corrector: "affine", jump_mm: 2.0, seed: 0,
    bump_count: 1, bump_trials: [1], last_error_mm: 0.85,
    rolling_mean_mm: 1.4, overall_mean_mm: 1.4,
    tablet: {
      centre_mm: [220, 0], size_px: [2360, 1640],
      nominal_corners_mm: [[150,-100],[290,-100],[290,100],[150,100]],
      actual_corners_mm: [[152,-98],[292,-98],[292,102],[152,102]],
      offset_mm: [2, 1], rotation_deg: 0.5, scale: 1.0, noise_mm: 0.25, nonlinearity_mm: 0.3,
    },
    workspace: { x: [150, 300], y: [-150, 150], max_reach: 310 },
    arm: { base_mm: [0, 0], l1_mm: 175, l2_mm: 165, position_mm: [220, 0] },
    fitted_config: null,
    last_step: {
      trial_id: 2, target_mm: [220, 0], command_mm: [218, -1], touch_mm: [220.5, 0.2],
      error_mm: 0.85, missed: false, miss_reason: null, bumped_before: true, corrector: "affine",
    },
    history: [
      { trial_id: 1, error_mm: 3.1, missed: false, bumped_before: false, touch_mm: [220, 0] },
      { trial_id: 2, error_mm: 0.85, missed: false, bumped_before: true, touch_mm: [220.5, 0.2] },
    ],
  };
  let rafCb = null;
  const ctx = vm.createContext({
    window: {
      devicePixelRatio: 1,
      matchMedia: (q) => ({ matches: reducedMotion && q.includes("prefers-reduced-motion") }),
      addEventListener() {},
    },
    document: {
      getElementById: (id) => (els[id] ||= makeEl(id)),
      addEventListener() {},
    },
    fetch: async (path) => ({
      ok: true, status: 200,
      json: async () => (path === "/api/step"
        ? { ...sampleState, trial_count: 3, arm: { ...sampleState.arm, position_mm: [240, 20] } }
        : sampleState),
    }),
    performance: { now: () => 1000 },
    requestAnimationFrame: (fn) => { rafCb = fn; return 1; },
    setTimeout: () => 0,
    clearTimeout: () => 0,
    Math, Number, String, Array, Object, JSON, Promise, parseFloat, Error, Boolean,
  });
  vm.runInContext(process.env.SIM_SCRIPT, ctx);
  return (async () => {
    await new Promise((r) => setImmediate(r));
    // Trigger step button and advance one frame.
    const stepFn = (els.stepBtn.listeners.click || [])[0];
    stepFn();
    await new Promise((r) => setImmediate(r));
    if (rafCb) rafCb(1000);
    // Check reduced-motion snap vs animated motion via statTrial after 1 frame at t=1000.
    const trialAfterOneFrame = els.statTrial.textContent;
    const toggleFn = (els.toggleBtn.listeners.click || [])[0];
    toggleFn();
    const pressedWhenRunning = els.toggleBtn.getAttribute("aria-pressed");
    toggleFn();
    const pressedWhenStopped = els.toggleBtn.getAttribute("aria-pressed");
    return {
      chartTexts,
      hasTargetWash: chartFills.some(
        (f) => String(f).includes("64, 181, 127") || String(f).includes("34, 197, 94"),
      ),
      trialAfterOneFrame,
      pressedWhenRunning,
      pressedWhenStopped,
      toastText: els.toast.textContent,
    };
  })();
}
Promise.all([runScenario(false), runScenario(true)]).then(([normal, reduced]) => {
  process.stdout.write(JSON.stringify({ normal, reduced }));
}).catch((err) => { process.stderr.write(String(err.stack || err)); process.exit(1); });
"""
    proc = subprocess.run(
        [node, "-e", runner],
        env={**os.environ, "SIM_SCRIPT": script},
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.returncode == 0, f"node failed: {proc.stderr}"
    res = json.loads(proc.stdout)

    texts = res["normal"]["chartTexts"]
    assert "4 mm" in texts, f"expected '4 mm' unit label (not '4m'), got {texts}"
    assert "1 mm" in texts, f"expected '1 mm' guide label, got {texts}"
    assert not any(re.fullmatch(r"\d+m", t) for t in texts), f"truncated 'm' unit found: {texts}"
    assert res["normal"]["hasTargetWash"] is True
    # Normal mode is mid-animation at t=1000 (trial 2); reduced-motion snaps immediately to trial 3.
    assert res["normal"]["trialAfterOneFrame"] == "2"
    assert res["reduced"]["trialAfterOneFrame"] == "3"
    assert res["normal"]["pressedWhenRunning"] == "true"
    assert res["normal"]["pressedWhenStopped"] == "false"


def test_latency_page_hud_formatting_quiet_zone_and_a11y():
    node = _node_or_skip()
    latency_page = _load_script("latency_page")
    bits = [[[0 if (r in (0, 5) or c in (0, 5)) else 1 for c in range(6)] for r in range(6)]] * 50
    html = (
        latency_page.PAGE.replace("__SLOT__", "100")
        .replace("__N__", "50")
        .replace("__BITS__", json.dumps(bits))
    )
    script = _extract_script(html, "scripts/latency_page.py")

    assert '<html lang="en">' in html
    assert "color-scheme: light" in html
    assert "tabular-nums" in html
    assert "prefers-reduced-motion: reduce" in html
    assert ":focus-visible" in html
    assert 'role="status"' in html
    assert 'aria-live="polite"' in html
    assert "safe-area-inset" in html

    runner = r"""
const vm = require("vm");
const rects = [];
const fakeCtx = {
  fillStyle: "",
  fillRect(x, y, w, h) { rects.push({ fill: this.fillStyle, x, y, w, h }); },
};
const canvas = { width: 0, height: 0, style: {}, getContext: () => fakeCtx };
const info = { textContent: "", dataset: {}, className: "" };
const els = { c: canvas, info };
let rafFn = null;
let tick = 1000;
const ctx = vm.createContext({
  window: { devicePixelRatio: 2 },
  innerWidth: 600, innerHeight: 400,
  document: {
    documentElement: {},
    body: { addEventListener() {} },
    getElementById: (id) => els[id],
  },
  navigator: {},
  performance: { now: () => { tick += 4.2; return tick; } },
  fetch: async () => ({ ok: true, json: async () => ({ ms: 700 }) }),
  requestAnimationFrame: (fn) => { rafFn = fn; return 1; },
  addEventListener() {},
  setInterval: () => 0,
  Math, String, Number,
});
vm.runInContext(process.env.LAT_SCRIPT, ctx);
(async () => {
  await new Promise((r) => setImmediate(r));
  if (rafFn) rafFn();
  // Pure white background + black marker cells with >= 1 cell quiet zone on every side.
  const whiteBg = rects[0];
  const blackRects = rects.filter((r) => r.fill === "#000");
  const cell = blackRects[0].w;
  const minX = Math.min(...blackRects.map((r) => r.x));
  const minY = Math.min(...blackRects.map((r) => r.y));
  const maxX = Math.max(...blackRects.map((r) => r.x + r.w));
  const maxY = Math.max(...blackRects.map((r) => r.y + r.h));
  process.stdout.write(JSON.stringify({
    infoText: info.textContent,
    whiteBg,
    cell,
    quietLeft: minX >= cell,
    quietTop: minY >= cell,
    quietRight: canvas.width - maxX >= cell,
    quietBottom: canvas.height - maxY >= cell,
  }));
})().catch((err) => { process.stderr.write(String(err.stack || err)); process.exit(1); });
"""
    proc = subprocess.run(
        [node, "-e", runner],
        env={**os.environ, "LAT_SCRIPT": script},
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.returncode == 0, f"node failed: {proc.stderr}"
    res = json.loads(proc.stdout)

    assert res["whiteBg"] == {"fill": "#fff", "x": 0, "y": 0, "w": 1200, "h": 800}
    assert res["quietLeft"] and res["quietTop"] and res["quietRight"] and res["quietBottom"]
    assert "ID 07" in res["infoText"], f"expected zero-padded 2-digit ID 07, got {res['infoText']}"
    assert "RTT 4.2 ms" in res["infoText"], f"expected formatted RTT 4.2 ms, got {res['infoText']}"
