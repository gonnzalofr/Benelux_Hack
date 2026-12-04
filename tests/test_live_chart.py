import http.client
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
CSV_TEXT = "trial_id,error_mm\n" + "".join(f"{i},{4.0 - i * 0.1:.2f}\n" for i in range(30))


def load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # @dataclass looks its module up here
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def tap_log(tmp_path):
    path = tmp_path / "trials.csv"
    path.write_bytes(CSV_TEXT.encode())  # no CRLF translation on Windows
    return path


def test_chart_server_serves_page_and_csv(tmp_path, tap_log):
    page = tmp_path / "index.html"
    page.write_text("<title>chart</title>", encoding="utf-8")
    server = load("live_chart").make_server("127.0.0.1", 0, tap_log, page)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        with urllib.request.urlopen(f"{base}/") as res:
            assert b"<title>chart</title>" in res.read()
        with urllib.request.urlopen(f"{base}/trials.csv?t=1") as res:
            assert res.headers["Cache-Control"] == "no-store"
            assert res.read().decode() == CSV_TEXT
        tap_log.unlink()  # before the first tap the page gets a 404 and keeps waiting
        with pytest.raises(urllib.error.HTTPError) as missing:
            urllib.request.urlopen(f"{base}/trials.csv")
        assert missing.value.code == 404
    finally:
        server.shutdown()
        server.server_close()


def test_chart_server_serves_the_tablet_apps_objects(tmp_path, tap_log):
    app = tmp_path / "app"
    (app / "static" / "images").mkdir(parents=True)
    (app / "objects.json").write_text('[{"object": "mug", "image": "mug.svg"}]', encoding="utf-8")
    (app / "static" / "images" / "mug.svg").write_text("<svg/>", encoding="utf-8")
    taps = tmp_path / "taps.csv"
    taps.write_bytes(b"trial_id,object,angle_deg\n1,mug,30\n")
    server = load("live_chart").make_server("127.0.0.1", 0, tap_log, taps_path=taps, app_dir=app)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        with urllib.request.urlopen(f"{base}/taps.csv") as res:
            assert res.read() == b"trial_id,object,angle_deg\n1,mug,30\n"
        with urllib.request.urlopen(f"{base}/objects.json") as res:
            assert b'"mug.svg"' in res.read()
        with urllib.request.urlopen(f"{base}/images/mug.svg") as res:
            assert res.headers["Content-Type"] == "image/svg+xml"
            assert res.read() == b"<svg/>"
        # Only plain picture names inside the images folder: nothing else on disk is reachable.
        for bad in ("../objects.json", "..%2Fobjects.json", "C:mug.svg", ".hidden.svg", "x.txt"):
            with pytest.raises(urllib.error.HTTPError) as refused:
                urllib.request.urlopen(f"{base}/images/{bad}")
            assert refused.value.code == 404
    finally:
        server.shutdown()
        server.server_close()


class FakeApi:
    def __init__(self):
        self.calls = []

    def create_repo(self, repo_id, **kwargs):
        self.calls.append(("create", repo_id, kwargs))

    def create_commit(self, **kwargs):
        self.calls.append(("commit", kwargs["repo_id"], list(kwargs["operations"])))


@pytest.fixture
def push(monkeypatch):
    module = load("push_results_hf")
    monkeypatch.setattr(module, "add_operation", lambda upload: upload.path_in_repo)
    return module


def test_push_refuses_without_yes(push, tap_log, capsys):
    api = FakeApi()
    code = push.main(["--csv", str(tap_log), "--repo", "org/data"], api=api)
    assert code == 2
    assert api.calls == []
    assert "Dry run" in capsys.readouterr().out


def test_push_commits_csv_card_and_space(push, tap_log):
    api = FakeApi()
    argv = ["--csv", str(tap_log), "--repo", "org/data", "--space", "org/chart", "--yes"]
    assert push.main(argv, api=api) == 0
    creates = [(c[1], c[2]["repo_type"], c[2]["private"]) for c in api.calls if c[0] == "create"]
    assert creates == [("org/data", "dataset", False), ("org/chart", "space", False)]
    commits = [c[1:] for c in api.calls if c[0] == "commit"]  # one per repo, dataset first
    assert commits == [
        ("org/data", ["trials.csv", "README.md"]),
        ("org/chart", ["index.html", "README.md"]),
    ]


def test_space_page_and_card_read_the_published_dataset(push, tap_log):
    uploads = push.plan(tap_log, "org/data", "org/chart")
    space = {u.path_in_repo: u.content.decode() for u in uploads if u.repo_type == "space"}
    for name in ("index.html", "README.md"):
        assert "org/data" in space[name]
        assert push.DEFAULT_REPO not in space[name]


def test_dataset_card_reports_the_run(push, tap_log):
    card = push.dataset_card("org/data", push.run_stats(tap_log), "other/chart")
    assert "30 taps" in card
    assert "data_files: trials.csv" in card
    assert "https://huggingface.co/spaces/other/chart" in card
    assert "removes" not in card  # no command/touch columns: no improvement claimed
    assert "spaces/" not in push.dataset_card("org/data", push.run_stats(tap_log))


def write_log(path, rows):
    head = "trial_id,command_x_mm,command_y_mm,touch_x_mm,touch_y_mm,error_mm\n"
    path.write_bytes((head + "".join(rows)).encode())
    return path


def test_improvement_matches_the_chart(push, tmp_path):
    # 25 taps; the last 20 land 0.5 mm from the target and 2 mm from the command (3-4-5 * 0.4).
    rows = [f"{i},0,0,3,4,5.0\n" for i in range(5)]
    rows += [f"{i},10,10,11.2,11.6,0.5\n" for i in range(5, 25)]
    stats = push.run_stats(write_log(tmp_path / "t.csv", rows))
    assert stats["taps"] == 25
    assert stats["corrected"] == pytest.approx(0.5)
    assert stats["uncorrected"] == pytest.approx(2.0)
    assert stats["improvement"] == pytest.approx(0.75)
    card = push.dataset_card("org/data", stats)
    assert "removes 75% of the error" in card


def test_improvement_needs_five_taps_and_a_nonzero_uncorrected_error(push, tmp_path):
    few = push.run_stats(write_log(tmp_path / "few.csv", ["0,0,0,3,4,1.0\n"] * 4))
    assert few["improvement"] is None
    still = push.run_stats(write_log(tmp_path / "still.csv", ["0,1,1,1,1,0.0\n"] * 6))
    assert still["uncorrected"] == 0 and still["improvement"] is None


def test_half_written_rows_are_skipped(push, tmp_path):
    rows = ["0,0,0,3,4,1.0\n", "1,0,0,3,4,\n", "2,0,0,3,4"]  # empty cell, then a cut-off row
    stats = push.run_stats(write_log(tmp_path / "t.csv", rows))
    assert stats["taps"] == 1
    assert stats["corrected"] == pytest.approx(1.0)


def test_log_without_error_column_exits_clearly(push, tmp_path):
    path = tmp_path / "t.csv"
    path.write_bytes(b"trial_id,x\n0,1\n")
    with pytest.raises(SystemExit, match="no error_mm column"):
        push.run_stats(path)


def test_chart_parse_taps_handles_scenes_legacy_logs_and_bad_values():
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    html = (SCRIPTS.parent / "chart" / "index.html").read_text(encoding="utf-8")
    match = re.search(r"<script[^>]*>(.*?)</script>", html, re.S)
    assert match, "no inline <script> found in chart/index.html"
    chart_script = match.group(1)

    runner = r"""
const vm = require("vm");
const makeEl = () => ({
  hidden: false, textContent: "", className: "", style: {}, firstChild: { textContent: "" },
  clientWidth: 800, clientHeight: 400, width: 800, height: 400,
  addEventListener() {}, replaceChildren() {}, getAttribute: () => null,
  getContext: () => ({
    setTransform() {}, clearRect() {}, beginPath() {}, moveTo() {}, lineTo() {},
    stroke() {}, fillText() {}, setLineDash() {}, arc() {}, fill() {}, save() {}, restore() {},
    createLinearGradient: () => ({ addColorStop() {} }),
  }),
});
const els = {};
const ctx = vm.createContext({
  window: { devicePixelRatio: 1, addEventListener() {} },
  document: {
    documentElement: {},
    getElementById: (id) => (els[id] ||= makeEl()),
    createElement: makeEl,
  },
  getComputedStyle: () => ({ getPropertyValue: () => "" }),
  location: { search: "", hostname: "127.0.0.1" },
  URLSearchParams,
  fetch: async () => ({ ok: false, status: 404 }),
  setTimeout: () => 0,
  clearTimeout: () => 0,
  AbortController,
  Number, Math, Set, Map, Date, Object, Array, JSON, Error,
});
vm.runInContext(process.env.CHART_SCRIPT, ctx);
const res = vm.runInContext(`(() => {
  const withScene = [
    "trial_id,object,target_x,target_y,touch_x,touch_y,dx,dy,dist,touch_px_x,touch_px_y,screen_w,screen_h,server_time,angle_deg,run_id,bg,light_deg,light",
    "1,mug,0.5,0.5,0.51,0.49,0.01,-0.01,0.014,600,400,1180,820,2026-12-03T15:00:00Z,35.5,r1,wood,120.5,0.74",
    "2,key,0.5,0.5,0.5,0.5,0,0,0,600,400,1180,820,2026-12-03T15:00:01Z,Infinity,r1,bad_bg,90,0.5",
  ].join("\\n");
  const m1 = parseTaps(withScene);
  const legacy = [
    "trial_id,object,target_x,target_y,touch_x,touch_y,dx,dy,dist,touch_px_x,touch_px_y,screen_w,screen_h,server_time,angle_deg,run_id",
    "1,pen,0.44,0.54,0.44,0.54,0,0,0,500,440,1180,820,2026-12-03T15:00:00Z,15,r1",
  ].join("\\n");
  const m2 = parseTaps(legacy);
  return {
    row1: m1.get(1)[0],
    row2: m1.get(2)[0],
    legacy: m2.get(1)[0],
    legacyLightNaN: Number.isNaN(m2.get(1)[0].light) && Number.isNaN(m2.get(1)[0].lightDeg),
  };
})()`, ctx);
process.stdout.write(JSON.stringify(res));
"""
    proc = subprocess.run(
        [node, "-e", runner],
        env={**os.environ, "CHART_SCRIPT": chart_script},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"node failed: {proc.stderr}"
    data = json.loads(proc.stdout)
    assert data["row1"]["bg"] == "wood"
    assert data["row1"]["lightDeg"] == pytest.approx(120.5)
    assert data["row1"]["light"] == pytest.approx(0.74)
    assert data["row1"]["angle"] == pytest.approx(35.5)
    # Unknown bg is rejected by allowlist, and non-finite angle_deg falls back to 0.
    assert data["row2"]["bg"] is None
    assert data["row2"]["angle"] == 0
    # Legacy CSV without scene columns parses cleanly with null bg and NaN lighting.
    assert data["legacy"]["bg"] is None
    assert data["legacyLightNaN"] is True


def test_dataset_card_negative_improvement_and_build_in_public_tags(push, tmp_path):
    # Corrected error (2.30 mm) is 15% worse than uncorrected (2.00 mm): never "removes -15%".
    rows = [f"{i},10,10,11.2,11.6,2.30\n" for i in range(1, 11)]
    stats = push.run_stats(write_log(tmp_path / "worse.csv", rows))
    assert stats["improvement"] == pytest.approx(-0.15)
    card = push.dataset_card("org/data", stats)
    assert "15% more error" in card
    assert "removes -" not in card
    assert "-15%" not in card

    # Tiny negative improvement that rounds to 0% must not render "-0%".
    tiny_rows = [f"{i},10,10,11.2,11.6,2.004\n" for i in range(1, 11)]
    tiny_card = push.dataset_card(
        "org/data", push.run_stats(write_log(tmp_path / "tiny.csv", tiny_rows))
    )
    assert "-0%" not in tiny_card
    assert "removes 0% of the error" in tiny_card

    # Exact Build-in-Public tags from docs/BRIEF.md (including exact spelling "hackhton").
    expected_tags = (
        "tags: [robotics, calibration, northstar, imec-nl-and-partners, beneluxroboticshackhton]"
    )
    assert expected_tags in card
    assert "northstar" in card
    assert "imec NL and partners" in card
    assert "#beneluxroboticshackhton" in card

    space_readme = (SCRIPTS.parent / "space" / "README.md").read_text(encoding="utf-8")
    assert "beneluxroboticshackhton" in space_readme
    assert "- northstar" in space_readme
    assert "- imec-nl-and-partners" in space_readme
    assert "imec NL and partners" in space_readme
    assert "#beneluxroboticshackhton" in space_readme

    plan_doc = (SCRIPTS.parent / "docs" / "PROJECT_PLAN.md").read_text(encoding="utf-8")
    assert "imec NL and partners" in plan_doc
    assert "#beneluxroboticshackhton" in plan_doc


def _run_chart_js(search: str, snippet: str) -> dict:
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    html = (SCRIPTS.parent / "chart" / "index.html").read_text(encoding="utf-8")
    match = re.search(r"<script[^>]*>(.*?)</script>", html, re.S)
    assert match, "no inline <script> found in chart/index.html"
    chart_script = match.group(1)

    runner = r"""
const vm = require("vm");
const makeEl = () => ({
  hidden: false, textContent: "", className: "", style: {},
  firstChild: { textContent: "" },
  children: [],
  listeners: {},
  clientWidth: 800, clientHeight: 400, width: 800, height: 400,
  offsetWidth: 120, offsetHeight: 40,
  getBoundingClientRect: () => ({ left: 0, top: 0, width: 800, height: 400 }),
  classList: { remove() {}, add() {} },
  addEventListener(type, fn) { (this.listeners[type] ||= []).push(fn); },
  append(...kids) { this.children.push(...kids); },
  replaceChildren(...kids) { this.children = kids; },
  getAttribute: () => null,
  setAttribute(name, value) { this[`attr:${name}`] = String(value); },
  getContext: () => ({
    setTransform() {}, clearRect() {}, beginPath() {}, moveTo() {}, lineTo() {},
    stroke() {}, fillText() {}, setLineDash() {}, arc() {}, fill() {}, save() {}, restore() {},
    createLinearGradient: () => ({ addColorStop() {} }),
  }),
});
class FakePath2D {
  moveTo() {}
  lineTo() {}
  closePath() {}
}
const els = {};
const ctx = vm.createContext({
  window: { devicePixelRatio: 1, addEventListener() {} },
  document: {
    documentElement: {},
    getElementById: (id) => (els[id] ||= makeEl()),
    createElement: makeEl,
  },
  getComputedStyle: () => ({ getPropertyValue: () => "" }),
  location: { search: process.env.CHART_SEARCH || "", hostname: "127.0.0.1" },
  URLSearchParams,
  Path2D: FakePath2D,
  fetch: async () => ({ ok: false, status: 404 }),
  setTimeout: () => 0,
  clearTimeout: () => 0,
  AbortController,
  Number, Math, Set, Map, Date, Object, Array, JSON, Error,
  __els: els,
});
vm.runInContext(process.env.CHART_SCRIPT, ctx);
const res = vm.runInContext(`(() => { ${process.env.CHART_SNIPPET} })()`, ctx);
process.stdout.write(JSON.stringify(res));
"""
    proc = subprocess.run(
        [node, "-e", runner],
        env={
            **os.environ,
            "CHART_SCRIPT": chart_script,
            "CHART_SEARCH": search,
            "CHART_SNIPPET": snippet,
        },
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.returncode == 0, f"node failed: {proc.stderr}"
    return json.loads(proc.stdout)


def test_chart_negative_better_label_and_hover_trial_id():
    snippet = r"""
const worseCsv = [
  "trial_id,command_x_mm,command_y_mm,touch_x_mm,touch_y_mm,error_mm,time",
  "1,10,10,11.2,11.6,2.30,1700000001",
  "2,10,10,11.2,11.6,2.30,1700000002",
  "3,10,10,11.2,11.6,2.30,1700000003",
  "4,10,10,11.2,11.6,2.30,1700000004",
  "5,10,10,11.2,11.6,2.30,1700000005",
].join("\n");
({ errors, raw, ids, times } = parseCsv(worseCsv));
updateStats(false);
const worseVal = __els.better.firstChild.textContent;
const worseNote = __els.betterNote.textContent;

hover = 0;
draw();
const tipFirst = __els.tip.children[0].textContent;

// With shifted 1-based trial_ids (e.g. after 4 calibration taps) and object match.
const shiftedCsv = [
  "trial_id,command_x_mm,command_y_mm,touch_x_mm,touch_y_mm,error_mm,time",
  "5,10,10,11.2,11.6,0.50,1700000005",
  "6,10,10,11.2,11.6,0.50,1700000006",
  "7,10,10,11.2,11.6,0.50,1700000007",
  "8,10,10,11.2,11.6,0.50,1700000008",
  "9,10,10,11.2,11.6,0.50,1700000009",
].join("\n");
({ errors, raw, ids, times } = parseCsv(shiftedCsv));
tablet = new Map([[5, [{ object: "mug", at: 1700000005 }]]]);
updateStats(false);
const goodVal = __els.better.firstChild.textContent;
const goodNote = __els.betterNote.textContent;
hover = 0;
draw();
const tipShifted = __els.tip.children[0].textContent;

// Without a trial_id column, fallback is still 1-based (Tap 1, not Tap 0).
({ errors, raw, ids, times } = parseCsv("error_mm\n0.8\n0.6\n"));
tablet = new Map();
hover = 0;
draw();
const tipNoId = __els.tip.children[0].textContent;

return { worseVal, worseNote, tipFirst, goodVal, goodNote, tipShifted, tipNoId };
"""
    res = _run_chart_js("", snippet)
    assert res["worseVal"] == "15%"
    assert res["worseNote"] == "more error"
    assert res["tipFirst"] == "Tap 1"
    assert res["goodVal"] == "75%"
    assert res["goodNote"] == "less error"
    assert res["tipShifted"] == "Tap 5 · mug"
    assert res["tipNoId"] == "Tap 1"


@pytest.mark.parametrize(
    ("search", "expected_gap"),
    [
        ("", 10),
        ("?gap=", 10),
        ("?gap=abc", 10),
        ("?gap=Infinity", 10),
        ("?gap=4", 4),
        ("?gap=4.6", 5),
        ("?gap=0", 1),
        ("?gap=-5", 1),
        ("?gap=500", 100),
    ],
)
def test_chart_gap_query_param_clamps_safely(search, expected_gap):
    snippet = (
        "const a = [0.5, 0.5, 0.5, 0.5, 4.5, 0.5]; "
        "return { gap: BUMP_GAP, marks: bumps(a, rolling(a)) };"
    )
    res = _run_chart_js(search, snippet)
    assert res["gap"] == expected_gap
    if expected_gap <= 4:
        assert res["marks"] == [4]
    else:
        assert res["marks"] == []


def test_chart_worse_color_touch_pointerup_and_prototype_safe_pictures():
    html = (SCRIPTS.parent / "chart" / "index.html").read_text(encoding="utf-8")
    assert ".better small.worse" in html
    assert "var(--bad)" in html

    snippet = r"""
const worseCsv = [
  "trial_id,command_x_mm,command_y_mm,touch_x_mm,touch_y_mm,error_mm,time",
  "1,10,10,11.2,11.6,2.30,1700000001",
  "2,10,10,11.2,11.6,2.30,1700000002",
  "3,10,10,11.2,11.6,2.30,1700000003",
  "4,10,10,11.2,11.6,2.30,1700000004",
  "5,10,10,11.2,11.6,2.30,1700000005",
].join("\n");
({ errors, raw, ids, times } = parseCsv(worseCsv));
updateStats(false);
const worseClass = __els.betterNote.className;

// Reset clears the worse class as well as the text.
errors = [];
updateStats(false);
const resetClass = __els.betterNote.className;

// Touch pointerup and pointercancel clear hover; mouse pointerup keeps hover.
({ errors, raw, ids, times } = parseCsv(worseCsv));
draw();
const fire = (type, ev = {}) => {
  for (const fn of __els.plot.listeners[type] || []) {
    fn({ currentTarget: __els.plot, clientX: 200, pointerType: "touch", ...ev });
  }
};
fire("pointerdown", { pointerType: "mouse" });
const afterDown = hover;
fire("pointerup", { pointerType: "mouse" });
const afterMouseUp = hover;
fire("pointerup", { pointerType: "touch" });
const afterTouchUp = hover;
fire("pointerdown", { pointerType: "touch" });
const afterTouchDown = hover;
fire("pointercancel", { pointerType: "touch" });
const afterCancel = hover;

// Object names colliding with Object.prototype must not produce an image src.
tablet = new Map([[5, [{
  object: "toString", angle: 0, target: [0.5, 0.5], touch: [0.5, 0.5],
  aspect: 1.6, at: 1700000005, bg: null, lightDeg: NaN, light: NaN,
}]]]);
updateReplay();
const protoImgHidden = __els.objImg.hidden;
const protoImgSrc = __els.objImg.src || null;

return {
  worseClass, resetClass, afterDown, afterMouseUp, afterTouchUp,
  afterTouchDown, afterCancel, protoImgHidden, protoImgSrc,
};
"""
    res = _run_chart_js("", snippet)
    assert res["worseClass"] == "worse"
    assert res["resetClass"] == ""
    assert res["afterDown"] is not None
    assert res["afterMouseUp"] == res["afterDown"]
    assert res["afterTouchUp"] is None
    assert res["afterTouchDown"] is not None
    assert res["afterCancel"] is None
    assert res["protoImgHidden"] is True
    assert res["protoImgSrc"] is None


# -- Pause for Bump: /api/pause --------------------------------------------------------------


@pytest.fixture
def pause_server(tap_log):
    from benelux_hack import bump_pause

    server = load("live_chart").make_server("127.0.0.1", 0, tap_log)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server, bump_pause, bump_pause.default_path(tap_log)  # next to --csv by default
    server.shutdown()
    server.server_close()


def _pause_call(server, method="GET", body=None, headers=None):
    port = server.server_address[1]
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    sent = {"Host": f"127.0.0.1:{port}"}
    if body is not None:
        sent["Content-Type"] = "application/json"
    sent.update(headers or {})
    payload = json.dumps(body).encode() if isinstance(body, dict) else body
    try:
        conn.request(method, "/api/pause", body=payload, headers=sent)
        res = conn.getresponse()
        return res.status, json.loads(res.read() or b"null")
    finally:
        conn.close()


def test_pause_api_follows_the_bench_and_lets_the_page_pause_and_resume(pause_server):
    server, bump_pause, path = pause_server
    status, idle = _pause_call(server)
    assert (status, idle["state"], idle["control"]) == (200, "idle", True)
    assert _pause_call(server, "POST", {"action": "pause"})[0] == 409  # no bench running
    assert not path.exists()

    bump_pause.write_status(path, bump_pause.RUNNING)  # the bench started
    status, paused = _pause_call(server, "POST", {"action": "pause"})
    assert (status, paused["state"]) == (200, "pause_requested")
    bump_pause.write_status(path, bump_pause.PAUSED_SAFE, "stylus at z=-85.0 mm")  # the bench
    status, safe = _pause_call(server)
    assert (status, safe["state"], safe["message"]) == (200, "paused_safe", "stylus at z=-85.0 mm")
    status, resumed = _pause_call(server, "POST", {"action": "resume"})
    assert (status, resumed["state"]) == (200, "running")
    assert bump_pause.read_status(path).state == "running"


@pytest.mark.parametrize(
    ("body", "headers", "code"),
    [
        ({"action": "pause"}, {"Content-Type": "text/plain"}, 415),
        ({"action": "pause"}, {"Origin": "http://evil.example"}, 403),
        ({"action": "pause"}, {"Origin": "null"}, 403),
        # DNS rebinding: evil.example resolving to 127.0.0.1 sends a matching Origin and Host.
        (
            {"action": "pause"},
            {"Host": "evil.example:8050", "Origin": "http://evil.example:8050"},
            403,
        ),
        (b'{"action": "pause", "pad": "' + b"x" * 300 + b'"}', {}, 413),
        (b"{not json", {}, 400),
        (b"\xff\xfe", {}, 400),
        (b"[]", {}, 400),
        ({"action": "paused_safe"}, {}, 400),  # the page can never claim "safe"
        ({}, {}, 400),
    ],
)
def test_pause_api_refuses_unsafe_or_malformed_posts(pause_server, body, headers, code):
    server, bump_pause, path = pause_server
    bump_pause.write_status(path, bump_pause.RUNNING)
    if isinstance(body, bytes):
        headers = {"Content-Type": "application/json", **headers}
    status, reply = _pause_call(server, "POST", body, headers)
    assert status == code
    assert reply["ok"] is False
    assert bump_pause.read_status(path).state == "running"  # unchanged


def test_pause_api_accepts_the_same_origin_page_on_localhost(pause_server):
    server, bump_pause, path = pause_server
    bump_pause.write_status(path, bump_pause.RUNNING)
    port = server.server_address[1]
    headers = {"Host": f"localhost:{port}", "Origin": f"http://localhost:{port}"}
    status, reply = _pause_call(server, "POST", {"action": "pause"}, headers)
    assert (status, reply["state"]) == (200, "pause_requested")


def test_pause_api_needs_content_length_and_reports_a_bad_file(pause_server):
    server, _, path = pause_server
    port = server.server_address[1]
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.putrequest("POST", "/api/pause", skip_host=True)
        conn.putheader("Host", f"127.0.0.1:{port}")
        conn.putheader("Content-Type", "application/json")
        conn.endheaders()
        assert conn.getresponse().status == 411
    finally:
        conn.close()
    headers = {"Content-Type": "application/json", "Content-Length": "²"}  # isdigit() only
    assert _pause_call(server, "POST", b"{}", headers)[0] == 411
    path.write_bytes(b"garbage")
    status, reply = _pause_call(server)
    assert status == 409
    assert "unreadable" in reply["message"]


def test_pause_api_control_is_for_loopback_clients_only():
    chart = load("live_chart")
    assert chart._is_loopback("127.0.0.1")
    assert chart._is_loopback("::1")
    assert not chart._is_loopback("192.168.1.20")
    assert not chart._is_loopback("not-an-ip")


def test_pause_button_shows_the_benchs_state_and_hides_without_a_bench():
    snippet = r"""
const btn = __els.pauseBtn;
const out = {};
showPause(null);
out.none = btn.hidden;
showPause({ state: "idle", control: true });
out.idle = btn.hidden;
for (const state of ["running", "pause_requested", "paused_safe", "paused_unverified"]) {
  showPause({ state, control: true, message: "m" });
  out[state] = { hidden: btn.hidden, text: btn.textContent, cls: btn.className,
    disabled: btn.disabled };
}
showPause({ state: "running", control: false });
out.remote = { disabled: btn.disabled, title: btn.title };
out.pauseUrl = PAUSE_URL;
return out;
"""
    res = _run_chart_js("", snippet)
    assert res["none"] is True
    assert res["idle"] is True  # no bench running: no button
    assert res["running"] == {
        "hidden": False,
        "text": "Pause for Bump",
        "cls": "pause-btn",
        "disabled": False,
    }
    assert res["pause_requested"]["text"] == "Pausing after current tap…"
    assert res["pause_requested"]["cls"] == "pause-btn pausing"
    assert res["paused_safe"]["text"] == "PAUSED AT HOVER — SAFE TO MOVE IPAD — Click to Resume"
    assert res["paused_safe"]["cls"] == "pause-btn safe"
    assert "NOT VERIFIED SAFE" in res["paused_unverified"]["text"]
    assert res["paused_unverified"]["cls"] == "pause-btn unverified"
    assert res["remote"]["disabled"] is True
    assert "laptop running the chart" in res["remote"]["title"]
    assert res["pauseUrl"] == "api/pause"


def test_pause_button_is_off_on_a_static_copy_of_the_chart():
    res = _run_chart_js("?csv=https://example.org/trials.csv", "return { url: PAUSE_URL };")
    assert res["url"] is None


def test_pause_button_clears_safe_banner_immediately_and_discards_stale_polls():
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    html = (SCRIPTS.parent / "chart" / "index.html").read_text(encoding="utf-8")
    match = re.search(r"<script[^>]*>(.*?)</script>", html, re.S)
    assert match, "no inline <script> found in chart/index.html"
    chart_script = match.group(1)

    runner = r"""
const vm = require("vm");
const makeEl = () => ({
  hidden: false, disabled: false, textContent: "", className: "", title: "", style: {},
  firstChild: { textContent: "" },
  children: [],
  listeners: {},
  clientWidth: 800, clientHeight: 400, width: 800, height: 400,
  offsetWidth: 120, offsetHeight: 40,
  getBoundingClientRect: () => ({ left: 0, top: 0, width: 800, height: 400 }),
  classList: { remove() {}, add() {} },
  addEventListener(type, fn) { (this.listeners[type] ||= []).push(fn); },
  append(...kids) { this.children.push(...kids); },
  replaceChildren(...kids) { this.children = kids; },
  getAttribute: () => null,
  getContext: () => ({
    setTransform() {}, clearRect() {}, beginPath() {}, moveTo() {}, lineTo() {},
    stroke() {}, fillText() {}, setLineDash() {}, arc() {}, fill() {}, save() {}, restore() {},
    createLinearGradient: () => ({ addColorStop() {} }),
  }),
});
const els = {};
let customFetch = null;
const ctx = vm.createContext({
  window: { devicePixelRatio: 1, addEventListener() {} },
  document: {
    documentElement: {},
    getElementById: (id) => (els[id] ||= makeEl()),
    createElement: makeEl,
  },
  getComputedStyle: () => ({ getPropertyValue: () => "" }),
  location: { search: "", hostname: "127.0.0.1" },
  URLSearchParams,
  fetch: (url, opts) => {
    if (customFetch) return customFetch(url, opts);
    return Promise.resolve({ ok: false, status: 404, json: async () => null });
  },
  setTimeout: () => 0,
  clearTimeout: () => 0,
  AbortController,
  Number, Math, Set, Map, Date, Object, Array, JSON, Error, Promise,
  __els: els,
  __setFetch: (fn) => { customFetch = fn; },
});
vm.runInContext(process.env.CHART_SCRIPT, ctx);

const scenario = vm.runInContext(`(async () => {
  const flush = async () => {
    for (let i = 0; i < 6; i++) await Promise.resolve();
  };
  const defer = () => {
    let resolve, reject;
    const promise = new Promise((res, rej) => { resolve = res; reject = rej; });
    return { promise, resolve, reject };
  };
  const jsonRes = (body, ok = true) => ({ ok, status: ok ? 200 : 500, json: async () => body });

  const calls = [];
  __setFetch((url, opts = {}) => {
    const d = defer();
    calls.push({ url, method: opts.method || "GET", body: opts.body || null, ...d });
    return d.promise;
  });

  const btn = __els.pauseBtn;
  const click = () => {
    const fns = btn.listeners.click || [];
    return Promise.all(fns.map((fn) => fn()));
  };
  const snap = () => ({
    state: pauseState, cls: btn.className, text: btn.textContent,
    disabled: btn.disabled, hidden: btn.hidden,
  });

  // Start in paused_safe.
  showPause({ state: "paused_safe", control: true, message: "at hover" });

  // 1) Poll A starts BEFORE Resume.
  const pollBefore = pollPause();
  const getBefore = calls.at(-1);

  // 2) Click Resume: safe banner must clear IMMEDIATELY, before POST resolves; button disabled.
  const resumeReq = click();
  const postResume = calls.at(-1);
  const duringResume = snap();

  // 3) Extra click while Resume is pending must be ignored (only 1 POST in flight).
  await click();
  const postCountWhilePending = calls.filter((c) => c.method === "POST").length;

  // 4) Poll B starts DURING Resume and finishes WHILE Resume is still pending -> must be discarded.
  const pollDuringFast = pollPause();
  const getDuringFast = calls.at(-1);
  getDuringFast.resolve(jsonRes({ state: "paused_safe", control: true }));
  await pollDuringFast;
  const afterPollDuringFast = snap();

  // 5) Poll C starts DURING Resume and finishes AFTER Resume settles -> must be discarded.
  const pollDuringSlow = pollPause();
  const getDuringSlow = calls.at(-1);

  // Resume POST settles with running.
  postResume.resolve(jsonRes({ state: "running", control: true }));
  await resumeReq;
  const afterResumeSettled = snap();

  // Resolve both stale polls (started before or during Resume) with paused_safe.
  getBefore.resolve(jsonRes({ state: "paused_safe", control: true }));
  getDuringSlow.resolve(jsonRes({ state: "paused_safe", control: true }));
  await Promise.all([pollBefore, pollDuringSlow]);
  const afterStalePollsOnResume = snap();

  // 6) Poll D starts AFTER Resume settles -> must be applied.
  const pollAfterResume = pollPause();
  const getAfterResume = calls.at(-1);
  getAfterResume.resolve(jsonRes({ state: "running", control: true, message: "fresh" }));
  await pollAfterResume;
  const afterFreshPoll = { ...snap(), title: btn.title };

  // 7) Same rules for Pause: stale poll started before or during Pause must be discarded.
  const pollBeforePause = pollPause();
  const getBeforePause = calls.at(-1);
  const pauseReq = click();
  const postPause = calls.at(-1);
  const duringPause = snap();

  // Click while Pause is pending is ignored.
  await click();
  const postCountDuringPause = calls.filter((c) => c.method === "POST").length;

  const pollDuringPauseFast = pollPause();
  const getDuringPauseFast = calls.at(-1);
  getDuringPauseFast.resolve(
    jsonRes({ state: "running", control: true, message: "stale-fast-pause-poll" }),
  );
  await pollDuringPauseFast;
  const afterPollDuringPauseFast = { ...snap(), title: btn.title };

  const pollDuringPauseSlow = pollPause();
  const getDuringPauseSlow = calls.at(-1);

  postPause.resolve(jsonRes({ state: "pause_requested", control: true }));
  await pauseReq;
  const afterPauseSettled = snap();

  getBeforePause.resolve(jsonRes({ state: "running", control: true }));
  getDuringPauseSlow.resolve(jsonRes({ state: "running", control: true }));
  await Promise.all([pollBeforePause, pollDuringPauseSlow]);
  const afterStalePollsOnPause = snap();

  // Poll after Pause settles IS applied.
  const pollAfterPause = pollPause();
  const getAfterPause = calls.at(-1);
  getAfterPause.resolve(jsonRes({ state: "paused_safe", control: true, message: "at hover" }));
  await pollAfterPause;
  const afterFreshPollPause = snap();

  // 8) Poll started before Resume that resolves WHILE Resume is still pending -> discarded.
  const pollPrePending = pollPause();
  const getPrePending = calls.at(-1);
  const resumeReq2 = click();
  const postResume2 = calls.at(-1);
  getPrePending.resolve(jsonRes({ state: "paused_safe", control: true }));
  await pollPrePending;
  const afterPrePendingResolved = snap();
  postResume2.resolve(jsonRes({ state: "running", control: true }));
  await resumeReq2;

  // 9) Timed-out Resume (no reply) must NOT let a later paused_safe poll restore SAFE banner
  //    until the server confirms running/idle/new pause request or a retry succeeds.
  showPause({ state: "paused_safe", control: true, message: "at hover" });
  const timedOutResume = click();
  const postTimedOut = calls.at(-1);
  postTimedOut.reject(new Error("AbortError"));
  await timedOutResume;
  const afterResumeTimeout = snap();

  const pollStillPaused = pollPause();
  calls.at(-1).resolve(
    jsonRes({ state: "paused_safe", control: true, message: "not yet written" }),
  );
  await pollStillPaused;
  const afterPausedPollPostTimeout = snap();

  // A transient poll failure must not clear resumeUncertain either.
  const pollFail = pollPause();
  calls.at(-1).reject(new Error("network"));
  await pollFail;
  const pollPausedAgain = pollPause();
  calls.at(-1).resolve(jsonRes({ state: "paused_safe", control: true, message: "still writing" }));
  await pollPausedAgain;
  const afterPausedPollAfterNetErr = snap();

  // Once the server finally reports running, resumeUncertain clears and Pause is shown again.
  const pollNowRunning = pollPause();
  calls.at(-1).resolve(jsonRes({ state: "running", control: true }));
  await pollNowRunning;
  const afterRunningConfirmed = snap();

  // Subsequent paused_safe (from a fresh pause) can show SAFE TO MOVE IPAD again.
  const pollFreshSafe = pollPause();
  calls.at(-1).resolve(jsonRes({ state: "paused_safe", control: true, message: "new pause" }));
  await pollFreshSafe;
  const afterFreshSafeAfterRecovery = snap();

  // Clicking the unconfirmed button retries Resume and clears uncertainty on 200 OK.
  const timedOutResume2 = click();
  calls.at(-1).reject(new Error("AbortError"));
  await timedOutResume2;
  const retryResume = click();
  const postRetryResume = calls.at(-1);
  postRetryResume.resolve(jsonRes({ state: "running", control: true }));
  await retryResume;
  const afterRetryResume = snap();
  await flush();

  return {
    postResumeBody: JSON.parse(postResume.body),
    postPauseBody: JSON.parse(postPause.body),
    postRetryResumeBody: JSON.parse(postRetryResume.body),
    duringResume,
    postCountWhilePending,
    afterPollDuringFast,
    afterResumeSettled,
    afterStalePollsOnResume,
    afterFreshPoll,
    duringPause,
    postCountDuringPause,
    afterPollDuringPauseFast,
    afterPauseSettled,
    afterStalePollsOnPause,
    afterFreshPollPause,
    afterPrePendingResolved,
    afterResumeTimeout,
    afterPausedPollPostTimeout,
    afterPausedPollAfterNetErr,
    afterRunningConfirmed,
    afterFreshSafeAfterRecovery,
    afterRetryResume,
  };
})()`, ctx);

scenario.then((res) => {
  process.stdout.write(JSON.stringify(res));
}).catch((err) => {
  process.stderr.write(String(err && err.stack || err));
  process.exit(1);
});
"""
    proc = subprocess.run(
        [node, "-e", runner],
        env={**os.environ, "CHART_SCRIPT": chart_script},
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.returncode == 0, f"node failed: {proc.stderr}"
    res = json.loads(proc.stdout)

    # Resume clears the safe banner immediately and disables the button while pending.
    assert res["postResumeBody"] == {"action": "resume"}
    assert res["duringResume"]["state"] != "paused_safe"
    assert "safe" not in res["duringResume"]["cls"]
    assert "SAFE TO MOVE IPAD" not in res["duringResume"]["text"]
    assert res["duringResume"]["disabled"] is True
    assert res["postCountWhilePending"] == 1

    # Poll starting and completing during pending Resume cannot restore the safe banner.
    assert res["afterPollDuringFast"]["state"] != "paused_safe"
    assert "safe" not in res["afterPollDuringFast"]["cls"]
    assert res["afterPollDuringFast"]["disabled"] is True

    # Resume settles to running; stale polls started before or during Resume are discarded.
    assert res["afterResumeSettled"]["state"] == "running"
    assert res["afterResumeSettled"]["disabled"] is False
    assert res["afterStalePollsOnResume"]["state"] == "running"
    assert "safe" not in res["afterStalePollsOnResume"]["cls"]
    assert res["afterStalePollsOnResume"]["text"] == "Pause for Bump"

    # Poll starting after Resume settles IS applied.
    assert res["afterFreshPoll"]["state"] == "running"
    assert "(fresh)" in res["afterFreshPoll"]["title"]

    # Pause enforces single-flight, disabled button, and discards stale polls.
    assert res["postPauseBody"] == {"action": "pause"}
    assert res["duringPause"]["disabled"] is True
    assert res["postCountDuringPause"] == 2
    assert "stale-fast-pause-poll" not in res["afterPollDuringPauseFast"]["title"]
    assert res["afterPollDuringPauseFast"]["disabled"] is True
    assert res["afterPauseSettled"]["state"] == "pause_requested"
    assert res["afterPauseSettled"]["disabled"] is False
    assert res["afterStalePollsOnPause"]["state"] == "pause_requested"
    assert res["afterFreshPollPause"]["state"] == "paused_safe"

    # Poll started before Resume resolving while Resume is pending cannot restore safe banner.
    assert res["afterPrePendingResolved"]["state"] != "paused_safe"
    assert "safe" not in res["afterPrePendingResolved"]["cls"]
    assert res["afterPrePendingResolved"]["disabled"] is True

    # Timed-out Resume keeps non-safe banner across paused_safe polls & transient network errors.
    for snap in (
        res["afterResumeTimeout"],
        res["afterPausedPollPostTimeout"],
        res["afterPausedPollAfterNetErr"],
    ):
        assert snap["state"] == "resuming"
        assert "safe" not in snap["cls"]
        assert "SAFE TO MOVE IPAD" not in snap["text"]
        assert "DO NOT TOUCH" in snap["text"]
        assert snap["disabled"] is False

    # Once server reports running, Resume uncertainty clears and normal Pause/Safe cycle resumes.
    assert res["afterRunningConfirmed"]["state"] == "running"
    assert res["afterRunningConfirmed"]["text"] == "Pause for Bump"
    assert res["afterFreshSafeAfterRecovery"]["state"] == "paused_safe"
    assert "SAFE TO MOVE IPAD" in res["afterFreshSafeAfterRecovery"]["text"]

    # Clicking the unconfirmed button retries Resume and restores running state on 200 OK.
    assert res["postRetryResumeBody"] == {"action": "resume"}
    assert res["afterRetryResume"]["state"] == "running"
    assert res["afterRetryResume"]["text"] == "Pause for Bump"


# -- ?ymax= outlier cap & active threshold pills -----------------------------------------------


@pytest.mark.parametrize(
    ("search", "expected_ymax", "expected_bump_pill", "expected_ymax_pill"),
    [
        ("", None, "Bump ≥ 2.0 mm", None),
        ("?ymax=", None, "Bump ≥ 2.0 mm", None),
        ("?ymax=%20", None, "Bump ≥ 2.0 mm", None),
        ("?ymax=0", None, "Bump ≥ 2.0 mm", None),
        ("?ymax=-5", None, "Bump ≥ 2.0 mm", None),
        ("?ymax=abc", None, "Bump ≥ 2.0 mm", None),
        ("?ymax=Infinity", None, "Bump ≥ 2.0 mm", None),
        ("?ymax=NaN", None, "Bump ≥ 2.0 mm", None),
        ("?ymax=10", 10, "Bump ≥ 2.0 mm", "Y cap ≤ 10 mm"),
        ("?bump=3.5&ymax=10", 10, "Bump ≥ 3.5 mm", "Y cap ≤ 10 mm"),
        ("?bump=3&ymax=2.5", 2.5, "Bump ≥ 3.0 mm", "Y cap ≤ 2.5 mm"),
        ("?ymax=1", 1, "Bump ≥ 2.0 mm", "Y cap ≤ 1 mm"),
    ],
)
def test_chart_ymax_query_param_parsing_and_pills(
    search, expected_ymax, expected_bump_pill, expected_ymax_pill
):
    snippet = r"""
return {
  ymax: YMAX_MM,
  bumpPill: __els.bumpPill.textContent,
  ymaxPillHidden: __els.ymaxPill.hidden,
  ymaxPill: __els.ymaxPill.textContent,
};
"""
    res = _run_chart_js(search, snippet)
    assert res["ymax"] == expected_ymax
    assert res["bumpPill"] == expected_bump_pill
    if expected_ymax_pill is None:
        assert res["ymaxPillHidden"] is True
        assert res["ymaxPill"] == ""
    else:
        assert res["ymaxPillHidden"] is False
        assert res["ymaxPill"] == expected_ymax_pill


def _run_chart_draw_trace(search: str, errors_list: list[float], hover_idx: int | None = None):
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    html = (SCRIPTS.parent / "chart" / "index.html").read_text(encoding="utf-8")
    match = re.search(r"<script[^>]*>(.*?)</script>", html, re.S)
    assert match, "no inline <script> found in chart/index.html"
    chart_script = match.group(1)

    runner = r"""
const vm = require("vm");
const vars = {
  "--font": "Inter", "--grid": "#1d1e21", "--text-3": "#62666d", "--good": "#40b57f",
  "--bad": "#d9434a", "--dot": "#5d6270", "--accent": "#7c84f6", "--surface": "#111214",
  "--warn": "#e8a23a", "--border-strong": "#ffffff", "--text": "#f7f8f8",
};
const ops = { arcs: [], paths: [], strokes: [], labels: [], dashedLines: [] };
let curPath = [];
let curDash = [];
const fakeCtx = {
  strokeStyle: "", fillStyle: "", lineWidth: 1, lineJoin: "", lineCap: "",
  globalAlpha: 1, font: "", textAlign: "", textBaseline: "", shadowColor: "", shadowBlur: 0,
  setTransform() {},
  clearRect() {
    ops.arcs = []; ops.paths = []; ops.strokes = []; ops.labels = []; ops.dashedLines = [];
  },
  beginPath() { curPath = []; },
  moveTo(x, y) { curPath.push(["M", x, y]); },
  lineTo(x, y) { curPath.push(["L", x, y]); },
  arc(x, y, r) { ops.arcs.push({ x, y, r, fillStyle: this.fillStyle }); },
  setLineDash(d) { curDash = d.slice(); },
  fill() {},
  stroke(p) {
    if (p && p.points) {
      ops.paths.push({ points: p.points.slice(), strokeStyle: this.strokeStyle });
      return;
    }
    if (curDash.length) {
      ops.dashedLines.push({ path: curPath.slice(), strokeStyle: this.strokeStyle });
    } else {
      ops.strokes.push({ path: curPath.slice(), strokeStyle: this.strokeStyle });
    }
  },
  fillText(text, x, y) { ops.labels.push({ text, x, y }); },
  save() {},
  restore() {},
  createLinearGradient: () => ({ addColorStop() {} }),
};
class TracingPath2D {
  constructor(other) { this.points = other ? other.points.slice() : []; }
  moveTo(x, y) { this.points.push([x, y]); }
  lineTo(x, y) { this.points.push([x, y]); }
  closePath() {}
}
const makeEl = () => ({
  hidden: false, disabled: false, textContent: "", className: "", title: "", style: {},
  firstChild: { textContent: "" },
  children: [],
  listeners: {},
  clientWidth: 800, clientHeight: 400, width: 800, height: 400,
  offsetWidth: 120, offsetHeight: 40,
  getBoundingClientRect: () => ({ left: 0, top: 0, width: 800, height: 400 }),
  classList: { remove() {}, add() {} },
  addEventListener(type, fn) { (this.listeners[type] ||= []).push(fn); },
  append(...kids) { this.children.push(...kids); },
  replaceChildren(...kids) { this.children = kids; },
  getAttribute: () => null,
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
  location: { search: process.env.CHART_SEARCH || "", hostname: "127.0.0.1" },
  URLSearchParams,
  Path2D: TracingPath2D,
  fetch: async () => ({ ok: false, status: 404 }),
  setTimeout: () => 0,
  clearTimeout: () => 0,
  AbortController,
  Number, Math, Set, Map, Date, Object, Array, JSON, Error,
  __els: els,
  __ops: ops,
  __errors: JSON.parse(process.env.CHART_ERRORS),
  __hover: JSON.parse(process.env.CHART_HOVER),
});
vm.runInContext(process.env.CHART_SCRIPT, ctx);
const res = vm.runInContext(`(() => {
  const csv = "trial_id,error_mm\\n" + __errors.map((v, i) => (i + 1) + "," + v).join("\\n");
  ({ errors, raw, ids, times } = parseCsv(csv));
  updateStats(false);
  hover = __hover;
  draw();
  showPause({ state: "paused_safe", control: true, message: "at hover" });
  return {
    layout,
    ops: __ops,
    lastStat: __els.last.textContent,
    bumpPill: __els.bumpPill.textContent,
    ymaxPill: __els.ymaxPill.textContent,
    ymaxPillHidden: __els.ymaxPill.hidden,
    tipHidden: __els.tip.hidden,
    tipHead: __els.tip.children[0] ? __els.tip.children[0].textContent : null,
    tipVal: __els.tip.children[1] ? __els.tip.children[1].textContent : null,
    tipValCls: __els.tip.children[1] ? __els.tip.children[1].className : null,
    tipMean: __els.tip.children[2] && __els.tip.children[2].children[2]
      ? __els.tip.children[2].children[2].textContent : null,
    pauseUrl: PAUSE_URL,
    pauseText: __els.pauseBtn.textContent,
    pauseCls: __els.pauseBtn.className,
  };
})()`, ctx);
process.stdout.write(JSON.stringify(res));
"""
    proc = subprocess.run(
        [node, "-e", runner],
        env={
            **os.environ,
            "CHART_SCRIPT": chart_script,
            "CHART_SEARCH": search,
            "CHART_ERRORS": json.dumps(errors_list),
            "CHART_HOVER": json.dumps(hover_idx),
        },
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.returncode == 0, f"node failed: {proc.stderr}"
    return json.loads(proc.stdout)


def test_chart_ymax_caps_plot_marks_clipped_outliers_and_preserves_true_tooltip():
    # Single 45 mm outlier among sub-mm taps.
    vals = [0.5, 0.6, 0.7, 0.5, 45.0, 0.8, 0.6]

    # Without ?ymax=: exact existing auto-scale (yMax = 46), no clipped markers or cap note.
    auto = _run_chart_draw_trace("", vals, hover_idx=4)
    assert auto["layout"]["yMax"] == 46
    assert auto["ymaxPillHidden"] is True
    assert auto["bumpPill"] == "Bump ≥ 2.0 mm"
    assert auto["tipVal"] == "45.00 mm"
    assert auto["tipValCls"] == "v"
    assert auto["tipMean"] == "9.46 mm"
    assert not [s for s in auto["ops"]["strokes"] if s["strokeStyle"] == "#e8a23a"]

    # With ?bump=3.5&ymax=10: yMax capped at 10, clipped triangle at top edge inside plot bounds,
    # unclipped tooltip and rolling mean preserved, and Pause for Bump still works intact.
    capped = _run_chart_draw_trace("?bump=3.5&ymax=10", vals, hover_idx=4)
    lay = capped["layout"]
    plot_top, plot_bottom = lay["t"], lay["h"] - lay["b"]
    assert lay["yMax"] == 10
    assert capped["bumpPill"] == "Bump ≥ 3.5 mm"
    assert capped["ymaxPillHidden"] is False
    assert capped["ymaxPill"] == "Y cap ≤ 10 mm"
    assert capped["tipVal"] == "45.00 mm (above 10 mm cap)"
    assert capped["tipValCls"] == "v clipped"
    assert capped["tipMean"] == "9.46 mm"
    assert capped["lastStat"] == "0.60"
    assert capped["pauseUrl"] == "api/pause"
    assert capped["pauseCls"] == "pause-btn safe"
    assert "SAFE TO MOVE IPAD" in capped["pauseText"]

    # Target 1 mm dashed line is visible inside the plot area.
    target_lines = [d for d in capped["ops"]["dashedLines"] if d["strokeStyle"] == "#40b57f"]
    assert len(target_lines) == 1
    assert plot_top <= target_lines[0]["path"][0][2] <= plot_bottom

    # Exactly 6 normal dot arcs (the 7th tap is clipped into an amber triangle).
    dot_arcs = [a for a in capped["ops"]["arcs"] if a["fillStyle"] == "#5d6270"]
    assert len(dot_arcs) == 6
    assert all(plot_top <= a["y"] <= plot_bottom for a in dot_arcs)

    # Exactly 1 amber clipped triangle anchored at plot_top with base strictly inside plot bounds.
    clipped_tris = [s for s in capped["ops"]["strokes"] if s["strokeStyle"] == "#e8a23a"]
    assert len(clipped_tris) == 1
    tri_ys = [pt[2] for pt in clipped_tris[0]["path"]]
    assert tri_ys[0] == pytest.approx(plot_top)
    assert all(plot_top <= y <= plot_bottom for y in tri_ys)

    # Rolling mean path points all stay inside [plot_top, plot_bottom].
    roll_paths = [p for p in capped["ops"]["paths"] if p["strokeStyle"] == "#7c84f6"]
    assert len(roll_paths) == 1
    assert all(plot_top <= pt[1] <= plot_bottom for pt in roll_paths[0]["points"])

    # Hovering a normal tap shows no cap note.
    normal_hover = _run_chart_draw_trace("?bump=3.5&ymax=10", vals, hover_idx=0)
    assert normal_hover["tipVal"] == "0.50 mm"
    assert normal_hover["tipValCls"] == "v"

    # Consecutive outliers pushing rolling mean > ymax: plotted rolling mean clamps at plot_top,
    # while the tooltip rolling mean reports the true unclipped 45.00 mm.
    high_roll = _run_chart_draw_trace("?ymax=10", [45.0, 45.0, 45.0], hover_idx=2)
    hr_top = high_roll["layout"]["t"]
    hr_roll = [p for p in high_roll["ops"]["paths"] if p["strokeStyle"] == "#7c84f6"][0]["points"]
    assert all(pt[1] == pytest.approx(hr_top) for pt in hr_roll)
    assert high_roll["tipVal"] == "45.00 mm (above 10 mm cap)"
    assert high_roll["tipMean"] == "45.00 mm"

    # When all taps are below ?ymax=10, auto-scaling below the cap is preserved (yMax = 3).
    small = _run_chart_draw_trace("?ymax=10", [0.4, 0.5, 0.6], hover_idx=None)
    assert small["layout"]["yMax"] == 3
    assert not [s for s in small["ops"]["strokes"] if s["strokeStyle"] == "#e8a23a"]

    # Boundary: ?ymax=1 keeps 1 mm target line visible; ?ymax=0.5 hides it instead of clamping it.
    at_target = _run_chart_draw_trace("?ymax=1", [0.4, 0.8], hover_idx=None)
    assert at_target["layout"]["yMax"] == 1
    assert len([d for d in at_target["ops"]["dashedLines"] if d["strokeStyle"] == "#40b57f"]) == 1

    below_target = _run_chart_draw_trace("?ymax=0.5", [0.2, 0.8], hover_idx=None)
    assert below_target["layout"]["yMax"] == 0.5
    assert not [d for d in below_target["ops"]["dashedLines"] if d["strokeStyle"] == "#40b57f"]


def test_chart_reliability_shares_far_misses_and_lost_attempts_from_id_gaps():
    snippet = r"""
const r = reliabilityStats([0.5, 1.5, 0.9, 6.0, 0.2], [5, 6, 8, 9, 12]);
const long = reliabilityStats([...Array(5).fill(3.0), ...Array(20).fill(0.5)], []);
return {
  r,
  longLast1: long.last1, longAll1: long.all1,
  noIdsLost: Number.isNaN(reliabilityStats([0.5, 0.6], [NaN, NaN]).lost),
  emptyShare: Number.isNaN(reliabilityStats([], []).all1),
  // A new run counting trial ids from 1 again is not a lost attempt.
  restartLost: reliabilityStats([0.5, 0.5], [40, 1]).lost,
};
"""
    res = _run_chart_js("", snippet)
    r = res["r"]
    assert r["n"] == 5
    assert r["all1"] == pytest.approx(0.6)  # 0.5, 0.9, 0.2 are under 1 mm
    assert r["all2"] == pytest.approx(0.8)
    assert r["far"] == 1
    assert r["lost"] == 3  # ids 7, 10 and 11 were used up by attempts that logged no tap
    assert res["longLast1"] == 1.0  # the last 20 only
    assert res["longAll1"] == pytest.approx(0.8)
    assert res["noIdsLost"] is True
    assert res["emptyShare"] is True
    assert res["restartLost"] == 0


def test_chart_speed_leaves_pauses_out_of_seconds_per_tap_but_not_run_time():
    snippet = r"""
const s = speedStats([0, 4, 8, 12, 92, 96, 100]);  // an 80 s pause for a bump
const same = speedStats([5, 5, 5]);                  // a fast simulator: taps logged ms apart
const none = speedStats([NaN, NaN]);
return {
  perTap: s.perTap, perMin: s.perMin, runS: s.runS, pauses: s.pauses, pausedS: s.pausedS,
  limit: s.limit, samples: s.samples, pauseFlags: s.gaps.map((g) => g.pause),
  samePerMinNaN: Number.isNaN(same.perMin), sameLimit: same.limit,
  noneNaN: Number.isNaN(none.perTap) && Number.isNaN(none.runS),
  durations: [fmtDuration(75), fmtDuration(4000), fmtDuration(NaN)],
};
"""
    res = _run_chart_js("", snippet)
    assert res["perTap"] == pytest.approx(4.0)
    assert res["perMin"] == pytest.approx(15.0)
    assert res["runS"] == pytest.approx(100.0)
    assert res["pauses"] == 1
    assert res["pausedS"] == pytest.approx(80.0)
    assert res["limit"] == pytest.approx(12.0)  # 3x the median gap of 4 s
    assert res["samples"] == 5
    assert res["pauseFlags"] == [False, False, False, True, False, False]
    assert res["samePerMinNaN"] is True
    assert res["sameLimit"] == 1  # the 1 s floor
    assert res["noneNaN"] is True
    assert res["durations"] == ["1:15", "1:06:40", "–"]


MAP_CSV = [
    "trial_id,target_x_mm,target_y_mm,command_x_mm,command_y_mm,touch_x_mm,touch_y_mm,error_mm,time",
    # Corrected: touch - target = (+0.3, -0.4). Uncorrected: touch - command = (+0.1, -3.0).
    "1,200,10,200.2,12.6,200.3,9.6,0.5,1000",
    "2,240,-60,240.2,-57.4,240.3,-60.4,0.5,1004",
    "4,170,50,170.2,52.6,170.3,49.6,0.5,1008",
]


def _map_snippet(csv_lines):
    return (
        f"const csv = {json.dumps(chr(10).join(csv_lines))};"
        + r"""
({ errors, raw, ids, times, points } = parseCsv(csv));
updateStats(true);
updateAnalytics();
const read = () => ({
  svg: __els.map.innerHTML, viewBox: __els.map["attr:viewBox"], empty: __els.mapEmpty.hidden,
  sub: __els.mapSub.textContent, bias: __els.bias.textContent, xy: __els.biasXY.textContent,
  label: __els.biasLabel.textContent, rawDisabled: __els.mapRaw.disabled,
  corrPressed: __els.mapCorr.ariaPressed, rawPressed: __els.mapRaw.ariaPressed,
});
const first = read();
mapMode = "uncorrected";
renderMap();
const second = read();
return {
  first, second, page: toPage(250, 30),
  cells: ["taps", "hits", "in1", "far", "lost", "perTap", "runTime"]
    .map((id) => __els[id].textContent),
};
"""
    )


def test_chart_screen_map_arrows_bias_and_uncorrected_view():
    res = _run_chart_js("", _map_snippet(MAP_CSV))
    first, second = res["first"], res["second"]
    # Page right is arm -y and page down is arm -x: the screen as seen from the arm.
    assert res["page"] == [-30, -250]
    assert first["empty"] is True
    assert len(re.findall(r'class="arr good"', first["svg"])) == 3
    assert 'class="arr bias"' in first["svg"] and 'class="scr"' in first["svg"]
    x0, y0, w, h = map(float, first["viewBox"].split())
    assert w >= 227.1 + 16 and h >= 157.8 + 16
    assert first["sub"] == "Last 3 taps, newest bold · arrows ×20"
    assert first["bias"] == "0.50 mm up & right"
    assert first["xy"] == "arm x +0.30 mm · y −0.40 mm"
    assert first["label"] == "Mean offset, last 3"
    assert (first["rawDisabled"], first["corrPressed"], first["rawPressed"]) == (
        False,
        "true",
        "false",
    )
    # Same taps without the correction: 3 mm arrows (red), mostly to the right, same zoom.
    assert len(re.findall(r'class="arr bad"', second["svg"])) == 3
    assert second["bias"] == "3.00 mm right"
    assert second["label"] == "Mean offset, last 3 uncorrected"
    assert second["sub"] == first["sub"]
    assert second["rawPressed"] == "true"
    # Reliability and speed from the same log: id 3 was lost, 4 s per tap, 8 s run.
    assert res["cells"] == ["3", "100%", "100%", "0", "1", "4.0", "0:08"]


def test_chart_screen_map_without_command_or_target_columns():
    no_command = [
        "trial_id,target_x_mm,target_y_mm,touch_x_mm,touch_y_mm,error_mm,time",
        "1,200,10,200.3,9.6,0.5,1000",
        "2,210,20,210.3,19.6,0.5,1004",
    ]
    res = _run_chart_js("?map=uncorrected", _map_snippet(no_command))
    # Without command columns only the corrected arrows exist, whatever ?map= or the buttons say.
    for view in (res["first"], res["second"]):
        assert view["rawDisabled"] is True
        assert view["corrPressed"] == "true"
        assert view["bias"] == "0.50 mm up & right"

    bare = _run_chart_js("", _map_snippet(["trial_id,error_mm", "1,0.5", "2,0.7"]))
    assert bare["first"]["empty"] is False
    assert bare["first"]["svg"] == ""
    assert bare["first"]["bias"] == "–"
    assert bare["cells"][:3] == ["2", "100%", "100%"]
    assert bare["cells"][5:] == ["–", "–"]  # no time column: no speed


def test_chart_map_query_param_starts_on_uncorrected_arrows():
    res = _run_chart_js("?map=uncorrected", _map_snippet(MAP_CSV))
    assert res["first"]["rawPressed"] == "true"
    assert res["first"]["bias"] == "3.00 mm right"
    assert _run_chart_js("?map=bogus", "return mapMode;") == "corrected"
