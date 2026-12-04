"""Tests for Hugging Face publishing upgrades in scripts/push_results_hf.py."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "push_results_hf.py"
CHART_PATH = REPO_ROOT / "chart" / "index.html"


def _load_push_module():
    spec = importlib.util.spec_from_file_location("push_results_hf_test_mod", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class _RecordingApi:
    def __init__(self) -> None:
        self.creates: list[tuple[str, dict]] = []
        self.commits: list[tuple[str, str, list]] = []

    def create_repo(self, repo_id: str, **kwargs) -> None:
        self.creates.append((repo_id, kwargs))

    def create_commit(self, **kwargs) -> None:
        self.commits.append((kwargs["repo_id"], kwargs["repo_type"], list(kwargs["operations"])))


@pytest.fixture
def push(monkeypatch):
    mod = _load_push_module()
    monkeypatch.setattr(mod, "add_operation", lambda upload: (upload.path_in_repo, upload.content))
    return mod


@pytest.fixture
def sample_csv(tmp_path: Path) -> Path:
    path = tmp_path / "trials.csv"
    header = (
        "trial_id,target_x_mm,target_y_mm,command_x_mm,command_y_mm,"
        "touch_x_mm,touch_y_mm,error_mm,time\n"
    )
    rows = [f"{i},220,0,216,0,220.4,0,0.4,{1700000000 + i}\n" for i in range(1, 26)]
    path.write_bytes((header + "".join(rows)).encode("utf-8"))
    return path


def test_bump_mm_patches_space_html_and_card_without_modifying_repo(push, sample_csv, capsys):
    original_chart = CHART_PATH.read_bytes()
    api = _RecordingApi()

    rc = push.main(
        [
            "--csv",
            str(sample_csv),
            "--repo",
            "org/data",
            "--space",
            "org/chart",
            "--bump-mm",
            "3.5",
            "--yes",
        ],
        api=api,
    )
    assert rc == 0
    assert CHART_PATH.read_bytes() == original_chart  # repo copy is never mutated

    out = capsys.readouterr().out
    assert "Chart: https://huggingface.co/spaces/org/chart?bump=3.5" in out

    assert len(api.commits) == 2
    ds_repo, ds_type, ds_ops = api.commits[0]
    sp_repo, sp_type, sp_ops = api.commits[1]
    assert (ds_repo, ds_type) == ("org/data", "dataset")
    assert (sp_repo, sp_type) == ("org/chart", "space")

    ds_files = {name: content for name, content in ds_ops}
    sp_files = {name: content for name, content in sp_ops}
    assert set(ds_files) == {"trials.csv", "README.md"}
    assert set(sp_files) == {"index.html", "README.md"}

    card = ds_files["README.md"].decode("utf-8")
    assert "https://huggingface.co/spaces/org/chart?bump=3.5" in card
    assert "Bump threshold: `3.5 mm`" in card

    space_html = sp_files["index.html"].decode("utf-8")
    assert (
        "const BUMP_JUMP_MM = Number.isFinite(rawBump) && rawBump > 0 ? rawBump : 3.5;"
        in space_html
    )
    assert push.BUMP_DEFAULT_JS not in space_html


def test_provenance_flags_remote_name_and_build_in_public_tags(push, sample_csv):
    api = _RecordingApi()
    rc = push.main(
        [
            "--csv",
            str(sample_csv),
            "--repo",
            "org/data",
            "--space",
            "org/chart",
            "--bump-mm",
            "2.75",
            "--corrector",
            "neural",
            "--source",
            "hardware",
            "--note",
            "Friday morning table run\nwith iPad A16",
            "--remote-name",
            "real_neural.csv",
            "--yes",
        ],
        api=api,
    )
    assert rc == 0

    ds_files = dict(api.commits[0][2])
    sp_files = dict(api.commits[1][2])
    assert set(ds_files) == {"real_neural.csv", "README.md"}
    assert ds_files["real_neural.csv"] == sample_csv.read_bytes()

    card = ds_files["README.md"].decode("utf-8")
    assert "data_files: real_neural.csv" in card
    assert "- File: `real_neural.csv`" in card
    assert "- Source: `hardware`" in card
    assert "- Corrector: `neural`" in card
    assert "- Bump threshold: `2.75 mm`" in card
    assert "- Note: Friday morning table run with iPad A16" in card
    assert "https://huggingface.co/spaces/org/chart?bump=2.75" in card

    # Build-in-Public organiser tags stay exact (including "hackhton").
    assert (
        "tags: [robotics, calibration, northstar, imec-nl-and-partners, beneluxroboticshackhton]"
        in card
    )
    assert "northstar" in card
    assert "imec NL and partners" in card
    assert "#beneluxroboticshackhton" in card

    space_html = sp_files["index.html"].decode("utf-8")
    assert "https://huggingface.co/datasets/org/data/resolve/main/real_neural.csv" in space_html
    assert (
        "const BUMP_JUMP_MM = Number.isFinite(rawBump) && rawBump > 0 ? rawBump : 2.75;"
        in space_html
    )


def test_dry_run_and_default_omitted_flags_stay_backwards_compatible(push, sample_csv, capsys):
    api = _RecordingApi()
    rc = push.main(
        [
            "--csv",
            str(sample_csv),
            "--repo",
            "org/data",
            "--remote-name",
            "real_affine.csv",
            "--corrector",
            "affine",
            "--source",
            "sim",
        ],
        api=api,
    )
    assert rc == 2
    assert api.creates == []
    assert api.commits == []
    out = capsys.readouterr().out
    assert "org/data/real_affine.csv" in out
    assert "Dry run" in out

    # Omitting optional flags preserves 2.0 default, trials.csv, and clean Space link.
    uploads = push.plan(sample_csv, "org/data", "org/chart")
    by_key = {(u.repo_type, u.path_in_repo): u.content.decode("utf-8") for u in uploads}
    assert ("dataset", "trials.csv") in by_key
    card = by_key[("dataset", "README.md")]
    assert "data_files: trials.csv" in card
    assert "- Source: `unspecified`" in card
    assert "Bump threshold:" not in card
    assert "https://huggingface.co/spaces/org/chart" in card
    assert "?bump=" not in card
    assert push.BUMP_DEFAULT_JS in by_key[("space", "index.html")]


@pytest.mark.parametrize(
    "bad_name",
    [
        "../evil.csv",
        "..\\evil.csv",
        "subdir/trials.csv",
        "subdir\\trials.csv",
        "/etc/passwd.csv",
        ".hidden.csv",
        "foo..bar.csv",
        "trials.txt",
        "",
        "trials.csv\n",
        "bad name.csv",
    ],
)
def test_invalid_remote_name_rejected(push, sample_csv, bad_name):
    with pytest.raises(ValueError, match="--remote-name"):
        push.validate_remote_name(bad_name)
    with pytest.raises(SystemExit) as exc:
        push.main(["--csv", str(sample_csv), "--remote-name", bad_name], api=_RecordingApi())
    assert exc.value.code == 2


@pytest.mark.parametrize("bad_bump", [0.0, -2.5, float("nan"), float("inf"), float("-inf"), True])
def test_invalid_bump_mm_rejected(push, bad_bump):
    with pytest.raises(ValueError, match="--bump-mm"):
        push.validate_bump_mm(bad_bump)


@pytest.mark.parametrize("bad_cli", ["0", "-1.5", "nan", "inf"])
def test_invalid_bump_mm_cli_rejected(push, sample_csv, bad_cli):
    with pytest.raises(SystemExit) as exc:
        push.main(["--csv", str(sample_csv), "--bump-mm", bad_cli], api=_RecordingApi())
    assert exc.value.code == 2


def test_invalid_source_rejected(push, sample_csv):
    with pytest.raises(ValueError, match="--source"):
        push.validate_source("invalid")
    with pytest.raises(SystemExit) as exc:
        push.main(["--csv", str(sample_csv), "--source", "invalid"], api=_RecordingApi())
    assert exc.value.code == 2


def test_patched_space_html_bump_default_executes_in_node(push, sample_csv):
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")

    uploads = push.plan(sample_csv, "org/data", "org/chart", bump_mm=4.25)
    space_html = next(
        u.content.decode("utf-8")
        for u in uploads
        if u.repo_type == "space" and u.path_in_repo == "index.html"
    )
    match = re.search(r"<script[^>]*>(.*?)</script>", space_html, re.S)
    assert match is not None
    script = match.group(1)

    runner = r"""
const vm = require("vm");
const makeEl = () => ({
  hidden: false, textContent: "", className: "", style: {}, firstChild: { textContent: "" },
  children: [], listeners: {}, clientWidth: 800, clientHeight: 400, width: 800, height: 400,
  addEventListener() {}, replaceChildren() {}, getAttribute: () => null,
  getContext: () => ({
    setTransform() {}, clearRect() {}, beginPath() {}, moveTo() {}, lineTo() {},
    stroke() {}, fillText() {}, setLineDash() {}, arc() {}, fill() {}, save() {}, restore() {},
    createLinearGradient: () => ({ addColorStop() {} }),
  }),
});
function runWith(search) {
  const els = {};
  const ctx = vm.createContext({
    window: { devicePixelRatio: 1, addEventListener() {} },
    document: {
      documentElement: {},
      getElementById: (id) => (els[id] ||= makeEl()),
      createElement: makeEl,
    },
    getComputedStyle: () => ({ getPropertyValue: () => "" }),
    location: { search, hostname: "example.hf.space" },
    URLSearchParams,
    fetch: async () => ({ ok: false, status: 404 }),
    setTimeout: () => 0,
    clearTimeout: () => 0,
    AbortController,
    Number, Math, Set, Map, Date, Object, Array, JSON, Error,
  });
  vm.runInContext(process.env.SPACE_SCRIPT, ctx);
  return vm.runInContext("({ bump: BUMP_JUMP_MM, csvUrl: CSV_URL })", ctx);
}
process.stdout.write(JSON.stringify({ def: runWith(""), override: runWith("?bump=6.5") }));
"""
    proc = subprocess.run(
        [node, "-e", runner],
        env={**os.environ, "SPACE_SCRIPT": script},
        capture_output=True,
        text=True,
        check=True,
    )
    res = json.loads(proc.stdout)
    assert res["def"]["bump"] == pytest.approx(4.25)
    assert (
        res["def"]["csvUrl"] == "https://huggingface.co/datasets/org/data/resolve/main/trials.csv"
    )
    assert res["override"]["bump"] == pytest.approx(6.5)
