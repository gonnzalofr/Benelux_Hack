import importlib.util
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
