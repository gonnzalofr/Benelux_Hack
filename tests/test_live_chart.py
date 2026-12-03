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


class FakeApi:
    def __init__(self):
        self.calls = []

    def create_repo(self, repo_id, **kwargs):
        self.calls.append(("create", repo_id, kwargs))

    def upload_file(self, **kwargs):
        self.calls.append(("upload", kwargs["repo_id"], kwargs["path_in_repo"]))


def test_push_refuses_without_yes(tap_log, capsys):
    api = FakeApi()
    code = load("push_results_hf").main(["--csv", str(tap_log), "--repo", "org/data"], api=api)
    assert code == 2
    assert api.calls == []
    assert "Dry run" in capsys.readouterr().out


def test_push_uploads_csv_card_and_space(tap_log):
    api = FakeApi()
    push = load("push_results_hf")
    argv = ["--csv", str(tap_log), "--repo", "org/data", "--space", "org/chart", "--yes"]
    assert push.main(argv, api=api) == 0
    creates = [(c[1], c[2]["repo_type"], c[2]["private"]) for c in api.calls if c[0] == "create"]
    assert creates == [("org/data", "dataset", False), ("org/chart", "space", False)]
    uploads = [c[1:] for c in api.calls if c[0] == "upload"]
    assert uploads == [
        ("org/data", "trials.csv"),
        ("org/data", "README.md"),
        ("org/chart", "index.html"),
        ("org/chart", "README.md"),
    ]


def test_dataset_card_reports_the_run(tap_log):
    push = load("push_results_hf")
    card = push.dataset_card("org/data", push.run_stats(tap_log))
    assert "30 taps" in card
    assert "data_files: trials.csv" in card
