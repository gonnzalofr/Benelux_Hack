"""Task B server: the API in app/API.md works without a robot."""

import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("flask")

SERVER = Path(__file__).resolve().parents[1] / "app" / "server.py"


@pytest.fixture
def server(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("task_b_server", SERVER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "TAPS_FILE", tmp_path / "taps.csv")
    return module


def test_tap_is_saved_with_error(server):
    client = server.app.test_client()
    trial = client.post("/api/next", json={"object": "mug"}).get_json()
    assert client.get("/api/current").get_json()["trial_id"] == trial["trial_id"]

    touch = {"x": trial["target"]["x"] + 0.1, "y": trial["target"]["y"]}
    reply = client.post("/api/tap", json={"trial_id": trial["trial_id"], "touch": touch})
    assert reply.get_json()["error"]["dx"] == pytest.approx(0.1)

    rows = client.get("/api/taps").get_json()
    assert len(rows) == 1 and rows[0]["object"] == "mug"


def test_tap_before_first_target_is_valid_json(server):
    client = server.app.test_client()
    reply = client.post("/api/tap", json={"trial_id": 0, "touch": {"x": 0.5, "y": 0.5}})
    assert reply.get_json() == {"ok": True, "error": None}
    assert client.get("/api/taps").get_json() == []  # trial-0 taps only with ?since=-1
    assert len(client.get("/api/taps?since=-1").get_json()) == 1


def test_trial_zero_tap_has_no_error_after_a_trial_started(server):
    client = server.app.test_client()
    client.post("/api/next")
    reply = client.post("/api/tap", json={"trial_id": 0, "touch": {"x": 0.5, "y": 0.5}})
    assert reply.get_json() == {"ok": True, "error": None}


def test_double_tap_saves_one_row(server):
    client = server.app.test_client()
    trial = client.post("/api/next").get_json()
    tap = {"trial_id": trial["trial_id"], "touch": {"x": 0.5, "y": 0.5}}
    assert client.post("/api/tap", json=tap).status_code == 200
    assert client.post("/api/tap", json=tap).status_code == 409
    assert len(client.get("/api/taps").get_json()) == 1


def test_a_tap_whose_save_failed_can_be_sent_again(server, monkeypatch):
    client = server.app.test_client()
    trial = client.post("/api/next").get_json()
    tap = {"trial_id": trial["trial_id"], "touch": {"x": 0.5, "y": 0.5}}
    real_save = server.save_tap

    def broken_save(row):
        raise OSError("disk full")

    monkeypatch.setattr(server, "save_tap", broken_save)
    assert client.post("/api/tap", json=tap).status_code == 500  # nothing saved
    monkeypatch.setattr(server, "save_tap", real_save)
    assert client.post("/api/tap", json=tap).status_code == 200
    assert len(client.get("/api/taps").get_json()) == 1
