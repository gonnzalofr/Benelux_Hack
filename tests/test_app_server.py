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


def test_every_object_has_its_picture(server):
    for obj in server.load_objects():
        assert (server.STATIC_DIR / "images" / obj["image"]).exists()


def test_no_rotation_until_screen_size_is_known(server):
    client = server.app.test_client()
    trial = client.post("/api/next", json={"object": "mug"}).get_json()
    assert trial["angle"] == 0
    assert trial["target"] == {"x": 0.625, "y": 0.5}


def test_grab_point_turns_with_the_picture(server):
    client = server.app.test_client()
    client.get("/api/current?w=1600&h=1000")  # the page reports a 16:10 screen
    # Mug handle is 200 px right of centre (on a 1600 px wide screen). Turned 90 degrees
    # clockwise it must be 200 px below the centre: y = 0.5 + 200 / 1000.
    trial = client.post("/api/next", json={"object": "mug", "angle": 90}).get_json()
    assert trial["target"]["x"] == pytest.approx(0.5)
    assert trial["target"]["y"] == pytest.approx(0.7)

    client.post("/api/tap", json={"trial_id": trial["trial_id"], "touch": {"x": 0.5, "y": 0.7}})
    row = client.get("/api/taps").get_json()[-1]
    assert float(row["angle_deg"]) == 90 and float(row["dist"]) == pytest.approx(0)


def test_random_angle_keeps_target_on_screen(server):
    client = server.app.test_client()
    client.get("/api/current?w=1280&h=800")
    for _ in range(200):
        t = client.post("/api/next").get_json()["target"]
        assert 0.05 < t["x"] < 0.95 and 0.05 < t["y"] < 0.95


def test_trial_records_the_screen_shape_it_was_turned_for(server):
    client = server.app.test_client()
    client.get("/api/current?w=1600&h=1000")
    trial = client.post("/api/next", json={"object": "mug", "angle": 90}).get_json()
    assert trial["aspect"] == pytest.approx(1.6)
    client.get("/api/current?w=1200&h=900")  # the page reloads at another shape
    assert client.get("/api/current").get_json()["target"] == trial["target"]  # target kept


def test_bad_angles_are_clear_errors(server, monkeypatch):
    client = server.app.test_client()
    client.get("/api/current?w=1600&h=1000")
    reply = client.post("/api/next", json={"object": "mug", "angle": "x"})
    assert reply.status_code == 400 and "angle" in reply.get_json()["message"]
    monkeypatch.setenv("APP_MAX_ANGLE", "lots")
    reply = client.post("/api/next", json={"object": "mug"})
    assert reply.status_code == 500 and "APP_MAX_ANGLE" in reply.get_json()["message"]


def test_old_taps_file_is_kept_aside_not_appended_to(server):
    old_header = ",".join(server.CSV_COLUMNS[:-1])  # the 14 columns before angle_deg
    server.TAPS_FILE.write_text(old_header + "\n1,mug" + ",0" * 13 + "\n", encoding="utf-8")
    client = server.app.test_client()
    trial = client.post("/api/next").get_json()
    tap = {"trial_id": trial["trial_id"], "touch": {"x": 0.5, "y": 0.5}}
    assert client.post("/api/tap", json=tap).status_code == 200
    assert client.get("/api/taps").status_code == 200
    assert len(list(server.TAPS_FILE.parent.glob("taps-old-*.csv"))) == 1


def test_a_late_tap_is_saved_with_its_own_trials_angle(server):
    client = server.app.test_client()
    client.get("/api/current?w=1600&h=1000")
    first = client.post("/api/next", json={"object": "mug", "angle": 90}).get_json()
    client.post("/api/next", json={"object": "mug", "angle": 0})
    tap = {"trial_id": first["trial_id"], "touch": {"x": 0.5, "y": 0.5}}
    client.post("/api/tap", json=tap)  # arrives after trial 2 started
    client.post("/api/tap", json={"trial_id": 0, "touch": {"x": 0.5, "y": 0.5}})
    rows = client.get("/api/taps?since=-1").get_json()
    assert [(r["trial_id"], float(r["angle_deg"])) for r in rows] == [("1", 90.0), ("0", 0.0)]


def test_every_trial_gets_a_scene_and_it_is_saved(server):
    client = server.app.test_client()
    seen = set()
    for _ in range(100):
        scene = client.post("/api/next").get_json()["scene"]
        assert scene["bg"] in server.BACKGROUNDS
        assert 0 <= scene["light_deg"] <= 360 and 0 <= scene["light"] <= 1
        seen.add(scene["bg"])
    assert len(seen) > 3  # it really is random

    trial = client.post("/api/next", json={"bg": "wood", "light_deg": 90, "light": 1}).get_json()
    assert trial["scene"] == {"bg": "wood", "light_deg": 90, "light": 1}
    client.post("/api/tap", json={"trial_id": trial["trial_id"], "touch": {"x": 0.5, "y": 0.5}})
    row = client.get("/api/taps").get_json()[-1]
    assert (row["bg"], float(row["light_deg"]), float(row["light"])) == ("wood", 90, 1)


def test_bad_scene_is_refused(server):
    client = server.app.test_client()
    assert client.post("/api/next", json={"bg": "lava"}).status_code == 400
    assert client.post("/api/next", json={"light": 2}).status_code == 400
    assert client.post("/api/next", json={"light_deg": "x"}).status_code == 400


def test_fixed_scene_when_random_is_off(server, monkeypatch):
    monkeypatch.setenv("APP_RANDOM_SCENE", "0")
    client = server.app.test_client()
    assert client.post("/api/next").get_json()["scene"] == server.DEFAULT_SCENE


def test_manual_settings_are_used_by_every_next(server):
    client = server.app.test_client()
    reply = client.get("/api/settings").get_json()
    assert all(v is None for v in reply["settings"].values())  # random by default
    assert "wood" in reply["backgrounds"] and "mug" in reply["objects"]

    client.post("/api/settings", json={"object": "key", "bg": "wood", "light": 0.5})
    for _ in range(10):
        trial = client.post("/api/next").get_json()  # the robot loop sends no body
        assert trial["object"] == "key"
        assert trial["scene"]["bg"] == "wood" and trial["scene"]["light"] == 0.5

    client.post("/api/settings", json={"object": None, "bg": ""})  # back to random
    objects = {client.post("/api/next").get_json()["object"] for _ in range(50)}
    assert len(objects) > 1


def test_bad_settings_are_refused(server):
    client = server.app.test_client()
    assert client.post("/api/settings", json={"bg": "lava"}).status_code == 400
    assert client.post("/api/settings", json={"object": "banana"}).status_code == 400
    assert client.post("/api/settings", json={"angle": "x"}).status_code == 400
    assert client.post("/api/settings", json={"colour": "red"}).status_code == 400
    assert all(v is None for v in client.get("/api/settings").get_json()["settings"].values())
