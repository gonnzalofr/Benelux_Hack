"""Task B server: the API in app/API.md works without a robot."""

import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import threading
from pathlib import Path

import pytest

pytest.importorskip("flask")

SERVER = Path(__file__).resolve().parents[1] / "app" / "server.py"


@pytest.fixture
def plain_server(tmp_path, monkeypatch):
    """A fresh server with its default settings (the "plain" style: a white ring on black)."""
    spec = importlib.util.spec_from_file_location("task_b_server", SERVER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "TAPS_FILE", tmp_path / "taps.csv")
    monkeypatch.setattr(module, "CALIBRATION_FILE", tmp_path / "calibration.csv")
    return module


@pytest.fixture
def server(plain_server):
    """The server in the old "objects" style (photos, angles, scenes) that most tests here check."""
    plain_server.settings["style"] = "objects"
    return plain_server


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
    old_header = ",".join(server.CSV_COLUMNS[:-1])  # an older server: no run_id column yet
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


def test_a_late_tap_is_scored_against_its_own_trials_target(server):
    client = server.app.test_client()
    client.get("/api/current?w=1600&h=1000")
    first = client.post("/api/next", json={"object": "mug", "angle": 90}).get_json()
    second = client.post("/api/next", json={"object": "mug", "angle": 0}).get_json()
    assert first["target"] != second["target"]
    touch = {"x": first["target"]["x"] + 0.03, "y": first["target"]["y"] - 0.04}
    reply = client.post("/api/tap", json={"trial_id": first["trial_id"], "touch": touch})
    error = reply.get_json()["error"]  # arrives after trial 2 started: still trial 1's target
    assert error["dx"] == pytest.approx(0.03) and error["dy"] == pytest.approx(-0.04)
    assert error["dist"] == pytest.approx(0.05)
    row = client.get("/api/taps").get_json()[-1]
    assert float(row["target_x"]) == pytest.approx(first["target"]["x"])
    assert float(row["target_y"]) == pytest.approx(first["target"]["y"])
    assert float(row["dx"]) == pytest.approx(0.03) and float(row["angle_deg"]) == 90


def test_a_tap_for_an_unknown_trial_is_saved_without_error(server):
    client = server.app.test_client()
    client.post("/api/next")
    reply = client.post("/api/tap", json={"trial_id": 99, "touch": {"x": 0.5, "y": 0.5}})
    assert reply.status_code == 200
    body = reply.get_json()
    assert body["ok"] and body["error"] is None and "unknown" in body["note"]
    row = client.get("/api/taps").get_json()[-1]
    assert row["trial_id"] == "99" and row["touch_x"] == "0.5"
    assert row["target_x"] == row["dx"] == row["dist"] == row["angle_deg"] == ""


def test_a_tap_from_an_earlier_server_run_is_not_scored(server):
    client = server.app.test_client()
    trial = client.post("/api/next").get_json()
    tap = {"trial_id": trial["trial_id"], "touch": {"x": 0.5, "y": 0.5}, "run_id": "old"}
    body = client.post("/api/tap", json=tap).get_json()
    assert body["error"] is None and "unknown" in body["note"]


def test_trial_history_is_bounded(server, monkeypatch):
    monkeypatch.setattr(server, "TRIAL_HISTORY_SIZE", 5)
    client = server.app.test_client()
    for _ in range(8):
        client.post("/api/next")
    assert list(server.trial_history) == [4, 5, 6, 7, 8]
    reply = client.post("/api/tap", json={"trial_id": 1, "touch": {"x": 0.5, "y": 0.5}})
    assert reply.get_json()["error"] is None  # forgotten: saved, but not scored


def test_run_id_is_in_every_trial_reply_and_tap_row(server):
    client = server.app.test_client()
    assert client.get("/api/current").get_json()["run_id"] == server.RUN_ID
    trial = client.post("/api/next").get_json()
    assert trial["run_id"] == server.RUN_ID
    client.post("/api/tap", json={"trial_id": trial["trial_id"], "touch": {"x": 0.5, "y": 0.5}})
    row = client.get("/api/taps").get_json()[-1]
    assert row["run_id"] == server.RUN_ID
    header = server.TAPS_FILE.read_text(encoding="utf-8").splitlines()[0]
    assert header.split(",") == server.CSV_COLUMNS and header.endswith(
        ",angle_deg,run_id,bg,light_deg,light"
    )


def test_bench_first_trial_does_not_time_out_after_old_csv_archive(server):
    from benelux_hack.bench_app import AppClient

    # An existing taps.csv from an older server (no run_id column) already has a trial-1 row.
    old_header = ",".join(server.CSV_COLUMNS[:-1])
    server.TAPS_FILE.write_text(old_header + "\n1,mug" + ",0" * 13 + "\n", encoding="utf-8")

    flask_client = server.app.test_client()
    now = [0.0]

    def call(method: str, path: str, body: dict | None = None):
        res = flask_client.open(path, method=method, json=body)
        assert res.status_code == 200, res.get_json()
        return res.get_json()

    bench = AppClient(
        "http://fake", sleep=lambda s: now.__setitem__(0, now[0] + s), clock=lambda: now[0]
    )
    bench._call = call

    # bench.next_trial() calls POST /api/next and then counts stale rows via GET /api/taps.
    # The old-schema CSV must already be archived so stale is 0 and wait_for_tap() finds the tap.
    trial = bench.next_trial()
    assert trial.stale == 0
    bench.post_tap(trial.trial_id, (0.4, 0.6), (1280, 800))
    touch = bench.wait_for_tap(trial.trial_id, timeout=1.0, skip=trial.stale)
    assert touch == pytest.approx((0.4, 0.6))
    assert len(list(server.TAPS_FILE.parent.glob("taps-old-*.csv"))) == 1


def test_archiving_twice_in_the_same_second_keeps_both_old_files(server, monkeypatch):
    class FrozenDatetime(server.datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 12, 3, 15, 0, 0, tzinfo=tz)

    monkeypatch.setattr(server, "datetime", FrozenDatetime)
    old_header = ",".join(server.CSV_COLUMNS[:-1])
    client = server.app.test_client()
    for _ in range(2):
        server.TAPS_FILE.write_text(old_header + "\n1,mug" + ",0" * 13 + "\n", encoding="utf-8")
        trial = client.post("/api/next").get_json()
        assert (
            client.post(
                "/api/tap", json={"trial_id": trial["trial_id"], "touch": {"x": 0.5, "y": 0.5}}
            ).status_code
            == 200
        )
    assert len(list(server.TAPS_FILE.parent.glob("taps-old-*.csv"))) == 2


def test_foreign_run_tap_does_not_block_current_run_tap_in_either_order(server):
    client = server.app.test_client()

    # Order 1: a delayed tap from an earlier run arrives before this run's real tap.
    t1 = client.post("/api/next", json={"object": "mug"}).get_json()
    foreign_1 = {"trial_id": t1["trial_id"], "touch": {"x": 0.1, "y": 0.2}, "run_id": "old"}
    r_foreign = client.post("/api/tap", json=foreign_1)
    assert r_foreign.status_code == 200
    assert r_foreign.get_json()["error"] is None and "unknown" in r_foreign.get_json()["note"]
    # Duplicate from the same earlier run is still rejected.
    assert client.post("/api/tap", json=foreign_1).status_code == 409

    # Current run's tap for trial 1 must still succeed and be scored.
    real_1 = {"trial_id": t1["trial_id"], "touch": t1["target"], "run_id": server.RUN_ID}
    r_real = client.post("/api/tap", json=real_1)
    assert r_real.status_code == 200
    assert r_real.get_json()["error"]["dist"] == pytest.approx(0.0)
    # Duplicate from the current run is still rejected.
    assert client.post("/api/tap", json=real_1).status_code == 409

    # Order 2: current run taps trial 2 first (omitting run_id, like SimTapper), then earlier run.
    t2 = client.post("/api/next", json={"object": "mug"}).get_json()
    assert (
        client.post(
            "/api/tap", json={"trial_id": t2["trial_id"], "touch": t2["target"]}
        ).status_code
        == 200
    )
    r_late_foreign = client.post(
        "/api/tap",
        json={"trial_id": t2["trial_id"], "touch": {"x": 0.2, "y": 0.3}, "run_id": "old"},
    )
    assert r_late_foreign.status_code == 200
    assert (
        r_late_foreign.get_json()["error"] is None
        and "unknown" in r_late_foreign.get_json()["note"]
    )

    # Order 3: an empty-string run_id is not this server's run and must not block the current run.
    t3 = client.post("/api/next", json={"object": "mug"}).get_json()
    r_empty = client.post(
        "/api/tap", json={"trial_id": t3["trial_id"], "touch": {"x": 0.3, "y": 0.4}, "run_id": ""}
    )
    assert r_empty.status_code == 200 and r_empty.get_json()["error"] is None
    r_real_3 = client.post("/api/tap", json={"trial_id": t3["trial_id"], "touch": t3["target"]})
    assert r_real_3.status_code == 200 and r_real_3.get_json()["error"]["dist"] == pytest.approx(
        0.0
    )

    # Saved CSV rows preserve the tap's run_id (foreign taps are not stamped with server.RUN_ID).
    rows = client.get("/api/taps").get_json()
    assert [(r["trial_id"], r["run_id"], r["dist"] != "") for r in rows] == [
        ("1", "old", False),
        ("1", server.RUN_ID, True),
        ("2", server.RUN_ID, True),
        ("2", "old", False),
        ("3", "", False),
        ("3", server.RUN_ID, True),
    ]


def test_every_trial_gets_a_scene_and_it_is_saved(server, monkeypatch):
    monkeypatch.setenv("APP_RANDOM_SCENE", "1")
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
    # Random by default (the fixture chose the "objects" style).
    assert {k: v for k, v in reply["settings"].items() if k != "style"} == dict.fromkeys(
        ["object", "bg", "light_deg", "light", "angle"]
    )
    assert reply["settings"]["style"] == "objects"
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
    assert client.post("/api/settings", json={"style": "photos"}).status_code == 400
    after = client.get("/api/settings").get_json()["settings"]
    assert after.pop("style") == "objects"  # unchanged
    assert all(v is None for v in after.values())


# -- the "plain" style (the default): a white ring on black, no picture --------------------------


def _mm_apart(a, b, aspect):
    """Distance between two normalised points in mm on the 227.06 mm wide iPad screen."""
    return math.hypot((a["x"] - b["x"]) * 227.06, (a["y"] - b["y"]) * 227.06 / aspect)


def test_plain_style_is_the_default(plain_server):
    client = plain_server.app.test_client()
    reply = client.get("/api/settings").get_json()
    assert reply["settings"]["style"] == "plain" and reply["styles"] == ["plain", "objects"]
    assert client.get("/api/current").get_json()["style"] == "plain"  # before the first trial

    trial = client.post("/api/next").get_json()
    assert trial["style"] == "plain" and trial["object"] == "target"
    assert trial["image"] is None and trial["angle"] == 0
    assert trial["scene"] == plain_server.PLAIN_SCENE == {"bg": "black", "light_deg": 0, "light": 0}
    # Same shape as ever: the robot loop and the bench read these fields.
    for key in ("trial_id", "target", "run_id", "aspect", "scene", "object", "image", "angle"):
        assert key in trial
    assert trial["trial_id"] == 1

    # Object, angle and scene settings are not used in the plain style.
    client.post("/api/settings", json={"object": "mug", "angle": 45, "bg": "wood"})
    trial = client.post("/api/next", json={"object": "key"}).get_json()
    assert trial["object"] == "target" and trial["image"] is None and trial["angle"] == 0
    assert trial["scene"]["bg"] == "black"


def test_plain_targets_stay_inside_the_safe_inset_and_move_far_enough(plain_server):
    client = plain_server.app.test_client()
    assert plain_server.PLAIN_INSET_MM == 30 and plain_server.PLAIN_MIN_MOVE_MM == 25
    for aspect, query in ((227.06 / 145.28, None), (1180 / 820, "w=1180&h=820")):
        if query:
            client.get(f"/api/current?{query}")  # the page reports its screen shape
        previous = None
        for _ in range(300):
            target = client.post("/api/next").get_json()["target"]
            assert 0.132 <= target["x"] <= 0.868 and 0.2065 <= target["y"] <= 0.7935, target
            if previous is not None:
                assert _mm_apart(target, previous, aspect) >= 25 - 1e-6, (target, previous)
            previous = target


def test_plain_taps_are_scored_and_saved_like_before(plain_server):
    client = plain_server.app.test_client()
    trial = client.post("/api/next").get_json()
    touch = {"x": trial["target"]["x"] + 0.01, "y": trial["target"]["y"]}
    reply = client.post("/api/tap", json={"trial_id": trial["trial_id"], "touch": touch})
    assert reply.status_code == 200 and reply.get_json()["error"]["dx"] == pytest.approx(0.01)
    row = client.get("/api/taps").get_json()[0]
    assert row["object"] == "target" and row["angle_deg"] == "0.0" and row["bg"] == "black"
    assert sorted(row) == sorted(plain_server.CSV_COLUMNS)  # the CSV columns are unchanged


def test_style_can_be_switched_per_setting_or_per_request(plain_server):
    client = plain_server.app.test_client()
    client.get("/api/current?w=1180&h=820")
    # Per request: the old object photos, turned and on a scene.
    trial = client.post("/api/next", json={"style": "objects", "object": "mug"}).get_json()
    assert trial["style"] == "objects" and trial["image"] == "/static/images/mug.svg"
    assert client.post("/api/next", json={"style": "neon"}).status_code == 400
    # Per setting: every next trial uses it until it is set back (null = the default, plain).
    client.post("/api/settings", json={"style": "objects"})
    assert client.post("/api/next").get_json()["style"] == "objects"
    reply = client.post("/api/settings", json={"style": None}).get_json()
    assert reply["settings"]["style"] == "plain"
    assert client.post("/api/next").get_json()["image"] is None


def test_random_next_never_repeats_consecutive_object(server):
    client = server.app.test_client()
    prev = None
    for _ in range(100):
        obj = client.post("/api/next").get_json()["object"]
        assert obj != prev
        prev = obj


def test_uniform_scaling_keeps_grab_point_aligned_on_portrait_and_wide_screens(server):
    client = server.app.test_client()
    # Portrait iPad (800x1000, aspect 0.8): 16:10 SVG fits to 800x500 centred on screen.
    # Mug grab (0.625, 0.5) is 100 px right of centre; rotated 90 deg CW -> 100 px below centre.
    client.get("/api/current?w=800&h=1000")
    t0 = client.post("/api/next", json={"object": "mug", "angle": 0}).get_json()
    assert t0["target"] == {"x": pytest.approx(0.625), "y": pytest.approx(0.5)}
    t90 = client.post("/api/next", json={"object": "mug", "angle": 90}).get_json()
    assert t90["target"] == {"x": pytest.approx(0.5), "y": pytest.approx(0.6)}

    # Wide screen (2000x1000, aspect 2.0): 16:10 SVG fits to 1600x1000 centred on screen.
    # Mug grab (0.625, 0.5) is 200 px right of centre -> x = 1200 / 2000 = 0.6.
    client.get("/api/current?w=2000&h=1000")
    tw = client.post("/api/next", json={"object": "mug", "angle": 0}).get_json()
    assert tw["target"] == {"x": pytest.approx(0.6), "y": pytest.approx(0.5)}


def test_concurrent_random_next_never_repeats_consecutive_object(server, monkeypatch):
    # With only 2 objects and trial 1 = "mug", two overlapping random POST /api/next calls would
    # both see previous_object == "mug" and both pick "key" unless choice and commit share `lock`.
    two_objects = [o for o in server.load_objects() if o["object"] in ("mug", "key")]
    monkeypatch.setattr(server, "load_objects", lambda: two_objects)
    client = server.app.test_client()
    assert client.post("/api/next", json={"object": "mug"}).get_json()["object"] == "mug"

    first_in = threading.Event()
    second_in = threading.Event()
    calls = 0
    calls_lock = threading.Lock()
    real_rotate = server.rotate_point

    def slow_rotate(*args, **kwargs):
        nonlocal calls
        with calls_lock:
            calls += 1
            n = calls
        if n == 1:
            first_in.set()
            second_in.wait(timeout=0.15)
        elif n == 2:
            second_in.set()
        return real_rotate(*args, **kwargs)

    monkeypatch.setattr(server, "rotate_point", slow_rotate)

    results = []

    def call_next():
        with server.app.test_client() as c:
            results.append(c.post("/api/next").get_json())

    t1 = threading.Thread(target=call_next)
    t2 = threading.Thread(target=call_next)
    t1.start()
    assert first_in.wait(timeout=2.0)
    t2.start()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)

    ordered = sorted(results, key=lambda r: r["trial_id"])
    assert [r["object"] for r in ordered] == ["key", "mug"]


def test_explicit_object_and_single_object_catalog_work(server, monkeypatch):
    client = server.app.test_client()
    # Explicit wanted object can repeat cleanly.
    assert client.post("/api/next", json={"object": "mug"}).get_json()["object"] == "mug"
    assert client.post("/api/next", json={"object": "mug"}).get_json()["object"] == "mug"

    # Single-object catalog does not fail when picking randomly.
    only_one = [server.load_objects()[0]]
    monkeypatch.setattr(server, "load_objects", lambda: only_one)
    for _ in range(3):
        reply = client.post("/api/next")
        assert reply.status_code == 200 and reply.get_json()["object"] == only_one[0]["object"]


def test_bool_malformed_and_nonfinite_inputs_are_refused(server):
    client = server.app.test_client()

    # Booleans are not numbers in JSON (even though bool subclasses int in Python).
    for bad in ({"light": True}, {"light_deg": False}, {"angle": True}):
        assert client.post("/api/settings", json=bad).status_code == 400
        assert client.post("/api/next", json=bad).status_code == 400

    # Bad angle is rejected even before the page has reported its screen size.
    assert client.post("/api/next", json={"angle": "x"}).status_code == 400

    # Falsy non-empty object values are rejected instead of treated as random.
    for bad_obj in ({"object": False}, {"object": 0}):
        assert client.post("/api/next", json=bad_obj).status_code == 400

    # Malformed non-empty JSON bodies are rejected instead of treated as {}.
    assert (
        client.post("/api/settings", data="{bad", content_type="application/json").status_code
        == 400
    )
    assert client.post("/api/next", data="{bad", content_type="application/json").status_code == 400

    # Non-finite w/h on /api/current must not corrupt screen_aspect.
    assert client.get("/api/current?w=inf&h=1000").status_code == 200
    assert server.screen_aspect is None or math.isfinite(server.screen_aspect)


def _run_tablet_page_js(test_snippet: str) -> dict:
    """Run app/static/index.html's inline script in Node with a minimal DOM, then test_snippet."""
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    html = (SERVER.parent / "static" / "index.html").read_text(encoding="utf-8")
    match = re.search(r"<script[^>]*>(.*?)</script>", html, re.S)
    assert match, "no inline <script> found in app/static/index.html"
    page_script = match.group(1)

    runner = r"""
const vm = require("vm");
const pageScript = process.env.PAGE_SCRIPT;
const testSnippet = process.env.TEST_SNIPPET;

function makeEl(id, opts = {}) {
  const listeners = {};
  let _val = opts.value !== undefined ? String(opts.value) : "";
  const el = {
    id,
    hidden: !!opts.hidden,
    checked: !!opts.checked,
    disabled: false,
    textContent: "",
    className: "",
    src: "",
    style: {},
    children: [],
    addEventListener(type, fn) { (listeners[type] ||= []).push(fn); },
    dispatch(type, ev = {}) {
      for (const fn of listeners[type] || []) fn({ target: el, ...ev });
    },
    replaceChildren(...kids) { this.children = kids; },
    appendChild(kid) { this.children.push(kid); },
    remove() {},
  };
  Object.defineProperty(el, "value", {
    get() { return _val; },
    set(v) {
      if (opts.range) {
        const n = Number(v);
        if (Number.isFinite(n)) {
          _val = String(Math.min(opts.max, Math.max(opts.min, n)));
        }
      } else {
        _val = String(v);
      }
    },
  });
  return el;
}

const elements = {
  stage: makeEl("stage"),
  photo: makeEl("photo", { hidden: true }),
  light: makeEl("light"),
  label: makeEl("label"),
  target: makeEl("target", { hidden: true }),
  calTarget: makeEl("calTarget", { hidden: true }),
  calText: makeEl("calText", { hidden: true }),
  status: makeEl("status"),
  viewport: makeEl("viewport"),
  fingerMode: makeEl("fingerMode"),
  calibrateBtn: makeEl("calibrateBtn", { hidden: true }),
  gear: makeEl("gear"),
  panel: makeEl("panel", { hidden: true }),
  setObject: makeEl("setObject"),
  setBg: makeEl("setBg"),
  rndLightDeg: makeEl("rndLightDeg", { checked: true }),
  setLightDeg: makeEl("setLightDeg", { range: true, min: 0, max: 360, value: 315 }),
  outLightDeg: makeEl("outLightDeg"),
  rndLight: makeEl("rndLight", { checked: true }),
  setLight: makeEl("setLight", { range: true, min: 0, max: 100, value: 60 }),
  outLight: makeEl("outLight"),
  rndAngle: makeEl("rndAngle", { checked: true }),
  setAngle: makeEl("setAngle", { range: true, min: -180, max: 180, value: 0 }),
  outAngle: makeEl("outAngle"),
  allRandom: makeEl("allRandom"),
  apply: makeEl("apply"),
  plainView: makeEl("plainView"),
};

const fetchCalls = [];
const windowObj = {
  innerWidth: 1180,
  innerHeight: 820,
  devicePixelRatio: 2,
  addEventListener() {},
};
const documentObj = {
  body: makeEl("body"),
  documentElement: {},
  getElementById(id) { return elements[id] || null; },
  createElement(tag) { return makeEl(tag); },
  querySelectorAll() { return []; },
  addEventListener() {},
};
const ctx = vm.createContext({
  window: windowObj,
  document: documentObj,
  navigator: {},
  location: { search: "" },
  URLSearchParams,
  matchMedia: () => ({ matches: false }),
  fetch: async (url, init) => {
    fetchCalls.push({ url, init });
    if (String(url).startsWith("/api/settings")) {
      const body = init && init.body ? JSON.parse(init.body) : {};
      return {
        ok: true,
        status: 200,
        json: async () => ({
          settings: { object: null, bg: null, light_deg: null, light: null, angle: null, ...body },
          objects: ["mug", "key"],
          backgrounds: ["plain", "wood"],
        }),
      };
    }
    return { ok: true, status: 200, json: async () => ({ trial_id: 0, target: null }) };
  },
  setInterval: () => 0,
  setTimeout: () => 0,
  clearTimeout: () => {},
  setImmediate,
  Number, Math, Set, Object, Array, JSON, Date, Error, Promise,
  __elements: elements,
  __fetchCalls: fetchCalls,
});
vm.runInContext(pageScript, ctx);
new Promise((r) => setImmediate(r))
  .then(() => vm.runInContext("(async () => { " + testSnippet + " })()", ctx))
  .then(
    (v) => { process.stdout.write(JSON.stringify(v)); },
    (err) => { console.error(err); process.exit(1); },
  );
"""
    proc = subprocess.run(
        [node, "-e", runner],
        env={**os.environ, "PAGE_SCRIPT": page_script, "TEST_SNIPPET": test_snippet},
        capture_output=True,
        text=True,
        encoding="utf-8",  # Node writes UTF-8; Windows would decode with cp1252 by default
        check=False,
    )
    assert proc.returncode == 0, f"node failed: {proc.stderr}"
    return json.loads(proc.stdout)


def _apply_css_transform_to_grab(
    transform: str, gx: float, gy: float, w: float, h: float
) -> tuple[float, float, float, float]:
    """Compute final normalised (x, y) of SVG grab (gx, gy) and photo (sx, sy) ratio after CSS."""
    now = w / h
    scale = min(now / 1.6, 1.0)
    # Initial pixel offset from screen centre under object-fit: contain (16:10 photo).
    px = (gx - 0.5) * (1.6 * scale * h)
    py = (gy - 0.5) * (scale * h)
    # Track unit basis vectors to verify photo aspect ratio (sx/sy == 1 means no stretching).
    ux, uy = 1.0, 0.0
    vx, vy = 0.0, 1.0
    ops = re.findall(r"(translate|scale|rotate)\(([^)]+)\)", transform)
    # CSS applies transform functions right-to-left.
    for name, raw_args in reversed(ops):
        parts = [a.strip() for a in raw_args.split(",")]
        if name == "rotate":
            rad = math.radians(float(parts[0].removesuffix("deg")))
            c, s = math.cos(rad), math.sin(rad)
            px, py = px * c - py * s, px * s + py * c
            ux, uy = ux * c - uy * s, ux * s + uy * c
            vx, vy = vx * c - vy * s, vx * s + vy * c
        elif name == "scale":
            sx = float(parts[0])
            sy = float(parts[1]) if len(parts) > 1 else sx
            px, py = px * sx, py * sy
            ux, uy = ux * sx, uy * sy
            vx, vy = vx * sx, vy * sy
        elif name == "translate":
            tx = float(parts[0].removesuffix("%")) / 100.0 * w
            ty = float(parts[1].removesuffix("%")) / 100.0 * h if len(parts) > 1 else 0.0
            px, py = px + tx, py + ty
    return (0.5 + px / w, 0.5 + py / h, math.hypot(ux, uy), math.hypot(vx, vy))


def test_tablet_page_place_photo_aligns_grab_point_with_and_without_aspect(server):
    # Case 1: trial started before the page reported its screen size (aspect is None, angle is 0).
    # Test on wide (2000x1000) and portrait (1024x1234) viewports, including CodeRabbit's (0.5, 0.8)
    # and real objects (mug, pen): grab point must match target AND circles must not stretch!
    cases = [
        {"w": 2000, "h": 1000, "gx": 0.625, "gy": 0.5, "angle": 0, "aspect": None},
        {"w": 1024, "h": 1234, "gx": 0.5, "gy": 0.8, "angle": 0, "aspect": None},
        {"w": 1024, "h": 1234, "gx": 0.4434, "gy": 0.5423, "angle": 0, "aspect": None},
        {"w": 1180, "h": 820, "gx": 0.4434, "gy": 0.5423, "angle": 0, "aspect": None},
        # Case 2: trial with recorded aspect (matching viewport, and after mid-trial resize).
        {"w": 1180, "h": 820, "gx": 0.625, "gy": 0.5, "angle": 35.5, "aspect": 1180 / 820},
        {"w": 1024, "h": 1234, "gx": 0.4434, "gy": 0.5423, "angle": 90, "aspect": 1180 / 820},
        {"w": 2000, "h": 1000, "gx": 0.3688, "gy": 0.5, "angle": -125, "aspect": 1024 / 1234},
    ]
    for case in cases:
        case["target"] = server.rotate_point(
            case["gx"], case["gy"], case["angle"], case["aspect"] or server.PHOTO_ASPECT
        )

    snippet = f"""
const cases = {json.dumps(cases)};
const out = [];
for (const c of cases) {{
  window.innerWidth = c.w;
  window.innerHeight = c.h;
  trial = {{ trial_id: 1, target: c.target, angle: c.angle, aspect: c.aspect }};
  placePhoto();
  out.push(__elements.photo.style.transform || "");
}}
return out;
"""
    transforms = _run_tablet_page_js(snippet)
    for case, transform in zip(cases, transforms, strict=True):
        rx, ry, sx, sy = _apply_css_transform_to_grab(
            transform, case["gx"], case["gy"], case["w"], case["h"]
        )
        assert rx == pytest.approx(case["target"]["x"], abs=1e-4), (case, transform)
        assert ry == pytest.approx(case["target"]["y"], abs=1e-4), (case, transform)
        # When aspect is None or viewport matches trial.aspect, photo stays unstretched (sx == sy).
        if case["aspect"] is None or math.isclose(case["w"] / case["h"], case["aspect"]):
            assert sx == pytest.approx(sy, abs=1e-4), (case, transform)


def test_tablet_page_preserves_out_of_range_fixed_angle_on_apply():
    snippet = """
showSettings({
  settings: { object: null, bg: null, light_deg: null, light: null, angle: 270 },
  objects: ["mug", "key"],
  backgrounds: ["plain", "wood"],
});
const beforeLabel = __elements.outAngle.textContent;
const beforeSlider = Number(__elements.setAngle.value);

// Change ONLY the background, leave angle untouched, and click Apply.
__elements.setBg.value = "wood";
__elements.panel.dispatch("change", { target: __elements.setBg });
const afterBgOnly = panelValues();

// Now move the angle slider explicitly: Apply should send the new angle.
__elements.setAngle.value = "45";
__elements.panel.dispatch("input", { target: __elements.setAngle });
const afterAngleLabel = __elements.outAngle.textContent;
const afterAngleEdit = panelValues();

return { beforeLabel, beforeSlider, afterBgOnly, afterAngleLabel, afterAngleEdit };
"""
    res = _run_tablet_page_js(snippet)
    assert res["beforeLabel"] == "270°"
    assert res["beforeSlider"] == -90
    assert res["afterBgOnly"].get("bg") == "wood"
    assert res["afterBgOnly"].get("angle", 270) == 270
    assert res["afterAngleLabel"] == "45°"
    assert res["afterAngleEdit"]["angle"] == 45


# -- calibration mode (app/API.md "Calibration mode") ----------------------------------------


def test_normal_trials_report_calibration_false_without_corner_or_id(server):
    client = server.app.test_client()
    initial = client.get("/api/current").get_json()
    assert initial["calibration"] is False
    assert "corner" not in initial and "calibration_id" not in initial

    normal = client.post("/api/next", json={"object": "mug"}).get_json()
    assert normal["calibration"] is False
    assert "corner" not in normal and "calibration_id" not in normal

    cal = client.post("/api/next", json={"calibration": True, "corner": 0}).get_json()
    assert cal["calibration"] is True and cal["corner"] == 0 and cal["calibration_id"]

    after = client.post("/api/next", json={"object": "key"}).get_json()
    assert after["calibration"] is False
    assert "corner" not in after and "calibration_id" not in after


def test_calibration_four_corners_logged_separately_from_taps(server):
    from urllib.parse import urlencode

    client = server.app.test_client()
    # Before any calibration exists, ?id=latest returns an empty, incomplete session.
    assert client.get("/api/calibration?id=latest").get_json() == {
        "calibration_id": None,
        "complete": False,
        "taps": [],
    }
    assert client.get("/api/calibration?id=missing").status_code == 404

    # Manual settings must not interfere with calibration trials.
    client.post("/api/settings", json={"object": "mug", "bg": "wood", "angle": 45})
    client.get("/api/current?w=1180&h=820")  # demo iPad 11" CSS px -> ~100 CSS px inset

    c0 = client.post("/api/next", json={"calibration": True, "corner": 0}).get_json()
    assert c0["calibration"] is True and c0["corner"] == 0
    assert c0["object"] is None and c0["image"] is None and c0["angle"] == 0.0
    assert c0["target"]["x"] == pytest.approx(100 / 1180, abs=1e-4)
    assert c0["target"]["y"] == pytest.approx(100 / 820, abs=1e-4)
    cal_id = c0["calibration_id"]

    # Newly started calibration is immediately queryable even before corner 0's tap arrives.
    q = urlencode({"id": cal_id})
    assert client.get(f"/api/calibration?{q}").get_json() == {
        "calibration_id": cal_id,
        "complete": False,
        "taps": [],
    }

    inset = {"x": 0.085, "y": 0.122}
    expected_targets = [
        (0.085, 0.122),
        (0.915, 0.122),
        (0.915, 0.878),
        (0.085, 0.878),
    ]
    # Restart a fresh calibration with explicit inset and walk all 4 corners.
    cal_id2 = None
    trial_ids = []
    for k, (ex, ey) in enumerate(expected_targets):
        step = client.post(
            "/api/next", json={"calibration": True, "corner": k, "inset": inset}
        ).get_json()
        assert step["calibration"] is True and step["corner"] == k
        assert step["target"] == {"x": pytest.approx(ex), "y": pytest.approx(ey)}
        if k == 0:
            cal_id2 = step["calibration_id"]
            assert cal_id2 != cal_id
        else:
            assert step["calibration_id"] == cal_id2
        assert client.get("/api/current").get_json()["calibration_id"] == cal_id2
        trial_ids.append(step["trial_id"])

        tap_body = {
            "trial_id": step["trial_id"],
            "run_id": step["run_id"],
            "touch": {"x": ex + 0.002, "y": ey - 0.003},
            "touch_px": {"x": round((ex + 0.002) * 1180), "y": round((ey - 0.003) * 820)},
            "screen_px": {"w": 1180, "h": 820},
        }
        res = client.post("/api/tap", json=tap_body)
        assert res.status_code == 200
        body = res.get_json()
        assert body["ok"] is True and body["calibration"] is True
        # One-tap-per-trial rule still applies to calibration trials.
        assert client.post("/api/tap", json=tap_body).status_code == 409

        cal_state = client.get(f"/api/calibration?{urlencode({'id': cal_id2})}").get_json()
        assert cal_state["calibration_id"] == cal_id2
        assert cal_state["complete"] is (k == 3)
        assert len(cal_state["taps"]) == k + 1

    # Calibration taps live in calibration.csv ONLY, never in taps.csv or GET /api/taps.
    assert not server.TAPS_FILE.exists()
    assert client.get("/api/taps?since=-1").get_json() == []
    header = server.CALIBRATION_FILE.read_text(encoding="utf-8").splitlines()[0]
    assert header.split(",") == server.CALIBRATION_CSV_COLUMNS

    # GET /api/calibration?id=latest returns numbers as numbers (not strings).
    latest = client.get("/api/calibration?id=latest").get_json()
    assert latest["calibration_id"] == cal_id2 and latest["complete"] is True
    assert [t["trial_id"] for t in latest["taps"]] == trial_ids
    assert [t["corner"] for t in latest["taps"]] == [0, 1, 2, 3]
    first_tap = latest["taps"][0]
    assert isinstance(first_tap["trial_id"], int) and isinstance(first_tap["corner"], int)
    assert isinstance(first_tap["target"]["x"], float)
    assert isinstance(first_tap["touch"]["x"], float)
    assert first_tap["screen_px"] == {"w": 1180, "h": 820}


def test_late_calibration_tap_still_routes_to_calibration_csv(server):
    from urllib.parse import urlencode

    client = server.app.test_client()
    c0 = client.post("/api/next", json={"calibration": True, "corner": 0}).get_json()
    # A normal trial starts before corner 0's tap arrives.
    normal = client.post("/api/next", json={"object": "mug"}).get_json()
    assert normal["calibration"] is False

    reply = client.post(
        "/api/tap",
        json={
            "trial_id": c0["trial_id"],
            "run_id": c0["run_id"],
            "touch": {"x": 0.09, "y": 0.12},
            "screen_px": {"w": 1180, "h": 820},
        },
    )
    assert reply.status_code == 200 and reply.get_json()["calibration"] is True
    assert client.get("/api/taps?since=-1").get_json() == []
    cal = client.get(f"/api/calibration?{urlencode({'id': c0['calibration_id']})}").get_json()
    assert len(cal["taps"]) == 1 and cal["taps"][0]["trial_id"] == c0["trial_id"]


def test_calibration_validation_session_rules_and_screen_mode_guard(server, monkeypatch):
    client = server.app.test_client()

    # Invalid inputs -> HTTP 400.
    for bad in (
        {"calibration": "yes", "corner": 0},
        {"calibration": 1, "corner": 0},
        {"corner": 0},
        {"inset": {"x": 0.1, "y": 0.1}},
        {"calibration": True},
        {"calibration": True, "corner": -1},
        {"calibration": True, "corner": 4},
        {"calibration": True, "corner": True},
        {"calibration": True, "corner": 1.5},
        {"calibration": True, "corner": "0"},
        {"calibration": True, "corner": 0, "inset": "bad"},
        {"calibration": True, "corner": 0, "inset": {"x": 0.1}},
        {"calibration": True, "corner": 0, "inset": {"x": 0.5, "y": 0.1}},
        {"calibration": True, "corner": 0, "inset": {"x": -0.01, "y": 0.1}},
        {"calibration": True, "corner": 0, "inset": {"x": True, "y": 0.1}},
    ):
        assert client.post("/api/next", json=bad).status_code == 400, bad

    # Corner 1..3 before corner 0 is refused.
    assert client.post("/api/next", json={"calibration": True, "corner": 1}).status_code == 400

    # Frozen clock still issues unique calibration_ids for back-to-back calibrations.
    class FrozenDatetime(server.datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 12, 3, 15, 0, 0, tzinfo=tz)

    monkeypatch.setattr(server, "datetime", FrozenDatetime)
    id1 = client.post("/api/next", json={"calibration": True, "corner": 0}).get_json()[
        "calibration_id"
    ]
    id2 = client.post("/api/next", json={"calibration": True, "corner": 0}).get_json()[
        "calibration_id"
    ]
    assert id1 != id2

    # Starting a normal trial clears the active calibration so corner 1 requires corner 0 again.
    client.post("/api/next")
    assert client.post("/api/next", json={"calibration": True, "corner": 1}).status_code == 400

    # Outside app screen mode, calibration taps are refused with 423.
    c0 = client.post("/api/next", json={"calibration": True, "corner": 0}).get_json()
    client.post("/api/screen", json={"mode": "board"})
    blocked = client.post(
        "/api/tap", json={"trial_id": c0["trial_id"], "touch": {"x": 0.085, "y": 0.122}}
    )
    assert blocked.status_code == 423
    assert not server.CALIBRATION_FILE.exists()


def test_old_calibration_csv_is_archived_before_writing(server):
    server.CALIBRATION_FILE.write_text("old_col_a,old_col_b\n1,2\n", encoding="utf-8")
    client = server.app.test_client()
    c0 = client.post("/api/next", json={"calibration": True, "corner": 0}).get_json()
    assert (
        client.post(
            "/api/tap",
            json={
                "trial_id": c0["trial_id"],
                "touch": {"x": 0.085, "y": 0.122},
                "screen_px": {"w": 1180, "h": 820},
            },
        ).status_code
        == 200
    )
    assert len(list(server.CALIBRATION_FILE.parent.glob("calibration-old-*.csv"))) == 1
    header = server.CALIBRATION_FILE.read_text(encoding="utf-8").splitlines()[0]
    assert header.split(",") == server.CALIBRATION_CSV_COLUMNS


def test_tablet_page_calibration_mode_ui_and_no_error_display():
    snippet = """
let currentReply = {
  trial_id: 12, object: null, image: null,
  target: { x: 0.085, y: 0.122 }, angle: 0, aspect: 1.44, run_id: "r1",
  calibration: true, corner: 0, calibration_id: "cal-1",
};
const postedTaps = [];
const nextCalls = [];
fetch = async (url, init) => {
  if (String(url).startsWith("/api/current")) {
    return { ok: true, status: 200, json: async () => currentReply };
  }
  if (url === "/api/tap") {
    postedTaps.push(JSON.parse(init.body));
    return {
      ok: true, status: 200,
      json: async () => ({
        ok: true, error: { dx: 0.02, dy: -0.01, dist: 0.022 }, calibration: true,
      }),
    };
  }
  if (url === "/api/next") {
    nextCalls.push(init && init.body ? JSON.parse(init.body) : null);
    return { ok: true, status: 200, json: async () => ({}) };
  }
  return { ok: true, status: 200, json: async () => ({}) };
};

// Finger mode OFF (robot run): button hidden, clicking it does nothing.
const btnHiddenOff = __elements.calibrateBtn.hidden;
__elements.calibrateBtn.dispatch("click");
await poll();

const inCal = {
  photoHidden: __elements.photo.hidden,
  lightHidden: __elements.light.hidden,
  targetHidden: __elements.target.hidden,
  calTargetHidden: __elements.calTarget.hidden,
  calTargetLeft: __elements.calTarget.style.left,
  calTargetTop: __elements.calTarget.style.top,
  calTextHidden: __elements.calText.hidden,
  calText: __elements.calText.textContent,
  stageClass: __elements.stage.className,
  statusBeforeTap: __elements.status.textContent,
};

// Tap on corner 0: sends POST /api/tap, no red dot appended, no error shown, double tap ignored.
fullscreenAsked = true;
const stageChildrenBefore = __elements.stage.children.length;
await onTouch({ clientX: 100, clientY: 100 });
await onTouch({ clientX: 105, clientY: 105 });  // ignored double tap
const afterTap = {
  tapsSent: postedTaps.length,
  redDotsAdded: __elements.stage.children.length - stageChildrenBefore,
  statusAfterTap: __elements.status.textContent,
  nextCallsWithFingerOff: nextCalls.length,
};

// Switch back to a normal trial: calibration elements hidden, scene & photo restored.
currentReply = {
  trial_id: 13, object: "mug", image: "/static/images/mug.svg",
  target: { x: 0.625, y: 0.5 }, angle: 0, aspect: 1.44, run_id: "r1",
  scene: { bg: "wood", light_deg: 90, light: 0.8 }, calibration: false,
};
await poll();
const backToNormal = {
  calTargetHidden: __elements.calTarget.hidden,
  calTextHidden: __elements.calText.hidden,
  photoHidden: __elements.photo.hidden,
  lightHidden: __elements.light.hidden,
  targetHidden: __elements.target.hidden,
  stageClass: __elements.stage.className,
};

return { btnHiddenOff, inCal, afterTap, backToNormal };
"""
    res = _run_tablet_page_js(snippet)
    assert res["btnHiddenOff"] is True
    assert res["inCal"] == {
        "photoHidden": True,
        "lightHidden": True,
        "targetHidden": True,
        "calTargetHidden": False,
        "calTargetLeft": "8.5%",
        "calTargetTop": "12.2%",
        "calTextHidden": False,
        "calText": "Calibration: corner 1 of 4",
        "stageClass": "bg-calibration",
        "statusBeforeTap": "Calibration: corner 1 of 4",
    }
    assert res["afterTap"]["tapsSent"] == 1
    assert res["afterTap"]["redDotsAdded"] == 0
    assert "error" not in res["afterTap"]["statusAfterTap"].lower()
    assert res["afterTap"]["nextCallsWithFingerOff"] == 0
    assert res["backToNormal"] == {
        "calTargetHidden": True,
        "calTextHidden": True,
        "photoHidden": False,
        "lightHidden": False,
        "targetHidden": False,
        "stageClass": "bg-wood",
    }


def test_tablet_page_corner_markers_are_off_by_default_and_opt_in():
    # docs/CAMERA.md: the camera corner markers appear only with /?markers=1.
    result = _run_tablet_page_js(
        """
const byDefault = document.body.children.filter((el) => el.className === "cornerMarker").length;
const requested = ["", "?markers=0", "?markers", "?finger=1", "?markers=1", "?finger=1&markers=1"]
  .map((q) => cornerMarkersRequested(q));
showCornerMarkers();
showCornerMarkers();  // again (a resize): resizes, does not add more
const imgs = document.body.children.filter((el) => el.className === "cornerMarker");
return {
  byDefault,
  requested,
  srcs: imgs.map((el) => el.src),
  sizes: imgs.map((el) => [el.style.width, el.style.height]),
  places: imgs.map((el) => [el.style.left, el.style.right, el.style.top, el.style.bottom]),
  touches: imgs.map((el) => el.style.pointerEvents),
  errorBefore: document.body.children.filter((el) => el.className === "cornerMarkerError").length,
  errorAfter: (() => {
    imgs[0].dispatch("error");
    imgs[1].dispatch("error");  // one note, not one per image
    const notes = document.body.children.filter((el) => el.className === "cornerMarkerError");
    return [notes.length, notes[0].textContent];
  })(),
};
"""
    )
    assert result["byDefault"] == 0
    assert result["requested"] == [False, False, False, False, True, True]
    assert result["srcs"] == [f"/static/markers/m{i}.png" for i in range(4)]
    assert result["sizes"] == [["164px", "164px"]] * 4  # 20% of the 820 px short side
    assert result["places"] == [
        ["0", None, "0", None],
        [None, "0", "0", None],
        [None, "0", None, "0"],
        ["0", None, None, "0"],
    ]
    assert result["touches"] == ["none"] * 4
    assert result["errorBefore"] == 0
    assert result["errorAfter"][0] == 1
    assert "scripts/make_markers.py" in result["errorAfter"][1]


def test_tablet_page_finger_mode_calibrate_button_walks_four_corners():
    snippet = """
const timers = [];
setTimeout = (fn) => { timers.push(fn); return timers.length; };
clearTimeout = () => {};

let seq = 0;
let currentReply = { trial_id: 0, target: null, run_id: "r1", calibration: false };
const nextRequests = [];

fetch = async (url, init) => {
  if (url === "/api/next") {
    const body = init && init.body ? JSON.parse(init.body) : null;
    nextRequests.push(body);
    seq += 1;
    if (body && body.calibration) {
      currentReply = {
        trial_id: seq, object: null, image: null,
        target: { x: 0.085, y: 0.122 }, angle: 0, aspect: 1.44, run_id: "r1",
        calibration: true, corner: body.corner, calibration_id: "cal-1",
      };
    } else {
      currentReply = {
        trial_id: seq, object: "mug", image: "/static/images/mug.svg",
        target: { x: 0.625, y: 0.5 }, angle: 0, aspect: 1.44, run_id: "r1",
        scene: { bg: "plain", light_deg: 315, light: 0.6 }, calibration: false,
      };
    }
    return { ok: true, status: 200, json: async () => currentReply };
  }
  if (String(url).startsWith("/api/current")) {
    return { ok: true, status: 200, json: async () => currentReply };
  }
  if (url === "/api/tap") {
    return {
      ok: true, status: 200,
      json: async () => ({
        ok: true, error: { dx: 0, dy: 0, dist: 0 }, calibration: !!currentReply.calibration,
      }),
    };
  }
  return { ok: true, status: 200, json: async () => ({}) };
};

// Enable finger mode -> Calibrate button appears.
__elements.fingerMode.checked = true;
__elements.fingerMode.dispatch("change");
const btnHiddenOn = __elements.calibrateBtn.hidden;
fullscreenAsked = true;

// Click Calibrate -> starts corner 0.
__elements.calibrateBtn.dispatch("click");
await new Promise((r) => setImmediate(r));
await new Promise((r) => setImmediate(r));

const captions = [];
for (let k = 0; k < 4; k++) {
  captions.push(__elements.calText.textContent);
  await onTouch({ clientX: 100, clientY: 100 });
  const cb = timers.pop();
  await cb();
}

return {
  btnHiddenOn,
  captions,
  nextRequests,
  finalCalibration: trial.calibration,
  finalObject: trial.object,
};
"""
    res = _run_tablet_page_js(snippet)
    assert res["btnHiddenOn"] is False
    assert res["captions"] == [
        "Calibration: corner 1 of 4",
        "Calibration: corner 2 of 4",
        "Calibration: corner 3 of 4",
        "Calibration: corner 4 of 4",
    ]
    assert res["nextRequests"] == [
        {"calibration": True, "corner": 0},
        {"calibration": True, "corner": 1, "calibration_id": "cal-1"},
        {"calibration": True, "corner": 2, "calibration_id": "cal-1"},
        {"calibration": True, "corner": 3, "calibration_id": "cal-1"},
        None,
    ]
    assert res["finalCalibration"] is False
    assert res["finalObject"] == "mug"


def test_calibration_id_uses_utc_z_without_plus_and_works_unencoded_in_query(server):
    client = server.app.test_client()
    c0 = client.post("/api/next", json={"calibration": True, "corner": 0}).get_json()
    cal_id = c0["calibration_id"]
    assert "+" not in cal_id
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z", cal_id), cal_id

    # Works directly in a raw query string without percent-encoding.
    res = client.get(f"/api/calibration?id={cal_id}")
    assert res.status_code == 200
    assert res.get_json()["calibration_id"] == cal_id


def test_get_calibration_archives_legacy_csv_instead_of_500(server):
    # Legacy CSV has calibration_id but lacks required columns (would raise KeyError without guard).
    server.CALIBRATION_FILE.write_text(
        "calibration_id,legacy_x,legacy_y\nold-cal-1,0.1,0.2\n", encoding="utf-8"
    )
    client = server.app.test_client()

    latest = client.get("/api/calibration?id=latest")
    assert latest.status_code == 200
    assert latest.get_json() == {"calibration_id": None, "complete": False, "taps": []}
    assert len(list(server.CALIBRATION_FILE.parent.glob("calibration-old-*.csv"))) == 1

    # Explicit id lookup on a legacy CSV also archives cleanly and returns 404 (never 500).
    server.CALIBRATION_FILE.write_text(
        "calibration_id,legacy_x,legacy_y\nold-cal-2,0.3,0.4\n", encoding="utf-8"
    )
    missing = client.get("/api/calibration?id=old-cal-2")
    assert missing.status_code == 404
    assert len(list(server.CALIBRATION_FILE.parent.glob("calibration-old-*.csv"))) == 2


def test_get_calibration_skips_corrupted_rows_without_500(server):
    header = ",".join(server.CALIBRATION_CSV_COLUMNS)
    good_row = "cal-1,1,0,0.085,0.122,0.086,0.121,101,99,1180,820,2026-12-03T15:00:00Z"
    bad_row = "cal-1,notanint,0,0.085,0.122,0.086,0.121,101,99,1180,820,2026-12-03T15:00:01Z"
    server.CALIBRATION_FILE.write_text(f"{header}\n{bad_row}\n{good_row}\n", encoding="utf-8")
    client = server.app.test_client()
    res = client.get("/api/calibration?id=cal-1")
    assert res.status_code == 200
    body = res.get_json()
    assert len(body["taps"]) == 1
    assert body["taps"][0]["trial_id"] == 1


def test_get_calibration_does_not_hold_global_lock_during_disk_scan_and_bounds_scan(
    server, monkeypatch
):
    header = ",".join(server.CALIBRATION_CSV_COLUMNS)
    rows = []
    for session in range(12):
        cid = f"2026-12-03T15:00:{session:02d}.000Z"
        for corner in range(4):
            tid = session * 4 + corner + 1
            rows.append(
                f"{cid},{tid},{corner},0.1,0.1,0.1,0.1,100,100,1180,820,2026-12-03T15:00:{session:02d}Z"
            )
    server.CALIBRATION_FILE.write_text(header + "\n" + "\n".join(rows) + "\n", encoding="utf-8")

    # Bounded scan keeps at most MAX_CALIBRATION_SCAN_ROWS tail rows while still serving latest.
    monkeypatch.setattr(server, "MAX_CALIBRATION_SCAN_ROWS", 8)
    bounded = server.read_calibration_rows()
    assert len(bounded) <= 8

    # Byte-bounded tail scan skips early file bytes while preserving the latest complete session.
    monkeypatch.setattr(server, "MAX_CALIBRATION_SCAN_ROWS", 4000)
    monkeypatch.setattr(server, "MAX_CALIBRATION_SCAN_BYTES", 512)
    byte_bounded = server.read_calibration_rows()
    assert 4 <= len(byte_bounded) < len(rows)
    assert byte_bounded[-1]["calibration_id"] == "2026-12-03T15:00:11.000Z"

    # Disk scan must NOT hold the global trial lock (ordinary requests stay unblocked).
    in_scan = threading.Event()
    release_scan = threading.Event()
    real_read = server.read_calibration_rows

    def slow_read(*args, **kwargs):
        in_scan.set()
        assert release_scan.wait(timeout=2.0)
        return real_read(*args, **kwargs)

    monkeypatch.setattr(server, "read_calibration_rows", slow_read)
    result = {}

    def fetch_latest():
        with server.app.test_client() as c:
            res = c.get("/api/calibration?id=latest")
            result["status"] = res.status_code
            result["body"] = res.get_json()

    t = threading.Thread(target=fetch_latest)
    t.start()
    assert in_scan.wait(timeout=2.0)

    # While GET /api/calibration is scanning disk, global lock is free and /api/next responds.
    assert server.lock.acquire(blocking=False)
    server.lock.release()
    with server.app.test_client() as c:
        assert c.post("/api/next", json={"object": "mug"}).status_code == 200

    release_scan.set()
    t.join(timeout=5.0)
    assert result["status"] == 200
    assert result["body"]["calibration_id"] == "2026-12-03T15:00:11.000Z"
    assert result["body"]["complete"] is True
    assert len(result["body"]["taps"]) == 4


def test_concurrent_corner_zero_replacement_is_safe_and_rejects_stale_continuation(
    server, monkeypatch
):
    class FrozenDatetime(server.datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 12, 3, 15, 0, 0, tzinfo=tz)

    monkeypatch.setattr(server, "datetime", FrozenDatetime)

    n_threads = 6
    barrier = threading.Barrier(n_threads)
    replies = []
    replies_lock = threading.Lock()

    def start_cal():
        with server.app.test_client() as c:
            barrier.wait(timeout=2.0)
            res = c.post("/api/next", json={"calibration": True, "corner": 0})
            with replies_lock:
                replies.append((res.status_code, res.get_json()))

    threads = [threading.Thread(target=start_cal) for _ in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)

    assert all(code == 200 for code, _ in replies)
    cal_ids = [body["calibration_id"] for _, body in replies]
    trial_ids = [body["trial_id"] for _, body in replies]
    assert len(set(cal_ids)) == n_threads
    assert len(set(trial_ids)) == n_threads

    client = server.app.test_client()
    current_now = client.get("/api/current").get_json()
    winner_id = current_now["calibration_id"]
    assert winner_id == server.active_calibration_id
    loser_id = next(cid for cid in cal_ids if cid != winner_id)

    # Stale continuation for a replaced session is rejected (409) without mutating current.
    stale = client.post(
        "/api/next",
        json={"calibration": True, "corner": 1, "calibration_id": loser_id},
    )
    assert stale.status_code == 409
    assert client.get("/api/current").get_json() == current_now

    # Active session continues cleanly.
    ok_next = client.post(
        "/api/next",
        json={"calibration": True, "corner": 1, "calibration_id": winner_id},
    )
    assert ok_next.status_code == 200
    assert ok_next.get_json()["calibration_id"] == winner_id
    assert ok_next.get_json()["corner"] == 1

    # Invalid calibration_id usages are refused (400), and cleared sessions reject pinned id (409).
    for bad in (
        {"calibration": False, "calibration_id": winner_id},
        {"calibration": True, "corner": 0, "calibration_id": winner_id},
        {"calibration": True, "corner": 1, "calibration_id": ""},
        {"calibration": True, "corner": 1, "calibration_id": 123},
    ):
        assert client.post("/api/next", json=bad).status_code == 400, bad
    client.post("/api/next", json={"object": "mug"})
    assert (
        client.post(
            "/api/next",
            json={"calibration": True, "corner": 1, "calibration_id": winner_id},
        ).status_code
        == 409
    )


def test_post_restart_and_evicted_calibration_taps_never_mix_into_taps_csv(server, monkeypatch):
    client = server.app.test_client()

    # Case 1: post-restart late calibration tap (foreign run_id + calibration=True from page).
    res = client.post(
        "/api/tap",
        json={
            "trial_id": 1,
            "run_id": "previous-server-run",
            "calibration": True,
            "calibration_id": "2026-12-03T14:00:00.000Z",
            "corner": 0,
            "touch": {"x": 0.085, "y": 0.122},
            "screen_px": {"w": 1180, "h": 820},
        },
    )
    assert res.status_code == 200
    body = res.get_json()
    assert body["ok"] is True
    assert body["calibration"] is True
    assert body["ignored"] is True
    assert body["error"] is None
    assert not server.TAPS_FILE.exists()
    assert not server.CALIBRATION_FILE.exists()
    assert client.get("/api/taps?since=-1").get_json() == []

    # Case 2: same-run calibration trial evicted from trial_history (even without calibration flag).
    monkeypatch.setattr(server, "TRIAL_HISTORY_SIZE", 5)
    c0 = client.post("/api/next", json={"calibration": True, "corner": 0}).get_json()
    for _ in range(6):
        client.post("/api/next", json={"object": "mug"})
    assert c0["trial_id"] not in server.trial_history

    evicted = client.post(
        "/api/tap",
        json={
            "trial_id": c0["trial_id"],
            "run_id": c0["run_id"],
            "touch": {"x": 0.085, "y": 0.122},
            "screen_px": {"w": 1180, "h": 820},
        },
    )
    assert evicted.status_code == 200
    evicted_body = evicted.get_json()
    assert evicted_body["calibration"] is True
    assert evicted_body["ignored"] is True
    assert evicted_body["error"] is None
    assert not server.TAPS_FILE.exists()
    assert client.get("/api/taps?since=-1").get_json() == []

    # Case 3: invalid calibration flags or claiming calibration on a known normal trial -> 400.
    normal = client.post("/api/next", json={"object": "mug"}).get_json()
    for bad_tap in (
        {"trial_id": normal["trial_id"], "touch": {"x": 0.5, "y": 0.5}, "calibration": "yes"},
        {"trial_id": normal["trial_id"], "touch": {"x": 0.5, "y": 0.5}, "calibration_id": 123},
        {"trial_id": normal["trial_id"], "touch": {"x": 0.5, "y": 0.5}, "calibration": True},
    ):
        assert client.post("/api/tap", json=bad_tap).status_code == 400, bad_tap


def test_tablet_page_tags_calibration_taps_and_stops_advancing_on_ignored_reply():
    snippet = """
const timers = [];
setTimeout = (fn) => { timers.push(fn); return timers.length; };
clearTimeout = () => {};

let currentReply = {
  trial_id: 12, object: null, image: null,
  target: { x: 0.085, y: 0.122 }, angle: 0, aspect: 1.44, run_id: "r1",
  calibration: true, corner: 0, calibration_id: "2026-12-03T15:00:00.000Z",
};
const postedTaps = [];
fetch = async (url, init) => {
  if (String(url).startsWith("/api/current")) {
    return { ok: true, status: 200, json: async () => currentReply };
  }
  if (url === "/api/tap") {
    postedTaps.push(JSON.parse(init.body));
    return {
      ok: true, status: 200,
      json: async () => ({
        ok: true, calibration: true, ignored: true, error: null, note: "server restarted",
      }),
    };
  }
  return { ok: true, status: 200, json: async () => ({}) };
};

__elements.fingerMode.checked = true;
__elements.fingerMode.dispatch("change");
fullscreenAsked = true;
await poll();
await onTouch({ clientX: 100, clientY: 100 });

return { postedTaps, scheduledTimers: timers.length };
"""
    res = _run_tablet_page_js(snippet)
    assert len(res["postedTaps"]) == 1
    assert res["postedTaps"][0]["calibration"] is True
    assert res["postedTaps"][0]["calibration_id"] == "2026-12-03T15:00:00.000Z"
    assert res["postedTaps"][0]["corner"] == 0
    assert res["scheduledTimers"] == 0


def test_tablet_page_draws_the_plain_style_like_the_calibration_screen():
    snippet = """
// Three red dots of earlier trials are on the stage (oldest first), plus 11 more to trim.
const dots = [];
for (let i = 0; i < 13; i++) {
  const d = document.createElement("div");
  d.removed = false;
  d.remove = () => { d.removed = true; };
  dots.push(d);
}
__elements.stage.querySelectorAll = () => dots;
trial = { trial_id: 4, style: "plain", object: "target", image: null, angle: 0, aspect: 1.439,
          target: { x: 0.25, y: 0.75 }, scene: { bg: "black", light_deg: 0, light: 0 } };
draw();
const plain = {
  body: document.body.className, stage: __elements.stage.className,
  photoHidden: __elements.photo.hidden, greenRingHidden: __elements.target.hidden,
  label: __elements.label.textContent, svg: __elements.plainView.innerHTML,
  viewHidden: __elements.plainView.hidden,
  removed: dots.filter((d) => d.removed).length,
  opacities: dots.filter((d) => !d.removed).map((d) => d.style.opacity),
};
// An old server (no style) without a picture is drawn plain too.
trial = { trial_id: 5, image: null, target: null };
draw();
const noStyle = { body: document.body.className, svg: __elements.plainView.innerHTML };
// The "objects" style is drawn as before: photo, green ring, background class.
__elements.stage.querySelectorAll = () => [];
trial = { trial_id: 6, style: "objects", object: "mug", image: "/static/images/mug.svg",
          angle: 0, aspect: 1.439, target: { x: 0.6, y: 0.5 },
          scene: { bg: "wood", light_deg: 90, light: 1 } };
draw();
const objects = {
  body: document.body.className, photoHidden: __elements.photo.hidden,
  greenRingHidden: __elements.target.hidden, viewHidden: __elements.plainView.hidden,
};
return { plain, noStyle, objects };
"""
    res = _run_tablet_page_js(snippet)
    plain = res["plain"]
    assert plain["body"] == "plain" and plain["stage"] == "plain"
    assert plain["photoHidden"] and plain["greenRingHidden"] and plain["label"] == ""
    assert plain["viewHidden"] is False
    svg = plain["svg"]
    # Placed at the target in % of the screen; ring and crosshair in CSS px (1180 px = 227.06 mm).
    assert 'x="25.0000%" y="75.0000%"' in svg
    px = 1180 / 227.06
    assert f'r="{6.25 * px:.2f}" stroke-width="{1.5 * px:.2f}"' in svg  # 14 mm ring, 1.5 mm thick
    assert f'r="{3.5 * px:.2f}"' in svg  # thin inner ring
    assert f'x1="{1.5 * px:.2f}" y1="0.00" x2="{10 * px:.2f}"' in svg  # open 3 mm centre
    assert "#fff" in svg and "text" not in svg and "#00c853" not in svg
    # The 10 newest earlier dots stay, fading from 0.14 (oldest) to 0.50 (previous trial).
    assert plain["removed"] == 3
    assert plain["opacities"][0] == "0.14" and plain["opacities"][-1] == "0.50"
    assert len(plain["opacities"]) == 10
    assert res["noStyle"] == {"body": "plain", "svg": ""}
    assert res["objects"] == {
        "body": "bg-wood",
        "photoHidden": False,
        "greenRingHidden": False,
        "viewHidden": True,
    }


def test_tablet_page_plain_style_css_matches_the_probe_screen(server):
    page = server.app.test_client().get("/").get_data(as_text=True)
    assert '<body class="plain">' in page and '<div id="plainView"></div>' in page
    assert ".plain { background: #000; }" in page
    assert "#stage.plain .touch { width: 9px; height: 9px; background: #ff2b2b; }" in page
    assert "body.plain #status, body.plain #viewport, body.plain #label { display: none; }" in page
    # Nothing outside the viewport may show colour (no green edge strips): the canvas is black.
    assert "html { background: #000; }" in page and 'name="theme-color" content="#000000"' in page


# -- post-PR-#59 endpoint hardening ----------------------------------------------------------


def test_post_tap_validates_payload_and_never_poisons_taps_csv(server):
    client = server.app.test_client()
    trial = client.post("/api/next", json={"object": "mug"}).get_json()
    tid = trial["trial_id"]

    # Malformed JSON, invalid UTF-8, non-object JSON, and oversized body -> 400 / 413 JSON.
    for raw_body in (b"{bad", b"\xff\xfe", b"[1]", b"null", b'"hi"', b"123"):
        res = client.post("/api/tap", data=raw_body, content_type="application/json")
        assert res.status_code == 400, raw_body
        assert res.get_json()["ok"] is False

    # Non-finite JSON literals (NaN/Infinity) and huge overflow ints -> 400 JSON.
    for raw_body in (
        f'{{"trial_id": {tid}, "touch": {{"x": NaN, "y": 0.5}}}}',
        f'{{"trial_id": {tid}, "touch": {{"x": 0.5, "y": Infinity}}}}',
        f'{{"trial_id": {tid}, "touch": {{"x": -Infinity, "y": 0.5}}}}',
        f'{{"trial_id": {tid}, "touch": {{"x": {"9" * 400}, "y": 0.5}}}}',
    ):
        res = client.post("/api/tap", data=raw_body, content_type="application/json")
        assert res.status_code == 400, raw_body
        assert res.get_json()["ok"] is False

    # Invalid structured payloads must be rejected with 400 and never written to taps.csv.
    bad_payloads = [
        {},
        {"trial_id": tid},
        {"trial_id": tid, "touch": None},
        {"trial_id": tid, "touch": [0.5, 0.5]},
        {"trial_id": tid, "touch": {"x": 0.5}},
        {"trial_id": tid, "touch": {"x": True, "y": 0.5}},
        {"trial_id": tid, "touch": {"x": "0.5", "y": 0.5}},
        {"trial_id": tid, "touch": {"x": "abc", "y": 0.5}},
        {"trial_id": tid, "touch": {"x": -0.01, "y": 0.5}},
        {"trial_id": tid, "touch": {"x": 1.01, "y": 0.5}},
        {"trial_id": tid, "touch": {"x": 0.5, "y": -0.001}},
        {"trial_id": tid, "touch": {"x": 0.5, "y": 1.5}},
        {"trial_id": "abc", "touch": {"x": 0.5, "y": 0.5}},
        {"trial_id": "1", "touch": {"x": 0.5, "y": 0.5}},
        {"trial_id": True, "touch": {"x": 0.5, "y": 0.5}},
        {"trial_id": 1.5, "touch": {"x": 0.5, "y": 0.5}},
        {"trial_id": -1, "touch": {"x": 0.5, "y": 0.5}},
        {"trial_id": 10**12, "touch": {"x": 0.5, "y": 0.5}},
        {"trial_id": tid, "touch": {"x": 0.5, "y": 0.5}, "touch_px": "bad"},
        {"trial_id": tid, "touch": {"x": 0.5, "y": 0.5}, "touch_px": [10, 20]},
        {"trial_id": tid, "touch": {"x": 0.5, "y": 0.5}, "touch_px": {"x": True, "y": 20}},
        {"trial_id": tid, "touch": {"x": 0.5, "y": 0.5}, "screen_px": "bad"},
        {"trial_id": tid, "touch": {"x": 0.5, "y": 0.5}, "screen_px": {"w": 0, "h": 800}},
        {"trial_id": tid, "touch": {"x": 0.5, "y": 0.5}, "screen_px": {"w": -10, "h": 800}},
        {"trial_id": tid, "touch": {"x": 0.5, "y": 0.5}, "screen_px": {"w": True, "h": 800}},
        {"trial_id": tid, "touch": {"x": 0.5, "y": 0.5}, "run_id": 123},
        {"trial_id": tid, "touch": {"x": 0.5, "y": 0.5}, "run_id": "bad\nline"},
        {"trial_id": tid, "touch": {"x": 0.5, "y": 0.5}, "run_id": "x" * 200},
        {"trial_id": tid, "touch": {"x": 0.5, "y": 0.5}, "corner": -1},
        {"trial_id": tid, "touch": {"x": 0.5, "y": 0.5}, "corner": 4},
        {"trial_id": tid, "touch": {"x": 0.5, "y": 0.5}, "corner": True},
        {"trial_id": tid, "touch": {"x": 0.5, "y": 0.5}, "client_time_ms": -5},
        {"trial_id": tid, "touch": {"x": 0.5, "y": 0.5}, "client_time_ms": True},
    ]
    for bad in bad_payloads:
        res = client.post("/api/tap", json=bad)
        assert res.status_code == 400, bad
        assert res.get_json()["ok"] is False

    # Oversized JSON payload rejected with HTTP 413 JSON.
    oversized = json.dumps({"trial_id": tid, "touch": {"x": 0.5, "y": 0.5}, "pad": "x" * 70_000})
    too_big = client.post("/api/tap", data=oversized, content_type="application/json")
    assert too_big.status_code == 413
    assert too_big.get_json()["ok"] is False

    assert not server.TAPS_FILE.exists()
    assert client.get("/api/taps").status_code == 200
    assert client.get("/api/taps").get_json() == []

    # Explicit null optional fields ("touch_px": null, "screen_px": null) work cleanly.
    ok_res = client.post(
        "/api/tap",
        json={"trial_id": tid, "touch": {"x": 0.5, "y": 0.5}, "touch_px": None, "screen_px": None},
    )
    assert ok_res.status_code == 200
    assert ok_res.get_json()["ok"] is True
    assert len(client.get("/api/taps").get_json()) == 1

    # Inclusive boundary endpoints 0.0 and 1.0 are valid touch coordinates.
    for corner_touch in ({"x": 0.0, "y": 0.0}, {"x": 1.0, "y": 1.0}, {"x": 0, "y": 1}):
        t_edge = client.post("/api/next", json={"object": "mug"}).get_json()
        edge_res = client.post(
            "/api/tap", json={"trial_id": t_edge["trial_id"], "touch": corner_touch}
        )
        assert edge_res.status_code == 200, corner_touch
        assert edge_res.get_json()["ok"] is True

    # Integer pixel fields stay clean integers in taps.csv (not "563.0" / "1180.0").
    trial2 = client.post("/api/next", json={"object": "key"}).get_json()
    ok_px = client.post(
        "/api/tap",
        json={
            "trial_id": trial2["trial_id"],
            "touch": {"x": 0.5, "y": 0.5},
            "touch_px": {"x": 563, "y": 480},
            "screen_px": {"w": 1180, "h": 820},
        },
    )
    assert ok_px.status_code == 200
    row2 = client.get("/api/taps").get_json()[-1]
    assert (row2["touch_px_x"], row2["touch_px_y"], row2["screen_w"], row2["screen_h"]) == (
        "563",
        "480",
        "1180",
        "820",
    )


def test_post_tap_single_lock_prevents_screen_mode_toctou_race(server, monkeypatch):
    client = server.app.test_client()
    trial = client.post("/api/next", json={"object": "mug"}).get_json()

    # Spy on server.lock: if POST /api/tap releases the lock after checking screen["mode"] and
    # before writing the tap, flip screen["mode"] to "board" in that TOCTOU window.
    real_lock = server.lock
    acquires = 0

    class ToctouLock:
        def __enter__(self):
            nonlocal acquires
            real_lock.acquire()
            acquires += 1
            return self

        def __exit__(self, exc_type, exc, tb):
            if acquires == 1:
                server.screen["mode"] = "board"
            real_lock.release()
            return False

    monkeypatch.setattr(server, "lock", ToctouLock())
    res = client.post(
        "/api/tap", json={"trial_id": trial["trial_id"], "touch": {"x": 0.5, "y": 0.5}}
    )
    # Single-lock design acquires `lock` exactly once (atomic mode check + save).
    assert acquires == 1
    assert res.status_code == 200

    # Once switched to "board", subsequent taps see mode != "app" under that same lock -> 423.
    blocked = client.post(
        "/api/tap", json={"trial_id": trial["trial_id"], "touch": {"x": 0.5, "y": 0.5}}
    )
    assert blocked.status_code == 423


def test_get_taps_skips_corrupted_rows_without_500(server):
    header = ",".join(server.CSV_COLUMNS)
    bad_row = ",".join(["notanint", "mug"] + [""] * (len(server.CSV_COLUMNS) - 2))
    good_row = ",".join(["2", "mug"] + [""] * (len(server.CSV_COLUMNS) - 2))
    server.TAPS_FILE.write_text(f"{header}\n{bad_row}\n{good_row}\n", encoding="utf-8")

    res = server.app.test_client().get("/api/taps")
    assert res.status_code == 200
    rows = res.get_json()
    assert [r["trial_id"] for r in rows] == ["2"]


def test_default_port_validates_app_port_range(server, monkeypatch):
    from benelux_hack import config

    monkeypatch.setattr(config, "load_env", lambda *args, **kwargs: None)
    monkeypatch.delenv("APP_PORT", raising=False)
    assert server.default_port() == 5000

    monkeypatch.setenv("APP_PORT", "5055")
    assert server.default_port() == 5055

    for bad_port in ("0", "-1", "65536", "99999", "notaport"):
        monkeypatch.setenv("APP_PORT", bad_port)
        with pytest.raises(SystemExit):
            server.default_port()
