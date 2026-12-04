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
  status: makeEl("status"),
  viewport: makeEl("viewport"),
  fingerMode: makeEl("fingerMode"),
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
  Number, Math, Set, Object, Array, JSON, Date, Error, Promise,
  __elements: elements,
  __fetchCalls: fetchCalls,
});
vm.runInContext(pageScript, ctx);
const out = vm.runInContext("(async () => { " + testSnippet + " })()", ctx);
Promise.resolve(out).then(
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
