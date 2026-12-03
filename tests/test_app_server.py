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
