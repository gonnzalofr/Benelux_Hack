import csv
import importlib.util
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest

from benelux_hack import config
from benelux_hack.bench import (
    AffineCorrector,
    MapCorrector,
    MeanOffsetCorrector,
    NoCorrection,
    TrialLog,
)
from benelux_hack.bench_app import (
    AppClient,
    AppError,
    SimTapper,
    calibrate_via_app,
    default_url,
    mm_to_norm,
    norm_to_mm,
    norm_to_px,
    px_to_norm,
    run_app_trial,
    run_calibration_via_app,
)
from benelux_hack.bench_sim import CENTRE_MM, SIZE_PX, SimTablet, nominal_frame
from benelux_hack.dobot import DobotError, WorkspaceError

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_tap_bench.py"
GRABS = [(0.30, 0.45), (0.65, 0.35), (0.50, 0.70)]  # like app/objects.json


class FakeApp:
    """In-memory stand-in for app/server.py, following app/API.md (rows come back as strings)."""

    def __init__(self) -> None:
        self.trial_id = 0
        self.target = None
        self.rows: list[dict] = []
        self.cal_seq = 0
        self.active_cal_id: str | None = None
        self.cal_trials: dict[int, tuple[str, int, dict]] = {}
        self.cal_taps: dict[str, list[dict]] = {}

    def restart(self) -> None:
        """The server restarts: trial ids start again, results/taps.csv keeps its rows."""
        self.trial_id, self.target, self.active_cal_id = 0, None, None
        self.cal_trials.clear()

    def handle(self, method: str, path: str, body: dict | None = None):
        url = urlparse(path)
        if (method, url.path) == ("POST", "/api/next"):
            payload = body or {}
            self.trial_id += 1
            if payload.get("calibration"):
                corner = int(payload["corner"])
                inset = payload.get("inset") or {"x": 0.085, "y": 0.122}
                ix, iy = float(inset["x"]), float(inset["y"])
                corners = [
                    (ix, iy),
                    (1.0 - ix, iy),
                    (1.0 - ix, 1.0 - iy),
                    (ix, 1.0 - iy),
                ]
                tx, ty = corners[corner]
                self.target = {"x": round(tx, 5), "y": round(ty, 5)}
                if corner == 0:
                    self.cal_seq += 1
                    self.active_cal_id = f"2026-12-03T15:02:{self.cal_seq:02d}.000Z"
                    self.cal_taps[self.active_cal_id] = []
                else:
                    req_id = payload.get("calibration_id")
                    if req_id is not None and req_id != self.active_cal_id:
                        raise AppError(
                            f"POST /api/next: HTTP 409 calibration session {req_id!r} replaced"
                        )
                assert self.active_cal_id is not None
                self.cal_trials[self.trial_id] = (self.active_cal_id, corner, self.target)
                return {
                    "trial_id": self.trial_id,
                    "object": None,
                    "image": None,
                    "target": self.target,
                    "calibration": True,
                    "corner": corner,
                    "calibration_id": self.active_cal_id,
                }
            self.active_cal_id = None
            self.target = dict(zip("xy", GRABS[self.trial_id % len(GRABS)], strict=True))
            return {
                "trial_id": self.trial_id,
                "object": "mug",
                "target": self.target,
                "calibration": False,
            }
        if (method, url.path) == ("GET", "/api/current"):
            return {"trial_id": self.trial_id, "target": self.target, "calibration": False}
        if (method, url.path) == ("POST", "/api/tap"):
            touch = body["touch"]
            screen_px = body.get("screen_px") or {}
            trial_id = body["trial_id"]
            if trial_id in self.cal_trials:
                cal_id, corner, target = self.cal_trials[trial_id]
                self.cal_taps[cal_id].append(
                    {
                        "trial_id": trial_id,
                        "corner": corner,
                        "target": target,
                        "touch": {"x": float(touch["x"]), "y": float(touch["y"])},
                        "screen_px": {"w": screen_px.get("w"), "h": screen_px.get("h")},
                    }
                )
                return {"ok": True, "calibration": True}
            row = {
                "trial_id": trial_id,
                "touch_x": touch["x"],
                "touch_y": touch["y"],
                "screen_w": "" if screen_px.get("w") is None else screen_px["w"],
                "screen_h": "" if screen_px.get("h") is None else screen_px["h"],
            }
            self.rows.append({k: str(v) for k, v in row.items()})
            return {"ok": True}
        if (method, url.path) == ("GET", "/api/taps"):
            since = int(parse_qs(url.query).get("since", ["0"])[0])
            return [r for r in self.rows if int(r["trial_id"]) > since]
        if (method, url.path) == ("GET", "/api/calibration"):
            wanted = parse_qs(url.query).get("id", ["latest"])[0]
            cal_id = (
                (list(self.cal_taps)[-1] if self.cal_taps else None)
                if wanted == "latest"
                else wanted
            )
            taps = self.cal_taps.get(cal_id, []) if cal_id else []
            complete = {t["corner"] for t in taps}.issuperset(range(4))
            return {"calibration_id": cal_id, "complete": complete, "taps": list(taps)}
        raise AssertionError(f"unexpected {method} {path}")


@pytest.fixture
def app():
    return FakeApp()


@pytest.fixture
def client(app):
    client = AppClient("http://fake", sleep=lambda s: None)
    client._call = app.handle
    return client


def quiet_tablet(**kw):
    return SimTablet(**{"nonlinearity_mm": 0.0, "noise_mm": 0.0, **kw})


# -- coordinates -----------------------------------------------------------------------------


def test_normalised_and_frame_pixels_share_the_top_left_origin():
    frame = nominal_frame()
    assert norm_to_px((0.0, 0.0), SIZE_PX) == (0.0, 0.0)
    assert norm_to_px((1.0, 1.0), SIZE_PX) == SIZE_PX
    centre = norm_to_mm(frame, (0.5, 0.5))
    assert centre == pytest.approx(CENTRE_MM)
    # Screen top is away from the arm (+x), screen left is the arm's left (+y): y is not flipped
    # twice, so moving down the screen comes towards the arm.
    top_left = norm_to_mm(frame, (0.0, 0.0))
    assert top_left[0] > centre[0] and top_left[1] > centre[1]
    assert norm_to_mm(frame, (0.5, 0.9))[0] < centre[0]
    assert norm_to_mm(frame, (0.9, 0.5))[1] < centre[1]


@pytest.mark.parametrize("p", [(0.0, 0.0), (1.0, 1.0), (0.3, 0.45), (0.92, 0.07)])
def test_coordinates_round_trip(p):
    frame = nominal_frame()
    assert px_to_norm(norm_to_px(p, SIZE_PX), SIZE_PX) == pytest.approx(p)
    assert mm_to_norm(frame, norm_to_mm(frame, p)) == pytest.approx(p)


def test_sim_touch_reported_normalised_lands_back_on_the_command():
    tablet = quiet_tablet(offset_mm=(0.0, 0.0), rotation_deg=0.0, scale=1.0)
    for command in [(200.0, 30.0), (260.0, -80.0)]:
        touch = px_to_norm(tablet.tap(command), SIZE_PX)
        assert norm_to_mm(nominal_frame(), touch) == pytest.approx(command)


# -- client ----------------------------------------------------------------------------------


def test_default_url_uses_ipv4_loopback(monkeypatch):
    env: dict[str, str] = {}
    monkeypatch.setattr(config, "get", lambda name: env.get(name))
    assert default_url() == "http://127.0.0.1:5000"
    env["APP_PORT"] = "5055"
    assert default_url() == "http://127.0.0.1:5055"
    env["APP_URL"] = "http://192.168.1.5:5000"
    assert default_url() == "http://192.168.1.5:5000"


def test_wait_for_tap_skips_taps_left_from_an_earlier_server_run(app, client):
    tapper = SimTapper(client, quiet_tablet())
    first = client.next_trial()
    tapper.tap(first.trial_id, (220.0, 0.0))
    app.restart()
    again = client.next_trial()
    assert again.trial_id == first.trial_id and again.stale == 1
    tapper.tap(again.trial_id, (250.0, 40.0))
    touch = client.wait_for_tap(again.trial_id, timeout=1.0, skip=again.stale)
    assert touch == pytest.approx(px_to_norm(quiet_tablet().tap((250.0, 40.0)), SIZE_PX))


def test_wait_for_tap_times_out(client):
    now = [0.0]
    client.clock = lambda: now[0]
    client.sleep = lambda s: now.__setitem__(0, now[0] + s)
    trial = client.next_trial()
    with pytest.raises(TimeoutError, match="finger mode"):
        client.wait_for_tap(trial.trial_id, timeout=2.0)


class _Handler(BaseHTTPRequestHandler):
    app: FakeApp

    def _reply(self, body: dict | None) -> None:
        payload = json.dumps(self.app.handle(self.command, self.path, body)).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):  # noqa: N802
        self._reply(None)

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        self._reply(json.loads(self.rfile.read(length) or b"{}"))

    def log_message(self, *args):
        pass


def test_client_talks_http_and_json(app):
    handler = type("Handler", (_Handler,), {"app": app})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)  # port 0: any free port
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        client = AppClient(f"http://127.0.0.1:{server.server_port}/")
        trial = client.next_trial()
        client.post_tap(trial.trial_id, (0.25, 0.75), SIZE_PX)
        assert client.wait_for_tap(trial.trial_id, timeout=1.0) == (0.25, 0.75)
        assert client.current()["trial_id"] == trial.trial_id
    finally:
        server.shutdown()
        server.server_close()
    with pytest.raises(AppError, match="cannot reach"):
        client.current()


# -- loop ------------------------------------------------------------------------------------


def test_loop_learns_through_the_app_and_logs_app_trial_ids(app, client, tmp_path):
    tablet = SimTablet(offset_mm=(4.0, -3.0), rotation_deg=2.0, seed=3)
    frame = nominal_frame()
    corrector = AffineCorrector(centre=CENTRE_MM)
    path = tmp_path / "trials.csv"
    with TrialLog(path) as log:
        errors = [
            run_app_trial(client, frame, corrector, SimTapper(client, tablet), log)[1]
            for _ in range(30)
        ]
    assert errors[0] > 3.0
    assert sum(errors[-10:]) / 10 < 1.0
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    assert [int(r["trial_id"]) for r in rows] == list(range(1, 31))
    assert len(app.rows) == 30
    target = norm_to_mm(frame, GRABS[1])  # trial 1 showed GRABS[1]
    assert float(rows[0]["target_x_mm"]) == pytest.approx(target[0], abs=1e-3)


def test_loop_with_a_fake_tapper(client):
    class Tapper:
        """Lands exactly 2 mm further from the arm (+x) than commanded."""

        def tap(self, trial_id, command):
            touch = mm_to_norm(nominal_frame(), (command[0] + 2.0, command[1]))
            client.post_tap(trial_id, touch, SIZE_PX)

    _, error = run_app_trial(client, nominal_frame(), NoCorrection(), Tapper())
    assert error == pytest.approx(2.0)


def test_calibration_through_the_app_absorbs_mounting_error(app, client):
    tablet = quiet_tablet(offset_mm=(4.0, -3.0), rotation_deg=2.0)
    frame = calibrate_via_app(client, SimTapper(client, tablet), nominal_frame(), timeout=1.0)
    assert app.rows == []  # calibration taps stay out of taps.csv / GET /api/taps
    assert len(app.cal_taps) == 1
    assert len(next(iter(app.cal_taps.values()))) == 4
    for command in [(200.0, 30.0), (250.0, -60.0)]:
        touch = px_to_norm(tablet.tap(command), SIZE_PX)
        assert norm_to_mm(frame, touch) == pytest.approx(command, abs=1e-6)


def test_calibration_through_real_flask_app_keeps_taps_csv_clean(tmp_path, monkeypatch):
    pytest.importorskip("flask")
    server_path = Path(__file__).resolve().parents[1] / "app" / "server.py"
    spec = importlib.util.spec_from_file_location("task_b_server_e2e_cal", server_path)
    server_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(server_mod)
    monkeypatch.setattr(server_mod, "TAPS_FILE", tmp_path / "taps.csv")
    monkeypatch.setattr(server_mod, "CALIBRATION_FILE", tmp_path / "calibration.csv")

    flask_client = server_mod.app.test_client()

    def call(method: str, path: str, body: dict | None = None):
        res = flask_client.open(path, method=method, json=body)
        assert res.status_code == 200, res.get_json()
        return res.get_json()

    client = AppClient("http://fake", sleep=lambda s: None)
    client._call = call

    # Pre-populate an older completed calibration so we prove the run never reuses it.
    tablet_old = quiet_tablet(offset_mm=(6.0, 6.0))
    old_cal = run_calibration_via_app(
        client, SimTapper(client, tablet_old), nominal_frame(), timeout=1.0
    )

    tablet = quiet_tablet(offset_mm=(4.0, -3.0), rotation_deg=2.0)
    cal = run_calibration_via_app(client, SimTapper(client, tablet), nominal_frame(), timeout=1.0)
    assert cal.calibration_id != old_cal.calibration_id
    assert cal.screen_px == (float(SIZE_PX[0]), float(SIZE_PX[1]))
    assert client.calibration(cal.calibration_id)["complete"] is True
    assert not server_mod.TAPS_FILE.exists()

    # Subsequent normal trials land in taps.csv with zero error thanks to the fresh frame.
    _, error = run_app_trial(
        client,
        cal.frame,
        NoCorrection(),
        SimTapper(client, tablet),
        expected_screen_px=cal.screen_px,
    )
    assert error == pytest.approx(0.0, abs=1e-4)
    assert len(client.taps(since=-1)) == 1
    cal_rows = list(csv.DictReader(server_mod.CALIBRATION_FILE.open(encoding="utf-8")))
    assert len(cal_rows) == 8  # 4 from old_cal + 4 from cal


def test_calibration_aborts_without_clobbering_concurrent_corner_zero_session(
    tmp_path, monkeypatch
):
    pytest.importorskip("flask")
    server_path = Path(__file__).resolve().parents[1] / "app" / "server.py"
    spec = importlib.util.spec_from_file_location("task_b_server_concurrent_cal", server_path)
    server_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(server_mod)
    monkeypatch.setattr(server_mod, "TAPS_FILE", tmp_path / "taps.csv")
    monkeypatch.setattr(server_mod, "CALIBRATION_FILE", tmp_path / "calibration.csv")

    flask_client = server_mod.app.test_client()

    def call(method: str, path: str, body: dict | None = None):
        res = flask_client.open(path, method=method, json=body)
        if res.status_code != 200:
            raise AppError(f"{method} {path}: HTTP {res.status_code} {res.get_data()[:200]!r}")
        return res.get_json()

    client = AppClient("http://fake", sleep=lambda s: None)
    client._call = call
    tablet = quiet_tablet()
    other_session: dict = {}

    class InterruptingTapper:
        def tap(self, trial_id, command):
            client.post_tap(trial_id, px_to_norm(tablet.tap(command), SIZE_PX), SIZE_PX)
            if not other_session:
                # A second client starts a fresh corner=0 session concurrently!
                other_session.update(
                    flask_client.post(
                        "/api/next", json={"calibration": True, "corner": 0}
                    ).get_json()
                )

    with pytest.raises(AppError, match="HTTP 409"):
        run_calibration_via_app(client, InterruptingTapper(), nominal_frame(), timeout=1.0)

    # The concurrent client's corner-0 session must remain intact on screen.
    current = flask_client.get("/api/current").get_json()
    assert current["calibration_id"] == other_session["calibration_id"]
    assert current["trial_id"] == other_session["trial_id"]
    assert current["corner"] == 0


def test_calibration_aborts_if_viewport_changes_mid_calibration(client):
    tablet = quiet_tablet()

    class ResizingTapper:
        def __init__(self) -> None:
            self.n = 0

        def tap(self, trial_id, command):
            self.n += 1
            size = (1180, 750) if self.n == 3 else (1180, 820)
            client.post_tap(trial_id, px_to_norm(tablet.tap(command), SIZE_PX), size)

    with pytest.raises(AppError, match="viewport changed during calibration"):
        run_calibration_via_app(client, ResizingTapper(), nominal_frame(), timeout=1.0)


def test_run_stops_immediately_when_viewport_changes_after_calibration(
    app, client, tmp_path, capsys
):
    import argparse

    from benelux_hack.bench import DEFAULT_FRAME

    script = _load_run_tap_bench()
    tablet = quiet_tablet()
    tap_count = 0
    default_before = DEFAULT_FRAME.stat().st_mtime_ns if DEFAULT_FRAME.exists() else None

    class ResizingAfterFirstTrialTapper:
        def tap(self, trial_id, command):
            nonlocal tap_count
            tap_count += 1
            # Corners 1..4 and normal trial 1 use 1180x820; normal trial 2 shrinks (address bar).
            size = (1180, 750) if tap_count == 6 else (1180, 820)
            client.post_tap(trial_id, px_to_norm(tablet.tap(command), SIZE_PX), size)

    frame_path = tmp_path / "tablet_frame.json"
    args = argparse.Namespace(
        tapper="sim",
        trials=3,
        corrector="map",
        jump_mm=2.0,
        max_correction_mm=15.0,
        max_outlier_mm=25.0,
        calibrate=True,
        bump_at=None,
        delay=0.0,
        timeout=1.0,
        tap_retries=2,
        out=tmp_path / "trials.csv",
    )
    with pytest.raises(AppError, match="viewport changed since calibration"):
        script.run(
            args,
            client,
            ResizingAfterFirstTrialTapper(),
            None,
            frame=nominal_frame(),
            inset_px=100.0,
            frame_path=frame_path,
        )
    # 4 calibration taps + 1 good trial + 1 resized trial -> stopped immediately (never retried).
    assert tap_count == 6
    assert frame_path.is_file()
    default_after = DEFAULT_FRAME.stat().st_mtime_ns if DEFAULT_FRAME.exists() else None
    assert default_after == default_before
    out = capsys.readouterr().out
    assert "viewport 1180x820 px" in out
    assert str(frame_path) in out


def test_run_checks_viewport_on_retry_loop_when_pause_control_is_active(app, client, tmp_path):
    import argparse

    from benelux_hack.bump_pause import PauseControl

    script = _load_run_tap_bench()
    tablet = quiet_tablet()
    now = [0.0]
    client.clock = lambda: now[0]
    client.sleep = lambda s: now.__setitem__(0, now[0] + s)
    tap_count = 0

    class DropThenResizeTapper:
        def tap(self, trial_id, command):
            nonlocal tap_count
            tap_count += 1
            if tap_count <= 4:
                # 4 calibration corners at 1180x820.
                client.post_tap(trial_id, px_to_norm(tablet.tap(command), SIZE_PX), (1180, 820))
            elif tap_count == 5:
                # First normal trial attempt drops its touch -> forces the pause retry loop.
                return
            else:
                # Retry attempt lands with a changed viewport -> must raise AppError, not retry.
                client.post_tap(trial_id, px_to_norm(tablet.tap(command), SIZE_PX), (1180, 750))

    args = argparse.Namespace(
        tapper="sim",
        trials=2,
        corrector="map",
        jump_mm=2.0,
        max_correction_mm=15.0,
        max_outlier_mm=25.0,
        calibrate=True,
        bump_at=None,
        delay=0.0,
        timeout=0.5,
        tap_retries=2,
        out=tmp_path / "trials.csv",
    )
    pause = PauseControl(tmp_path / ".bench_pause.json")
    with pytest.raises(AppError, match="viewport changed since calibration"):
        script.run(
            args,
            client,
            DropThenResizeTapper(),
            tablet,
            frame=nominal_frame(),
            inset_px=100.0,
            retry_delay_s=0.0,
            pause=pause,
        )
    # 4 calibration corners + 1 timed-out attempt + 1 resized retry (never uses retry 2).
    assert tap_count == 6


def _load_run_tap_bench():
    spec = importlib.util.spec_from_file_location("run_tap_bench", SCRIPT)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    return script


def test_dobot_refuses_without_yes(capsys):
    script = _load_run_tap_bench()
    assert script.main(["--tapper", "dobot", "--server", "http://unused"]) == 2
    assert "MOVES A REAL ARM" in capsys.readouterr().out


def test_make_corrector_wires_jump_and_guard_limits():
    script = _load_run_tap_bench()
    frame = nominal_frame()

    affine = script.make_corrector(
        "affine", frame, jump_mm=4.5, max_correction_mm=12.0, max_outlier_mm=20.0
    )
    assert isinstance(affine, AffineCorrector)
    assert affine.jump_mm == 4.5
    assert affine.max_correction_mm == 12.0
    assert affine.max_outlier_mm == 20.0

    mapped = script.make_corrector(
        "map", frame, jump_mm=3.5, max_correction_mm=10.0, max_outlier_mm=18.0
    )
    assert isinstance(mapped, MapCorrector)
    assert mapped.base.jump_mm == 3.5
    assert mapped.base.max_correction_mm == 10.0
    assert mapped.base.max_outlier_mm == 18.0

    offset = script.make_corrector("offset", frame, max_correction_mm=1.0, max_outlier_mm=5.0)
    assert isinstance(offset, MeanOffsetCorrector)
    assert offset.max_correction_mm == 1.0
    assert offset.max_outlier_mm == 5.0
    offset.update((220.0, 0.0), (230.0, 0.0))  # 10 mm away > 5 mm outlier cap
    assert offset.offset == (0.0, 0.0)

    baseline = script.make_corrector("none", frame, max_correction_mm=1.0, max_outlier_mm=5.0)
    assert isinstance(baseline, NoCorrection)


def test_cli_wires_jump_and_guard_flags(client, tmp_path, monkeypatch):
    script = _load_run_tap_bench()
    created = []
    real_make_corrector = script.make_corrector

    def spy_make_corrector(*args, **kwargs):
        corrector = real_make_corrector(*args, **kwargs)
        created.append(corrector)
        return corrector

    monkeypatch.setattr(script, "AppClient", lambda url: client)
    monkeypatch.setattr(script, "make_corrector", spy_make_corrector)
    rc = script.main(
        [
            "--tapper",
            "sim",
            "--trials",
            "3",
            "--corrector",
            "map",
            "--jump-mm",
            "4.5",
            "--max-correction-mm",
            "12.0",
            "--max-outlier-mm",
            "20.0",
            "--server",
            "http://fake",
            "--out",
            str(tmp_path / "trials.csv"),
        ]
    )
    assert rc == 0
    assert len(created) == 1
    assert isinstance(created[0], MapCorrector)
    assert created[0].base.jump_mm == 4.5
    assert created[0].base.max_correction_mm == 12.0
    assert created[0].base.max_outlier_mm == 20.0
    assert "pydobot" not in sys.modules


@pytest.mark.parametrize(
    "flag_args",
    [
        ["--jump-mm", "0"],
        ["--jump-mm", "inf"],
        ["--max-correction-mm", "-1"],
        ["--max-correction-mm", "inf"],
        ["--max-outlier-mm", "nan"],
        ["--max-outlier-mm=-inf"],
    ],
)
def test_cli_rejects_non_positive_guard_flags(flag_args, capsys):
    script = _load_run_tap_bench()
    with pytest.raises(SystemExit) as exc_info:
        script.main(["--tapper", "sim", *flag_args])
    assert exc_info.value.code == 2
    assert "must be a finite number > 0" in capsys.readouterr().err


@pytest.mark.parametrize("corrector_name", ["offset", "affine", "map"])
def test_run_warns_when_outlier_touch_is_skipped(client, tmp_path, capsys, corrector_name):
    import argparse

    script = _load_run_tap_bench()
    frame = nominal_frame()

    class OutlierOnFirstTap:
        def tap(self, trial_id, command):
            touch_mm = (command[0] + 40.0, command[1]) if trial_id == 1 else command
            client.post_tap(trial_id, mm_to_norm(frame, touch_mm), frame.size_px)

    args = argparse.Namespace(
        tapper="sim",
        trials=2,
        corrector=corrector_name,
        jump_mm=2.0,
        max_correction_mm=15.0,
        max_outlier_mm=25.0,
        calibrate=False,
        bump_at=None,
        delay=0.0,
        timeout=1.0,
        out=tmp_path / "trials.csv",
    )
    script.run(args, client, OutlierOnFirstTap(), None, frame=frame, inset_px=100.0)
    warning_lines = [
        line for line in capsys.readouterr().out.splitlines() if line.startswith("warning:")
    ]
    assert len(warning_lines) == 1
    assert "trial 1" in warning_lines[0]
    assert "25" in warning_lines[0]


@pytest.mark.parametrize(
    "error",
    [
        WorkspaceError("x=320.0 mm is outside [150, 300]"),
        DobotError("arm did not reach target"),
    ],
)
def test_cli_exits_cleanly_on_dobot_and_workspace_errors(
    client, tmp_path, monkeypatch, capsys, error
):
    import benelux_hack.dobot as dobot_mod

    script = _load_run_tap_bench()
    exited_with = []

    class FakeArm:
        @classmethod
        def from_config(cls):
            return cls()

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            exited_with.append(exc_type)
            return False

        def tap(self, x, y):
            raise error

    monkeypatch.setattr(config, "ENV_FILE", tmp_path / "missing.env")
    monkeypatch.delenv("TABLET_PPI", raising=False)
    monkeypatch.setattr(script, "AppClient", lambda url: client)
    monkeypatch.setattr(dobot_mod, "DobotArm", FakeArm)
    rc = script.main(
        [
            "--tapper",
            "dobot",
            "--yes",
            "--trials",
            "3",
            "--server",
            "http://fake",
            "--out",
            str(tmp_path / "trials.csv"),
        ]
    )
    assert rc == 1
    assert exited_with == [type(error)]
    assert f"Stopped: {error}" in capsys.readouterr().out


def test_dobot_guess_is_the_ipad_and_sim_keeps_its_tablet(monkeypatch):
    script = _load_run_tap_bench()
    monkeypatch.setenv("TABLET_PPI", "264")
    frame, inset_px = script.frame_guess("dobot")
    assert frame.size_px == (2360, 1640)
    assert inset_px * 25.4 / 264 == pytest.approx(19.0)
    frame, inset_px = script.frame_guess("sim")
    assert frame == nominal_frame()
    assert inset_px == 100.0


def test_dobot_calibration_preflight_catches_bad_ppi_before_tapping(monkeypatch):
    from benelux_hack.dobot import DobotArm, TabletSetup

    script = _load_run_tap_bench()
    arm = DobotArm(port="FAKE", tablet=TabletSetup(surface_z=-50.0))

    # Default iPad 11" (264 ppi) passes preflight cleanly.
    monkeypatch.setenv("TABLET_PPI", "264")
    frame, inset_px = script.frame_guess("dobot")
    script.check_calibration_plan(frame, inset_px, arm)

    # Low TABLET_PPI pushes near corners below x=150: refused before any tap or app trial.
    monkeypatch.setenv("TABLET_PPI", "233.9")
    frame, inset_px = script.frame_guess("dobot")
    with pytest.raises(WorkspaceError):
        script.check_calibration_plan(frame, inset_px, arm)

    # Huge TABLET_PPI typo (e.g. 2640) makes inset >= h/2: refused instead of inverted taps.
    monkeypatch.setenv("TABLET_PPI", "2640")
    frame, inset_px = script.frame_guess("dobot")
    with pytest.raises(ValueError, match="inset"):
        script.check_calibration_plan(frame, inset_px, arm)
    # main() also rejects it before contacting the server or opening the arm.
    assert (
        script.main(["--tapper", "dobot", "--calibrate", "--yes", "--server", "http://unused"]) == 1
    )


def test_main_uses_remote_dobot_when_dobot_url_is_set(client, tmp_path, monkeypatch, capsys):
    import benelux_hack.dobot as dobot_mod
    import benelux_hack.remote_dobot as remote_mod

    script = _load_run_tap_bench()
    frame = nominal_frame()
    used_remote = []

    class FakeRemoteArm:
        def __init__(self, url):
            self.url = url

        @classmethod
        def from_config(cls):
            return cls(config.require("DOBOT_URL"))

        def __enter__(self):
            used_remote.append(("enter", self.url))
            return self

        def __exit__(self, exc_type, exc, tb):
            used_remote.append(("exit", exc_type))
            return False

        def tap(self, x, y):
            used_remote.append(("tap", x, y))
            client.post_tap(1, mm_to_norm(frame, (x, y)), frame.size_px)

    def fail_local(*args, **kwargs):
        raise AssertionError("DobotArm.from_config() must not be called when DOBOT_URL is set")

    monkeypatch.setattr(config, "ENV_FILE", tmp_path / "missing.env")
    monkeypatch.setenv("DOBOT_URL", "http://127.0.0.1:8070")
    monkeypatch.delenv("DOBOT_PORT", raising=False)
    monkeypatch.delenv("TABLET_PPI", raising=False)
    monkeypatch.setattr(script, "AppClient", lambda url: client)
    monkeypatch.setattr(remote_mod, "RemoteDobotArm", FakeRemoteArm)
    monkeypatch.setattr(dobot_mod.DobotArm, "from_config", classmethod(fail_local))

    rc = script.main(
        [
            "--tapper",
            "dobot",
            "--yes",
            "--trials",
            "1",
            "--server",
            "http://fake",
            "--out",
            str(tmp_path / "trials.csv"),
        ]
    )
    assert rc == 0
    assert used_remote[0] == ("enter", "http://127.0.0.1:8070")
    assert used_remote[1][0] == "tap"
    assert used_remote[2] == ("exit", None)
    assert "Dobot service at http://127.0.0.1:8070" in capsys.readouterr().out


def test_remote_dobot_calibration_preflight_checks_service_before_tapping(
    client, tmp_path, monkeypatch
):
    import test_dobot_service as svc_test

    from benelux_hack.remote_dobot import RemoteDobotArm

    script = _load_run_tap_bench()
    device = svc_test.FakeDevice()
    service = svc_test.app.DobotService(svc_test.fake_arm(device))
    server = svc_test.app.make_server(service, "127.0.0.1", 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        arm = RemoteDobotArm(url)
        monkeypatch.setenv("TABLET_PPI", "264")
        frame, inset_px = script.frame_guess("dobot")
        script.check_calibration_plan(frame, inset_px, arm)
        assert device.calls == []  # preflight never opens the serial port

        monkeypatch.setenv("TABLET_PPI", "233.9")
        frame, inset_px = script.frame_guess("dobot")
        with pytest.raises(WorkspaceError):
            script.check_calibration_plan(frame, inset_px, arm)
        assert device.calls == []

        # Also verify main() refuses bad PPI with DOBOT_URL set without tapping.
        monkeypatch.setattr(config, "ENV_FILE", tmp_path / "missing.env")
        monkeypatch.setenv("DOBOT_URL", url)
        monkeypatch.setattr(script, "AppClient", lambda _url: client)
        rc = script.main(
            [
                "--tapper",
                "dobot",
                "--calibrate",
                "--yes",
                "--trials",
                "1",
                "--server",
                "http://fake",
                "--out",
                str(tmp_path / "trials.csv"),
            ]
        )
        assert rc == 1
        assert device.calls == []
    finally:
        server.shutdown()
        server.server_close()


# -- HTTP client hardening -------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_url",
    [
        "file:///etc/passwd",
        "ftp://127.0.0.1:5000",
        "http://user:pass@127.0.0.1:5000",
        "http://127.0.0.1:0",
        "http://127.0.0.1:70000",
        "http://127.0.0.1:5000?x=1",
        "http://127.0.0.1:5000#frag",
    ],
)
def test_app_client_and_default_url_reject_unsafe_or_invalid_urls(monkeypatch, bad_url):
    monkeypatch.setattr(config, "load_env", lambda *args, **kwargs: None)
    monkeypatch.delenv("APP_PORT", raising=False)
    with pytest.raises(ValueError):
        AppClient(bad_url)
    monkeypatch.setenv("APP_URL", bad_url)
    with pytest.raises(ValueError):
        default_url()


@pytest.mark.parametrize("bad_port", ["abc", "0", "-5", "65536"])
def test_default_url_rejects_invalid_app_port(monkeypatch, bad_port):
    monkeypatch.setattr(config, "load_env", lambda *args, **kwargs: None)
    monkeypatch.delenv("APP_URL", raising=False)
    monkeypatch.setenv("APP_PORT", bad_port)
    with pytest.raises(ValueError, match="APP_PORT"):
        default_url()


@pytest.mark.parametrize(
    "kw",
    [
        {"http_timeout_s": 0},
        {"http_timeout_s": -1.0},
        {"http_timeout_s": float("nan")},
        {"http_timeout_s": True},
        {"poll_s": -0.1},
        {"poll_s": float("inf")},
        {"poll_s": False},
    ],
)
def test_app_client_rejects_invalid_timeouts(kw):
    with pytest.raises(ValueError):
        AppClient("http://127.0.0.1:5000", **kw)


def test_app_client_bounds_reads_wraps_bad_json_bypasses_proxy_and_closes_http_error(monkeypatch):
    import io
    import urllib.error
    import urllib.request

    from benelux_hack import bench_app

    mode = {"reply": (200, b'{"trial_id": 1, "target": null}')}

    class HardeningHandler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            status, body = mode["reply"]
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), HardeningHandler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_port}"
    try:
        # Loopback requests must bypass ambient proxies.
        monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
        monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:1")
        monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
        monkeypatch.setenv("https_proxy", "http://127.0.0.1:1")
        monkeypatch.delenv("NO_PROXY", raising=False)
        monkeypatch.delenv("no_proxy", raising=False)
        monkeypatch.setattr(urllib.request, "proxy_bypass", lambda _host: False)

        client = AppClient(base_url, http_timeout_s=3.0)
        assert client.current()["trial_id"] == 1

        # Bounded response read rejects oversized payloads cleanly as AppError.
        monkeypatch.setattr(bench_app, "MAX_RESPONSE_BYTES", 64)
        mode["reply"] = (200, b'{"pad": "' + b"x" * 128 + b'"}')
        with pytest.raises(AppError, match="exceeds"):
            client.current()

        # Malformed JSON and invalid UTF-8 raise AppError (not raw JSONDecodeError/UnicodeError).
        monkeypatch.setattr(bench_app, "MAX_RESPONSE_BYTES", 4096)
        for bad_body in (b"{not json", b"\xff\xfe"):
            mode["reply"] = (200, bad_body)
            with pytest.raises(AppError, match="invalid JSON"):
                client.current()

        # Unexpected JSON root types raise AppError.
        mode["reply"] = (200, b"[1, 2]")
        with pytest.raises(AppError, match="expected JSON object"):
            client.current()
        mode["reply"] = (200, b"{}")
        with pytest.raises(AppError, match="expected JSON list"):
            client.taps()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)

    # HTTPError must bound its body read and always close() in finally.
    read_sizes: list[int | None] = []
    closed = {"count": 0}

    class SpyHTTPError(urllib.error.HTTPError):
        def read(self, amt=None):
            read_sizes.append(amt)
            return b"bad request details"

        def close(self):
            closed["count"] += 1
            super().close()

    def raise_http_error(req, *, timeout, has_auth=False):
        raise SpyHTTPError(req.full_url, 400, "Bad Request", {}, io.BytesIO(b"err"))

    monkeypatch.setattr(bench_app, "open_http", raise_http_error)
    client = AppClient("http://127.0.0.1:5000")
    with pytest.raises(AppError, match="HTTP 400"):
        client.current()
    assert closed["count"] == 1
    assert len(read_sizes) == 1 and read_sizes[0] is not None and read_sizes[0] > 0


@pytest.mark.parametrize(
    "read_exc_factory",
    [
        lambda: TimeoutError("timed out reading error body"),
        lambda: OSError("connection reset"),
        lambda: ValueError("read of closed file"),
        lambda: __import__("http.client").client.IncompleteRead(b""),
    ],
)
def test_app_client_converts_http_error_body_read_failure_to_app_error_and_closes(
    monkeypatch, read_exc_factory
):
    import io
    import urllib.error

    from benelux_hack import bench_app

    closed = {"count": 0}
    read_sizes: list[int | None] = []
    read_exc = read_exc_factory()

    class FailingReadHTTPError(urllib.error.HTTPError):
        def read(self, amt=None):
            read_sizes.append(amt)
            raise read_exc

        def close(self):
            closed["count"] += 1
            super().close()

    def raise_http_error(req, *, timeout, has_auth=False):
        raise FailingReadHTTPError(req.full_url, 503, "Service Unavailable", {}, io.BytesIO(b""))

    monkeypatch.setattr(bench_app, "open_http", raise_http_error)
    client = AppClient("http://127.0.0.1:5000")
    with pytest.raises(AppError, match="HTTP 503"):
        client.current()
    assert closed["count"] == 1
    assert read_sizes == [bench_app._MAX_ERROR_BODY_BYTES]


def test_sim_tapper_skips_off_glass_landings_and_posts_on_glass_edge_taps(app, client):
    tablet = quiet_tablet(offset_mm=(0.0, 0.0), rotation_deg=0.0, scale=1.0)
    tapper = SimTapper(client, tablet)

    # Off-glass landing (far past the 10.1" tablet edge) must NOT POST /api/tap.
    t_miss = client.next_trial()
    tapper.tap(t_miss.trial_id, (400.0, 0.0))
    assert app.rows == []

    # Exact edge landing (0.0 and 1.0 normalised corners) still posts cleanly.
    t_edge = client.next_trial()
    tapper.tap(t_edge.trial_id, norm_to_mm(tablet.frame, (0.0, 1.0)))
    assert len(app.rows) == 1
    assert float(app.rows[0]["touch_x"]) == pytest.approx(0.0, abs=1e-9)
    assert float(app.rows[0]["touch_y"]) == pytest.approx(1.0, abs=1e-9)


# -- run_tap_bench.py CLI bounds, collinear calibration, and NeuralCorrector centre ----------


@pytest.mark.parametrize(
    ("flag_args", "expected_err"),
    [
        (["--trials", "0"], "--trials must be >= 1"),
        (["--trials", "-5"], "--trials must be >= 1"),
        (["--delay", "-0.1"], "--delay must be a finite number >= 0"),
        (["--delay", "nan"], "--delay must be a finite number >= 0"),
        (["--delay", "inf"], "--delay must be a finite number >= 0"),
        (["--timeout", "0"], "--timeout must be a finite number > 0"),
        (["--timeout", "-1"], "--timeout must be a finite number > 0"),
        (["--timeout", "nan"], "--timeout must be a finite number > 0"),
        (["--timeout", "inf"], "--timeout must be a finite number > 0"),
    ],
)
def test_cli_rejects_invalid_trials_delay_and_timeout(flag_args, expected_err, capsys):
    script = _load_run_tap_bench()
    with pytest.raises(SystemExit) as exc_info:
        script.main(["--tapper", "sim", *flag_args])
    assert exc_info.value.code == 2
    assert expected_err in capsys.readouterr().err


def test_cli_validates_server_url_and_defers_default_url_resolution(tmp_path, monkeypatch, capsys):
    script = _load_run_tap_bench()
    monkeypatch.setattr(config, "load_env", lambda *args, **kwargs: None)
    monkeypatch.delenv("APP_URL", raising=False)
    monkeypatch.setenv("APP_PORT", "99999")

    # Bad APP_PORT in env must not crash parse_args when --server is explicitly provided.
    assert script.main(["--tapper", "dobot", "--server", "http://unused"]) == 2
    capsys.readouterr()

    # Bad APP_PORT when --server is omitted exits 1 cleanly (not an uncaught ValueError).
    rc_env = script.main(["--tapper", "sim", "--trials", "1", "--out", str(tmp_path / "a.csv")])
    assert rc_env == 1
    assert "Bad server URL" in capsys.readouterr().out

    # Unsafe --server scheme or invalid port exits 1 cleanly.
    for bad_server in ("file:///etc/passwd", "http://127.0.0.1:70000"):
        rc = script.main(
            [
                "--tapper",
                "sim",
                "--trials",
                "1",
                "--server",
                bad_server,
                "--out",
                str(tmp_path / "b.csv"),
            ]
        )
        assert rc == 1
        assert "Bad server URL" in capsys.readouterr().out


def test_cli_exits_cleanly_on_collinear_calibration_taps(client, tmp_path, monkeypatch, capsys):
    script = _load_run_tap_bench()

    class CollinearTapper:
        def __init__(self, c, _tablet) -> None:
            self.client = c

        def tap(self, trial_id, _command_mm) -> None:
            self.client.post_tap(trial_id, (0.5, 0.5), SIZE_PX)

    monkeypatch.setattr(script, "AppClient", lambda _url: client)
    monkeypatch.setattr(script, "SimTapper", CollinearTapper)
    rc = script.main(
        [
            "--tapper",
            "sim",
            "--calibrate",
            "--trials",
            "1",
            "--server",
            "http://fake",
            "--out",
            str(tmp_path / "trials.csv"),
        ]
    )
    assert rc == 1
    assert "Stopped:" in capsys.readouterr().out


def test_make_corrector_and_calibrate_pass_calibrated_centre_to_neural_corrector(
    client, tmp_path, monkeypatch
):
    pytest.importorskip("numpy")
    from benelux_hack.bench import real_tablet
    from benelux_hack.neural_corrector import NeuralCorrector, NumpyTransformerWeights

    script = _load_run_tap_bench()
    weights = NumpyTransformerWeights.random_init(
        d_model=16, nhead=2, num_layers=1, d_ff=32, context_len=4, seed=7, centre_mm=(220.0, 0.0)
    )
    npz_path = tmp_path / "model.npz"
    weights.save_npz(npz_path)

    # 1) make_corrector passes the frame's actual centre to NeuralCorrector (not hardcoded 220, 0).
    shifted_frame = real_tablet().frame((245.0, -18.5))
    direct = script.make_corrector("neural", shifted_frame, weights=npz_path)
    assert isinstance(direct, NeuralCorrector)
    assert direct.centre == pytest.approx((245.0, -18.5))

    # 2) main() with --calibrate updates the preloaded NeuralCorrector to the calibrated centre.
    created: list[NeuralCorrector] = []
    real_make = script.make_corrector

    def spy_make(*args, **kwargs):
        c = real_make(*args, **kwargs)
        if isinstance(c, NeuralCorrector):
            created.append(c)
        return c

    monkeypatch.setattr(script, "AppClient", lambda _url: client)
    monkeypatch.setattr(script, "make_corrector", spy_make)
    monkeypatch.setattr(
        script,
        "SimTablet",
        lambda seed=0: quiet_tablet(offset_mm=(8.0, -5.0), rotation_deg=0.0, scale=1.0),
    )
    rc = script.main(
        [
            "--tapper",
            "sim",
            "--calibrate",
            "--corrector",
            "neural",
            "--weights",
            str(npz_path),
            "--trials",
            "2",
            "--server",
            "http://fake",
            "--out",
            str(tmp_path / "trials.csv"),
        ]
    )
    assert rc == 0
    assert len(created) == 1
    assert created[0].centre == pytest.approx((212.0, 5.0), abs=1e-2)
