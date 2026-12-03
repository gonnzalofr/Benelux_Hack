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

    def restart(self) -> None:
        """The server restarts: trial ids start again, results/taps.csv keeps its rows."""
        self.trial_id, self.target = 0, None

    def handle(self, method: str, path: str, body: dict | None = None):
        url = urlparse(path)
        if (method, url.path) == ("POST", "/api/next"):
            self.trial_id += 1
            self.target = dict(zip("xy", GRABS[self.trial_id % len(GRABS)], strict=True))
            return {"trial_id": self.trial_id, "object": "mug", "target": self.target}
        if (method, url.path) == ("GET", "/api/current"):
            return {"trial_id": self.trial_id, "target": self.target}
        if (method, url.path) == ("POST", "/api/tap"):
            touch = body["touch"]
            row = {"trial_id": body["trial_id"], "touch_x": touch["x"], "touch_y": touch["y"]}
            self.rows.append({k: str(v) for k, v in row.items()})
            return {"ok": True}
        if (method, url.path) == ("GET", "/api/taps"):
            since = int(parse_qs(url.query).get("since", ["0"])[0])
            return [r for r in self.rows if int(r["trial_id"]) > since]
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


def test_calibration_through_the_app_absorbs_mounting_error(client):
    tablet = quiet_tablet(offset_mm=(4.0, -3.0), rotation_deg=2.0)
    frame = calibrate_via_app(client, SimTapper(client, tablet), nominal_frame(), timeout=1.0)
    for command in [(200.0, 30.0), (250.0, -60.0)]:
        touch = px_to_norm(tablet.tap(command), SIZE_PX)
        assert norm_to_mm(frame, touch) == pytest.approx(command, abs=1e-6)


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
