import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest
from test_dobot import FakeDevice, make_arm

from benelux_hack import config
from benelux_hack.dobot import DobotError, Pose, WorkspaceError
from benelux_hack.tablet_probe import (
    AppTouches,
    Contact,
    ProbeAbort,
    ProbeSettings,
    TabletProber,
    Touch,
    check_points,
    descent_heights,
    fit_plane,
    level,
    save,
    start_z_from_saved,
)

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "tablet_probe.py"
POINTS = [(220.0, 0.0), (180.0, 60.0), (260.0, 60.0), (260.0, -60.0), (180.0, -60.0)]
SETTINGS = ProbeSettings(start_z=-38.0)  # floor -46, sideways moves at -28


def load_script():
    spec = importlib.util.spec_from_file_location("tablet_probe_script", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["tablet_probe_script"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(autouse=True)
def no_dotenv(monkeypatch):
    monkeypatch.setattr(config, "load_env", lambda *args, **kwargs: None)
    monkeypatch.delenv("DOBOT_URL", raising=False)


class FakeArm:
    """Arrives instantly; records every target."""

    def __init__(self, start=(220.0, 0.0, 0.0)):
        self.at = start
        self.moves = []

    def pose(self):
        return Pose(*self.at, 0.0)

    def move_to(self, x, y, z):
        self.moves.append((x, y, z))
        self.at = (x, y, z)
        return self.pose()


class FakeGlass:
    """The app: one touch per trial once the stylus is at or below the glass under it."""

    def __init__(self, arm, glass_z=lambda x, y: -42.3, extra=None, touch_at=None):
        self.arm = arm
        self.glass_z = glass_z
        self.trial = 0
        self.touched = False
        self.extra = extra or {}  # poll number -> list of Touch to report as well
        self.touch_at = touch_at  # normalised touch to report (default: centre)
        self.polls = 0

    def begin(self):
        self.trial += 1
        self.touched = False
        return self.trial, "run-1"

    def poll(self):
        self.polls += 1
        out = list(self.extra.get(self.polls, []))
        x, y, z = self.arm.at
        if not self.touched and z <= self.glass_z(x, y) + 1e-9:
            self.touched = True
            out.append(Touch(self.trial, self.touch_at or (0.5, 0.5), "run-1"))
        return out


def prober(arm, touches, settings=SETTINGS, **kwargs):
    kwargs.setdefault("log", lambda line: None)
    kwargs.setdefault("sleep", lambda s: None)
    return TabletProber(arm, touches, settings, **kwargs)


def test_descent_heights_end_exactly_on_the_floor():
    assert descent_heights(-38.0, -46.0, 0.5)[-1] == -46.0
    assert descent_heights(-38.0, -39.2, 0.5) == [-38.0, -38.5, -39.0, -39.2]


def test_stops_at_first_touch_lifts_and_refines():
    arm = FakeArm()
    contacts = prober(arm, FakeGlass(arm)).probe_all(POINTS[:1])
    (c,) = contacts
    assert c.coarse_z == pytest.approx(-42.5)  # first coarse step at or below the glass
    assert c.z == pytest.approx(-42.3)  # the fine pass finds it to 0.1 mm
    zs = [m[2] for m in arm.moves]
    assert min(zs) == pytest.approx(-42.5)  # never one step past the first touch
    after_coarse = zs[zs.index(-42.5) + 1]
    assert after_coarse == SETTINGS.start_z  # lifted straight away
    assert arm.at[2] == SETTINGS.travel_z  # and clear at the end


def test_never_exceeds_max_travel_without_a_touch():
    arm = FakeArm()
    with pytest.raises(ProbeAbort, match="no touch"):
        prober(arm, FakeGlass(arm, glass_z=lambda x, y: -100.0)).probe_all(POINTS)
    assert min(m[2] for m in arm.moves) == pytest.approx(SETTINGS.start_z - SETTINGS.max_travel_mm)
    assert arm.at[2] == SETTINGS.travel_z  # lifted after the abort


def test_max_travel_is_capped_and_global_floor_wins():
    with pytest.raises(ValueError):
        ProbeSettings(start_z=-38.0, max_travel_mm=20.0)
    s = ProbeSettings(start_z=-75.0, max_travel_mm=10.0)
    assert s.floor_z == -80.0


def test_aborts_on_a_touch_for_another_trial():
    arm = FakeArm()
    stray = {3: [Touch(99, (0.5, 0.5), "run-1")]}
    with pytest.raises(ProbeAbort, match="trial 99"):
        prober(arm, FakeGlass(arm, glass_z=lambda x, y: -100.0, extra=stray)).probe_all(POINTS)
    assert arm.at[2] == SETTINGS.travel_z
    assert min(m[2] for m in arm.moves) > SETTINGS.floor_z


def test_aborts_on_a_touch_from_another_server_run():
    arm = FakeArm()
    stray = {2: [Touch(1, (0.5, 0.5), "old-run")]}
    with pytest.raises(ProbeAbort):
        prober(arm, FakeGlass(arm, glass_z=lambda x, y: -100.0, extra=stray)).probe_all(POINTS)


def test_aborts_on_a_touch_far_from_the_probe_point():
    arm = FakeArm()
    glass = FakeGlass(arm)
    with pytest.raises(ProbeAbort, match="mm from the probe point"):
        prober(arm, glass, to_mm=lambda p: (100.0, 100.0)).probe_all(POINTS)
    assert arm.at[2] == SETTINGS.travel_z


def test_aborts_on_a_touch_already_at_the_start_height():
    arm = FakeArm()
    with pytest.raises(ProbeAbort, match="higher than expected"):
        prober(arm, FakeGlass(arm, glass_z=lambda x, y: -30.0)).probe_all(POINTS)
    assert arm.at[2] == SETTINGS.travel_z


def test_refuses_points_outside_the_workspace_before_moving():
    arm = FakeArm()
    with pytest.raises(WorkspaceError):
        check_points([(100.0, 0.0)], SETTINGS)
    with pytest.raises(WorkspaceError):
        prober(arm, FakeGlass(arm)).probe_all([(220.0, 0.0), (320.0, 0.0)])
    assert arm.moves == []


def test_ctrl_c_mid_descent_lifts_through_the_arms_stop_path():
    script = load_script()
    envelope = script.probe_envelope(SETTINGS)
    device = FakeDevice(start=(220.0, 0.0, 0.0, 0.0))

    class InterruptingGlass(FakeGlass):
        def poll(self):
            if self.polls == 4:
                raise KeyboardInterrupt
            return super().poll()

    with pytest.raises(KeyboardInterrupt):
        with make_arm(device, tablet=envelope) as arm:
            glass = InterruptingGlass(arm=None, glass_z=lambda x, y: -100.0)
            glass.arm = type("Pos", (), {"at": property(lambda _: arm.pose()[:3])})()
            prober(arm, glass).probe_all(POINTS)
    assert "halt" in device.calls
    assert device.moves[-1][2] == pytest.approx(SETTINGS.travel_z)  # lifted clear
    assert min(m[2] for m in device.moves) >= SETTINGS.floor_z
    assert device.closed


def test_the_local_arm_refuses_below_the_probe_floor():
    script = load_script()
    device = FakeDevice(start=(220.0, 0.0, 0.0, 0.0))
    with make_arm(device, tablet=script.probe_envelope(SETTINGS)) as arm:
        with pytest.raises(WorkspaceError):
            arm.move_to(220.0, 0.0, SETTINGS.floor_z - 0.5)


def test_manual_mode_steps_only_on_enter_and_records_t():
    arm = FakeArm()
    answers = iter(["", "f", "t"])
    contacts = prober(arm, None, ask=lambda prompt: next(answers)).probe_all(POINTS[:1])
    assert contacts[0].z == pytest.approx(-38.0 - 0.5 - 0.1)
    assert arm.at[2] == SETTINGS.travel_z


def test_manual_mode_keeps_the_floor():
    arm = FakeArm()
    with pytest.raises(ProbeAbort, match="no touch"):
        prober(arm, None, ask=lambda prompt: "").probe_all(POINTS[:1])
    assert min(m[2] for m in arm.moves) == pytest.approx(SETTINGS.floor_z)


def test_plane_fit_recovers_a_known_tilt():
    a, b, c = -40.0, 0.01, -0.02
    pts = [(x, y, a + b * x + c * y) for x, y in POINTS]
    plane = fit_plane(pts)
    assert (plane.a, plane.b, plane.c) == pytest.approx((a, b, c))
    assert plane.tilt_deg == pytest.approx(math.degrees(math.atan(math.hypot(b, c))))
    contacts = [Contact(i, x, y, z, z, z, (0.5, 0.5)) for i, (x, y, z) in enumerate(pts)]
    result = level(contacts)
    assert result.centre_z == pytest.approx(a + b * 220.0)
    assert max(abs(r) for r in result.residuals) < 1e-9
    assert any("tilt" in w for w in result.warnings)  # 1.28 deg > 1 deg


def test_level_flat_tablet_has_no_warnings_and_saves(tmp_path):
    contacts = [
        Contact(i, x, y, -42.3, -42.5, -42.3, (0.5, 0.5)) for i, (x, y) in enumerate(POINTS)
    ]
    result = level(contacts)
    assert result.warnings == []
    assert result.tablet_z == pytest.approx(-42.3)
    path = tmp_path / "tablet_level.json"
    record = save(path, contacts, result, SETTINGS, "auto", "test pencil")
    assert record["recommended"]["DOBOT_TABLET_Z"] == pytest.approx(-42.3)
    assert start_z_from_saved(path) == pytest.approx(-37.3)


def test_app_touches_reports_only_new_rows():
    class Client:
        def __init__(self):
            self.rows = [{"trial_id": "4", "touch_x": "0.1", "touch_y": "0.2", "run_id": "r"}]

        def next_trial(self):
            return type("T", (), {"trial_id": 5})()

        def current(self):
            return {"run_id": "r"}

        def taps(self, since=0):
            return [r for r in self.rows if int(r["trial_id"]) > since]

    client = Client()
    touches = AppTouches(client)
    assert touches.begin() == (5, "r")
    assert touches.poll() == []
    client.rows.append({"trial_id": "5", "touch_x": "0.5", "touch_y": "0.25", "run_id": "r"})
    assert touches.poll() == [Touch(5, (0.5, 0.25), "r")]
    assert touches.poll() == []


def test_script_without_yes_moves_nothing_and_needs_start_z(tmp_path, capsys):
    script = load_script()
    out = tmp_path / "level.json"
    with pytest.raises(SystemExit):
        script.main(["--out", str(out)])
    assert script.main(["--start-z", "-38", "--out", str(out)]) == 0
    assert "Nothing moved" in capsys.readouterr().out


def test_script_default_points_are_inside_the_workspace():
    script = load_script()
    points = script.default_points(25.0)
    assert len(points) == 5
    assert points[0] == pytest.approx((220.0, 0.0))
    check_points(points, SETTINGS)


def test_manual_mode_rejects_unrecognised_answers_without_stepping():
    arm = FakeArm()
    logs = []
    answers = iter(["x", "touch", "stop", "", "nope", "t"])
    contacts = prober(arm, None, ask=lambda prompt: next(answers), log=logs.append).probe_all(
        POINTS[:1]
    )
    assert contacts[0].z == pytest.approx(-38.5)
    # Only travel_z (-28), start_z (-38), one Enter step (-38.5), lift to start_z, lift to travel_z.
    descent_zs = [z for _, _, z in arm.moves if z <= SETTINGS.start_z]
    assert descent_zs == pytest.approx([-38.0, -38.5, -38.0])
    assert any("Unrecognised" in line for line in logs)
    assert arm.at[2] == SETTINGS.travel_z


def test_manual_mode_eof_aborts_and_lifts():
    arm = FakeArm()

    def closed_stdin(_prompt):
        raise EOFError

    with pytest.raises(ProbeAbort, match="input closed"):
        prober(arm, None, ask=closed_stdin).probe_all(POINTS[:1])
    assert arm.at[2] == SETTINGS.travel_z


def test_save_manual_contacts_produces_strict_json_without_nan(tmp_path):
    contacts = [
        Contact(1, 220.0, 0.0, -42.3, -42.5, -42.3, (math.nan, math.nan), None),
        Contact(2, 180.0, 60.0, -42.3, -42.5, -42.3, (math.nan, math.nan), None),
        Contact(3, 260.0, 60.0, -42.3, -42.5, -42.3, (0.5, 0.25), (260.0, 60.0)),
    ]
    result = level(contacts)
    path = tmp_path / "manual_level.json"
    record = save(path, contacts, result, SETTINGS, "manual", "test pencil")
    raw = path.read_text(encoding="utf-8")
    assert "NaN" not in raw
    assert "Infinity" not in raw

    def reject_constant(token):
        raise ValueError(f"non-standard JSON constant: {token}")

    parsed = json.loads(raw, parse_constant=reject_constant)
    assert parsed["points"][0]["touch"] is None
    assert parsed["points"][0]["touch_mm"] is None
    assert parsed["points"][2]["touch"] == [0.5, 0.25]
    assert parsed["points"][2]["touch_mm"] == [260.0, 60.0]
    assert record["points"][0]["touch"] is None

    bad = tmp_path / "bad.json"
    bad.write_text('{"points": [{"z": NaN}]}', encoding="utf-8")
    assert start_z_from_saved(bad) is None


def test_early_tap_after_next_trial_is_not_swallowed_and_aborts_before_descent():
    class RacingClient:
        """Simulates a tap arriving right after POST /api/next, before the baseline poll."""

        def __init__(self):
            self.trial = 4
            self.rows = [{"trial_id": "4", "touch_x": "0.1", "touch_y": "0.2", "run_id": "r"}]

        def current(self):
            return {"trial_id": self.trial, "run_id": "r"}

        def next_trial(self):
            self.trial += 1
            # A stray/early touch consumes trial 5's single server slot immediately!
            self.rows.append(
                {
                    "trial_id": str(self.trial),
                    "touch_x": "0.5",
                    "touch_y": "0.5",
                    "run_id": "r",
                }
            )
            return type("T", (), {"trial_id": self.trial})()

        def taps(self, since=0):
            return [r for r in self.rows if int(r["trial_id"]) > since]

    touches = AppTouches(RacingClient())
    assert touches.begin() == (5, "r")
    assert touches.poll() == [Touch(5, (0.5, 0.5), "r")]

    arm = FakeArm()
    with pytest.raises(ProbeAbort, match="before the descent started"):
        prober(arm, AppTouches(RacingClient())).probe_all(POINTS[:1])
    # Must abort at travel_z without ever descending to start_z.
    assert all(z == SETTINGS.travel_z for _, _, z in arm.moves)


def test_non_finite_touch_aborts_place_check_and_zero_touch_is_preserved():
    class ZeroClient:
        def __init__(self):
            self.rows = []

        def current(self):
            return {"trial_id": 0, "run_id": "r"}

        def next_trial(self):
            return type("T", (), {"trial_id": 1})()

        def taps(self, since=0):
            return list(self.rows)

    client = ZeroClient()
    touches = AppTouches(client)
    touches.begin()
    client.rows.append({"trial_id": 1, "touch_x": 0.0, "touch_y": 0.0, "run_id": "r"})
    assert touches.poll() == [Touch(1, (0.0, 0.0), "r")]

    arm = FakeArm()
    glass = FakeGlass(arm, touch_at=(math.nan, math.nan))
    with pytest.raises(ProbeAbort, match="non-finite touch"):
        prober(arm, glass, to_mm=lambda p: (p[0] * 100.0, p[1] * 100.0)).probe_all(POINTS[:1])
    assert arm.at[2] == SETTINGS.travel_z


def test_descent_heights_never_rounds_below_floor_and_validates_inputs():
    heights = descent_heights(-38.00006, -38.10008, 0.1)
    assert all(h >= -38.10008 for h in heights)
    assert heights[-1] == -38.10008

    with pytest.raises(ValueError):
        descent_heights(-38.0, -40.0, 0.0)
    with pytest.raises(ValueError):
        descent_heights(-40.0, -38.0, 0.5)

    settings = ProbeSettings(
        start_z=-38.00006, max_travel_mm=0.10002, step_mm=0.1, fine_step_mm=0.1
    )
    arm = FakeArm()
    with pytest.raises(ProbeAbort, match="no touch"):
        prober(arm, FakeGlass(arm, glass_z=lambda x, y: -100.0), settings=settings).probe_all(
            POINTS[:1]
        )


def test_settings_and_script_reject_invalid_floor_place_tolerance_and_press(tmp_path):
    with pytest.raises(ValueError):
        ProbeSettings(start_z=-38.0, global_floor_z=math.nan)
    with pytest.raises(ValueError):
        ProbeSettings(start_z=-38.0, global_floor_z=-90.0)
    with pytest.raises(ValueError):
        ProbeSettings(start_z=-38.0, place_tolerance_mm=math.inf)
    with pytest.raises(ValueError):
        ProbeSettings(start_z=-38.0, place_tolerance_mm=math.nan)

    script = load_script()
    out = tmp_path / "level.json"
    for bad_argv in (
        ["--start-z", "-38", "--floor", "nan", "--out", str(out)],
        ["--start-z", "-38", "--floor", "-100", "--out", str(out)],
        ["--start-z", "-38", "--press", "10", "--out", str(out)],
        ["--start-z", "-38", "--press", "-1", "--out", str(out)],
        ["--start-z", "-38", "--press", "nan", "--out", str(out)],
    ):
        assert script.main(bad_argv) == 2


def test_cli_reports_unconfirmed_lift_when_abort_lift_fails(tmp_path, monkeypatch, capsys):
    script = load_script()
    out = tmp_path / "level.json"

    class FailingLiftArm:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def pose(self):
            return Pose(220.0, 0.0, -40.0, 0.0)

        def move_to(self, x, y, z):
            raise DobotError("red LED alarm")

    monkeypatch.setattr(script, "open_arm", lambda settings: FailingLiftArm())
    code = script.main(["--start-z", "-38", "--manual", "--no-app", "--yes", "--out", str(out)])
    assert code == 1
    output = capsys.readouterr().out
    assert "the stylus was lifted" not in output
    assert "lift NOT confirmed" in output
