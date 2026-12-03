import importlib.util
import math
import sys
from pathlib import Path

import pytest
from test_dobot import FakeDevice, make_arm

from benelux_hack import config
from benelux_hack.dobot import Pose, WorkspaceError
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
