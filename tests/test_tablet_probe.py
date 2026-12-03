import builtins
import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest
from test_dobot import FakeDevice, make_arm

from benelux_hack import config
from benelux_hack.bench import real_tablet
from benelux_hack.bench_app import norm_to_mm
from benelux_hack.dobot import DobotError, Pose, Workspace, WorkspaceError
from benelux_hack.tablet_probe import (
    AppTouches,
    Contact,
    ProbeAbort,
    ProbeSettings,
    TabletProber,
    Touch,
    anchor_points,
    check_points,
    descent_heights,
    env_lines,
    fit_plane,
    level,
    load_anchor,
    recommended_env,
    save,
    save_anchor,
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
    monkeypatch.delenv("DOBOT_Z_MIN", raising=False)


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
        ProbeSettings(start_z=-38.0, global_floor_z=-150.0, workspace=Workspace(z=(-140.0, 150.0)))
    with pytest.raises(ValueError):
        ProbeSettings(start_z=-38.0, place_tolerance_mm=math.inf)
    with pytest.raises(ValueError):
        ProbeSettings(start_z=-38.0, place_tolerance_mm=math.nan)

    script = load_script()
    out = tmp_path / "level.json"
    for bad_argv in (
        ["--start-z", "-38", "--floor", "nan", "--out", str(out)],
        ["--start-z", "-38", "--floor", "-150", "--out", str(out)],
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


def test_cli_abort_and_ctrl_c_messages_reflect_clearance_honestly(tmp_path, monkeypatch, capsys):
    script = load_script()
    out = tmp_path / "level.json"

    class LiftFailingArm:
        def __init__(self):
            self.z = 0.0  # starts above travel_z (-28), so initial lift is a no-op

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def pose(self):
            return Pose(220.0, 0.0, self.z, 0.0)

        def move_to(self, x, y, z):
            if z > self.z:
                raise RuntimeError("serial dead on lift")
            self.z = z
            return self.pose()

    monkeypatch.setattr(script, "open_arm", lambda settings: LiftFailingArm())
    monkeypatch.setattr(builtins, "input", lambda _prompt: "q")
    rc = script.main(["--start-z", "-38", "--manual", "--no-app", "--out", str(out), "--yes"])
    assert rc == 1
    captured = capsys.readouterr().out
    assert "lift NOT confirmed" in captured
    assert "verify the stylus is clear" in captured

    # When the abort lift succeeds, the CLI reports travel_z and still advises checking clearance.
    device = FakeDevice(start=(220.0, 0.0, 0.0, 0.0))
    monkeypatch.setattr(
        script,
        "open_arm",
        lambda settings: make_arm(
            device, tablet=script.probe_envelope(settings), workspace=settings.workspace
        ),
    )
    rc = script.main(["--start-z", "-38", "--manual", "--no-app", "--out", str(out), "--yes"])
    assert rc == 1
    captured = capsys.readouterr().out
    assert "stylus lifted to z=-28.00 mm" in captured
    assert "verify clearance" in captured

    class InterruptArm:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def pose(self):
            raise KeyboardInterrupt

    monkeypatch.setattr(script, "open_arm", lambda settings: InterruptArm())
    rc = script.main(["--start-z", "-38", "--manual", "--no-app", "--out", str(out), "--yes"])
    assert rc == 130
    captured = capsys.readouterr().out
    assert "halt and lift were requested" in captured
    assert "verify the stylus is clear" in captured


# -- DOBOT_Z_MIN & deep hardware setup ----------------------------------------------------------


def test_probe_settings_stays_env_isolated_while_cli_honors_dobot_z_min(
    tmp_path, monkeypatch, capsys
):
    script = load_script()
    out = tmp_path / "level.json"
    monkeypatch.setenv("DOBOT_Z_MIN", "-115")

    # Bare ProbeSettings and Workspace keep the -80 default even with DOBOT_Z_MIN=-115 in env.
    assert Workspace().z[0] == -80.0
    assert ProbeSettings(start_z=-75.0, max_travel_mm=10.0).floor_z == -80.0

    # CLI picks up DOBOT_Z_MIN=-115 for real hardware where the iPad sits at z=-100.7.
    rc = script.main(["--start-z", "-95", "--max-travel", "8", "--out", str(out)])
    assert rc == 0
    plan = capsys.readouterr().out
    assert "floor -103.00" in plan
    assert "workspace z_min -115" in plan
    assert "Nothing moved" in plan


@pytest.mark.parametrize("bad_floor", ["-150", "nan", "inf"])
def test_cli_rejects_invalid_floor_and_bad_dobot_z_min(tmp_path, monkeypatch, capsys, bad_floor):
    script = load_script()
    out = tmp_path / "level.json"
    rc = script.main(["--start-z", "-38", "--floor", bad_floor, "--out", str(out)])
    assert rc == 2
    assert "Not moving" in capsys.readouterr().out

    monkeypatch.setenv("DOBOT_Z_MIN", bad_floor)
    rc = script.main(["--start-z", "-38", "--out", str(out)])
    assert rc == 2
    assert "Not moving" in capsys.readouterr().out


# -- Arbitrary tablet placement (anchor) --------------------------------------------------------


def test_save_anchor_is_readonly_and_writes_expected_json(tmp_path, monkeypatch, capsys):
    script = load_script()
    anchor_file = tmp_path / "tablet_anchor.json"
    device = FakeDevice(start=(225.2, -38.9, -100.2, 12.5))
    monkeypatch.setattr(script, "open_arm_readonly", lambda: make_arm(device, tablet=None))
    rc = script.main(["--save-anchor", "--anchor-file", str(anchor_file)])
    assert rc == 0
    assert device.moves == []  # strictly read-only!
    assert device.closed

    data = json.loads(anchor_file.read_text(encoding="utf-8"))
    assert set(data.keys()) == {"x", "y", "z_above_glass", "r", "timestamp"}
    assert data["x"] == pytest.approx(225.2)
    assert data["y"] == pytest.approx(-38.9)
    assert data["z_above_glass"] == pytest.approx(-100.2)
    assert data["r"] == pytest.approx(12.5)
    assert data["timestamp"]

    out = capsys.readouterr().out
    assert "--anchor-file" in out
    assert "DOBOT_Z_MIN=" in out  # helpful hint because -100.2 < -80

    loaded = load_anchor(anchor_file)
    assert loaded.xy == pytest.approx((225.2, -38.9))
    assert loaded.z_above_glass == pytest.approx(-100.2)


def test_anchor_points_and_workspace_check_before_moving(tmp_path, capsys):
    pts = anchor_points((225.2, -38.9), 50.0)
    assert pts == [
        (225.2, -38.9),
        (175.2, 11.1),
        (275.2, 11.1),
        (275.2, -88.9),
        (175.2, -88.9),
    ]
    script = load_script()
    out = tmp_path / "level.json"
    # Anchor too close to base (x=160 with span=50 -> 110 < 150) is refused before connecting.
    rc = script.main(["--anchor", "160,0", "--span", "50", "--start-z", "-38", "--out", str(out)])
    assert rc == 2
    assert "Not moving" in capsys.readouterr().out


def test_anchor_file_sets_start_z_shifts_place_check_and_saves_anchor(
    tmp_path, monkeypatch, capsys
):
    script = load_script()
    anchor_file = tmp_path / "tablet_anchor.json"
    out = tmp_path / "tablet_level.json"
    save_anchor(anchor_file, Pose(225.2, -38.9, -100.2, 0.0))
    monkeypatch.setenv("DOBOT_Z_MIN", "-115")

    # Dry-run plan uses z_above_glass + 5.0 = -95.20 and logs it clearly.
    rc = script.main(["--anchor-file", str(anchor_file), "--out", str(out)])
    assert rc == 0
    plan = capsys.readouterr().out
    assert "-95.20" in plan
    assert "anchor z_above_glass -100.20 + 5 mm" in plan
    assert "iPad frame centred at (225.2, -38.9)" in plan
    assert "Nothing moved" in plan

    # Full run with shifted frame: touches land at the real iPad centre (225.2, -38.9) at -100.7.
    shifted_frame = real_tablet().frame(centre_mm=(225.2, -38.9))
    w, h = shifted_frame.size_px
    device = FakeDevice(start=(225.2, -38.9, -70.0, 0.0))

    class ShiftedAppClient:
        def __init__(self, _url=None):
            self.trial = 0
            self.rows = []

        def current(self):
            return {"trial_id": self.trial, "run_id": "run-anchor"}

        def next_trial(self):
            self.trial += 1
            return type("T", (), {"trial_id": self.trial})()

        def taps(self, since=0):
            x, y, z = device.position[:3]
            if z <= -100.7 + 1e-9 and not any(int(r["trial_id"]) == self.trial for r in self.rows):
                px, py = shifted_frame.to_px((x, y))
                self.rows.append(
                    {
                        "trial_id": str(self.trial),
                        "touch_x": f"{px / w:.6f}",
                        "touch_y": f"{py / h:.6f}",
                        "run_id": "run-anchor",
                    }
                )
            return [r for r in self.rows if int(r["trial_id"]) > since]

    monkeypatch.setattr(script, "AppClient", ShiftedAppClient)
    monkeypatch.setattr(
        script,
        "open_arm",
        lambda settings: make_arm(
            device,
            tablet=script.probe_envelope(settings),
            workspace=settings.workspace,
        ),
    )
    monkeypatch.setattr(script.time, "sleep", lambda _s: None)
    monkeypatch.setattr("benelux_hack.tablet_probe.time.sleep", lambda _s: None)

    rc = script.main(
        [
            "--anchor-file",
            str(anchor_file),
            "--max-travel",
            "8",
            "--skip-touch-check",
            "--out",
            str(out),
            "--yes",
        ]
    )
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "DOBOT_TABLET_Z=-100.70" in stdout
    assert "DOBOT_Z_MIN=-115" in stdout
    assert "--tap 225.2 -38.9 --yes" in stdout

    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["anchor"]["x"] == pytest.approx(225.2)
    assert saved["anchor"]["y"] == pytest.approx(-38.9)
    assert saved["anchor"]["z_above_glass"] == pytest.approx(-100.2)
    assert saved["anchor"]["span_mm"] == pytest.approx(50.0)
    assert saved["recommended"]["DOBOT_TABLET_Z"] == pytest.approx(-100.7)
    assert saved["recommended"]["DOBOT_Z_MIN"] == pytest.approx(-115.0)
    assert saved["warnings"] == []

    # Verify shifted place_check catches a touch landing at the OLD (220, 0) centre!
    old_norm = (0.5, 0.5)
    # Normalised (0.5, 0.5) maps to (225.2, -38.9), over 35 mm from the old (220, 0) centre.
    assert (
        math.hypot(
            norm_to_mm(shifted_frame, old_norm)[0] - 220.0,
            norm_to_mm(shifted_frame, old_norm)[1] - 0.0,
        )
        > 35.0
    )
    arm = FakeArm(start=(225.2, -38.9, -70.0))
    # Touch reported at where (220, 0) would be on the shifted screen -> ~39 mm off -> ProbeAbort!
    old_px = shifted_frame.to_px((220.0, 0.0))
    bad_glass = FakeGlass(
        arm,
        glass_z=lambda x, y: -100.7,
        touch_at=(old_px[0] / w, old_px[1] / h),
    )
    deep_settings = ProbeSettings(
        start_z=-95.2,
        global_floor_z=-115.0,
        workspace=Workspace(z=(-115.0, 150.0)),
    )
    with pytest.raises(ProbeAbort, match="from the probe point"):
        prober(
            arm,
            bad_glass,
            settings=deep_settings,
            to_mm=lambda p: norm_to_mm(shifted_frame, p),
        ).probe_all(anchor_points((225.2, -38.9), 50.0))


def test_cli_anchor_flag_and_explicit_start_z_override(tmp_path, capsys):
    script = load_script()
    out = tmp_path / "level.json"
    anchor_file = tmp_path / "anchor.json"
    save_anchor(anchor_file, Pose(225.2, -38.9, -45.0, 0.0))

    # --anchor X,Y with --span 40 generates 5 points around (225.2, -38.9).
    rc = script.main(
        ["--anchor", "225.2,-38.9", "--span", "40", "--start-z", "-38", "--out", str(out)]
    )
    assert rc == 0
    plan = capsys.readouterr().out
    assert "Anchor: (225.2, -38.9) mm, span 40 mm" in plan
    assert "P1: x=225.2 y=-38.9" in plan
    assert "P2: x=185.2 y=1.1" in plan

    # Explicit --start-z overrides anchor's z_above_glass + 5.0.
    rc = script.main(["--anchor-file", str(anchor_file), "--start-z", "-35", "--out", str(out)])
    assert rc == 0
    plan = capsys.readouterr().out
    assert "Start z -35.00" in plan
    assert "anchor z_above_glass" not in plan


def _flat_contacts(z):
    return [Contact(i, x, y, z, z, z, (0.5, 0.5)) for i, (x, y) in enumerate(POINTS)]


def _flat_result(z):
    return level(_flat_contacts(z))


def test_recommended_z_min_always_keeps_the_tap_above_the_floor(tmp_path):
    # Default floor fits: no DOBOT_Z_MIN line.
    assert recommended_env(_flat_result(-42.3), 0.5) == {
        "DOBOT_TABLET_Z": -42.3,
        "DOBOT_PRESS_MM": 0.5,
    }
    # A lowered floor that fits is recommended as is.
    assert recommended_env(_flat_result(-100.7), 0.5, -115.0)["DOBOT_Z_MIN"] == -115.0
    # Contact right at the floor: the tap (-115.5) would be below -115, so lower it to -116.
    values = recommended_env(_flat_result(-115.0), 0.5, -115.0)
    assert values["DOBOT_Z_MIN"] == -116.0
    assert values["DOBOT_Z_MIN"] <= values["DOBOT_TABLET_Z"] - values["DOBOT_PRESS_MM"]
    assert env_lines(_flat_result(-115.0), 0.5, -115.0)[-1] == "DOBOT_Z_MIN=-116"
    # Also when the tap just crosses the -80 default.
    assert recommended_env(_flat_result(-79.8), 0.5)["DOBOT_Z_MIN"] == -81.0

    # Needing a floor below the hard -140 mm: no recommendation, printed or saved.
    deep = _flat_result(-139.8)
    with pytest.raises(ValueError, match="hard mechanical floor"):
        env_lines(deep, 1.0, -140.0)
    settings = ProbeSettings(
        start_z=-135.0, global_floor_z=-140.0, workspace=Workspace(z=(-140.0, 150.0))
    )
    record = save(
        tmp_path / "deep.json",
        _flat_contacts(-139.8),
        deep,
        settings,
        "auto",
        "pencil",
        press_mm=1.0,
    )
    assert record["recommended"] == {}
    assert any("hard mechanical floor" in w for w in record["warnings"])


def test_save_anchor_quotes_a_path_with_spaces_in_the_printed_commands(
    tmp_path, monkeypatch, capsys
):
    script = load_script()
    anchor_file = tmp_path / "my anchors" / "tablet anchor.json"
    device = FakeDevice(start=(220.0, 0.0, -40.0, 0.0))
    monkeypatch.setattr(script, "open_arm_readonly", lambda: make_arm(device, tablet=None))
    assert script.main(["--save-anchor", "--anchor-file", str(anchor_file)]) == 0
    out = capsys.readouterr().out
    assert f'--anchor-file "{anchor_file}" --max-travel 6' in out
    assert script.quote_path(Path("plain.json")) == "plain.json"


def test_save_anchor_remote_is_truly_readonly_and_does_not_stop_or_lift(tmp_path, monkeypatch):
    import threading

    from test_dobot import TABLET

    app_path = Path(__file__).resolve().parents[1] / "jetson" / "dobot_service" / "app.py"
    spec = importlib.util.spec_from_file_location("dobot_service_app_probe_test", app_path)
    app_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(app_mod)

    # Simulate an arm that already moved earlier (so _sent_motion=True) and was then lowered by
    # hand just above the glass (-49.5 mm, below hover -35.0 mm) to capture the anchor.
    device = FakeDevice(start=(220.0, 0.0, 0.0, 0.0))
    service = app_mod.DobotService(make_arm(device, tablet=TABLET))
    server = app_mod.make_server(service, "127.0.0.1", 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}"
        service.move({"x": 220.0, "y": 0.0, "z": TABLET.hover_z})
        device.position = [225.2, -38.9, -49.5, 7.5]  # placed by hand over tablet centre
        moves_before = list(device.moves)
        calls_before = list(device.calls)
        epoch_before = service.health()["epoch"]

        script = load_script()
        anchor_file = tmp_path / "remote_anchor.json"
        monkeypatch.setenv("DOBOT_URL", url)
        rc = script.main(["--save-anchor", "--anchor-file", str(anchor_file)])
        assert rc == 0
        # Read-only pose capture must NEVER send POST /stop, lift the stylus, or bump epoch.
        assert device.moves == moves_before
        assert device.calls == calls_before
        assert service.health()["epoch"] == epoch_before
        assert service.health()["connected"] is True

        saved = json.loads(anchor_file.read_text(encoding="utf-8"))
        assert saved["x"] == pytest.approx(225.2)
        assert saved["y"] == pytest.approx(-38.9)
        assert saved["z_above_glass"] == pytest.approx(-49.5)
        assert saved["r"] == pytest.approx(7.5)
    finally:
        server.shutdown()
        server.server_close()


def test_load_anchor_rejects_boolean_coordinates(tmp_path):
    for payload in (
        {"x": 220.0, "y": False},
        {"x": True, "y": 0.0},
        {"x": 220.0, "y": 0.0, "z_above_glass": False},
        {"x": 220.0, "y": 0.0, "r": True},
    ):
        path = tmp_path / "bad_anchor.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ValueError):
            load_anchor(path)


def test_anchor_rejects_corner_outside_radial_reach_before_moving(tmp_path, capsys):
    script = load_script()
    out = tmp_path / "level.json"
    # Anchor (250, -90) with span 50 keeps every corner inside [150, 300] x [-150, 150],
    # but corner (300, -140) has reach 331.1 mm > 310 mm.
    rc = script.main(["--anchor", "250,-90", "--span", "50", "--start-z", "-38", "--out", str(out)])
    assert rc == 2
    assert "reach" in capsys.readouterr().out
