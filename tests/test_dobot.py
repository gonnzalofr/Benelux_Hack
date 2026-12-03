import sys
import threading
import types

import pytest

from benelux_hack import dobot
from benelux_hack.dobot import (
    DobotArm,
    DobotError,
    TabletSetup,
    Workspace,
    WorkspaceError,
    tap_waypoints,
)

TABLET = TabletSetup(surface_z=-50.0, press_mm=1.0, hover_mm=15.0)  # tap z -51, hover z -35


class FakeDevice:
    """Arrives instantly at every target; records what was sent."""

    def __init__(self, start=(200.0, 0.0, 0.0, 0.0), fail_on_move=None):
        self.position = list(start)
        self.moves = []
        self.calls = []
        self.fail_on_move = fail_on_move
        self.closed = False
        self.index = 0

    def pose(self):
        return (*self.position, 0.0, 0.0, 0.0, 0.0)

    def move_to(self, x, y, z, r):
        if self.fail_on_move is not None and len(self.moves) == self.fail_on_move:
            self.fail_on_move = None
            raise KeyboardInterrupt
        self.moves.append((x, y, z))
        self.position = [x, y, z, r]

    def speed(self, velocity, acceleration):
        self.calls.append(("speed", velocity, acceleration))

    def home(self):
        self.position = [250.0, 0.0, 50.0, 0.0]
        self.index += 1
        return self.index

    def queue_index(self):
        return self.index

    def halt(self):
        self.calls.append("halt")

    def close(self):
        self.closed = True


def make_arm(device, **kwargs):
    kwargs.setdefault("tablet", TABLET)
    clock = iter(range(10_000))
    kwargs.setdefault("sleep", lambda s: None)
    kwargs.setdefault("clock", lambda: float(next(clock)))
    return DobotArm(port="FAKE", open_device=lambda port: device, **kwargs)


class SimClock:
    """Time that passes only when the driver sleeps, like a real polling loop."""

    def __init__(self):
        self.now = 0.0

    def sleep(self, seconds):
        self.now += seconds

    def __call__(self):
        return self.now


def test_workspace_rejects_points_outside_box_floor_and_reach():
    ws = Workspace()
    ws.check(200.0, 0.0, 10.0, z_floor=0.0)
    for point in [(100.0, 0.0, 10.0), (200.0, 200.0, 10.0), (200.0, 0.0, 200.0)]:
        with pytest.raises(WorkspaceError):
            ws.check(*point, z_floor=0.0)
    with pytest.raises(WorkspaceError, match="z="):
        ws.check(200.0, 0.0, -5.0, z_floor=0.0)
    with pytest.raises(WorkspaceError, match="reach"):
        ws.check(290.0, 140.0, 10.0, z_floor=0.0)


def test_tap_z_is_the_floor_and_nothing_moves_when_a_target_is_out_of_bounds():
    device = FakeDevice()
    with make_arm(device) as arm:
        with pytest.raises(WorkspaceError):
            arm.move_to(200.0, 0.0, TABLET.tap_z - 0.5)
        with pytest.raises(WorkspaceError):
            arm.tap(100.0, 0.0)
        assert device.moves == []


def test_uncalibrated_arm_refuses_to_tap_and_keeps_the_default_floor():
    device = FakeDevice()
    with make_arm(device, tablet=None) as arm:
        with pytest.raises(DobotError, match="DOBOT_TABLET_Z"):
            arm.tap(200.0, 0.0)
        with pytest.raises(WorkspaceError):
            arm.move_to(200.0, 0.0, -1.0)
    assert device.moves == []


def test_tap_sequence_is_hover_press_lift():
    device = FakeDevice()
    with make_arm(device) as arm:
        arm.tap(220.0, 10.0)
    assert device.moves == tap_waypoints(220.0, 10.0, TABLET)
    assert device.moves == [(220.0, 10.0, -35.0), (220.0, 10.0, -51.0), (220.0, 10.0, -35.0)]
    assert device.closed


def test_tap_lifts_straight_up_first_when_the_stylus_is_low():
    device = FakeDevice(start=(200.0, 0.0, -45.0, 0.0))
    with make_arm(device) as arm:
        arm.tap(220.0, 10.0)
    assert device.moves[0] == (200.0, 0.0, -35.0)
    assert device.moves[1:] == tap_waypoints(220.0, 10.0, TABLET)


def test_connect_sets_the_slow_default_speed_and_fast_is_opt_in():
    device = FakeDevice()
    with make_arm(device):
        pass
    assert device.calls[0] == ("speed", 25.0, 25.0)
    with pytest.raises(ValueError, match="fast=True"):
        make_arm(FakeDevice(), speed=80.0)
    make_arm(FakeDevice(), speed=80.0, fast=True)


def test_refuses_to_move_from_a_folded_unhomed_pose():
    device = FakeDevice(start=(12.3, 0.0, -11.4, 0.0))  # what a fresh, un-homed Magician reports
    with make_arm(device) as arm:
        with pytest.raises(DobotError, match="Home the arm"):
            arm.move_to(200.0, 0.0, 0.0)
    assert device.moves == []
    assert device.closed


def test_home_waits_for_the_queue_then_allows_moves():
    device = FakeDevice(start=(12.3, 0.0, -11.4, 0.0))
    with make_arm(device) as arm:
        assert arm.home().x == 250.0
        arm.move_to(200.0, 0.0, 0.0)
    assert device.moves == [(200.0, 0.0, 0.0)]


@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
def test_error_mid_tap_halts_lifts_to_hover_and_closes(error):
    device = FakeDevice()
    with pytest.raises(error), make_arm(device) as arm:
        arm.tap(220.0, 10.0)  # goes down to the tablet
        device.position = [220.0, 10.0, TABLET.tap_z, 0.0]  # pretend it stuck at the bottom
        raise error
    assert "halt" in device.calls
    assert device.moves[-1] == (220.0, 10.0, TABLET.hover_z)
    assert device.closed


def test_ctrl_c_during_the_press_still_lifts_and_closes():
    device = FakeDevice()
    with pytest.raises(KeyboardInterrupt), make_arm(device) as arm:
        device.fail_on_move = 2  # Ctrl+C while sending the lift after the press
        arm.tap(220.0, 10.0)
    assert device.calls[-1] == "halt"
    assert device.moves[-1] == (220.0, 10.0, TABLET.hover_z)
    assert device.closed


def test_timeout_raises_instead_of_hanging():
    class StuckDevice(FakeDevice):
        def move_to(self, x, y, z, r):
            self.moves.append((x, y, z))  # alarm: accepted but never executed

    device = StuckDevice()
    with pytest.raises(DobotError, match="did not reach"), make_arm(device) as arm:
        arm.move_to(220.0, 0.0, 0.0)
    assert device.closed


def test_tablet_setup_rejects_deep_presses_and_low_hover():
    with pytest.raises(ValueError):
        TabletSetup(surface_z=-50.0, press_mm=10.0)
    with pytest.raises(ValueError):
        TabletSetup(surface_z=-50.0, hover_mm=1.0)
    with pytest.raises(ValueError, match="finite"):  # DOBOT_TABLET_Z=nan passes every comparison
        TabletSetup(surface_z=float("nan"))


def test_a_lift_that_times_out_on_exit_is_cleared_from_the_queue():
    class StuckDevice(FakeDevice):
        def move_to(self, x, y, z, r):
            self.moves.append((x, y, z))  # alarm: accepted but never executed

    device = StuckDevice(start=(220.0, 10.0, TABLET.tap_z, 0.0))  # stylus on the glass
    with pytest.raises(RuntimeError), make_arm(device) as arm:
        arm.move_to(220.0, 10.0, TABLET.tap_z)  # already there, so it "arrives"
        raise RuntimeError
    assert device.moves[-1] == (220.0, 10.0, TABLET.hover_z)  # the lift was sent...
    assert device.calls.count("halt") == 2  # stop path, then the queue cleared after the lift
    assert device.closed


def test_port_comes_from_config(monkeypatch):
    monkeypatch.setenv("DOBOT_PORT", "port-from-env")
    arm = DobotArm.from_config(tablet=None)
    assert arm.port == "port-from-env"


class GlidingDevice(FakeDevice):
    """Moves `step` mm toward the last target per pose read; halt does not stop the running move."""

    def __init__(self, step=5.0, **kwargs):
        super().__init__(**kwargs)
        self.step = step
        self.target = list(self.position)

    def move_to(self, x, y, z, r):
        self.moves.append((x, y, z))
        self.target = [x, y, z, r]

    def pose(self):
        gap = [t - p for t, p in zip(self.target[:3], self.position[:3], strict=True)]
        dist = sum(g * g for g in gap) ** 0.5
        frac = 1.0 if dist <= self.step else self.step / dist
        self.position = [p + g * frac for p, g in zip(self.position[:3], gap, strict=True)] + [
            self.target[3]
        ]
        return (*self.position, 0.0, 0.0, 0.0, 0.0)


def test_reading_the_pose_never_moves_the_arm_even_with_the_stylus_low():
    device = FakeDevice(start=(200.0, 0.0, TABLET.surface_z, 0.0))  # held on the glass by hand
    with make_arm(device) as arm:
        arm.pose()
    assert device.moves == []
    assert device.closed
    device = FakeDevice(start=(200.0, 0.0, TABLET.surface_z, 0.0))
    with pytest.raises(KeyboardInterrupt), make_arm(device):
        raise KeyboardInterrupt
    assert device.moves == []
    assert device.closed


def test_ctrl_c_right_after_the_press_is_queued_waits_for_it_then_lifts():
    # Slow enough that the first pose read after the halt still looks like hover height.
    device = GlidingDevice(step=0.5, start=(220.0, 10.0, TABLET.hover_z, 0.0))
    clock = SimClock()
    with pytest.raises(KeyboardInterrupt), make_arm(device, clock=clock, sleep=clock.sleep) as arm:
        arm.move_to(220.0, 10.0, TABLET.hover_z)
        device.move_to(220.0, 10.0, TABLET.tap_z, 0.0)  # press queued, still at hover height
        raise KeyboardInterrupt
    assert device.moves[-1] == (220.0, 10.0, TABLET.hover_z)
    assert device.pose()[2] == pytest.approx(TABLET.hover_z, abs=1.0)  # arrival tolerance
    assert device.closed


def test_port_argument_works_without_dobot_port(monkeypatch):
    def missing():
        raise RuntimeError("DOBOT_PORT is not set")

    monkeypatch.setattr(dobot, "_require_port", missing)
    monkeypatch.setenv("DOBOT_PRESS_MM", "10")  # invalid, but unused when a tablet is passed
    assert DobotArm.from_config(port="port-from-arg", tablet=TABLET).port == "port-from-arg"
    with pytest.raises(RuntimeError, match="DOBOT_PORT"):
        DobotArm.from_config(tablet=None)


def test_start_pose_box_is_strict_but_the_floor_allows_arrival_tolerance():
    device = FakeDevice(start=(149.5, 0.0, 0.0, 0.0))  # half a mm outside the box side
    with make_arm(device) as arm:
        with pytest.raises(DobotError, match="outside"):
            arm.move_to(200.0, 0.0, 0.0)
    assert device.moves == []
    device = FakeDevice(start=(220.0, 10.0, TABLET.tap_z - 0.3, 0.0))  # a hair below the press z
    with make_arm(device) as arm:
        arm.move_to(220.0, 10.0, TABLET.hover_z)
    assert device.moves == [(220.0, 10.0, TABLET.hover_z)]


def test_tablet_z_outside_the_plausible_range_is_refused():
    for surface in (50.0, -500.0):  # lost minus sign, cm typed as mm
        with pytest.raises(ValueError, match="DOBOT_TABLET_Z"):
            TabletSetup(surface_z=surface)


def test_stop_lifts_even_when_the_stylus_is_pressed_in_below_the_floor():
    device = FakeDevice()
    with pytest.raises(KeyboardInterrupt), make_arm(device) as arm:
        arm.move_to(220.0, 10.0, TABLET.hover_z - 5.0)
        device.position = [220.0, 10.0, TABLET.tap_z - 3.0, 0.0]  # pressed 3 mm too deep
        raise KeyboardInterrupt
    assert device.moves[-1] == (220.0, 10.0, TABLET.hover_z)


def test_approach_stops_just_above_the_glass_without_pressing():
    device = FakeDevice()
    with make_arm(device) as arm:
        arm.approach(220.0, 10.0)
        with pytest.raises(ValueError):
            arm.approach(220.0, 10.0, gap_mm=0.0)
    above = TABLET.surface_z + dobot.APPROACH_GAP_MM
    assert device.moves[:2] == [(220.0, 10.0, TABLET.hover_z), (220.0, 10.0, above)]
    assert min(z for _, _, z in device.moves) > TABLET.surface_z
    assert device.moves[-1] == (220.0, 10.0, TABLET.hover_z)  # leaving the block lifts it back


class FakePydobot:
    """Stands in for pydobot's Dobot: records the order of what it is asked to send."""

    def __init__(self):
        self.sent = []
        self.lock = threading.Lock()
        self.ser = types.SimpleNamespace(reset_input_buffer=lambda: self.sent.append("flush"))

    def __getattr__(self, name):
        if name.startswith("_set_") or name in ("_get_pose", "speed"):
            return lambda *args: self.sent.append((name, *args))
        raise AttributeError(name)

    def _send_command(self, msg):
        self.sent.append(("raw", msg.id, msg.ctrl))


def test_startup_clears_the_queue_and_sets_slow_speeds_before_starting_it():
    fake = FakePydobot()
    dobot.start_quietly(fake, 25.0, 25.0)
    names = [entry[0] for entry in fake.sent]
    assert names[:2] == ["_set_queued_cmd_stop_exec", "_set_queued_cmd_clear"]
    assert names.index("_set_queued_cmd_start_exec") > names.index("speed")
    assert ("speed", 25.0, 25.0) in fake.sent
    assert ("_set_ptp_joint_params", 25.0, 25.0, 25.0, 25.0, 25.0, 25.0, 25.0, 25.0) in fake.sent


def test_halt_force_stops_the_move_in_progress(monkeypatch):
    message = types.ModuleType("pydobot.message")
    message.Message = types.SimpleNamespace  # only id, ctrl and params are set
    monkeypatch.setitem(sys.modules, "pydobot.message", message)
    device = dobot.PydobotDevice.__new__(dobot.PydobotDevice)
    device._dobot = fake = FakePydobot()
    device.halt()
    assert fake.sent[1] == ("raw", dobot.FORCE_STOP_CMD_ID, 0x01)
    assert [entry[0] for entry in fake.sent[2:]] == [
        "_set_queued_cmd_clear",
        "_set_queued_cmd_start_exec",
    ]


def test_dobot_z_min_defaults_and_env_isolation(monkeypatch):
    monkeypatch.setattr(dobot.config, "load_env", lambda *args, **kwargs: None)
    monkeypatch.delenv("DOBOT_Z_MIN", raising=False)
    assert dobot.dobot_z_min() == -80.0
    assert Workspace.from_env().z == (-80.0, 150.0)

    # Setting DOBOT_Z_MIN in env must NOT leak into bare Workspace() or TabletSetup() defaults.
    monkeypatch.setenv("DOBOT_Z_MIN", "-115")
    assert dobot.dobot_z_min() == -115.0
    assert Workspace().z == (-80.0, 150.0)
    assert Workspace.from_env().z == (-115.0, 150.0)
    with pytest.raises(ValueError, match="DOBOT_TABLET_Z"):
        TabletSetup(surface_z=-100.7)
    assert TabletSetup(surface_z=-100.7, z_min=-115.0).tap_z == pytest.approx(-101.7)


@pytest.mark.parametrize("bad", ["-141", "-500", "-19", "0", "10", "nan", "inf", "-inf", "abc"])
def test_dobot_z_min_rejects_out_of_bounds_or_non_finite(monkeypatch, bad):
    monkeypatch.setattr(dobot.config, "load_env", lambda *args, **kwargs: None)
    monkeypatch.setenv("DOBOT_Z_MIN", bad)
    with pytest.raises(ValueError):
        dobot.dobot_z_min()
    with pytest.raises(ValueError):
        Workspace.from_env()


def test_from_config_wires_dobot_z_min_for_deep_tablet(monkeypatch):
    monkeypatch.setattr(dobot.config, "load_env", lambda *args, **kwargs: None)
    monkeypatch.setenv("DOBOT_PORT", "FAKE")
    monkeypatch.setenv("DOBOT_Z_MIN", "-115")
    monkeypatch.setenv("DOBOT_TABLET_Z", "-100.7")
    monkeypatch.setenv("DOBOT_PRESS_MM", "0.5")
    monkeypatch.delenv("DOBOT_HOVER_MM", raising=False)

    device = FakeDevice(start=(225.2, -38.9, -50.0, 0.0))
    clock = iter(range(10_000))
    arm = DobotArm.from_config(
        open_device=lambda port: device,
        sleep=lambda s: None,
        clock=lambda: float(next(clock)),
    )
    assert arm.workspace.z[0] == -115.0
    assert arm.tablet is not None
    assert arm.tablet.surface_z == pytest.approx(-100.7)
    assert arm.tablet.tap_z == pytest.approx(-101.2)
    with arm:
        arm.tap(225.2, -38.9)
        with pytest.raises(WorkspaceError):
            arm.move_to(225.2, -38.9, -102.0)
    assert device.moves == [
        (225.2, -38.9, pytest.approx(-85.7)),
        (225.2, -38.9, pytest.approx(-101.2)),
        (225.2, -38.9, pytest.approx(-85.7)),
    ]


@pytest.mark.parametrize("bad_floor", [float("nan"), float("inf"), float("-inf")])
def test_workspace_check_rejects_non_finite_z_floor(bad_floor):
    with pytest.raises(WorkspaceError):
        Workspace().check(200.0, 0.0, 10.0, z_floor=bad_floor)


def test_dobot_check_fallback_ignores_invalid_dobot_z_min_for_pose_and_home(monkeypatch, capsys):
    import importlib.util
    from pathlib import Path

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "dobot_check.py"
    spec = importlib.util.spec_from_file_location("dobot_check_script_test", script_path)
    check_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(check_mod)

    monkeypatch.setattr(dobot.config, "load_env", lambda *args, **kwargs: None)
    monkeypatch.setenv("DOBOT_PORT", "FAKE")
    monkeypatch.setenv("DOBOT_Z_MIN", "-500")
    monkeypatch.delenv("DOBOT_TABLET_Z", raising=False)

    # Homing plan (no --yes) ignores invalid DOBOT_Z_MIN instead of crashing on fallback.
    monkeypatch.setattr(sys, "argv", ["dobot_check.py", "--home"])
    assert check_mod.main() == 0
    assert "Ignoring them for now" in capsys.readouterr().out

    # --tap still refuses when DOBOT_Z_MIN is invalid.
    monkeypatch.setattr(sys, "argv", ["dobot_check.py", "--tap", "220", "0"])
    assert check_mod.main() == 1
