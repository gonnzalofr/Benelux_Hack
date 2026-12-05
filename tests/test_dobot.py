import json
import math
import random
import struct
import sys
import threading
import types

import pytest

from benelux_hack import config, dobot
from benelux_hack.dobot import (
    DobotArm,
    DobotError,
    TabletSetup,
    Workspace,
    WorkspaceError,
    tap_waypoints,
)

TABLET = TabletSetup(surface_z=-50.0, press_mm=1.0, hover_mm=15.0)  # tap z -51, hover z -35
# The driver's default speeds (mm/s) and acceleration (mm/s^2): retuning them needs no test edit.
TRAVEL = dobot.DEFAULT_TRAVEL_SPEED
Z_SPEED = dobot.DEFAULT_Z_SPEED
APPROACH = dobot.DEFAULT_APPROACH_SPEED
BOOST = dobot.DEFAULT_APPROACH_BOOST  # added to the whole descent limit by DobotArm
PRESS = APPROACH + BOOST  # the arm's press speed
ACCEL = dobot.DEFAULT_ACCELERATION
ABOVE_SAFE = dobot.SAFE_MAX_SPEED + 20.0  # needs fast=True, still under HARD_MAX_SPEED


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
    assert device.calls[0] == ("speed", APPROACH, ACCEL)  # the slowest one
    for name in ("travel_speed", "z_speed", "acceleration"):
        with pytest.raises(ValueError, match="fast=True"):
            make_arm(FakeDevice(), **{name: ABOVE_SAFE})
        make_arm(FakeDevice(), **{name: ABOVE_SAFE}, fast=True)
    with pytest.raises(ValueError, match="approach_speed"):
        make_arm(FakeDevice(), approach_speed=Z_SPEED + 5.0)  # above the default z speed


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
    # The halt, then the lift with its speed sent again (the halt may have dropped the last one).
    assert device.calls[-2:] == ["halt", ("speed", Z_SPEED, ACCEL)]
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
        self.packets = []
        self.replies = True
        self.lock = threading.Lock()
        self.ser = types.SimpleNamespace(reset_input_buffer=lambda: self.sent.append("flush"))

    def __getattr__(self, name):
        if name.startswith("_set_") or name in ("_get_pose", "speed"):
            return lambda *args: self.sent.append((name, *args))
        raise AttributeError(name)

    def _send_command(self, msg):
        self.sent.append(("raw", msg.id, msg.ctrl))
        self.packets.append(msg)
        if self.replies:  # the arm answers a queued command with its queue index
            return types.SimpleNamespace(id=msg.id, params=bytes(8))
        return None


@pytest.fixture
def raw_messages(monkeypatch):
    """`send_raw` without pydobot installed: only id, ctrl, params, len and checksum are set."""
    message = types.ModuleType("pydobot.message")
    message.Message = types.SimpleNamespace
    monkeypatch.setitem(sys.modules, "pydobot.message", message)


def test_startup_clears_the_queue_and_sets_slow_speeds_before_starting_it(raw_messages):
    fake = FakePydobot()
    dobot.start_quietly(fake, 6.0, 25.0)
    names = [entry[0] for entry in fake.sent]
    assert names[:2] == ["_set_queued_cmd_stop_exec", "_set_queued_cmd_clear"]
    speed = ("raw", dobot.PTP_COORDINATE_PARAMS_ID, 0x03)
    assert names.index("_set_queued_cmd_start_exec") > fake.sent.index(speed)
    # The ratio is fixed and the Cartesian values are scaled by it, so 6 means 6 mm/s.
    assert ("_set_ptp_common_params", 25.0, 25.0) in fake.sent
    assert struct.unpack("<4f", fake.packets[0].params) == (24.0, 24.0, 100.0, 100.0)
    assert ("_set_ptp_joint_params", 25.0, 25.0, 25.0, 25.0, 25.0, 25.0, 25.0, 25.0) in fake.sent


def test_a_speed_the_arm_does_not_confirm_stops_the_run(raw_messages):
    device = dobot.PydobotDevice.__new__(dobot.PydobotDevice)
    device._dobot = fake = FakePydobot()
    device.speed(20.0, 25.0)
    assert len(fake.packets) == 1 and struct.unpack("<4f", fake.packets[0].params)[0] == 80.0
    fake.replies = False  # e.g. a dropped packet: the faster speed could still be in force
    with pytest.raises(DobotError, match="did not confirm the speed"):
        device.speed(6.0, 25.0)
    assert len(fake.packets) == 3  # asked twice, then gave up


def test_raw_packets_carry_the_protocol_checksum_where_pydobots_is_wrong(raw_messages):
    fake = FakePydobot()
    for params in (b"", bytes([256 - 81 - 3]), bytes([257 - 81 - 3]), bytes(range(16))):
        dobot.send_raw(fake, 81, ctrl=0x03, params=params)
        msg = fake.packets[-1]
        assert (msg.id + msg.ctrl + sum(msg.params) + msg.checksum) % 256 == 0
        assert msg.len == 2 + len(params)
    assert [m.checksum for m in fake.packets[1:3]] == [0, 255]  # pydobot would send 1 and 0


def test_halt_force_stops_the_move_in_progress(raw_messages):
    device = dobot.PydobotDevice.__new__(dobot.PydobotDevice)
    device._dobot = fake = FakePydobot()
    device.halt()
    assert fake.sent[1] == ("raw", dobot.FORCE_STOP_CMD_ID, 0x01)
    assert [entry[0] for entry in fake.sent[2:]] == [
        "_set_queued_cmd_clear",
        "_set_queued_cmd_start_exec",
    ]


# -- tilted tablet plane and tablet_level.json loader ----------------------------------------


def test_tilted_tablet_plane_computes_per_point_heights_and_enforces_bounds():
    # z = -52.2 + 0.01 * x - 0.005 * y  -> at (220, 0): -50.0 mm, tilt ~0.64 deg
    tilted = TabletSetup(
        surface_z=-50.0,
        press_mm=1.0,
        hover_mm=15.0,
        plane=(-52.2, 0.01, -0.005),
        centre_mm=(220.0, 0.0),
    )
    assert tilted.tilt_deg == pytest.approx(0.6406, abs=1e-3)
    assert tilted.surface_z_at(220.0, 0.0) == pytest.approx(-50.0)
    assert tilted.surface_z_at(260.0, -40.0) == pytest.approx(-49.4)
    assert tilted.tap_z_at(260.0, -40.0) == pytest.approx(-50.4)
    assert tilted.hover_z_at(260.0, -40.0) == pytest.approx(-34.4)

    # Non-finite coordinates raise WorkspaceError before any motion.
    with pytest.raises(WorkspaceError):
        tilted.surface_z_at(float("nan"), 0.0)
    with pytest.raises(WorkspaceError):
        tilted.surface_z_at(220.0, float("inf"))

    # A plane that stays within MAX_TILT_DEG can still exit TABLET_Z_RANGE at extreme (x, y).
    edge_plane = TabletSetup(surface_z=-75.0, plane=(-70.0, -0.03, 0.0))
    assert edge_plane.surface_z_at(200.0, 0.0) == pytest.approx(-76.0)
    with pytest.raises(WorkspaceError, match="outside"):
        edge_plane.surface_z_at(400.0, 0.0)  # z = -82.0 < -80.0


def test_tilted_tablet_setup_rejects_invalid_planes_and_excessive_tilt():
    with pytest.raises(ValueError, match="3-tuple"):
        TabletSetup(surface_z=-50.0, plane=(-50.0, 0.0))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="finite"):
        TabletSetup(surface_z=-50.0, plane=(-50.0, float("nan"), 0.0))
    with pytest.raises(ValueError, match="number"):
        TabletSetup(surface_z=-50.0, plane=(-50.0, True, 0.0))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="tilt"):
        TabletSetup(surface_z=-50.0, plane=(-50.0, 0.2, 0.0))  # 11.3 deg > MAX_TILT_DEG
    with pytest.raises(ValueError, match="2-tuple"):
        TabletSetup(surface_z=-50.0, centre_mm=(220.0,))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="centre"):
        TabletSetup(surface_z=-50.0, plane=(10.0, 0.0, 0.0), centre_mm=(220.0, 0.0))


def test_dobot_arm_compensates_tilted_plane_and_enforces_local_z_floor():
    # Higher glass at y = -80 (-48.4 mm), lower glass at y = +80 (-51.6 mm).
    tilted = TabletSetup(
        surface_z=-50.0,
        press_mm=1.0,
        hover_mm=15.0,
        plane=(-50.0, 0.0, -0.02),
        centre_mm=(220.0, 0.0),
    )
    device = FakeDevice()
    with make_arm(device, tablet=tilted) as arm:
        # Pressing too deep on the higher side (y=-80: tap_z=-49.4) is refused!
        with pytest.raises(WorkspaceError, match="z="):
            arm.move_to(220.0, -80.0, -50.0)
        assert device.moves == []

        # Tapping on the lower side (y=+80: tap_z=-52.6, hover=-36.6) uses local plane z!
        arm.tap(220.0, 80.0)
        assert device.moves == [
            (220.0, 80.0, pytest.approx(-36.6)),
            (220.0, 80.0, pytest.approx(-52.6)),
            (220.0, 80.0, pytest.approx(-36.6)),
        ]

        # Approach also stops gap_mm above the tilted surface at (x, y).
        device.moves.clear()
        arm.approach(220.0, -80.0, gap_mm=3.0)
        assert device.moves == [
            (220.0, -80.0, pytest.approx(-33.4)),
            (220.0, -80.0, pytest.approx(-45.4)),
        ]

    # Ctrl+C on the higher side lifts to hover_z_at(220, -80) = -33.4 mm.
    device2 = FakeDevice()
    with pytest.raises(KeyboardInterrupt), make_arm(device2, tablet=tilted) as arm:
        arm.tap(220.0, -80.0)
        device2.position = [220.0, -80.0, tilted.tap_z_at(220.0, -80.0), 0.0]
        raise KeyboardInterrupt
    assert device2.moves[-1] == (220.0, -80.0, pytest.approx(-33.4))


def test_recover_halts_settles_and_lifts_without_closing_the_port():
    device = FakeDevice()
    with make_arm(device) as arm:
        device.position = [220.0, 0.0, TABLET.tap_z, 0.0]  # stuck on the glass after a timeout
        rest = arm.recover()
        assert "halt" in device.calls
        assert device.moves[-1] == (220.0, 0.0, TABLET.hover_z)
        assert rest.z == TABLET.hover_z and not device.closed
        arm.tap(220.0, 0.0)  # the port is still open: a retry can tap
    assert device.closed


def test_recover_fails_if_the_arm_does_not_settle():
    class Drifting(FakeDevice):
        def pose(self):
            self.position[0] += 1.0  # never at rest
            return super().pose()

    # The fake clock ticks 1 s per read, so ask for 5 s of stillness that never comes.
    with make_arm(Drifting(), settle_s=5.0) as arm, pytest.raises(DobotError, match="rest"):
        arm.recover()


def test_recover_without_a_tablet_height_is_not_retryable():
    with make_arm(FakeDevice(), tablet=None) as arm, pytest.raises(DobotError, match="TABLET_Z"):
        arm.recover()


def test_start_pose_floor_allows_the_arrival_tolerance_along_a_tilted_plane():
    # Tap at (220, 0, -51). The arm reports (220.08, 0, -51.996): 0.9992 mm away, so it arrived,
    # but 1.0024 mm below the floor at its own x. The next move must not refuse that pose.
    tilted = TabletSetup(surface_z=-50.0, plane=(-67.6, 0.08, 0.0), centre_mm=(220.0, 0.0))
    assert tilted.tap_z_at(220.0, 0.0) == pytest.approx(-51.0)
    device = FakeDevice()
    with make_arm(device, tablet=tilted) as arm:
        device.position = [220.08, 0.0, -51.996, 0.0]
        arm.move_to(220.0, 0.0, tilted.hover_z_at(220.0, 0.0))
        # A pose clearly deeper than the slope allows is still refused.
        device.position = [220.08, 0.0, -52.2, 0.0]
        with pytest.raises(DobotError, match="start pose"):
            arm.move_to(220.0, 0.0, tilted.hover_z_at(220.0, 0.0))


def test_reported_poses_near_the_plane_height_limit_can_still_move_and_lift():
    # The glass is exactly at TABLET_Z_RANGE's top (z = 0) at (220, 0); a tap there presses to -1.
    # The arm reports (220.5, 0, -1): arrived, but the plane extrapolates to z = 0.03125 above
    # the range at that x. The next move and the stop-path lift must still be allowed.
    tilted = TabletSetup(surface_z=0.0, plane=(-13.75, 0.0625, 0.0))
    assert tilted.tap_z_at(220.0, 0.0) == -1.0
    device = FakeDevice()
    with make_arm(device, tablet=tilted) as arm:
        device.position = [220.5, 0.0, -1.0, 0.0]
        arm.move_to(220.0, 0.0, tilted.hover_z_at(220.0, 0.0))
        # Commanded targets stay strict: the glass at x = 221 is above the range.
        with pytest.raises(WorkspaceError, match="outside"):
            arm.tap(221.0, 0.0)

    device2 = FakeDevice()
    with pytest.raises(KeyboardInterrupt), make_arm(device2, tablet=tilted) as arm:
        arm.move_to(220.0, 0.0, tilted.hover_z_at(220.0, 0.0))  # motion sent: stop() will lift
        device2.position = [220.5, 0.0, -1.0, 0.0]  # pressed, and drifted 0.5 mm
        raise KeyboardInterrupt
    assert device2.moves[-1] == (220.5, 0.0, pytest.approx(15.03125))


def test_tablet_setup_from_level_file_matches_tablet_probe_output(tmp_path, monkeypatch):
    from benelux_hack.tablet_probe import Contact, ProbeSettings, level, save

    monkeypatch.setattr(config, "ENV_FILE", tmp_path / "missing.env")
    monkeypatch.delenv("DOBOT_PRESS_MM", raising=False)
    monkeypatch.delenv("DOBOT_HOVER_MM", raising=False)
    monkeypatch.delenv("DOBOT_Z_MIN", raising=False)

    # Generate a real tablet_level.json via tablet_probe.save().
    a, b, c = -51.8, 0.008, -0.004
    pts = [(222.0, -3.0), (170.0, 70.0), (270.0, 70.0), (270.0, -70.0), (170.0, -70.0)]
    contacts = [
        Contact(
            index=i,
            x=x,
            y=y,
            z=a + b * x + c * y,
            coarse_z=a + b * x + c * y,
            reported_z=a + b * x + c * y,
            touch=(0.5, 0.5),
        )
        for i, (x, y) in enumerate(pts)
    ]
    levelling = level(contacts, centre=(222.0, -3.0))
    level_path = tmp_path / "tablet_level.json"
    save(level_path, contacts, levelling, ProbeSettings(start_z=-45.0), mode="app", stylus="pen")

    loaded = TabletSetup.from_level_file(level_path)
    assert loaded.centre_mm == pytest.approx((222.0, -3.0))
    assert loaded.plane == pytest.approx((a, b, c), abs=1e-6)
    assert loaded.surface_z == pytest.approx(a + b * 222.0 + c * (-3.0))
    assert loaded.press_mm == pytest.approx(0.5)  # recommended.DOBOT_PRESS_MM
    assert loaded.hover_mm == pytest.approx(15.0)

    # Env overrides recommended press depth; explicit kwargs override env.
    monkeypatch.setenv("DOBOT_PRESS_MM", "1.2")
    monkeypatch.setenv("DOBOT_HOVER_MM", "20.0")
    from_env = TabletSetup.from_level_file(level_path)
    assert from_env.press_mm == pytest.approx(1.2)
    assert from_env.hover_mm == pytest.approx(20.0)

    explicit = TabletSetup.from_level_file(level_path, press_mm=0.8, hover_mm=12.0)
    assert explicit.press_mm == pytest.approx(0.8)
    assert explicit.hover_mm == pytest.approx(12.0)


@pytest.mark.parametrize(
    ("payload", "match"),
    [
        ("not-json", "invalid JSON"),
        ("[]", "JSON object"),
        (json.dumps({}), "plane"),
        (json.dumps({"plane": {"a": -50.0, "b": 0.0}}), "missing key"),
        # 5.7 deg tilt, while the glass at the nominal centre (-72 + 0.1 * 220 = -50) is in range.
        (json.dumps({"plane": {"a": -72.0, "b": 0.1, "c": 0.0}}), "tilt"),
        (
            json.dumps(
                {
                    "plane": {"a": -50.0, "b": 0.0, "c": 0.0},
                    "centre": {"x": 220.0, "y": 0.0, "z": -40.0},
                }
            ),
            "disagrees",
        ),
        (
            json.dumps(
                {"plane": {"a": -50.0, "b": 0.0, "c": 0.0}, "recommended": {"DOBOT_PRESS_MM": 9.0}}
            ),
            "press depth",
        ),
    ],
)
def test_tablet_setup_from_level_file_rejects_malformed_files(
    tmp_path, monkeypatch, payload, match
):
    monkeypatch.setattr(config, "ENV_FILE", tmp_path / "missing.env")
    monkeypatch.delenv("DOBOT_PRESS_MM", raising=False)
    monkeypatch.delenv("DOBOT_HOVER_MM", raising=False)
    monkeypatch.delenv("DOBOT_Z_MIN", raising=False)
    bad_path = tmp_path / "bad_level.json"
    bad_path.write_text(payload, encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        TabletSetup.from_level_file(bad_path)


def test_dobot_is_self_contained_for_jetson_sync_driver(tmp_path):
    """The vendored Jetson copy (`sync_driver.FILES`) must import without `bench.py`."""
    import importlib.util
    import os
    import subprocess
    from pathlib import Path

    from benelux_hack.bench import TABLET_CENTRE_MM

    sync_path = Path(__file__).resolve().parents[1] / "jetson" / "dobot_service" / "sync_driver.py"
    spec = importlib.util.spec_from_file_location("dobot_sync_parity_check", sync_path)
    assert spec is not None and spec.loader is not None
    sync_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sync_mod)

    vendor_pkg = tmp_path / "benelux_hack"
    sync_mod.sync(target=vendor_pkg)
    env = {**os.environ, "PYTHONPATH": str(tmp_path)}
    proc = subprocess.run(
        [sys.executable, "-S", "-c", "import benelux_hack.dobot as d; print(d.DEFAULT_Z_SPEED)"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert float(proc.stdout.strip()) == dobot.DEFAULT_Z_SPEED
    assert dobot._DEFAULT_TABLET_CENTRE_MM == TABLET_CENTRE_MM


def test_recover_rejects_unhomed_or_out_of_workspace_arm():
    device = FakeDevice(start=(12.3, 0.0, -11.4, 0.0))  # folded, above hover_z (-35)
    with make_arm(device) as arm, pytest.raises(DobotError, match="outside"):
        arm.recover()
    assert device.moves == []


def test_recover_clears_queue_when_lift_times_out():
    class StuckDevice(FakeDevice):
        def move_to(self, x, y, z, r):
            self.moves.append((x, y, z))  # alarm: accepted but never executed

    device = StuckDevice(start=(220.0, 0.0, TABLET.tap_z, 0.0))
    with make_arm(device) as arm:
        with pytest.raises(DobotError, match="did not reach"):
            arm.recover()
        # First halt before settling, second halt to clear the timed-out recovery lift.
        assert device.calls.count("halt") == 2


def test_tilted_plane_validates_surface_consistency_and_slack(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="disagrees"):
        TabletSetup(surface_z=-50.0, plane=(-20.0, 0.0, 0.0), centre_mm=(220.0, 0.0))

    monkeypatch.setattr(config, "ENV_FILE", tmp_path / "missing.env")
    monkeypatch.delenv("DOBOT_PRESS_MM", raising=False)
    monkeypatch.delenv("DOBOT_HOVER_MM", raising=False)
    monkeypatch.delenv("DOBOT_Z_MIN", raising=False)
    for name, payload, match in (
        (
            "rec_mismatch.json",
            {"plane": {"a": -50.0, "b": 0.0, "c": 0.0}, "recommended": {"DOBOT_TABLET_Z": -40.0}},
            "disagrees",
        ),
        (
            "out_of_range_plane.json",
            {"plane": {"a": -100.0, "b": 0.0, "c": 0.0}, "recommended": {"DOBOT_TABLET_Z": -50.0}},
            "outside|disagrees",
        ),
    ):
        path = tmp_path / name
        path.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ValueError, match=match):
            TabletSetup.from_level_file(path)

    tilted = TabletSetup(surface_z=-50.0, plane=(-50.0, 0.01, 0.0))
    for bad_slack in (float("inf"), float("nan"), -0.5, True):
        with pytest.raises(ValueError, match="slack_mm"):
            tilted.surface_z_at(220.0, 0.0, slack_mm=bad_slack)  # type: ignore[arg-type]


def test_tilted_plane_and_level_file_respect_dobot_z_min(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ENV_FILE", tmp_path / "missing.env")
    monkeypatch.delenv("DOBOT_PRESS_MM", raising=False)
    monkeypatch.delenv("DOBOT_HOVER_MM", raising=False)
    monkeypatch.delenv("DOBOT_Z_MIN", raising=False)
    monkeypatch.delenv("DOBOT_Z_MIN", raising=False)

    # Real-hardware deep iPad at z = -100.7 mm, centre (225.2, -38.9) with a gentle tilt.
    b, c = 0.005, -0.004
    cx, cy = 225.2, -38.9
    a = -100.7 - b * cx - c * cy
    level_path = tmp_path / "deep_level.json"
    level_path.write_text(
        json.dumps(
            {
                "plane": {"a": a, "b": b, "c": c},
                "centre": {"x": cx, "y": cy, "z": -100.7},
                "recommended": {
                    "DOBOT_TABLET_Z": -100.7,
                    "DOBOT_PRESS_MM": 0.5,
                    "DOBOT_Z_MIN": -115.0,
                },
            }
        ),
        encoding="utf-8",
    )

    # Refused without DOBOT_Z_MIN (default floor is -80 mm).
    with pytest.raises(ValueError, match="DOBOT_Z_MIN"):
        TabletSetup.from_level_file(level_path)

    # Accepted once DOBOT_Z_MIN=-115 is configured, and taps follow the tilted plane below -80 mm.
    monkeypatch.setenv("DOBOT_Z_MIN", "-115")
    monkeypatch.setenv("DOBOT_PORT", "FAKE")
    loaded = TabletSetup.from_level_file(level_path)
    assert loaded.z_min == -115.0
    assert loaded.surface_z_at(cx, cy) == pytest.approx(-100.7)
    assert loaded.tap_z_at(245.2, -38.9) == pytest.approx(-100.7 + 0.005 * 20.0 - 0.5)

    device = FakeDevice(start=(cx, cy, -50.0, 0.0))
    clock = iter(range(10_000))
    with DobotArm.from_config(
        tablet=loaded,
        open_device=lambda port: device,
        sleep=lambda s: None,
        clock=lambda: float(next(clock)),
    ) as arm:
        arm.tap(245.2, -38.9)
    assert device.moves[1] == (245.2, -38.9, pytest.approx(-101.1))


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


def test_a_move_the_arm_never_started_is_sent_once_more():
    class DropsFirstMove(FakeDevice):
        def move_to(self, x, y, z, r):
            self.moves.append((x, y, z))
            if len(self.moves) > 1:  # the first command is lost; the resend arrives
                self.position = [x, y, z, r]

    device = DropsFirstMove(start=(200.0, 0.0, -35.0, 0.0))
    time = SimClock()
    with make_arm(device, sleep=time.sleep, clock=time) as arm:
        assert arm.move_to(210.0, 0.0, -35.0).x == 210.0
    assert device.moves == [(210.0, 0.0, -35.0)] * 2  # sent twice, never a third time
    assert dobot.RESEND_AFTER_S < time.now < 5.0  # long before the 30 s timeout


# -- speeds: sideways vs vertical, and the descent limited by the height above the glass -----------


def speeds(device):
    """The speed in force for each move, in order: [(speed, (x, y, z)), ...]."""
    out, now = [], None
    for entry in device.log:
        if entry[0] == "speed":
            now = entry[1]
        else:
            out.append((now, entry[1:]))
    return out


class LoggingDevice(FakeDevice):
    """Keeps speed changes and moves in one list, in the order the arm would run them."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.log = []

    def move_to(self, x, y, z, r):
        super().move_to(x, y, z, r)
        self.log.append(("move", x, y, z))

    def speed(self, velocity, acceleration):
        super().speed(velocity, acceleration)
        self.log.append(("speed", velocity))


def test_sideways_moves_are_faster_than_vertical_ones_and_the_press_is_slowest():
    device = LoggingDevice(start=(200.0, 0.0, TABLET.hover_z, 0.0))
    with make_arm(device) as arm:
        arm.tap(220.0, 10.0)
    (v_over, over), (v_press, press), (v_lift, lift) = speeds(device)
    assert [over, press, lift] == tap_waypoints(220.0, 10.0, TABLET)  # no extra stop in a tap
    assert (v_over, v_press, v_lift) == (TRAVEL, PRESS, Z_SPEED)
    assert v_over > v_lift > v_press
    assert v_press <= 10.0  # a gentle press onto the glass (the old default really was 6.25)
    # Each speed is sent once, before its move, and the lift's before the dwell on the glass.
    kinds = [e[0] for e in device.log[1:]]  # after the slow speed set on connecting
    assert kinds == ["speed", "move", "speed", "move", "speed", "move"]


def test_only_mostly_sideways_moves_get_the_travel_acceleration():
    device = LoggingDevice(start=(200.0, 0.0, TABLET.hover_z, 0.0))
    with make_arm(device) as arm:
        arm.tap(220.0, 10.0)
        hop, press, lift = (c for c in device.calls[1:] if c[0] == "speed")
    assert hop[2] == dobot.DEFAULT_TRAVEL_ACCELERATION > dobot.DEFAULT_ACCELERATION
    assert press[2] == lift[2] == dobot.DEFAULT_ACCELERATION  # the press stays gentle


def test_travel_acceleration_is_checked_and_fast_is_opt_in():
    above = dobot.SAFE_MAX_ACCELERATION + 50.0
    with pytest.raises(ValueError, match="fast=True"):
        dobot.DobotArm(port="X", travel_acceleration=above)
    assert dobot.DobotArm(port="X", travel_acceleration=above, fast=True).travel_acceleration
    for bad in (0.0, -1.0, float("nan"), dobot.HARD_MAX_ACCELERATION + 1.0):
        with pytest.raises(ValueError):
            dobot.DobotArm(port="X", travel_acceleration=bad, fast=True)
    with pytest.raises(ValueError, match="below acceleration"):
        dobot.DobotArm(port="X", acceleration=50.0, travel_acceleration=40.0)


def test_a_slanted_move_keeps_both_the_sideways_and_the_vertical_limit():
    device = LoggingDevice(start=(200.0, 0.0, 0.0, 0.0))
    with make_arm(device, tablet=None) as arm:
        arm.move_to(203.0, 0.0, 4.0)  # 3 across, 4 up: 5 mm of path
        arm.move_to(243.0, 0.0, 4.5)  # nearly level
        arm.move_to(243.0, 0.0, 30.0)  # straight up
    ((v_slant, _), (v_level, _), (v_up, _)) = speeds(device)
    assert Z_SPEED * 5 / 4 < TRAVEL  # so the slant is limited by its vertical part
    assert v_slant == pytest.approx(Z_SPEED * 5 / 4)  # its vertical part is exactly the z speed
    assert v_level == TRAVEL  # capped by the travel speed
    assert v_up == Z_SPEED


def test_descent_speed_decays_exponentially_towards_the_estimated_glass():
    limit = dobot.descent_speed
    assert limit(-1.0) == limit(0.0) == limit(3.0) == APPROACH  # inside the margin, and below
    decay = dobot.TAP_APPROACH_DECAY_MM
    assert decay == 2.5  # doubles every ~1.7 mm above the margin
    assert limit(3.0 + decay * 0.5) == pytest.approx(APPROACH * math.exp(0.5))
    assert limit(100.0) == limit(1e9) == Z_SPEED  # never above the z speed
    heights = [h / 4 for h in range(-8, 200)]
    values = [limit(h) for h in heights]
    assert values == sorted(values)  # the closer, the slower
    # A wider margin (a level file with large residuals) keeps the slow zone further up.
    assert limit(5.0, margin_mm=6.0) == APPROACH < limit(5.0)
    assert limit(50.0, approach=4.0, cruise=40.0, margin_mm=3.0, decay_mm=5.0) == 40.0


def test_plan_descent_never_exceeds_the_limit_and_splits_only_when_it_pays():
    glass = -50.0
    # A tap from the default hover height: one segment, at the approach speed.
    assert dobot.plan_descent(-35.0, -51.0, glass) == [(-51.0, APPROACH)]
    # From far above: a fast part to where the limit reaches the z speed, then the slow part.
    plan = dobot.plan_descent(40.0, -51.0, glass)
    assert len(plan) == 2 and plan[0][1] == Z_SPEED and plan[-1] == (-51.0, APPROACH)
    cruise_from = glass + 3.0 + dobot.TAP_APPROACH_DECAY_MM * math.log(Z_SPEED / APPROACH)
    assert plan[0][0] == pytest.approx(cruise_from, abs=0.01)
    # A descent that ends far above the glass is one fast move.
    assert dobot.plan_descent(40.0, -20.0, glass) == [(-20.0, Z_SPEED)]
    for top, cruise in ((40.0, Z_SPEED), (40.0, 80.0), (-20.0, 25.0), (-46.0, 12.0)):
        above = top
        for z, speed in dobot.plan_descent(top, -51.0, glass, cruise=cruise):
            assert z < above  # always downwards
            assert speed <= dobot.descent_speed(z - glass, cruise=cruise) + 1e-9
            above = z
        assert above == -51.0


def test_a_long_descent_onto_the_tablet_slows_down_above_the_estimated_glass():
    device = LoggingDevice(start=(220.0, 10.0, 40.0, 0.0))
    with make_arm(device) as arm:
        arm.move_to(220.0, 10.0, TABLET.tap_z)
    (v_far, far), (v_near, near) = speeds(device)[:2]  # then the lift on leaving the block
    assert v_far == Z_SPEED and v_near == PRESS
    assert far[2] > TABLET.surface_z + 3.0  # the fast part ends above the margin
    assert near == (220.0, 10.0, TABLET.tap_z)


def test_the_margin_grows_with_the_level_files_residuals_and_follows_the_plane(tmp_path):
    level = {
        "plane": {"a": -50.0, "b": 0.02, "c": 0.0},
        "centre": {"x": 220.0, "y": 0.0},
        "points": [{"residual": 0.2}, {"residual": -1.5}, {"residual": None}, "junk"],
    }
    path = tmp_path / "level.json"
    path.write_text(json.dumps(level), encoding="utf-8")
    tablet = TabletSetup.from_level_file(path, press_mm=0.5, z_min=-80.0)
    assert tablet.residual_mm == 1.5
    device = LoggingDevice(start=(260.0, 0.0, 40.0, 0.0))
    with make_arm(device, tablet=tablet) as arm:
        arm.move_to(260.0, 0.0, tablet.tap_z_at(260.0, 0.0))
    (v_far, far), (v_near, _) = speeds(device)[:2]
    glass = tablet.surface_z_at(260.0, 0.0)  # 0.8 mm higher than at the centre
    assert v_far == Z_SPEED and v_near == PRESS
    decay = dobot.TAP_APPROACH_DECAY_MM
    cruise_from = glass + 3.0 + 1.5 + decay * math.log((Z_SPEED - BOOST) / APPROACH)
    assert far[2] == pytest.approx(cruise_from, abs=0.01)


def test_with_no_tablet_height_every_move_down_is_at_the_approach_speed():
    device = LoggingDevice(start=(200.0, 0.0, 100.0, 0.0))
    with make_arm(device, tablet=None) as arm:
        arm.move_to(200.0, 0.0, 10.0)  # straight down, 90 mm: still one slow move
        arm.move_to(240.0, 0.0, 7.0)  # sideways and 3 mm down
    (v_down, _), (v_slant, _) = speeds(device)
    assert v_down == APPROACH
    assert v_slant == TRAVEL  # 40 mm across: its vertical part stays under the limit
    assert v_slant * 3.0 / (40.0**2 + 3.0**2) ** 0.5 <= APPROACH


def test_an_explicit_speed_is_used_as_given_and_needs_fast_above_the_safe_maximum():
    device = LoggingDevice(start=(220.0, 10.0, TABLET.hover_z, 0.0))
    with make_arm(device) as arm:
        arm.move_to(220.0, 10.0, TABLET.tap_z, speed=4.0)
        with pytest.raises(ValueError, match="fast=True"):
            arm.move_to(220.0, 10.0, TABLET.hover_z, speed=ABOVE_SAFE)
    assert speeds(device)[0] == (4.0, (220.0, 10.0, TABLET.tap_z))
    assert len(device.moves) == 2  # the press, and the lift on leaving; the refused move never


def test_a_halt_makes_the_next_move_send_its_speed_again():
    device = LoggingDevice(start=(220.0, 10.0, TABLET.tap_z, 0.0))
    with make_arm(device) as arm:
        arm.move_to(220.0, 10.0, TABLET.hover_z)  # up: z speed
        device.position[2] = TABLET.tap_z
        device.log.clear()
        arm.recover()  # halts (a queued speed change may be gone), then lifts
    assert device.log[0] == ("speed", Z_SPEED)


def test_speeds_come_from_env_and_fast_stays_opt_in(monkeypatch):
    monkeypatch.setattr(dobot.config, "load_env", lambda *args, **kwargs: None)
    # Not this laptop's .env (another test may have loaded it into os.environ).
    for key in (*dobot._SPEED_ENV.values(), *dobot._DESCENT_ENV.values(), "DOBOT_FAST"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.delenv("DOBOT_Z_MIN", raising=False)
    monkeypatch.setenv("DOBOT_TRAVEL_SPEED", "40")
    arm = DobotArm.from_config(port="FAKE", tablet=None)
    assert (arm.travel_speed, arm.z_speed, arm.approach_speed) == (40.0, Z_SPEED, APPROACH)
    assert DobotArm.from_config(port="FAKE", tablet=None, travel_speed=15.0).travel_speed == 15.0
    monkeypatch.setenv("DOBOT_TRAVEL_SPEED", "80")  # above SAFE_MAX_SPEED
    with pytest.raises(ValueError, match="fast=True"):
        DobotArm.from_config(port="FAKE", tablet=None)
    monkeypatch.setenv("DOBOT_FAST", "1")
    assert DobotArm.from_config(port="FAKE", tablet=None).travel_speed == 80.0


def test_the_descent_shape_comes_from_env_and_is_range_checked(monkeypatch):
    monkeypatch.setattr(dobot.config, "load_env", lambda *args, **kwargs: None)
    for key in (*dobot._SPEED_ENV.values(), *dobot._DESCENT_ENV.values(), "DOBOT_FAST"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.delenv("DOBOT_Z_MIN", raising=False)
    arm = DobotArm.from_config(port="FAKE", tablet=None)
    assert arm.approach_decay_mm == dobot.TAP_APPROACH_DECAY_MM == 2.5
    assert arm.approach_margin_mm == dobot.DEFAULT_APPROACH_MARGIN_MM
    monkeypatch.setenv("DOBOT_APPROACH_DECAY_MM", "4")
    monkeypatch.setenv("DOBOT_APPROACH_MARGIN_MM", "5")
    arm = DobotArm.from_config(port="FAKE", tablet=None)
    assert (arm.approach_decay_mm, arm.approach_margin_mm) == (4.0, 5.0)
    assert (
        DobotArm.from_config(port="FAKE", tablet=None, approach_decay_mm=3.0).approach_decay_mm
        == 3.0
    )
    for key, bad in (
        ("DOBOT_APPROACH_DECAY_MM", "0.1"),
        ("DOBOT_APPROACH_DECAY_MM", "nan"),
        ("DOBOT_APPROACH_MARGIN_MM", "-1"),
        ("DOBOT_APPROACH_MARGIN_MM", "61"),
    ):
        monkeypatch.setenv("DOBOT_APPROACH_DECAY_MM", "4")
        monkeypatch.setenv("DOBOT_APPROACH_MARGIN_MM", "5")
        monkeypatch.setenv(key, bad)
        with pytest.raises(ValueError, match="approach"):
            DobotArm.from_config(port="FAKE", tablet=None)
    monkeypatch.setenv("DOBOT_APPROACH_MARGIN_MM", "5")
    monkeypatch.setenv("DOBOT_APPROACH_DECAY_MM", "five")
    with pytest.raises(ValueError, match="not a number"):
        DobotArm.from_config(port="FAKE", tablet=None)


def test_the_steeper_decay_reaches_the_z_speed_sooner_above_the_glass():
    # 2.5 mm: the limit doubles every 2.5 * ln 2 = 1.73 mm above the margin (5 mm: 3.47 mm).
    above = 3.0 + 2.5 * math.log(2.0)
    assert dobot.descent_speed(above) == pytest.approx(2 * APPROACH)
    assert dobot.descent_speed(above, decay_mm=5.0) < 2 * APPROACH
    assert dobot.DEFAULT_APPROACH_DECAY_MM == 5.0  # the height probe keeps its own default


# -- FastSerial: our own request/reply transport ---------------------------------------------


class FakeSerialPort:
    """A serial port whose arm answers each written packet as `respond(packet)` says.

    `respond` returns the reply chunks (bytes, delivered one per read) or None for silence. Time
    only passes while a read waits for nothing (SERIAL_READ_POLL_S each), on `self.now`.
    """

    def __init__(self, respond):
        self.respond = respond
        self.now = 0.0
        self.written: list[bytes] = []
        self.flushes = 0
        self._chunks: list[bytes] = []
        self.stale = b""  # bytes already waiting before the next write (flushed away)

    @property
    def in_waiting(self):
        return len(self._chunks[0]) if self._chunks else 0

    def reset_input_buffer(self):
        self.flushes += 1
        self.stale = b""
        self._chunks = []

    def write(self, packet):
        self.written.append(bytes(packet))
        self._chunks = list(self.respond(bytes(packet)) or [])

    def read(self, n):
        if not self._chunks:
            self.now += dobot.SERIAL_READ_POLL_S
            return b""
        chunk = self._chunks.pop(0)
        return chunk

    def clock(self):
        return self.now


def reply_to(packet: bytes, params: bytes = bytes(8)) -> bytes:
    """The arm's well-formed answer to `packet` (same id and ctrl)."""
    return dobot.encode_packet(packet[3], packet[4], params)


def fast(respond):
    port = FakeSerialPort(respond)
    return port, dobot.FastSerial(port, threading.Lock(), clock=port.clock)


@pytest.fixture
def pydobot_module():
    """pydobot, imported for this test only (other tests check that a sim run never loads it)."""
    before = {name for name in sys.modules if name.split(".")[0] in ("pydobot", "serial")}
    yield pytest.importorskip("pydobot")
    for name in [n for n in sys.modules if n.split(".")[0] in ("pydobot", "serial")]:
        if name not in before:
            del sys.modules[name]


def test_encode_packet_matches_the_protocol_checksum():
    packet = dobot.encode_packet(81, 0x03, bytes(range(16)))
    assert packet[:3] == bytes([0xAA, 0xAA, 18]) and packet[3:5] == bytes([81, 3])
    assert sum(packet[3:]) % 256 == 0
    assert dobot.encode_packet(10, 0x00) == bytes([0xAA, 0xAA, 2, 10, 0, 246])


def test_fast_serial_reads_a_reply_split_across_reads_after_garbage():
    pose = struct.pack("<8f", 220.0, 10.0, -60.0, 0.0, 1, 2, 3, 4)

    def respond(packet):
        frame = reply_to(packet, pose)
        return [b"\x00\x13\xaa", b"\x07garbage\xaa", frame[:4], frame[4:9], frame[9:]]

    port, transport = fast(respond)
    reply = transport.send_command(types.SimpleNamespace(id=10, ctrl=0, params=b""))
    assert reply.id == 10 and struct.unpack_from("<4f", reply.params) == (220.0, 10.0, -60.0, 0.0)
    assert port.written == [dobot.encode_packet(10, 0)] and port.flushes == 1
    assert port.now < 0.05  # no fixed sleeps: only the empty reads cost time


def test_fast_serial_skips_bad_checksums_and_late_replies_to_other_commands():
    def respond(packet):
        good = reply_to(packet)
        bad = bytearray(good)
        bad[-1] ^= 0xFF  # corrupted checksum
        late = dobot.encode_packet(84, 0x03, bytes(8))  # an earlier move's reply, arriving late
        return [bytes(bad), late, good]

    _, transport = fast(respond)
    reply = transport.send_command(types.SimpleNamespace(id=81, ctrl=0x03, params=bytes(16)))
    assert reply is not None and reply.id == 81


def test_fast_serial_asks_a_read_twice_then_raises():
    answers = [None, "ok"]

    def respond(packet):
        return [reply_to(packet, bytes(32))] if answers.pop(0) else None

    port, transport = fast(respond)
    reply = transport.send_command(types.SimpleNamespace(id=10, ctrl=0, params=b""))
    assert reply is not None and len(port.written) == 2  # the lost one was asked again
    assert port.now == pytest.approx(dobot.SERIAL_REPLY_TIMEOUT_S, abs=0.02)
    port, transport = fast(lambda packet: None)
    with pytest.raises(DobotError, match="no reply from the Dobot to command 10"):
        transport.send_command(types.SimpleNamespace(id=10, ctrl=0, params=b""))
    assert len(port.written) == 2


def test_fast_serial_wait_gives_up_when_the_queue_never_reaches_the_command():
    def respond(packet):
        if packet[3] == dobot.QUEUE_INDEX_CMD_ID:
            return [reply_to(packet, struct.pack("<Q", 6))]  # stuck on the command before
        return [reply_to(packet, struct.pack("<Q", 7))]  # queued as index 7

    port = FakeSerialPort(respond)

    def sleep(seconds):
        port.now += seconds

    transport = dobot.FastSerial(port, threading.Lock(), clock=port.clock, sleep=sleep)
    with pytest.raises(DobotError, match="did not reach queued command 7"):
        transport.send_command(types.SimpleNamespace(id=84, ctrl=3, params=bytes(17)), wait=True)
    assert port.now == pytest.approx(dobot.QUEUE_WAIT_TIMEOUT_S, abs=1.0)


def test_fast_serial_never_resends_a_write_and_the_speed_still_stops_the_run(raw_messages):
    port, transport = fast(lambda packet: None)
    assert transport.send_command(types.SimpleNamespace(id=84, ctrl=3, params=bytes(17))) is None
    assert len(port.written) == 1  # a move is never queued twice by the transport
    fake = types.SimpleNamespace(_send_command=transport.send_command)
    with pytest.raises(DobotError, match="did not confirm the speed"):
        dobot._set_coordinate_speed(fake, 6.0, 25.0)
    assert len(port.written) == 3  # the speed was asked twice, as before, then the run stops


def test_fast_serial_drives_pydobots_own_commands(pydobot_module):
    pydobot = pydobot_module
    pose = struct.pack("<8f", 200.0, -5.0, 12.5, 30.0, 0, 0, 0, 0)

    def respond(packet):
        return [reply_to(packet, pose if packet[3] == 10 else bytes(8))]

    port, transport = fast(respond)
    arm = pydobot.Dobot.__new__(pydobot.Dobot)
    arm._on, arm.verbose, arm.lock, arm.ser = True, False, transport.lock, port
    arm._send_command = transport.send_command
    assert arm.pose()[:4] == pytest.approx((200.0, -5.0, 12.5, 30.0))
    dobot.start_quietly(arm, 6.0, 25.0)  # enum ids and ctrl values, and our raw packets
    ids = [packet[3] for packet in port.written]
    assert ids[:3] == [10, 241, 245] and ids[-2:] == [240, 10]
    assert all(sum(packet[3:]) % 256 == 0 for packet in port.written)  # pydobot's bug is gone
    assert not transport.lock.locked()


def test_fast_serial_releases_the_lock_when_interrupted():
    port, transport = fast(lambda packet: None)

    def interrupted(n):
        raise KeyboardInterrupt

    port.read = interrupted
    with pytest.raises(KeyboardInterrupt):
        transport.send_command(types.SimpleNamespace(id=10, ctrl=0, params=b""))
    assert not transport.lock.locked()  # halt() can still talk to the arm


def test_the_fast_serial_kill_switch(monkeypatch):
    monkeypatch.setattr(dobot.config, "load_env", lambda *args, **kwargs: None)
    monkeypatch.delenv("DOBOT_FAST_SERIAL", raising=False)
    assert dobot.fast_serial_enabled()
    for off in ("0", "false", "OFF", " no "):
        monkeypatch.setenv("DOBOT_FAST_SERIAL", off)
        assert not dobot.fast_serial_enabled()
    monkeypatch.setenv("DOBOT_FAST_SERIAL", "1")
    assert dobot.fast_serial_enabled()


@pytest.mark.parametrize("fast_serial", [True, False])
def test_pydobot_device_installs_fast_serial_unless_switched_off(
    monkeypatch, fast_serial, pydobot_module
):
    pydobot = pydobot_module
    serial = pytest.importorskip("serial")
    opened = {}

    def respond(packet):
        params = bytes(32) if packet[3] == 10 else bytes(8)
        return [reply_to(packet, params)]

    def fake_serial(port, baudrate, timeout=None):
        opened.update(port=port, baudrate=baudrate, timeout=timeout)
        fake = FakeSerialPort(respond)
        fake.close = lambda: None
        return fake

    monkeypatch.setattr(serial, "Serial", fake_serial)
    if not fast_serial:  # pydobot's own transport sleeps 0.2 s per command: count, don't wait
        calls = []

        def counted(self, msg, wait=False):
            calls.append(msg)
            return types.SimpleNamespace(id=_plain(msg.id), params=bytes(32))

        monkeypatch.setattr(pydobot.Dobot, "_send_command", counted)
    device = dobot.PydobotDevice("COM9", fast_serial=fast_serial)
    assert device.fast_serial is fast_serial
    assert opened["timeout"] == (dobot.SERIAL_READ_POLL_S if fast_serial else None)
    if fast_serial:
        assert device._dobot._send_command.__self__.__class__ is dobot.FastSerial
    else:
        assert "_send_command" not in vars(device._dobot) and calls  # pydobot's, untouched


def _plain(value):
    return int(getattr(value, "value", value))


def test_the_dwell_starts_once_the_press_has_had_time_to_stop():
    class ShortDevice(FakeDevice):
        """Reports the press 0.8 mm short of its target: within the arrival tolerance."""

        def move_to(self, x, y, z, r):
            super().move_to(x, y, z, r)
            if z == TABLET.tap_z:
                self.position[2] = z + 0.8

    sleeps = []
    with make_arm(ShortDevice(), sleep=sleeps.append, clock=lambda: 0.0) as arm:
        arm.tap(220.0, 10.0)
    # press_s plus the time a stop from 0.8 mm away can take at the press's acceleration.
    assert max(sleeps) == pytest.approx(arm.press_s + math.sqrt(2 * 0.8 / ACCEL))
    sleeps.clear()
    with make_arm(FakeDevice(), sleep=sleeps.append, clock=lambda: 0.0) as arm:
        arm.tap(220.0, 10.0)
    assert max(sleeps) == pytest.approx(arm.press_s)  # exactly there: just the dwell
    assert set(arm.last_tap_timing) == {"to_hover", "press", "lift"}


# -- blocked arm / lost steps, and the hard speed limit near the glass ----------------------


def test_a_pose_off_the_path_stops_with_a_position_error_and_only_lifts_after():
    class BlockedDevice(FakeDevice):
        """The hop 'arrives' 20 mm off to the side: blocked, or lost steps."""

        def move_to(self, x, y, z, r):
            super().move_to(x, y, z, r)
            if (x, y) == (240.0, 30.0):
                self.position[0] += 20.0

    device = BlockedDevice(start=(220.0, 10.0, TABLET.hover_z, 0.0))
    with pytest.raises(dobot.ArmPositionError, match="re-home it"), make_arm(device) as arm:
        arm.tap(240.0, 30.0)
    assert arm.position_suspect
    assert not any(z < TABLET.hover_z for _, _, z in device.moves)  # never pressed
    assert "halt" in device.calls  # the stop path halted, then lifted only if needed


def test_after_a_position_error_only_straight_lifts_are_allowed():
    device = FakeDevice(start=(220.0, 10.0, TABLET.tap_z, 0.0))
    with make_arm(device) as arm:
        arm.position_suspect = True
        with pytest.raises(dobot.ArmPositionError, match="refusing a sideways move"):
            arm.move_to(240.0, 10.0, TABLET.hover_z)
        with pytest.raises(dobot.ArmPositionError):
            arm.tap(230.0, 10.0)
        arm.move_to(220.0, 10.0, TABLET.hover_z + 5.0)  # straight up is fine
        assert device.moves == [(220.0, 10.0, TABLET.hover_z), (220.0, 10.0, TABLET.hover_z + 5)]
        with pytest.raises(dobot.ArmPositionError, match="refusing a descent"):
            arm.move_to(220.0, 10.0, TABLET.tap_z)  # straight down onto the glass: never
        assert device.moves[-1] == (220.0, 10.0, TABLET.hover_z + 5)  # nothing was sent
        arm.move_to(220.0, 10.0, TABLET.hover_z + 5.0)  # staying put is fine
        arm.home()
        assert not arm.position_suspect  # homed: taps are allowed again


def test_an_early_deviation_cannot_redefine_the_expected_path():
    class DriftDevice(FakeDevice):
        """The first sample after dispatch is already 5 mm off the line, then it heads home."""

        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.script = []

        def move_to(self, x, y, z, r):
            start = self.position[:2]
            super().move_to(x, y, z, r)
            if (x, y) == (240.0, 0.0):
                # On the line from the drifted sample to the target, not from the start.
                self.script = [(start[0], 5.0), (start[0] + 2.0, 4.5), (240.0, 0.0)]

        def pose(self):
            if self.script:
                self.position[0], self.position[1] = self.script.pop(0)
            return super().pose()

    device = DriftDevice(start=(220.0, 0.0, TABLET.hover_z, 0.0))
    with pytest.raises(dobot.ArmPositionError, match="off its path"), make_arm(device) as arm:
        arm.move_to(240.0, 0.0, TABLET.hover_z)
    assert arm.position_suspect


def test_a_dropped_move_is_resent_even_if_the_last_move_settled_during_dispatch():
    class SettleThenDropDevice(FakeDevice):
        """Accepted 0.5 mm short of x=220, it settles there while the next move is dropped."""

        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.sent = []

        def move_to(self, x, y, z, r):
            self.sent.append((x, y, z))
            if len(self.sent) == 1:
                self.position[0] = 220.0  # the previous move finishes; this packet is lost
                return
            super().move_to(x, y, z, r)

    device = SettleThenDropDevice(start=(219.5, 0.0, TABLET.hover_z, 0.0))
    with make_arm(device) as arm:
        arm.move_to(240.0, 0.0, TABLET.hover_z)
        assert not arm.position_suspect
    assert device.sent == [(240.0, 0.0, TABLET.hover_z)] * 2  # sent once more, then arrived


def test_a_move_that_never_arrives_is_a_position_error():
    class StuckDevice(FakeDevice):
        def move_to(self, x, y, z, r):
            self.moves.append((x, y, z))

    with pytest.raises(dobot.ArmPositionError, match="did not reach"):
        with make_arm(StuckDevice()) as arm:
            arm.move_to(220.0, 0.0, 0.0)


def _vertical_speeds(device, start):
    """(end z, end x, end y, vertical mm/s) of every move down, from a LoggingDevice log."""
    pose, speed, out = start, None, []
    for entry in device.log:
        if entry[0] == "speed":
            speed = entry[1]
        else:
            _, x, y, z = entry
            path = math.dist(pose, (x, y, z))
            if pose[2] - z > 0.01:
                out.append((z, x, y, speed * (pose[2] - z) / path))
            pose = (x, y, z)
    return out


@pytest.mark.parametrize("boost", [0.0, 2.0, 4.0])
@pytest.mark.parametrize("seed", range(3))
def test_no_descent_into_the_slow_zone_is_faster_than_the_approach_speed(seed, boost, tmp_path):
    rng = random.Random(seed)
    level = {
        "plane": {"a": -50.0, "b": rng.uniform(-0.03, 0.03), "c": rng.uniform(-0.03, 0.03)},
        "centre": {"x": 220.0, "y": 0.0},
        "points": [{"residual": rng.uniform(0.0, 1.5)}],
    }
    path = tmp_path / "level.json"
    path.write_text(json.dumps(level), encoding="utf-8")
    tablet = TabletSetup.from_level_file(path, press_mm=1.5, hover_mm=8.0, z_min=-80.0)
    for _ in range(8):
        x, y = rng.uniform(180.0, 260.0), rng.uniform(-60.0, 60.0)
        glass = tablet.surface_z_at(x, y)
        top = glass + rng.choice([0.5, 2.0, 5.0, 8.0, 15.0, 40.0, 80.0])
        side = rng.choice([0.0, 0.0, 3.0, 30.0])
        start = (x - side, y, top)
        device = LoggingDevice(start=(*start, 0.0))
        arm = make_arm(device, tablet=tablet, z_speed=50.0, travel_speed=60.0, approach_boost=boost)
        with arm:
            if rng.random() < 0.5:
                arm.move_to(x, y, tablet.tap_z_at(x, y))
            else:
                arm.tap(x, y)
            limits = arm._descent_limits()
        zone = limits["margin_mm"]
        for z, ex, ey, vertical in _vertical_speeds(device, start):
            height = z - tablet.surface_z_at(ex, ey)
            assert vertical <= dobot.descent_speed(height, **limits) + 1e-6
            if height <= zone:  # the slow zone and the press: approach + boost, nothing faster
                assert vertical <= APPROACH + boost + 1e-6


def test_a_fast_descent_near_the_glass_is_refused_before_anything_moves():
    device = FakeDevice(start=(220.0, 10.0, TABLET.hover_z, 0.0))
    with make_arm(device) as arm:
        with pytest.raises(ValueError, match="refusing to go down"):
            arm.move_to(220.0, 10.0, TABLET.tap_z, speed=PRESS + 0.5)
        assert device.moves == []
        arm.move_to(220.0, 10.0, TABLET.surface_z + 1.0, speed=APPROACH / 2)  # slower: fine
        arm._plan_move = lambda *args: [(TABLET.tap_z, Z_SPEED)]  # a planner bug
        with pytest.raises(DobotError, match="refusing to go down"):
            arm.move_to(220.0, 10.0, TABLET.tap_z)
        assert device.moves == [(220.0, 10.0, TABLET.surface_z + 1.0)]


# -- a USB link that drops mid-run ------------------------------------------------------------


class DroppingDevice(FakeDevice):
    """Loses its USB link on the n-th pose read; `reconnect` brings it back (or never does)."""

    def __init__(self, drop_on_pose, comes_back=True, **kwargs):
        super().__init__(**kwargs)
        self.poses = 0
        self.drop_on_pose = drop_on_pose
        self.comes_back = comes_back
        self.link_lost = False
        self.reconnects = 0

    def pose(self):
        self.poses += 1
        if self.link_lost or self.poses == self.drop_on_pose:
            self.link_lost = True
            raise dobot.LinkLost("USB link to the Dobot dropped (PermissionError 13)")
        return super().pose()

    def reconnect(self):
        self.reconnects += 1
        if not self.comes_back:
            raise DobotError("USB link to the Dobot dropped; check the cable/hub")
        self.link_lost = False

    def halt(self):
        if self.link_lost:
            raise dobot.LinkLost("dead port")
        super().halt()


def test_a_dropped_link_is_reopened_by_recover_which_then_only_lifts():
    device = DroppingDevice(drop_on_pose=8, start=(220.0, 10.0, TABLET.hover_z, 0.0))
    with make_arm(device) as arm:
        with pytest.raises(dobot.LinkLost):
            arm.tap(230.0, 10.0)  # the link drops while the press is under way
        assert isinstance(dobot.LinkLost("x"), DobotError)  # retryable by --tap-retries
        assert not isinstance(dobot.LinkLost("x"), dobot.ArmPositionError)
        moves_before = len(device.moves)
        device.position[2] = TABLET.tap_z  # where the press left it
        arm.recover()
        assert device.reconnects == 1 and not device.link_lost
        assert device.calls[-2:] == ["halt", ("speed", Z_SPEED, ACCEL)]  # speed sent again
        assert device.moves[moves_before:] == [(230.0, 10.0, TABLET.hover_z)]  # straight up only
        arm.tap(240.0, 10.0)  # the retried trial works
    assert device.closed


def test_a_link_that_does_not_come_back_stops_without_moving(capsys):
    device = DroppingDevice(drop_on_pose=8, comes_back=False)
    with pytest.raises(dobot.LinkLost), make_arm(device) as arm:
        arm.tap(230.0, 10.0)
    assert "check the cable/hub" in arm.last_stop_error
    assert device.closed and "halt" not in device.calls
    assert "check the cable/hub" in capsys.readouterr().err
    device = DroppingDevice(drop_on_pose=2, comes_back=False)
    with make_arm(device) as arm:
        with pytest.raises(dobot.LinkLost):
            arm.pose()
        with pytest.raises(DobotError, match="check the cable/hub"):
            arm.recover()  # recover() says the same, and never moves
    assert device.moves == [] and "halt" not in device.calls


def test_pydobot_device_turns_a_dead_port_into_link_lost_and_reopens_it(
    monkeypatch, pydobot_module
):
    serial = pytest.importorskip("serial")
    opens = []

    def respond(packet):
        params = bytes(32) if packet[3] == 10 else bytes(8)
        return [reply_to(packet, params)]

    def fake_serial(port, baudrate, timeout=None):
        opens.append(port)
        if len(opens) == 2:  # re-enumerating: not there yet
            raise serial.SerialException(f"could not open port '{port}'")
        fake = FakeSerialPort(respond)
        fake.close = lambda: None
        return fake

    monkeypatch.setattr(serial, "Serial", fake_serial)
    device = dobot.PydobotDevice("COM6", fast_serial=True)
    port = device._dobot.ser

    def dead(n):
        raise serial.SerialException("GetOverlappedResult failed (PermissionError(13))")

    port.read = dead
    with pytest.raises(dobot.LinkLost, match="dropped"):
        device.pose()
    assert device.link_lost
    device.reconnect(sleep=lambda s: None)
    assert opens == ["COM6", "COM6", "COM6"] and not device.link_lost
    assert device.pose()[:3] == (0.0, 0.0, 0.0)
    port = device._dobot.ser
    port.read = dead
    with pytest.raises(dobot.LinkLost):
        device.halt()
    monkeypatch.setattr(serial, "Serial", lambda *a, **k: (_ for _ in ()).throw(OSError("gone")))
    ticks = iter(range(100))
    with pytest.raises(DobotError, match="check the cable/hub"):
        device.reconnect(sleep=lambda s: None, clock=lambda: float(next(ticks)))
    device.close()  # a dead port closes quietly


def test_the_approach_boost_is_a_small_constant_on_the_whole_descent_curve(monkeypatch):
    limit = dobot.descent_speed
    for height in (-1.5, 0.0, 3.0, 4.0, 6.0):
        assert limit(height, boost=2.0) == pytest.approx(min(limit(height) + 2.0, Z_SPEED))
    assert limit(100.0, boost=2.0) == Z_SPEED  # never above the cruise speed
    assert limit(0.0) == APPROACH  # descent_speed's own default stays 0 (the height probe)
    with make_arm(FakeDevice(), approach_boost=0.0) as arm:
        assert arm._descent_limits()["boost"] == 0.0
    for bad in (4.5, -0.1, float("nan"), True):
        with pytest.raises(ValueError, match="approach boost"):
            make_arm(FakeDevice(), approach_boost=bad)
    make_arm(FakeDevice(), approach_boost=dobot.MAX_APPROACH_BOOST)  # 4.0 is allowed
    with pytest.raises(ValueError, match=r"approach_speed \+ approach_boost"):
        make_arm(FakeDevice(), approach_speed=8.0, z_speed=10.0, approach_boost=3.0)
    monkeypatch.setattr(dobot.config, "load_env", lambda *args, **kwargs: None)
    for key in (*dobot._SPEED_ENV.values(), *dobot._DESCENT_ENV.values(), "DOBOT_FAST"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.delenv("DOBOT_Z_MIN", raising=False)
    assert DobotArm.from_config(port="FAKE", tablet=None).approach_boost == 2.0
    monkeypatch.setenv("DOBOT_APPROACH_BOOST", "1.5")
    assert DobotArm.from_config(port="FAKE", tablet=None).approach_boost == 1.5
    monkeypatch.setenv("DOBOT_APPROACH_BOOST", "4.5")
    with pytest.raises(ValueError, match="approach boost"):
        DobotArm.from_config(port="FAKE", tablet=None)
