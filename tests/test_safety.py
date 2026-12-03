from types import SimpleNamespace

import pytest

from benelux_hack.safety import SAFE_MAX_RELATIVE_TARGET, safe_robot


class FakeBus:
    def __init__(self):
        self.is_connected = False
        self.torque_disabled = False

    def disconnect(self, disable_torque=True):
        self.torque_disabled = disable_torque
        self.is_connected = False


class FakeRobot:
    def __init__(self, max_relative_target=None, disable_torque_on_disconnect=True, fail=False):
        self.config = SimpleNamespace(
            max_relative_target=max_relative_target,
            disable_torque_on_disconnect=disable_torque_on_disconnect,
        )
        self.bus = FakeBus()
        self.cameras_ok = False
        self.fail = fail
        self.disconnects = 0

    @property
    def is_connected(self):
        return self.bus.is_connected and self.cameras_ok

    def connect(self):
        self.bus.is_connected = True  # port opens and torque comes on first
        if self.fail:
            raise RuntimeError("camera not found")
        self.cameras_ok = True

    def disconnect(self):
        self.bus.disconnect()
        self.disconnects += 1


def test_disconnects_after_normal_exit():
    robot = FakeRobot()
    with safe_robot(robot):
        assert robot.is_connected
    assert robot.disconnects == 1


@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
def test_disconnects_on_error_or_ctrl_c(error):
    robot = FakeRobot()
    with pytest.raises(error), safe_robot(robot):
        raise error
    assert robot.disconnects == 1


def test_half_failed_connect_still_turns_torque_off_and_releases_cameras():
    robot = FakeRobot(fail=True)
    camera = SimpleNamespace(is_connected=True)
    camera.disconnect = lambda: setattr(camera, "is_connected", False)
    robot.cameras = {"wrist": camera}
    with pytest.raises(RuntimeError), safe_robot(robot):
        pass
    assert not robot.bus.is_connected
    assert robot.bus.torque_disabled
    assert not camera.is_connected


def test_applies_motion_cap_only_when_unset():
    capped, explicit = FakeRobot(), FakeRobot(max_relative_target=20.0)
    with safe_robot(capped), safe_robot(explicit):
        pass
    assert capped.config.max_relative_target == SAFE_MAX_RELATIVE_TARGET
    assert explicit.config.max_relative_target == 20.0


def test_refuses_robot_that_keeps_torque_on():
    robot = FakeRobot(disable_torque_on_disconnect=False)
    with pytest.raises(ValueError), safe_robot(robot):
        pass
    assert not robot.bus.is_connected
