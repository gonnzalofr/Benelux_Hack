from types import SimpleNamespace

import pytest

from benelux_hack.safety import safe_robot


class FakeRobot:
    def __init__(self, disable_torque_on_disconnect=True):
        self.config = SimpleNamespace(disable_torque_on_disconnect=disable_torque_on_disconnect)
        self.is_connected = False
        self.disconnects = 0

    def connect(self):
        self.is_connected = True

    def disconnect(self):
        self.is_connected = False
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


def test_refuses_robot_that_keeps_torque_on():
    robot = FakeRobot(disable_torque_on_disconnect=False)
    with pytest.raises(ValueError), safe_robot(robot):
        pass
    assert not robot.is_connected
