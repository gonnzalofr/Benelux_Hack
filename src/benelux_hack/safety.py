"""Safe-by-default helpers for any code that moves an arm (REVIEW.md rule 3).

Usage with any LeRobot `Robot`:

    config = SO101FollowerConfig(port=require("ROBOT_FOLLOWER_PORT"))
    with safe_robot(make_robot_from_config(config)) as robot:
        ...  # Ctrl+C or any exception still ends with the motors' torque off
"""

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from typing import Any

# Largest change, in degrees, one action may ask of any joint; LeRobot clips bigger targets.
# Faster motion is opt-in through a CLI flag or config, never by raising this default.
SAFE_MAX_RELATIVE_TARGET = 5.0


@contextmanager
def safe_robot(robot: Any) -> Iterator[Any]:
    """Connect `robot`, yield it, and always turn torque off and release it, even on Ctrl+C.

    Applies SAFE_MAX_RELATIVE_TARGET when the config leaves the motion limit unset.
    The helper owns the connection: don't pass a robot that is already connected.
    """
    config = getattr(robot, "config", None)
    if getattr(config, "disable_torque_on_disconnect", True) is False:
        raise ValueError("Refusing to run with disable_torque_on_disconnect=False.")
    if hasattr(config, "max_relative_target") and config.max_relative_target is None:
        config.max_relative_target = SAFE_MAX_RELATIVE_TARGET
    try:
        robot.connect()
        yield robot
    finally:
        _stop(robot)


def _stop(robot: Any) -> None:
    if robot.is_connected:
        robot.disconnect()
        return
    # A connect() that failed halfway (calibration, cameras, motor setup) can leave the serial
    # port open with torque on while the robot reports "not connected". Close the bus directly,
    # then any camera that did connect.
    bus = getattr(robot, "bus", None)
    try:
        if bus is not None and bus.is_connected:
            bus.disconnect(disable_torque=True)
    finally:
        with ExitStack() as cleanup:  # runs every disconnect even if one of them raises
            for camera in getattr(robot, "cameras", {}).values():
                if camera.is_connected:
                    cleanup.callback(camera.disconnect)
