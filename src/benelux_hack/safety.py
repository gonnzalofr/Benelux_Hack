"""Safe-by-default helpers for any code that moves an arm (REVIEW.md rule 3).

Usage with any LeRobot `Robot`:

    config = SO101FollowerConfig(port=require("ROBOT_FOLLOWER_PORT"),
                                 max_relative_target=SAFE_MAX_RELATIVE_TARGET)
    with safe_robot(make_robot_from_config(config)) as robot:
        ...  # Ctrl+C or any exception still ends in robot.disconnect()
"""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

# Largest change, in degrees, one action may ask of any joint; LeRobot clips bigger targets.
# Faster motion is opt-in through a CLI flag or config, never by raising this default.
SAFE_MAX_RELATIVE_TARGET = 5.0


@contextmanager
def safe_robot(robot: Any) -> Iterator[Any]:
    """Connect `robot`, yield it, and always disconnect it (torque off) on exit, error or Ctrl+C."""
    config = getattr(robot, "config", None)
    if getattr(config, "disable_torque_on_disconnect", True) is False:
        raise ValueError("Refusing to run with disable_torque_on_disconnect=False.")
    robot.connect()
    try:
        yield robot
    finally:
        if robot.is_connected:
            robot.disconnect()
