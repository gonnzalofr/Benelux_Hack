"""Check the Dobot Magician connection. Read-only unless you add --yes.

    python scripts/dobot_check.py                  # connect, print the pose, disconnect
    python scripts/dobot_check.py --home           # print what homing does; nothing moves
    python scripts/dobot_check.py --home --yes     # run the homing routine
    python scripts/dobot_check.py --tap 220 0      # print the tap plan; nothing moves
    python scripts/dobot_check.py --tap 220 0 --yes

The port comes from DOBOT_PORT and the tablet height from DOBOT_TABLET_Z (.env, see
docs/DOBOT.md). Ctrl+C at any point halts the queue, lifts the stylus and closes the port.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from benelux_hack.dobot import (  # noqa: E402
    DobotArm,
    TabletSetup,
    WorkspaceError,
    tap_waypoints,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", help="serial port (default: DOBOT_PORT from .env)")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--tap", nargs=2, type=float, metavar=("X", "Y"), help="one tap, in mm")
    action.add_argument("--home", action="store_true", help="run the Magician's homing routine")
    parser.add_argument("--yes", action="store_true", help="really move the arm")
    args = parser.parse_args()

    port = {"port": args.port} if args.port else {}
    try:
        tablet = TabletSetup.from_env()
        arm = DobotArm.from_config(tablet=tablet, **port)
    except ValueError as error:
        print(f"The tablet settings in .env are not usable: {error}")
        if args.tap:
            return 1
        # Reading the pose and homing need no tablet; they are how you re-measure it.
        print("Ignoring them for now. Re-measure the tablet and fix .env (docs/DOBOT.md).")
        tablet = None
        arm = DobotArm.from_config(tablet=None, **port)

    if args.home:
        print("Homing: the firmware moves every joint to its limit and back to the home pose.")
        print("The path is not workspace-checked. Clear the area and lift the stylus first.")
    elif args.tap:
        x, y = args.tap
        if tablet is None:
            print("DOBOT_TABLET_Z is not set: measure the tablet first (docs/DOBOT.md).")
            return 1
        waypoints = tap_waypoints(x, y, tablet)
        try:
            for point in waypoints:
                arm.check(*point)
        except WorkspaceError as error:
            print(f"Refusing: {error}")
            return 1
        print(f"Tap at x={x:.1f} y={y:.1f} mm, speed {arm.speed}, acceleration {arm.acceleration}:")
        print(f"  0. if the stylus is below z={tablet.hover_z:.1f}, lift it straight up")
        for step, (wx, wy, wz) in enumerate(waypoints, start=1):
            print(f"  {step}. move to ({wx:.1f}, {wy:.1f}, {wz:.1f})")
    if (args.home or args.tap) and not args.yes:
        print("Nothing moved. Add --yes to run it.")
        return 0

    with arm:
        print(f"Connected. Pose before: {format_pose(arm)}")
        if args.home:
            arm.home()
        elif args.tap:
            arm.tap(*args.tap)
        if args.home or args.tap:
            print(f"Pose after:  {format_pose(arm)}")
    return 0


def format_pose(arm: DobotArm) -> str:
    pose = arm.pose()
    return f"x={pose.x:.1f} y={pose.y:.1f} z={pose.z:.1f} mm, r={pose.r:.1f} deg"


if __name__ == "__main__":
    sys.exit(main())
