"""Scripted pick-and-place of the box with the simulated SO-101.

    python scripts/sim_pick_place.py --viewer                 # watch it in the MuJoCo viewer
    python scripts/sim_pick_place.py --pick 0.22 0.08 --place 0.2 -0.15
    python scripts/sim_pick_place.py --save-image overhead.png   # headless, saves the camera view

Ctrl+C or closing the viewer returns the arm to rest (the `with` block calls `stop()`).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from benelux_hack.sim import SimArm  # noqa: E402

HOVER_Z = 0.09  # metres above the table while travelling
GRASP_Z = 0.03  # fingertip height when closing on the 6 cm box
# The fixed jaw is on the base side and the moving jaw opens away from the base, so the fingertip
# target sits this far before the box centre, along the line from the base to the box.
GRASP_OFFSET = 0.02
GRIPPER_OPEN, GRIPPER_CLOSED = 1.4, 0.0


def toward_base(xy: tuple[float, float], distance: float) -> tuple[float, float]:
    radial = np.asarray(xy) / np.linalg.norm(xy)
    x, y = np.asarray(xy) - distance * radial
    return float(x), float(y)


def pick_and_place(arm: SimArm, pick: tuple[float, float], place: tuple[float, float]) -> None:
    px, py = toward_base(pick, GRASP_OFFSET)
    arm.move_to((px, py, HOVER_Z), gripper=GRIPPER_OPEN)
    arm.move_to((px, py, GRASP_Z))
    arm.set_gripper(GRIPPER_CLOSED)
    arm.move_to((px, py, HOVER_Z))
    qx, qy = toward_base(place, GRASP_OFFSET)
    arm.move_to((qx, qy, HOVER_Z))
    arm.move_to((qx, qy, GRASP_Z + 0.005))
    arm.set_gripper(GRIPPER_OPEN)
    arm.move_to((qx, qy, HOVER_Z))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pick", nargs=2, type=float, default=(0.25, 0.0), metavar=("X", "Y"))
    parser.add_argument("--place", nargs=2, type=float, default=(0.2, -0.15), metavar=("X", "Y"))
    parser.add_argument("--viewer", action="store_true", help="open the MuJoCo viewer")
    parser.add_argument("--save-image", metavar="PNG", help="save the overhead camera view")
    args = parser.parse_args()

    with SimArm(viewer=args.viewer) as arm:
        arm.place_object("box", (*args.pick, 0.03))
        arm.settle(0.3)
        pick_and_place(arm, tuple(args.pick), tuple(args.place))
        arm.settle(0.5)
        box = arm.object_position("box")
        error = np.linalg.norm(box[:2] - np.asarray(args.place))
        print(f"box at {box.round(3).tolist()}, {error * 1000:.0f} mm from the place target")
        if args.save_image:
            from PIL import Image

            Image.fromarray(arm.render("overhead")).save(args.save_image)
            print(f"saved {args.save_image}")
    return 0 if error < 0.02 else 1


if __name__ == "__main__":
    sys.exit(main())
