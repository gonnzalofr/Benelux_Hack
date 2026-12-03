# SO-101 simulation (MuJoCo)

Day 1 plan from issue #6: build and test the control code against a simulated SO-101, then run the
same code on the real arm on Day 2. No GPU needed; works on Windows, macOS and Linux.

## Setup (once)

In your LeRobot env (Python 3.12):

```bash
pip install mujoco pillow
python scripts/fetch_sim_assets.py # official SO-101 model (MuJoCo Menagerie) into third_party/
```

`third_party/` is gitignored (the model is ~19 MB of meshes). To use another copy of the model,
set `SO101_MODEL_DIR` in `.env`.

## Run

```bash
python scripts/sim_pick_place.py --viewer                     # watch a pick-and-place
python scripts/sim_pick_place.py --pick 0.22 0.08 --place 0.28 -0.05
python scripts/sim_pick_place.py --save-image overhead.png    # headless, saves the top camera
```

It prints how far the box landed from the place target and exits non-zero if it missed by more
than 2 cm. Closing the viewer or Ctrl+C returns the arm to rest.

## How the code is laid out

- `src/benelux_hack/arm.py`: the backend-neutral `Arm` interface (`read_joints`, `move_joints`,
  `stop`), joint names (same as LeRobot's SO-101), joint limits, the rest pose and conservative
  speed and workspace limits (REVIEW.md rule 3).
- `src/benelux_hack/sim.py`: `SimArm`, the MuJoCo backend. Adds `move_to(xyz)` with IK (position
  first, gripper pointing down within 30 degrees), `place_object` for the box, and `render()` for
  the `overhead` view or the `wrist_cam`, which is what the perception / VLM layer will look at.
- `scripts/sim_pick_place.py`: the scripted demo.

## What we learned in sim

- Coordinates are metres in the robot base frame: x forward, y left, z up.
- With the gripper pointing down, the reachable band is roughly x 0.15 to 0.35 m, |y| up to 0.2 m,
  at heights up to about 9 cm. Higher targets need a tilted gripper.
- The fixed jaw is on the base side and the moving jaw opens away from the base, so the fingertip
  target sits 2 cm before the object centre, along the line from the base (`GRASP_OFFSET`).
- Placement lands about 1.3 cm from the target. Good enough for bins, not for stacking yet.

## Next

> **Status (Thu 3 Dec):** the Day 2 live demo switched to the Dobot Magician tap bench
> ([PROJECT_PLAN.md](PROJECT_PLAN.md), [DOBOT.md](DOBOT.md)), so the SO-101 items below are paused
> as stretch goals.

- Perception against the sim: find the box in `render("overhead")` and map pixels to table x, y.
  On the real arm this becomes the camera-to-table calibration.
- Real-arm backend for Day 2: an `Arm` built on LeRobot's SO-101 follower. LeRobot reports joints
  in degrees by default (`use_degrees=True` in LeRobot 0.7; gripper 0 to 100), so the backend
  converts to the radians used here. Check the joint
  zero offsets against the sim after calibration before running `move_to` on hardware.
