"""MuJoCo backend for the SO-101 (the `Arm` interface, in simulation).

Uses the official SO-101 model from MuJoCo Menagerie. Fetch it once with
`python scripts/fetch_sim_assets.py`, or set `SO101_MODEL_DIR` (env or .env) to another copy.
"""

from __future__ import annotations

import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

from benelux_hack import config
from benelux_hack.arm import (
    JOINT_NAMES,
    REST_POSE,
    MotionLimits,
    check_workspace,
    clamp_to_limits,
)

DEFAULT_MODEL_DIR = config.REPO_ROOT / "third_party" / "mujoco_menagerie" / "robotstudio_so101"
ARM_JOINTS = JOINT_NAMES[:5]  # everything except the gripper
TIP_SITE = "gripperframe"  # site at the fingertips; its x-axis is the approach direction


def model_dir() -> Path:
    path = Path(config.get("SO101_MODEL_DIR") or DEFAULT_MODEL_DIR)
    if not (path / "so101.xml").exists():
        raise FileNotFoundError(
            f"SO-101 model not found in {path}. Run: python scripts/fetch_sim_assets.py "
            "(or set SO101_MODEL_DIR)."
        )
    return path


class SimArm:
    """SO-101 in MuJoCo. Use as a context manager so `stop()` always runs."""

    def __init__(
        self,
        scene: str = "scene_box.xml",
        limits: MotionLimits | None = None,
        viewer: bool = False,
    ) -> None:
        self.limits = limits or MotionLimits()
        self.model = mujoco.MjModel.from_xml_path(str(model_dir() / scene))
        self.data = mujoco.MjData(self.model)
        self._qadr = {n: self.model.joint(n).qposadr[0] for n in JOINT_NAMES}
        self._dadr = [self.model.joint(n).dofadr[0] for n in ARM_JOINTS]
        self._act = {n: self.model.actuator(n).id for n in JOINT_NAMES}
        self._site = self.model.site(TIP_SITE).id
        self._renderer: mujoco.Renderer | None = None
        self._viewer = mujoco.viewer.launch_passive(self.model, self.data) if viewer else None
        self._stopped = False
        self._set_pose(REST_POSE)

    # --- Arm interface -------------------------------------------------------------------------

    def read_joints(self) -> dict[str, float]:
        return {n: float(self.data.qpos[self._qadr[n]]) for n in JOINT_NAMES}

    def move_joints(self, targets: dict[str, float]) -> None:
        targets = clamp_to_limits(targets)
        start = {n: float(self.data.ctrl[self._act[n]]) for n in JOINT_NAMES}
        goal = {**start, **targets}
        distance = max(abs(goal[n] - start[n]) for n in JOINT_NAMES)
        duration = max(distance / self.limits.max_joint_speed, 0.05)
        steps = int(duration / self.model.opt.timestep)
        for i in range(1, steps + 1):
            alpha = i / steps
            for n in JOINT_NAMES:
                self.data.ctrl[self._act[n]] = start[n] + alpha * (goal[n] - start[n])
            self._step()
        self.settle(0.3)

    def stop(self) -> None:
        if self._stopped:
            return
        self._stopped = True
        try:
            self.move_joints(REST_POSE)
        finally:
            if self._viewer is not None:
                self._viewer.close()
            if self._renderer is not None:
                self._renderer.close()

    def __enter__(self) -> SimArm:
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()

    # --- Cartesian helpers ---------------------------------------------------------------------

    def tip_position(self) -> np.ndarray:
        return self.data.site_xpos[self._site].copy()

    def move_to(self, xyz: tuple[float, float, float], gripper: float | None = None) -> None:
        """Move the fingertips to `xyz` (metres) with the gripper pointing straight down."""
        check_workspace(xyz, self.limits)
        targets = self.solve_ik(np.asarray(xyz, dtype=float))
        if gripper is not None:
            targets["gripper"] = gripper
        self.move_joints(targets)

    def set_gripper(self, value: float) -> None:
        self.move_joints({"gripper": value})

    def solve_ik(
        self,
        xyz: np.ndarray,
        approach: tuple[float, float, float] = (0.0, 0.0, -1.0),
        restarts: int = 12,
    ) -> dict[str, float]:
        """IK for tip position plus approach direction, from several starting guesses.

        Returns the reaching solution closest to the current pose. Raises if none reaches.
        """
        rng = np.random.default_rng(0)
        current = np.array([self.data.qpos[self._qadr[n]] for n in ARM_JOINTS])
        seeds = [current, np.array([0.0, 0.0, 0.0, 1.57, 0.0])]
        lows = np.array([self.model.jnt_range[self.model.joint(n).id][0] for n in ARM_JOINTS])
        highs = np.array([self.model.jnt_range[self.model.joint(n).id][1] for n in ARM_JOINTS])
        seeds += [rng.uniform(lows, highs) * 0.8 for _ in range(restarts)]
        results = [self._ik_from(s, np.asarray(xyz, float), np.asarray(approach)) for s in seeds]
        reached = [q for q, miss in results if miss < 2e-3]
        if not reached:
            closest = min(miss for _, miss in results)
            raise ValueError(
                f"IK could not reach {np.round(xyz, 3).tolist()} (off by {closest * 1000:.1f} mm)"
            )
        best = min(reached, key=lambda q: np.abs(q - current).sum())
        return {n: float(best[k]) for k, n in enumerate(ARM_JOINTS)}

    def _ik_from(
        self, seed: np.ndarray, xyz: np.ndarray, approach: np.ndarray, iterations: int = 200
    ) -> tuple[np.ndarray, float]:
        """IK from one seed: reach the position first, and point along `approach` with whatever
        freedom is left (null-space projection). Returns joint values and tip position error."""
        work = mujoco.MjData(self.model)
        work.qpos[:] = self.data.qpos
        for k, name in enumerate(ARM_JOINTS):
            work.qpos[self._qadr[name]] = seed[k]
        want_axis = approach / np.linalg.norm(approach)
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        damping = 1e-4
        for _ in range(iterations):
            mujoco.mj_kinematics(self.model, work)
            mujoco.mj_comPos(self.model, work)
            pos_err = xyz - work.site_xpos[self._site]
            axis = work.site_xmat[self._site].reshape(3, 3)[:, 0]
            rot_err = np.cross(axis, want_axis)
            if np.linalg.norm(pos_err) < 1e-4 and np.linalg.norm(rot_err) < 0.02:
                break
            mujoco.mj_jacSite(self.model, work, jacp, jacr, self._site)
            jp, jr = jacp[:, self._dadr], jacr[:, self._dadr]
            jp_pinv = jp.T @ np.linalg.inv(jp @ jp.T + damping * np.eye(3))
            null = np.eye(len(ARM_JOINTS)) - jp_pinv @ jp
            jr_pinv = jr.T @ np.linalg.inv(jr @ jr.T + 1e-2 * np.eye(3))
            step = jp_pinv @ pos_err + null @ (0.5 * jr_pinv @ rot_err)
            for k, name in enumerate(ARM_JOINTS):
                work.qpos[self._qadr[name]] += step[k]
            limited = clamp_to_limits({n: work.qpos[self._qadr[n]] for n in ARM_JOINTS})
            for name, value in limited.items():
                work.qpos[self._qadr[name]] = value
        mujoco.mj_kinematics(self.model, work)
        axis = work.site_xmat[self._site].reshape(3, 3)[:, 0]
        miss = float(np.linalg.norm(xyz - work.site_xpos[self._site]))
        if np.dot(axis, want_axis) < np.cos(np.radians(30)):  # tilted more than 30 degrees
            miss = max(miss, 1.0)
        return np.array([work.qpos[self._qadr[n]] for n in ARM_JOINTS]), miss

    # --- Scene helpers -------------------------------------------------------------------------

    def object_position(self, body: str) -> np.ndarray:
        return self.data.xpos[self.model.body(body).id].copy()

    def place_object(self, body: str, xyz: tuple[float, float, float]) -> None:
        """Teleport a free-floating object (e.g. the box) to `xyz`, upright and at rest."""
        joint = self.model.body(body).jntadr[0]
        adr = self.model.jnt_qposadr[joint]
        self.data.qpos[adr : adr + 7] = [*xyz, 1, 0, 0, 0]
        self.data.qvel[self.model.jnt_dofadr[joint] : self.model.jnt_dofadr[joint] + 6] = 0
        mujoco.mj_forward(self.model, self.data)

    def render(self, camera: str = "overhead", width: int = 640, height: int = 480) -> np.ndarray:
        """RGB image from `wrist_cam` or a fixed `overhead` view, for the perception/VLM layer."""
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height, width)
        if camera == "overhead":
            cam = mujoco.MjvCamera()
            cam.lookat[:] = (0.22, 0.0, 0.0)
            cam.distance, cam.azimuth, cam.elevation = 0.9, 180.0, -89.0
            self._renderer.update_scene(self.data, camera=cam)
        else:
            self._renderer.update_scene(self.data, camera=camera)
        return self._renderer.render()

    def settle(self, seconds: float) -> None:
        for _ in range(int(seconds / self.model.opt.timestep)):
            self._step()

    # --- Internals -----------------------------------------------------------------------------

    def _set_pose(self, pose: dict[str, float]) -> None:
        for name, value in pose.items():
            self.data.qpos[self._qadr[name]] = value
            self.data.ctrl[self._act[name]] = value
        mujoco.mj_forward(self.model, self.data)

    def _step(self) -> None:
        mujoco.mj_step(self.model, self.data)
        if self._viewer is not None:
            if not self._viewer.is_running():
                self._viewer = None  # so stop() can still return to rest, headless
                raise KeyboardInterrupt("viewer closed")
            self._viewer.sync()
            time.sleep(self.model.opt.timestep)
