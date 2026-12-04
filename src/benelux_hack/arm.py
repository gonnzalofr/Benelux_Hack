"""Backend-neutral SO-101 arm interface.

The demo code talks to an `Arm` only, so the same code drives the MuJoCo simulation today and the
real SO-101 tomorrow: only the backend changes. Joint names match LeRobot's SO-101 motors.
Joint values are radians; the gripper is radians of the moving jaw (about 0 closed, 1.7 open).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

JOINT_NAMES: tuple[str, ...] = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)

# Joint ranges in radians, from the SO-101 model (MuJoCo Menagerie robotstudio_so101).
JOINT_LIMITS: dict[str, tuple[float, float]] = {
    "shoulder_pan": (-1.91986, 1.91986),
    "shoulder_lift": (-1.74533, 1.74533),
    "elbow_flex": (-1.69, 1.69),
    "wrist_flex": (-1.65806, 1.65806),
    "wrist_roll": (-2.74385, 2.84121),
    "gripper": (-0.17453, 1.74533),
}

# Rest pose: arm folded, gripper closed. Every backend returns here on stop.
REST_POSE: dict[str, float] = {
    "shoulder_pan": 0.0,
    "shoulder_lift": -1.57,
    "elbow_flex": 1.57,
    "wrist_flex": 0.7,
    "wrist_roll": 0.0,
    "gripper": 0.0,
}


def _finite_real(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number, got {value!r}")
    try:
        val = float(value)
    except OverflowError as error:
        raise ValueError(f"{label} must be a finite number, got {value!r}") from error
    if not math.isfinite(val):
        raise ValueError(f"{label} must be a finite number, got {value!r}")
    return val


@dataclass(frozen=True)
class MotionLimits:
    """Conservative defaults (REVIEW.md rule 3). Faster settings are opt-in."""

    max_joint_speed: float = 0.8  # rad/s for every joint
    # Workspace box for the gripper tip, metres in the robot base frame.
    workspace_min: tuple[float, float, float] = (0.08, -0.30, 0.0)
    workspace_max: tuple[float, float, float] = (0.40, 0.30, 0.35)

    def __post_init__(self) -> None:
        speed = _finite_real(self.max_joint_speed, "max_joint_speed")
        if speed <= 0.0:
            raise ValueError(f"max_joint_speed must be > 0, got {self.max_joint_speed!r}")
        if (
            not isinstance(self.workspace_min, (tuple, list))
            or not isinstance(self.workspace_max, (tuple, list))
            or len(self.workspace_min) != 3
            or len(self.workspace_max) != 3
        ):
            raise ValueError("workspace_min and workspace_max must each have 3 coordinates")
        for axis, low, high in zip("xyz", self.workspace_min, self.workspace_max, strict=True):
            lo = _finite_real(low, f"workspace_min.{axis}")
            hi = _finite_real(high, f"workspace_max.{axis}")
            if lo > hi:
                raise ValueError(f"workspace {axis} min ({lo}) exceeds max ({hi})")


def clamp_to_limits(targets: dict[str, float]) -> dict[str, float]:
    """Reject unknown or non-finite joints and clamp every target into its joint range."""
    unknown = set(targets) - set(JOINT_NAMES)
    if unknown:
        raise ValueError(f"unknown joint(s): {sorted(unknown)}")
    clamped = {}
    for name, value in targets.items():
        val = _finite_real(value, f"joint {name!r}")
        low, high = JOINT_LIMITS[name]
        clamped[name] = min(max(val, low), high)
    return clamped


def check_workspace(xyz: tuple[float, float, float], limits: MotionLimits) -> None:
    """Raise if a Cartesian target is non-finite or outside the allowed workspace box."""
    for axis, value, low, high in zip(
        "xyz", xyz, limits.workspace_min, limits.workspace_max, strict=True
    ):
        val = _finite_real(value, f"target {axis}")
        if not low <= val <= high:
            raise ValueError(f"target {axis}={val:.3f} m is outside [{low}, {high}]")


class Arm(Protocol):
    """What the demo needs from an arm. Backends: `SimArm` (MuJoCo), the real SO-101 next."""

    def read_joints(self) -> dict[str, float]:
        """Current joint positions in radians."""
        ...

    def move_joints(self, targets: dict[str, float]) -> None:
        """Move to joint targets (radians) at no more than the configured joint speed."""
        ...

    def stop(self) -> None:
        """Return to the rest pose and release the hardware. Safe to call twice."""
        ...
