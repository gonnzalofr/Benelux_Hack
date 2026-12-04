import pytest

from benelux_hack.arm import (
    JOINT_LIMITS,
    JOINT_NAMES,
    REST_POSE,
    MotionLimits,
    check_workspace,
    clamp_to_limits,
)


def test_joint_tables_cover_every_joint():
    assert set(JOINT_LIMITS) == set(JOINT_NAMES) == set(REST_POSE)


def test_rest_pose_is_within_limits():
    assert clamp_to_limits(REST_POSE) == REST_POSE


def test_clamp_to_limits_clamps_out_of_range_targets():
    low, high = JOINT_LIMITS["elbow_flex"]
    assert clamp_to_limits({"elbow_flex": high + 1}) == {"elbow_flex": high}
    assert clamp_to_limits({"elbow_flex": low - 1}) == {"elbow_flex": low}


def test_clamp_to_limits_rejects_unknown_joints():
    with pytest.raises(ValueError, match="unknown joint"):
        clamp_to_limits({"elbow": 0.0})


def test_check_workspace():
    limits = MotionLimits()
    check_workspace((0.25, 0.0, 0.05), limits)
    with pytest.raises(ValueError, match="z="):
        check_workspace((0.25, 0.0, -0.01), limits)
    with pytest.raises(ValueError, match="x="):
        check_workspace((0.6, 0.0, 0.05), limits)


@pytest.mark.parametrize(
    "bad", [float("nan"), float("inf"), float("-inf"), True, False, 10**400, -(10**400)]
)
def test_clamp_to_limits_rejects_non_finite_and_bool_targets(bad):
    with pytest.raises(ValueError, match="elbow_flex"):
        clamp_to_limits({"elbow_flex": bad})


@pytest.mark.parametrize(
    "bad_xyz",
    [
        (float("nan"), 0.0, 0.05),
        (0.25, float("inf"), 0.05),
        (0.25, 0.0, float("-inf")),
        (True, 0.0, 0.05),
        (0.25, False, 0.05),
        (10**400, 0.0, 0.05),
    ],
)
def test_check_workspace_rejects_non_finite_and_bool_coordinates(bad_xyz):
    with pytest.raises(ValueError):
        check_workspace(bad_xyz, MotionLimits())


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_joint_speed": 0.0},
        {"max_joint_speed": -1.0},
        {"max_joint_speed": float("nan")},
        {"max_joint_speed": float("inf")},
        {"max_joint_speed": True},
        {"max_joint_speed": 10**400},
        {"workspace_min": (0.5, -0.3, 0.0), "workspace_max": (0.4, 0.3, 0.35)},
        {"workspace_min": (float("nan"), -0.3, 0.0)},
        {"workspace_max": (0.4, True, 0.35)},
        {"workspace_min": None},
        {"workspace_max": None},
    ],
)
def test_motion_limits_rejects_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        MotionLimits(**kwargs)
