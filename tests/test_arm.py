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
