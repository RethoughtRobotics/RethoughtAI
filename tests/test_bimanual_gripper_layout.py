import numpy as np
import pytest

from inference.policies import LeRobotPolicy, action_layout, bimanual_grippers


def config(state, action):
    return {
        'input_features': {'observation.state': {'shape': [state]}},
        'output_features': {'action': {'shape': [action]}},
    }


def test_two_arm_layouts_with_and_without_grippers():
    assert action_layout(config(28, 14)) == action_layout(config(30, 16)) == 'bimanual_absolute'
    assert not bimanual_grippers(config(28, 14)) and bimanual_grippers(config(30, 16))
    with pytest.raises(ValueError):
        action_layout(config(30, 14))


def policy(grippers):
    p = object.__new__(LeRobotPolicy)
    p.bimanual, p.absolute, p.grippers, p._zero_gripper = True, True, grippers, False
    return p


def test_gripper_state_is_pose_gripper_joints_per_arm_as_the_dataset():
    tcp_p = {'left': np.r_[1, 2, 3], 'right': np.r_[11, 12, 13]}
    tcp_q = {'left': np.r_[0, 0, 0, 1], 'right': np.r_[0, 0, 1, 0]}
    joints = {'left': np.arange(7), 'right': np.arange(10, 17)}
    state = policy(True).state(tcp_p, tcp_q, {'left': 0.25, 'right': 0.75}, joints)
    assert state.shape == (30,)
    assert state[7] == 0.25 and state[22] == 0.75  # left.gripper, right.gripper
    assert list(state[15:18]) == [11, 12, 13] and list(state[23:30]) == list(range(10, 17))
    assert policy(False).state(tcp_p, tcp_q, None, joints).shape == (28,)


def test_no_gripper_zeroes_the_grippers_never_a_two_arm_quaternion():
    p = policy(True)
    p._zero_gripper = True
    joints = {a: np.zeros(7) for a in ('left', 'right')}
    state = p.state(
        {a: np.zeros(3) for a in joints}, {a: np.r_[0, 0, 0, 1] for a in joints}, {'left': 1, 'right': 1}, joints
    )
    assert state[7] == state[22] == 0.0
