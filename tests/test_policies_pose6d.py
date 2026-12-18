"""LeRobotPolicy with relative6d checkpoints (both single-arm and bimanual)."""

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from adapter.pose6d import Layout
from inference.policies import LeRobotPolicy, policy_layout

BIMANUAL = Layout(('left', 'right'))
SINGLE = Layout(('left',))
IDENTITY_1 = np.array([0, 0, 0, 1, 0, 0, 0, 1, 0, 1.0])
IDENTITY_2 = np.tile(IDENTITY_1, 2)


def stand_in(plan, layout=BIMANUAL):
    """A relative6d LeRobotPolicy whose network inpaints by returning `plan` and records what it was given."""
    policy = LeRobotPolicy.__new__(LeRobotPolicy)
    seen = {}

    def inpainted(batch, known, weights):
        seen['known'] = np.asarray(known)
        return torch.as_tensor(plan[None])

    policy.__dict__.update(
        poses=layout,
        arms=layout.arms,
        grippers=layout.gripper,
        torch=torch,
        _zero_gripper=False,
        _batch=lambda obs, history=(): {},
        _inpainted=inpainted,
        post=lambda a: a,
        type='multi_task_dit',
    )
    return policy, seen


def arms():
    p = {'left': np.array([0.6, 0.3, 0.1]), 'right': np.array([0.6, -0.3, 0.2])}
    q = {'left': Rotation.random(random_state=1).as_quat(), 'right': Rotation.random(random_state=2).as_quat()}
    return p, q


@pytest.mark.parametrize('layout', [BIMANUAL, SINGLE, Layout(('right',), gripper=False)])
def test_relative6d_checkpoint_supports_single_arm_and_bimanual(layout):
    config = {'rethought.actions': {'actions': 'relative6d', 'state_names': layout.state_names()}}
    assert policy_layout(config) == layout


def test_non_relative6d_checkpoint_is_rejected():
    with pytest.raises(ValueError, match='relative6d'):
        policy_layout({'input_features': {'observation.state': {'shape': [17]}}})


def test_the_state_does_not_depend_on_the_quaternion_sign():
    policy, _ = stand_in(np.tile(IDENTITY_2, (4, 1)))
    p, q = arms()
    grip, joints = {'left': 0.2, 'right': 0.4}, {'left': np.zeros(7), 'right': np.ones(7)}
    a = policy.state(p, q, grip, joints)
    b = policy.state(p, {k: -v for k, v in q.items()}, grip, joints)
    assert a.shape == (34,) and np.allclose(a, b)


def test_single_arm_relative6d_round_trip_and_zero_gripper():
    policy, seen = stand_in(np.tile(IDENTITY_1, (4, 1)), layout=SINGLE)
    p, q = arms()
    state = policy.state({'left': p['left']}, {'left': q['left']}, {'left': 1.0}, {'left': np.zeros(7)})
    assert state.shape == (17,)
    here = np.r_[p['left'], -q['left'], 1.0]
    out = policy({'observation.state': state}, prev=(np.tile(here, (3, 1)), np.ones(3)))
    np.testing.assert_allclose(seen['known'], np.tile(IDENTITY_1, (3, 1)), atol=1e-6)
    assert out.shape == (4, 8)
    np.testing.assert_allclose(out[:, :3], np.tile(p['left'], (4, 1)), atol=1e-6)
    angle = (Rotation.from_quat(out[:, 3:7]).inv() * Rotation.from_quat(q['left'])).magnitude()
    assert np.all(angle < 1e-6)

    policy._zero_gripper = True
    out_zero = policy({'observation.state': state}, prev=(np.tile(here, (3, 1)), np.ones(3)))
    assert np.all(out_zero[:, 7] == 0.0)


def test_a_plan_to_stay_put_comes_back_as_the_pose_observed_and_continues_from_it():
    policy, seen = stand_in(np.tile(IDENTITY_2, (4, 1)))
    p, q = arms()
    state = policy.state(p, q, {'left': 1.0, 'right': 1.0}, {'left': np.zeros(7), 'right': np.zeros(7)})
    here = np.concatenate([np.r_[p[a], -q[a], 1.0] for a in ('left', 'right')])
    out = policy({'observation.state': state}, prev=(np.tile(here, (3, 1)), np.ones(3)))
    np.testing.assert_allclose(seen['known'], np.tile(IDENTITY_2, (3, 1)), atol=1e-6)
    assert out.shape == (4, 16)
    for i, a in enumerate(('left', 'right')):
        np.testing.assert_allclose(out[:, 8 * i : 8 * i + 3], np.tile(p[a], (4, 1)), atol=1e-6)
        angle = (Rotation.from_quat(out[:, 8 * i + 3 : 8 * i + 7]).inv() * Rotation.from_quat(q[a])).magnitude()
        assert np.all(angle < 1e-6)
