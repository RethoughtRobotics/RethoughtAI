"""LeRobotPolicy with a relative6d checkpoint: the server's absolute quaternion poses in and out, adapter.pose6d's
relative 6-D actions inside. The network is stood in for."""

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from adapter.pose6d import Layout
from inference.policies import LeRobotPolicy, action_layout, bimanual_grippers

LAYOUT = Layout(('left', 'right'))
IDENTITY = np.tile([0, 0, 0, 1, 0, 0, 0, 1, 0, 1.0], 2)  # each arm stays where it is, gripper closed


def stand_in(plan):
    """A relative6d LeRobotPolicy whose network inpaints by returning `plan` (K, 20) and records what it was given."""
    policy = LeRobotPolicy.__new__(LeRobotPolicy)
    seen = {}

    def inpainted(batch, known, weights):
        seen['known'] = np.asarray(known)
        return torch.as_tensor(plan[None])

    policy.__dict__.update(
        poses=LAYOUT,
        bimanual=True,
        grippers=True,
        absolute=True,
        rtc=False,
        torch=torch,
        nudge=None,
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


def test_a_relative6d_checkpoint_serves_as_two_arms_with_grippers():
    config = {'rethought.actions': {'actions': 'relative6d', 'state_names': LAYOUT.state_names()}}
    assert action_layout(config) == 'bimanual_absolute' and bimanual_grippers(config)


def test_the_state_does_not_depend_on_the_quaternion_sign():
    policy, _ = stand_in(np.tile(IDENTITY, (4, 1)))
    p, q = arms()
    grip, joints = {'left': 0.2, 'right': 0.4}, {'left': np.zeros(7), 'right': np.ones(7)}
    a = policy.state(p, q, grip, joints)
    b = policy.state(p, {k: -v for k, v in q.items()}, grip, joints)
    assert a.shape == (34,) and np.allclose(a, b)


def test_a_plan_to_stay_put_comes_back_as_the_pose_observed_and_continues_from_it():
    policy, seen = stand_in(np.tile(IDENTITY, (4, 1)))
    p, q = arms()
    state = policy.state(p, q, {'left': 1.0, 'right': 1.0}, {'left': np.zeros(7), 'right': np.zeros(7)})
    here = np.concatenate([np.r_[p[a], -q[a], 1.0] for a in ('left', 'right')])  # either sign
    out = policy({'observation.state': state}, prev=(np.tile(here, (3, 1)), np.ones(3)))
    np.testing.assert_allclose(seen['known'], np.tile(IDENTITY, (3, 1)), atol=1e-6)  # the state is float32
    assert out.shape == (4, 16)
    for i, a in enumerate(('left', 'right')):
        np.testing.assert_allclose(out[:, 8 * i : 8 * i + 3], np.tile(p[a], (4, 1)), atol=1e-6)
        angle = (Rotation.from_quat(out[:, 8 * i + 3 : 8 * i + 7]).inv() * Rotation.from_quat(q[a])).magnitude()
        assert np.all(angle < 1e-6)
