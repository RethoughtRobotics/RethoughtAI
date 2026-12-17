"""Tests of wrapped_dataset.py: python -m pytest tests/test_training_wrapped_dataset.py"""

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from training.transforms import state_history_to_17d_torch, tcp_relative_torch
from training.wrapped_dataset import CupToContainerDataset


class _Meta:
    def __init__(self, features):
        self.features = features
        self.camera_keys = [k for k in features if k.startswith('observation.images.')]
        self.video_keys = list(self.camera_keys)
        self.stats = {}


class _Base(torch.utils.data.Dataset):
    """A LeRobotDataset stand-in: `n` samples of a fixed state and action chunk, and one camera."""

    def __init__(self, state, actions, n=3):
        self.state, self.actions, self.n = state, actions, n
        self.meta = _Meta({
            'observation.state': {'dtype': 'float32', 'shape': [state.shape[-1]], 'names': ['s'] * state.shape[-1]},
            'action': {'dtype': 'float32', 'shape': [actions.shape[-1]], 'names': ['a'] * actions.shape[-1]},
            'observation.images.cam': {'dtype': 'video', 'shape': [8, 8, 3]},
        })

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        return {
            'observation.state': self.state.clone(),
            'action': self.actions.clone(),
            'observation.images.cam': torch.zeros(3, 8, 8),
        }


def _one_arm(steps=4):
    """A 15-D one-arm state (xyz, unit quaternion with qy >= 0, gripper, 7 joints) and 8-D absolute goals."""
    rng = np.random.default_rng(0)
    quat = Rotation.random(random_state=0).as_quat()
    quat = -quat if quat[1] < 0 else quat
    state = np.concatenate([rng.normal(size=3), quat, [1.0], rng.normal(size=7)]).astype(np.float32)
    goals = np.column_stack([
        rng.normal(size=(steps, 3)),
        Rotation.random(steps, random_state=1).as_quat(),
        rng.integers(0, 2, (steps, 1)),
    ]).astype(np.float32)
    return torch.from_numpy(state), torch.from_numpy(goals)


def test_raw_passes_state_and_actions_through():
    state, actions = torch.randn(28), torch.randn(5, 14)  # a bimanual layout
    data = CupToContainerDataset(_Base(state, actions), stats={}, actions='raw')
    sample = data[0]
    assert torch.equal(sample['observation.state'], state)
    assert torch.equal(sample['action'], actions)
    assert data.meta.features['observation.state']['shape'] == [28]
    assert data.meta.features['action']['shape'] == [14]


def test_tcp_relative_is_the_transform_and_the_default():
    state, goals = _one_arm()
    data = CupToContainerDataset(_Base(state, goals), stats={})
    sample = data[0]
    assert torch.equal(sample['observation.state'], state_history_to_17d_torch(state))
    assert torch.equal(sample['action'], tcp_relative_torch(goals, state))
    assert data.meta.features['observation.state']['shape'] == [17]
    assert data.meta.features['action']['shape'] == [7]


def test_raw_refuses_state_dims_and_unknown_actions_are_refused():
    state, actions = torch.randn(28), torch.randn(5, 14)
    with pytest.raises(ValueError):
        CupToContainerDataset(_Base(state, actions), stats={}, state_dims=[0, 1], actions='raw')
    with pytest.raises(ValueError):
        CupToContainerDataset(_Base(state, actions), stats={}, actions='joints')


def test_raw_drops_cameras_as_tcp_relative_does():
    state, actions = torch.randn(28), torch.randn(5, 14)
    data = CupToContainerDataset(_Base(state, actions), stats={}, cameras=[], actions='raw')
    assert 'observation.images.cam' not in data[0]
    assert 'observation.images.cam' not in data.meta.features


@pytest.mark.parametrize('legacy', [True, False])
def test_relative6d_gives_6d_poses_and_actions_from_the_current_pose(legacy):
    """A bimanual quaternion dataset and its 6-D export train alike: the goal that is the current pose is the
    identity, whichever sign its quaternion was stored with."""
    from adapter.pose6d import Layout, rot6

    layout = Layout(('left', 'right'), legacy=legacy)
    poses = [
        (np.array([0.6, 0.3, 0.1]), Rotation.random(random_state=1)),
        (np.array([0.6, -0.3, 0.2]), Rotation.random(random_state=2)),
    ]
    pose = (lambda R: -R.as_quat()) if legacy else rot6  # a stored sign the model must not see
    state = np.concatenate([np.r_[p, pose(R), [0.5], np.zeros(7)] for p, R in poses])
    goal = np.concatenate([np.r_[p, pose(R), [1.0]] for p, R in poses])
    base = _Base(
        torch.as_tensor(state, dtype=torch.float32), torch.as_tensor(np.tile(goal, (4, 1)), dtype=torch.float32)
    )
    base.meta.features['observation.state']['names'] = layout.state_names()
    base.meta.features['action']['names'] = layout.action_names()
    wrapped = CupToContainerDataset(base, stats={}, actions='relative6d')
    sample = wrapped[0]
    assert wrapped.meta.features['observation.state']['shape'] == [34] and wrapped.meta.features['action']['shape'] == [
        20
    ]
    assert sample['observation.state'].shape == (34,) and sample['action'].shape == (4, 20)
    np.testing.assert_allclose(sample['action'][0], np.tile([0, 0, 0, 1, 0, 0, 0, 1, 0, 1.0], 2), atol=1e-6)
    np.testing.assert_allclose(sample['observation.state'][3:9], rot6(poses[0][1]), atol=1e-6)
