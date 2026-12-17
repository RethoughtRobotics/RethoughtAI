"""
Dataset wrapper that gives the policy a dataset's state and actions in one of two representations.

Wraps a LeRobotDataset and, with `actions="tcp_relative"` (the one-arm CupToContainer layout):
  - transforms observation.state from 15-D to 17-D
  - transforms action from (K, 8) absolute to (K, 7) TCP-relative
  - optionally keeps only some of the 17 state dimensions (state ablations)
With `actions="relative6d"` (adapter.pose6d, any arms): each pose's rotation as 6-D, each action chunk relative to the
current pose in its own frame; the dataset's layout is read from its state names, quaternion datasets converted.
With `actions="raw"` the state and actions pass through as the dataset stores them, whatever their size
(a bimanual dataset's 28-D state and 14-D joint actions, say). Either way it:
  - exposes a patched meta.features with the shapes the policy sees
  - optionally drops cameras (e.g. train wrist-only)
  - exposes patched meta.stats (passed in at construction)
"""

import copy

import torch

from adapter.pose6d import RELATIVE, Layout, model_rows

from .transforms import state_history_to_17d_torch, tcp_relative_torch

ACTIONS = (RELATIVE, 'tcp_relative', 'raw')  # the representations the wrapper and compute_stats know


def split_episodes(total_episodes: int, val_episodes=(), first_n=None) -> tuple[list[int], list[int]]:
    """(training, validation) episode indices of a dataset with `total_episodes` episodes.

    Every episode not in `val_episodes` trains, so the split follows the dataset rather than a fixed count;
    `first_n` keeps the first N of those (data-scaling runs). An empty `val_episodes` trains on all of them.
    Raises ValueError for validation episodes the dataset lacks or a split that leaves nothing to train on.
    """
    val = sorted(set(int(e) for e in val_episodes))
    missing = [e for e in val if not 0 <= e < total_episodes]
    if missing:
        raise ValueError(f'validation episodes {missing} are not in a dataset of {total_episodes} episodes')
    train = [e for e in range(total_episodes) if e not in set(val)]
    if first_n is not None:
        if first_n > len(train):
            raise ValueError(f'first {first_n} training episodes requested, only {len(train)} available')
        train = train[:first_n]
    if not train:
        raise ValueError('no training episodes left after the validation split')
    return train, val


class _PatchedMeta:
    """Proxy for LeRobotDatasetMetadata with overridden features and stats."""

    def __init__(self, original_meta, features_patch: dict, stats: dict):
        self._meta = original_meta
        self._features = features_patch
        self.stats = stats

    @property
    def features(self):
        return self._features

    @property
    def video_keys(self):
        return [k for k in self._meta.video_keys if k in self._features]

    @property
    def camera_keys(self):
        return [k for k in self._meta.camera_keys if k in self._features]

    def __getattr__(self, name):
        return getattr(self._meta, name)


def _patch_features(
    original_features: dict, drop_keys: list[str], state_dims: list[int] | None = None, actions: str = 'tcp_relative'
) -> dict:
    """Return a copy of the dataset feature dict with updated shapes for our transformed keys."""
    features = {k: v for k, v in copy.deepcopy(original_features).items() if k not in drop_keys}
    if actions == 'raw':
        return features
    if actions == RELATIVE:
        layout = Layout.of(features['observation.state']['names']).current()
        features['observation.state'].update(shape=[len(layout.state_names())], names=layout.state_names())
        features['action'].update(shape=[len(layout.action_names())], names=layout.action_names())
        return features
    # observation.state: 15 to 17 (or the kept subset of the 17)
    if 'observation.state' in features:
        features['observation.state']['shape'] = [len(state_dims) if state_dims is not None else 17]
        # Drop 'names' so lerobot doesn't try to use the old 15-item list
        features['observation.state'].pop('names', None)
    # action: 8 to 7  (per-step shape; lerobot uses this for the action feature)
    if 'action' in features:
        features['action']['shape'] = [7]
        features['action'].pop('names', None)
    return features


class CupToContainerDataset(torch.utils.data.Dataset):
    """
    Wraps a LeRobotDataset of CupToContainer recordings.

    The underlying dataset must have been created with:
        delta_timestamps = {"action": [k / 25 for k in range(100)]}

    Transforms applied per __getitem__:
      1. state 15-D to 17-D (quaternion to 6-D rotation)
      2. action (100, 8) absolute to (100, 7) TCP-relative

    The wrapper does NOT pad action_is_pad; the training loss is applied to all
    100 steps including the repeated last-frame hold (see spec §3).
    """

    def __init__(
        self,
        base_dataset,
        stats: dict,
        cameras: list[str] | None = None,
        state_dims: list[int] | None = None,
        actions: str = 'tcp_relative',
    ):
        """`cameras`: video/image keys to keep; None keeps all. Dropped cameras are removed from
        both the samples and meta.features, so the policy is built without them.
        `state_dims`: indices into the 17-D state to keep, in order; None keeps all 17. `stats` must
        already hold the matching state stats (train.py's select_state_stats). TCP-relative only.
        `actions`: "tcp_relative" (the 15-D state and 8-D absolute TCP goal of one arm, transformed) or
        "raw" (state and actions as stored)."""
        if actions not in ACTIONS:
            raise ValueError(f'actions {actions!r}: one of {ACTIONS}')
        if actions == 'raw' and state_dims is not None:
            raise ValueError("state_dims index the 17-D TCP-relative state; raw actions keep the dataset's state")
        self._dataset = base_dataset
        self._actions = actions
        self._layout = (
            Layout.of(base_dataset.meta.features['observation.state']['names']) if actions == RELATIVE else None
        )
        self._state_idx = None if state_dims is None else torch.as_tensor(state_dims, dtype=torch.long)
        all_cameras = list(base_dataset.meta.camera_keys)
        if cameras is not None:
            unknown = set(cameras) - set(all_cameras)
            if unknown:
                raise ValueError(f'Unknown cameras {sorted(unknown)}; dataset has {all_cameras}')
        self._drop = [] if cameras is None else [k for k in all_cameras if k not in cameras]
        patched_features = _patch_features(dict(base_dataset.meta.features), self._drop, state_dims, actions)
        self.meta = _PatchedMeta(base_dataset.meta, patched_features, stats)

    def __len__(self) -> int:
        return len(self._dataset)

    def __getitem__(self, idx: int) -> dict:
        sample = self._dataset[idx]
        for k in self._drop:
            sample.pop(k, None)
        if self._actions == 'raw':
            return sample
        if self._actions == RELATIVE:
            state, chunk = model_rows(self._layout, sample['observation.state'].numpy(), sample['action'].numpy())
            sample['observation.state'] = torch.as_tensor(state, dtype=torch.float32)
            sample['action'] = torch.as_tensor(chunk, dtype=torch.float32)
            return sample

        state_raw = sample['observation.state']  # (15,), or (S, 15) with observation history
        action_raw = sample['action']  # (K, 8) float32 tensor
        current_state = state_raw if state_raw.ndim == 1 else state_raw[-1]

        state = state_history_to_17d_torch(state_raw)  # (17,) or (S, 17)
        sample['observation.state'] = state if self._state_idx is None else state[..., self._state_idx]
        # Actions are relative to the current pose, even when the window starts in the past.
        sample['action'] = tcp_relative_torch(action_raw, current_state)  # (K, 7)

        return sample
