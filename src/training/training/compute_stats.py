"""
Compute normalization stats (mean/std) of a dataset's state and actions, in the representation the
policy trains on: TCP-relative (the one-arm CupToContainer layout) or raw (as stored).

Stats are computed only over the training split (the episodes not held out for validation).
Outputs a stats.json file compatible with lerobot's LeRobotDatasetMetadata.

Usage:
    python -m training.compute_stats --dataset_repo_id user/Demos --output_path stats_Demos.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from lerobot.datasets import LeRobotDataset
from tqdm import tqdm

from adapter.pose6d import RELATIVE, Layout, model_rows

from .transforms import state_to_17d_np, tcp_relative_np
from .wrapped_dataset import ACTIONS, split_episodes


def _to_jsonable(obj):
    if isinstance(obj, dict):
        return {k: _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, (np.ndarray, torch.Tensor)):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def compute_stats(
    repo_id: str,
    dataset_dir: Path | None,
    output_path: Path,
    video_backend: str = 'torchcodec',
    chunk_size: int = 100,
    action_start: int = 0,
    episodes=None,
    actions: str = 'tcp_relative',
) -> dict:
    """Stats over the training split, read from the parquet columns only.

    Like ABC's states_actions.bin reader, this never decodes video: each frame's action
    chunk is rebuilt from the episode's action column, clamping past the episode end to its
    last frame, which matches LeRobotDataset's padding for delta_timestamps.

    `action_start` shifts the chunk window: e.g. -1 for policies whose action window begins one
    step before the current observation (Diffusion/DiT with n_obs_steps=2). Actions are always
    made relative to the *current* state. Min/max are tracked too, for MIN_MAX policies.
    `actions`: "tcp_relative" (15-D state to 17-D, 8-D absolute TCP goals to 7-D relative ones) or "raw"
    (state and actions as stored, any size).
    """
    if actions not in ACTIONS:
        raise ValueError(f'actions {actions!r}: one of {ACTIONS}')
    print(f'Loading {repo_id} (root={dataset_dir})')
    dataset = LeRobotDataset(
        repo_id=repo_id,
        root=dataset_dir,
        episodes=episodes,  # None: every episode
        video_backend=video_backend,
    )
    if actions == 'raw':
        to_state, to_action = (lambda state: state), (lambda chunk, state: chunk)
    elif actions == RELATIVE:
        layout = Layout.of(dataset.meta.features['observation.state']['names'])
        to_state = lambda state: model_rows(layout, state)[0]  # noqa: E731
        to_action = lambda chunk, state: model_rows(layout, state, chunk)[1]  # noqa: E731
    else:
        to_state, to_action = state_to_17d_np, tcp_relative_np
    print(
        f'Training episodes: {len(episodes) if episodes is not None else dataset.meta.total_episodes} / '
        f'{dataset.meta.total_episodes} total'
    )
    print(f'Training frames: {len(dataset)}')

    cols = dataset.hf_dataset.with_format('numpy')
    states = np.stack(cols['observation.state']).astype(np.float64)  # (N, state size as stored)
    action_rows = np.stack(cols['action']).astype(np.float64)  # (N, action size as stored)
    episodes = np.asarray(cols['episode_index']).reshape(-1)
    state_dim = len(to_state(states[0]))
    action_dim = to_action(action_rows[:1], states[0]).shape[1]

    state_sum = np.zeros(state_dim, dtype=np.float64)
    state_sum2 = np.zeros(state_dim, dtype=np.float64)
    action_sum = np.zeros(action_dim, dtype=np.float64)
    action_sum2 = np.zeros(action_dim, dtype=np.float64)
    n_state = 0
    n_action = 0  # each frame contributes chunk_size action steps
    state_min, state_max = np.full(state_dim, np.inf), np.full(state_dim, -np.inf)
    action_min, action_max = np.full(action_dim, np.inf), np.full(action_dim, -np.inf)

    offsets = np.arange(action_start, action_start + chunk_size)
    for ep in tqdm(np.unique(episodes), desc='Computing stats'):
        rows = np.flatnonzero(episodes == ep)
        ep_states, ep_actions = states[rows], action_rows[rows]
        last = len(rows) - 1
        for t in range(len(rows)):
            state_raw = ep_states[t]
            action_raw = ep_actions[np.clip(t + offsets, 0, last)]  # (chunk_size, action size as stored)

            state = to_state(state_raw)  # (state_dim,): 17 TCP-relative, as stored raw
            chunk = to_action(action_raw, state_raw)  # (chunk_size, action_dim): 7 TCP-relative, as stored raw

            state_sum += state
            state_sum2 += state.astype(np.float64) ** 2
            n_state += 1

            action_sum += chunk.sum(axis=0)
            action_sum2 += (chunk.astype(np.float64) ** 2).sum(axis=0)
            n_action += chunk_size
            state_min, state_max = np.minimum(state_min, state), np.maximum(state_max, state)
            action_min = np.minimum(action_min, chunk.min(axis=0))
            action_max = np.maximum(action_max, chunk.max(axis=0))

    state_mean = state_sum / n_state
    state_std = np.sqrt(np.maximum(state_sum2 / n_state - state_mean**2, 1e-8))
    action_mean = action_sum / n_action
    action_std = np.sqrt(np.maximum(action_sum2 / n_action - action_mean**2, 1e-8))

    # lerobot stats format: nested dict {key: {mean: [...], std: [...]}}
    stats = {
        'observation.state': {
            'mean': state_mean.tolist(),
            'std': state_std.tolist(),
            'min': state_min.tolist(),
            'max': state_max.tolist(),
        },
        'action': {
            'mean': action_mean.tolist(),
            'std': action_std.tolist(),
            'min': action_min.tolist(),
            'max': action_max.tolist(),
        },
    }

    # Preserve image stats from the original dataset (IDENTITY normalization uses them but
    # they're passed through unchanged: include them for completeness)
    for key, val in dataset.meta.stats.items():
        if key not in stats:
            stats[key] = val
    stats = _to_jsonable(stats)

    # Write to a temp file then rename, so a crash never leaves a truncated stats.json
    # that load_or_compute_stats would later try to load.
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix('.json.tmp')
    with open(tmp_path, 'w') as f:
        json.dump(stats, f, indent=2)
    tmp_path.replace(output_path)
    print(f'Stats written to {output_path}')
    print(f'  state mean  = {state_mean}')
    print(f'  state std   = {state_std}')
    print(f'  action mean = {action_mean}')
    print(f'  action std  = {action_std}')

    return stats


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_repo_id', required=True)
    parser.add_argument('--dataset_dir', type=Path, default=None)
    parser.add_argument('--output_path', type=Path, required=True)
    parser.add_argument('--val_episodes', type=int, nargs='*', default=[], help='Episodes left out of the stats')
    parser.add_argument(
        '--actions',
        choices=ACTIONS,
        default=RELATIVE,
        help=f'{RELATIVE}: adapter.pose6d, every dataset from now on; tcp_relative: the one-arm cup layout; raw: as stored',
    )
    args = parser.parse_args()
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata

    total = LeRobotDatasetMetadata(args.dataset_repo_id, root=args.dataset_dir).total_episodes
    compute_stats(
        args.dataset_repo_id,
        args.dataset_dir,
        args.output_path,
        episodes=split_episodes(total, args.val_episodes)[0],
        actions=args.actions,
    )
