"""Policy wrappers for N-arm (single-arm or bimanual) relative-6D inference."""

import json
from pathlib import Path

import numpy as np

# Policies whose predict_action_chunk reads the last n_obs_steps observations from queues that only
# select_action fills: LeRobotPolicy fills them itself from the observations it is given.
OBS_HISTORY = {'multi_task_dit'}
ACTIONS_KEY = 'rethought.actions'


def letterbox(image, height, width):
    """Scale (H, W, 3) uint8 image to fit (height, width) with aspect ratio preserved, centered on black."""
    h, w = image.shape[:2]
    if (h, w) == (height, width):
        return image
    scale = min(height / h, width / w)
    nh, nw = round(h * scale), round(w * scale)
    out = np.zeros((height, width, 3), np.uint8)
    top, left = (height - nh) // 2, (width - nw) // 2
    out[top : top + nh, left : left + nw] = stretch(image, nh, nw)
    return out


def stretch(image, height, width):
    """Resize (H, W, 3) uint8 image to (height, width) without preserving aspect ratio."""
    if image.shape[:2] == (height, width):
        return image
    import torch
    import torch.nn.functional as F

    resized = F.interpolate(
        torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1)[None].float(),
        (height, width),
        mode='bilinear',
        antialias=True,
    )
    return resized[0].permute(1, 2, 0).round().clamp(0, 255).byte().numpy()


class ReplayPolicy:
    """Replay a recorded episode as an N-arm absolute-pose chunk source (`inference serve --replay`).

    Starts only once all configured arms are within `START_RADIUS` of the recording's first pose.
    """

    START_RADIUS = 0.10  # m
    n_obs_steps = 1
    type = 'replay'
    features = ['observation.state']

    def __init__(self, episode, arms, fps, chunk_size, clock=None):
        import time

        from adapter.labels import load_measured

        self.arms = tuple(arms)
        self.grippers = False
        episodes = load_measured(episode, self.arms, fps, lead=0)
        self.actions = np.concatenate([np.c_[episodes[a].target_p, episodes[a].target_q] for a in self.arms], axis=1)
        self.fps, self.chunk_size, self.clock = float(fps), int(chunk_size), clock or time.monotonic
        self.started = None

    def __len__(self):
        return len(self.actions)

    @property
    def start(self):
        """{arm: position} of the recording's first step."""
        return {arm: self.actions[0, 7 * i : 7 * i + 3] for i, arm in enumerate(self.arms)}

    def reset(self):
        self.started = None

    def state(self, tcp_p, tcp_q, gripper, joints):
        return np.concatenate([np.r_[tcp_p[a], tcp_q[a], joints[a]] for a in self.arms]).astype(np.float32)

    def __call__(self, observation, prev=None, history=()):
        if self.started is None:
            state = np.asarray(observation['observation.state'])
            off = [
                float(np.linalg.norm(state[14 * i : 14 * i + 3] - self.actions[0, 7 * i : 7 * i + 3]))
                for i in range(len(self.arms))
            ]
            if max(off) > self.START_RADIUS:
                distances = ' / '.join(f'{d * 100:.0f}' for d in off)
                names = ' / '.join(self.arms)
                raise ValueError(
                    f'arms {distances} cm ({names}) from the recording start; '
                    f'guide them within {self.START_RADIUS * 100:.0f} cm'
                )
            self.started = self.clock()
        step = int(round((self.clock() - self.started) * self.fps))
        k = np.minimum(np.arange(step, step + self.chunk_size), len(self.actions) - 1)
        return self.actions[k].copy()


def model_dir(model, revision=None):
    """Return local checkpoint directory for `model` (local path or Hugging Face Hub repo)."""
    if Path(model).is_dir():
        return Path(model)
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(model, revision=revision))


def model_file(model, name, revision=None):
    """Return path to `name` inside `model`, or None if absent."""
    if Path(model).is_dir():
        path = Path(model) / name
    else:
        from huggingface_hub import hf_hub_download

        try:
            path = Path(hf_hub_download(model, name, revision=revision))
        except Exception:
            return None
    return path if path.exists() else None


def model_config(model, revision=None):
    """Load checkpoint config.json plus optional actions.json under ACTIONS_KEY without loading weights."""
    if Path(model).is_dir():
        config = json.loads((Path(model) / 'config.json').read_text())
    else:
        from huggingface_hub import hf_hub_download

        config = json.loads(Path(hf_hub_download(model, 'config.json', revision=revision)).read_text())
    actions = model_file(model, 'actions.json', revision)
    if actions is not None:
        config[ACTIONS_KEY] = json.loads(actions.read_text())
    return config


def pose_layout(config):
    """Return the pose6d Layout of a relative6d checkpoint, or None if not relative6d."""
    from adapter.pose6d import RELATIVE, Layout

    actions = config.get(ACTIONS_KEY, {})
    return Layout.of(actions['state_names']) if actions.get('actions') == RELATIVE else None


def policy_layout(config):
    """Validate and return the pose6d Layout for a relative6d checkpoint (1 or 2 arms)."""
    poses = pose_layout(config)
    if poses is None:
        raise ValueError('checkpoint must be trained with relative6d actions (missing actions.json)')
    if not 1 <= len(poses.arms) <= 2 or not set(poses.arms) <= {'left', 'right'}:
        raise ValueError(f'relative6d checkpoint arms must be left, right, or both; got {poses.arms}')
    return poses


def train_config(model, revision=None):
    """Load checkpoint train_config.json, or None if absent."""
    path = model_file(model, 'train_config.json', revision)
    return json.loads(path.read_text()) if path is not None else None


def trained_lead(model, revision=None):
    """Return the training dataset name if its labels already lead the TCP (`_lead<N>ms`), else None."""
    import re

    train = train_config(model, revision)
    name = train and train['dataset']['repo_id']
    return name if name and re.search(r'_lead\d+ms', name) else None


def trained_tasks(model, revision=None):
    """Return task prompt strings the checkpoint was trained on, or () if unknown."""
    trained_on = model_file(model, 'trained_on.json', revision)
    if trained_on is not None:
        return tuple(json.loads(trained_on.read_text())['tasks'])
    train = train_config(model, revision)
    if not train:
        return ()
    import pandas as pd
    from huggingface_hub import hf_hub_download

    dataset = train['dataset']
    try:
        path = hf_hub_download(
            dataset['repo_id'], 'meta/tasks.parquet', repo_type='dataset', revision=dataset.get('revision')
        )
    except Exception:
        return ()
    return tuple(pd.read_parquet(path).index)


def chunk_length(config):
    """Number of action steps returned per chunk (`chunk_size` or `n_action_steps`)."""
    return config.get('chunk_size') or config['n_action_steps']


def load_config(path):
    """Load PreTrainedConfig from `path`, ignoring fields unknown to the installed LeRobot version."""
    import dataclasses
    import tempfile
    import warnings

    import lerobot.policies  # noqa: F401  registers LeRobot policy types
    from lerobot.configs.policies import PreTrainedConfig

    config = json.loads((path / 'config.json').read_text())
    known = {f.name for f in dataclasses.fields(PreTrainedConfig.get_choice_class(config['type']))} | {'type'}
    extra = {k: config.pop(k) for k in list(config) if k not in known}
    if not extra:
        return PreTrainedConfig.from_pretrained(path)
    if ignored := {k: v for k, v in extra.items() if v is not None}:
        warnings.warn(f'{path}: this LeRobot ignores {ignored}')
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / 'config.json').write_text(json.dumps(config))
        return PreTrainedConfig.from_pretrained(tmp)


def record_encoding(encoder, sink):
    """Wrap `encoder.encode` so each call saves its first item as float32 numpy on `sink.z`."""
    original = encoder.encode

    def encode(batch):
        out = original(batch)
        sink.z = out[0].float().cpu().numpy()
        return out

    encoder.encode = encode


class LeRobotPolicy:
    """Wrapper around LeRobot policies (Multi-Task DiT, SmolVLA) for N-arm relative-6D inference."""

    def __init__(self, model, device, task='', revision=None, overrides=None):
        import torch
        from lerobot.policies import get_policy_class, make_pre_post_processors
        from lerobot.processor import NormalizerProcessorStep

        path = model_dir(model, revision)
        cfg = load_config(path)
        config = model_config(path)
        self.poses = policy_layout(config)
        self.arms = self.poses.arms
        self.grippers = self.poses.gripper
        cfg.device, cfg.pretrained_path = device, path
        for key, value in (overrides or {}).items():
            setattr(cfg, key, value)
        cameras = {tuple(f.shape) for k, f in cfg.input_features.items() if k.startswith('observation.images.')}
        pads = getattr(cfg, 'image_resize_pad', False)
        self.resize = getattr(cfg, 'image_resize_shape', None) if len(cameras) > 1 and not pads else None
        if self.resize:
            for key, feature in cfg.input_features.items():
                if key.startswith('observation.images.'):
                    feature.shape = (feature.shape[0], *self.resize)
        self.policy = get_policy_class(cfg.type).from_pretrained(path, config=cfg)
        self.policy.to(device).eval()
        self.z = None
        if cfg.type == 'multi_task_dit':
            record_encoding(self.policy.observation_encoder, self)

        if (path / 'policy_preprocessor.json').exists():
            pre_overrides = {'device_processor': {'device': device}}
            if (path / 'tokenizer').is_dir():
                pre_overrides['tokenizer_processor'] = {'tokenizer_name': str(path / 'tokenizer')}
            self.pre, self.post = make_pre_post_processors(
                cfg, pretrained_path=path, preprocessor_overrides=pre_overrides
            )
        else:
            stats = json.loads((path / 'normalization_stats.json').read_text())
            stats = {
                k: {s: np.asarray(v, dtype=np.float32) for s, v in st.items() if v is not None}
                for k, st in stats.items()
            }
            self.pre, self.post = make_pre_post_processors(cfg, dataset_stats=stats)
        self.normalizer = next((s for s in self.pre.steps if isinstance(s, NormalizerProcessorStep)), None)
        self.torch, self.device, self.task = torch, torch.device(device), task
        self.type, self.chunk_size = cfg.type, chunk_length(vars(cfg))
        self.n_obs_steps = cfg.n_obs_steps if cfg.type in OBS_HISTORY else 1
        self.features = list(cfg.input_features)
        self.state_size = cfg.input_features['observation.state'].shape[0]
        self.image_shapes = {
            k: tuple(f.shape[1:]) for k, f in cfg.input_features.items() if k.startswith('observation.images.')
        }
        self._zero_gripper = False

    def reset(self):
        self.policy.reset()
        self.pre.reset()
        self.post.reset()

    def _inpainted(self, batch, known, weights):
        """Sample a DiT chunk with its first len(weights) steps inpainted toward `known`."""
        from lerobot.processor import TransitionKey, create_transition

        from inference import inpaint

        policy, torch = self.policy, self.torch
        if self.type != 'multi_task_dit' or not hasattr(policy.objective, 'noise_scheduler'):
            raise ValueError(f'inpainting is for diffusion MultiTask DiT checkpoints, not {self.type}')
        for k in batch:
            if k in policy._queues:
                batch[k] = torch.stack(list(policy._queues[k]), dim=1)
        start = policy.config.n_obs_steps - 1
        known = torch.as_tensor(np.asarray(known), dtype=torch.float32, device=self.device)
        known = self.normalizer(create_transition(action=known))[TransitionKey.ACTION]
        known = torch.cat([known[:1].expand(start, -1), known])
        weights = np.r_[np.full(start, weights[0]), weights]
        conditioning = policy.observation_encoder.encode(batch)
        x = inpaint.sample(policy.objective, policy.noise_predictor, conditioning, known, weights)
        return x[:, start : start + policy.config.n_action_steps]

    def state(self, tcp_p, tcp_q, gripper, joints):
        """Build 6D observation.state for `self.poses` from per-arm TCP poses, grippers, and joints."""
        from adapter.pose6d import Layout, to_current

        if self._zero_gripper and self.grippers:
            gripper = {a: 0.0 for a in self.arms}
        stored = Layout(self.poses.arms, self.poses.gripper, legacy=True)
        grip = (lambda a: [gripper[a]]) if self.poses.gripper else (lambda a: [])
        row = np.concatenate([np.r_[tcp_p[a], tcp_q[a], grip(a), joints[a]] for a in self.poses.arms])
        return to_current(stored, state=row)[0].astype(np.float32)

    def _batch(self, observation, history=()):
        """Preprocess `observation` (and `history` for multi-step policies) for inference."""
        from lerobot.policies.utils import populate_queues, prepare_observation_for_inference

        def preprocess(obs):
            return self.pre(
                prepare_observation_for_inference(
                    {
                        k: (stretch if self.resize else letterbox)(obs[k], *self.image_shapes[k])
                        if k in self.image_shapes
                        else obs[k]
                        for k in self.features
                    },
                    self.device,
                    self.task,
                )
            )

        if self.type not in OBS_HISTORY:
            return preprocess(observation)
        self.policy.reset()
        for obs in [*history[-(self.n_obs_steps - 1) :], observation]:
            batch = self.policy._prepare_batch({k: v for k, v in preprocess(obs).items() if k != 'action'})
            self.policy._queues = populate_queues(self.policy._queues, batch)
        return batch

    def encode(self, observation, history=()):
        """Return the MultiTask DiT observation encoding without sampling a chunk."""
        if self.type != 'multi_task_dit':
            raise ValueError(f'encode is for MultiTask DiT checkpoints, not {self.type}')
        with self.torch.inference_mode():
            batch = self._batch(observation, history)
            for k in batch:
                if k in self.policy._queues:
                    batch[k] = self.torch.stack(list(self.policy._queues[k]), dim=1)
            return self.policy.observation_encoder.encode(batch)

    def __call__(self, observation, prev=None, history=()):
        """Predict an absolute quaternion action chunk from `observation`.

        `prev`: optional `(known (P, A) absolute quaternion rows, weights (P,))` for DiT inpainting.
        """
        from adapter.pose6d import absolute, from_quaternion_rows, message_layout, quaternion_rows, relative

        current = np.asarray(observation['observation.state'], dtype=float)
        if prev is not None:
            prev = (relative(self.poses, from_quaternion_rows(self.poses, prev[0]), current), prev[1])

        with self.torch.inference_mode():
            batch = self._batch(observation, history)
            if prev is not None:
                actions = self._inpainted(batch, *prev)
            else:
                actions = self.policy.predict_action_chunk(batch)
            actions = self.post(actions)[0].float().cpu().numpy().astype(np.float64)

        actions = quaternion_rows(self.poses, absolute(self.poses, actions, current))
        if self._zero_gripper and self.grippers:
            sent = message_layout(True, self.arms)
            actions[:, [sent.action_gripper(i) for i in range(len(self.arms))]] = 0.0
        return actions
