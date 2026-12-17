"""Policies for the runtime: callables from an observation to an action chunk (adapter.labels)."""

import json
from pathlib import Path

import numpy as np

# Policies whose predict_action_chunk reads the last n_obs_steps observations from queues that only
# select_action fills: LeRobotPolicy fills them itself from the observations it is given.
OBS_HISTORY = {'multi_task_dit'}


def raw_state(tcp_p, tcp_q, gripper, joints):
    """The dataset's 15-D state as exported (lerobot_export): TCP position, quaternion [x y z w],
    gripper, 7 joints. The quaternion takes the sign with qy >= 0, as every recorded frame has it (the
    gripper points down: qy 0.87 .. 1 in BlueCupToContainer)."""
    q = np.asarray(tcp_q, dtype=np.float64)
    return np.concatenate([tcp_p, -q if q[1] < 0 else q, [gripper], joints]).astype(np.float32)


def letterbox(image, height, width):
    """(H, W, 3) uint8 image scaled to fit (height, width), keeping its aspect, centred on black: how
    BlueCupToContainer's 224 x 224 frames were made from the cameras' (mean error 0.006 against them).
    An image already at (height, width), the checkpoints trained at camera resolution, is unchanged."""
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
    """(H, W, 3) uint8 image resized to (height, width), aspect not kept, as a policy with an
    `image_resize_shape` resizes its cameras' frames."""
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
    """A recorded episode played back as a policy: at step t, the chunk labelled at step t of the
    recording, ignoring the observation. Everything around it (anchoring on the live TCP, chunk
    execution, the teleop) is what a trained policy runs through, so a replay that reproduces the
    demonstration tests all of it.

    A teleop recording's labels are its goals (load_episode); a kinesthetic one's, the measured TCP
    at the same step (load_measured, lead 0), as the kinesthetic datasets are exported. `absolute`:
    the labels are absolute goals made relative to the live TCP, as an absolute-goal checkpoint's
    chunks are (LeRobotPolicy), so the arm is drawn back onto the demonstration; otherwise they are
    relative to the recorded TCP, as a relative checkpoint's."""

    def __init__(self, episode, arm, fps, chunk_size, absolute=False):
        from adapter.labels import NoTeleopGoal, load_episode, load_measured

        try:
            self.episode = load_episode(episode, arm, fps)
        except NoTeleopGoal:
            self.episode = load_measured(episode, (arm,), fps, lead=0)[arm]
        self.chunk_size, self.absolute = chunk_size, bool(absolute)

    @property
    def start(self):
        """The demonstration's first TCP pose (position, quaternion): relative actions reproduce it only
        from where it began. None for absolute goals, which start where the arm is, as a policy does."""
        return None if self.absolute else (self.episode.tcp_p[0], self.episode.tcp_q[0])

    def __len__(self):
        return len(self.episode)

    def __call__(self, observation):
        from adapter.labels import chunk_actions, relative_actions

        step = observation['step']
        if not self.absolute:
            return chunk_actions(self.episode, step, self.chunk_size)
        from scipy.spatial.transform import Rotation

        k = np.minimum(np.arange(step, step + self.chunk_size), len(self.episode) - 1)
        e = self.episode
        tcp = (np.asarray(observation['tcp_position']), np.asarray(observation['tcp_orientation']))
        return relative_actions(e.target_p[k], Rotation.from_quat(e.target_q[k]), e.trigger[k], *tcp)


class BimanualReplayPolicy:
    """A two-arm kinesthetic recording played back as a bimanual absolute-pose checkpoint, served in the
    network's place (`inference serve --replay`): each call returns the recording's chunk from the step
    as long after the first call (since a reset) as the recording had run, as raw absolute
    [left p3, q4, right p3, q4] goals (load_measured, lead 0, as the kinesthetic datasets are exported).
    The chunk topic, merge, runtime and teleops after it are the ones a policy runs through.

    It starts only from where the recording starts: a first call with either arm further than
    START_RADIUS from the recording's first pose raises, so BimanualPolicyNode holds and tries again."""

    START_RADIUS = 0.10  # m

    bimanual, absolute, rtc, n_obs_steps, type = True, True, None, 1, 'replay'
    features = ['observation.state']

    def __init__(self, episode, fps, chunk_size, clock=None):
        import time

        from adapter.labels import load_measured

        episodes = load_measured(episode, ('left', 'right'), fps, lead=0)
        self.actions = np.concatenate(
            [np.c_[episodes[a].target_p, episodes[a].target_q] for a in ('left', 'right')], axis=1
        )
        self.fps, self.chunk_size, self.clock = float(fps), int(chunk_size), clock or time.monotonic
        self.started = None

    def __len__(self):
        return len(self.actions)

    @property
    def start(self):
        """{arm: position} of the recording's first step."""
        return {'left': self.actions[0, 0:3], 'right': self.actions[0, 7:10]}

    def reset(self):
        self.started = None

    def state(self, tcp_p, tcp_q, gripper, joints):
        return np.concatenate([np.r_[tcp_p[a], tcp_q[a], joints[a]] for a in ('left', 'right')]).astype(np.float32)

    def __call__(self, observation, prev=None, history=()):
        if self.started is None:
            state = np.asarray(observation['observation.state'])
            off = [np.linalg.norm(state[s : s + 3] - self.actions[0, a : a + 3]) for s, a in ((0, 0), (14, 7))]
            if max(off) > self.START_RADIUS:
                raise ValueError(
                    f'arms {off[0] * 100:.0f} / {off[1] * 100:.0f} cm (left / right) from the recording start; '
                    f'guide them within {self.START_RADIUS * 100:.0f} cm'
                )
            self.started = self.clock()
        step = int(round((self.clock() - self.started) * self.fps))
        k = np.minimum(np.arange(step, step + self.chunk_size), len(self.actions) - 1)
        return self.actions[k].copy()


ACTIONS_KEY = 'rethought.actions'  # where model_config keeps a checkpoint's actions.json


def model_dir(model, revision=None):
    """Local checkpoint directory: `model` itself or its Hub download."""
    if Path(model).is_dir():
        return Path(model)
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(model, revision=revision))


def model_config(model, revision=None):
    """The checkpoint's config.json, without loading the weights, with its actions.json (the representation it was
    trained on, train.save_ckpt) under ACTIONS_KEY when it has one."""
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
    """The pose6d Layout of a relative6d checkpoint (model_config), from the state names it was trained on; None
    for the earlier representations."""
    from adapter.pose6d import RELATIVE, Layout

    actions = config.get(ACTIONS_KEY, {})
    return Layout.of(actions['state_names']) if actions.get('actions') == RELATIVE else None


def model_file(model, name, revision=None):
    """The checkpoint's file `name` (a local directory or a Hub repo at the revision), or None if it has none."""
    if Path(model).is_dir():
        path = Path(model) / name
    else:
        from huggingface_hub import hf_hub_download

        try:
            path = Path(hf_hub_download(model, name, revision=revision))
        except Exception:
            return None
    return path if path.exists() else None


def train_config(model, revision=None):
    """The checkpoint's train_config.json, or None if it has none."""
    path = model_file(model, 'train_config.json', revision)
    return json.loads(path.read_text()) if path is not None else None


def trained_lead(model, revision=None):
    """The training dataset's name if its labels already lead the TCP (an export's `_lead<N>ms`
    variant, e.g. BlueCupRedContainer_kin_lead640ms), else None: a run-time lead would add to it."""
    import re

    train = train_config(model, revision)
    name = train and train['dataset']['repo_id']
    return name if name and re.search(r'_lead\d+ms', name) else None


def trained_tasks(model, revision=None):
    """The task prompts the checkpoint was trained on, or () if unknown: its trained_on.json (the cup
    task's train.py), else those of its train_config.json's dataset at the revision. Language-conditioned
    policies (SmolVLA, MultiTask DiT) only know these exact strings."""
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
    except Exception:  # offline and not cached, or an older dataset format
        return ()
    return tuple(pd.read_parquet(path).index)


def chunk_length(config):
    """Actions in a chunk the policy returns (config.json as a dict): `chunk_size` (ACT, SmolVLA), or
    `n_action_steps` for a policy that plans `horizon` steps and returns the first ones (VITA)."""
    return config.get('chunk_size') or config['n_action_steps']


def action_layout(config):
    """Validate the state/action contract before loading weights or starting a runtime. A two-arm relative6d
    checkpoint serves as 'bimanual_absolute': LeRobotPolicy converts to and from absolute quaternion poses."""
    poses = pose_layout(config)
    if poses is not None:
        if len(poses.arms) != 2:
            raise ValueError(f'relative6d serving is for two arms; this checkpoint has {poses.arms}')
        return 'bimanual_absolute'
    layout = (
        config['input_features']['observation.state']['shape'][0],
        config['output_features']['action']['shape'][0],
    )
    if layout == (17, 7):
        return 'relative'
    if layout[1] == 7 and 1 <= layout[0] < 17:
        # A state ablation: a subset of the 17-D state, named by the checkpoint's state_dims.json
        # (state_dims checks it); actions as in the full layout.
        return 'relative'
    if layout == (15, 8):
        return 'absolute'
    if layout in bimanual_quaternion_sizes():
        return 'bimanual_absolute'
    raise ValueError(
        f'state/action dims {layout}, expected (17, 7), (n<17, 7), (15, 8), a two-arm quaternion layout '
        f'{sorted(bimanual_quaternion_sizes())} or a relative6d checkpoint'
    )


def bimanual_quaternion_sizes():
    """{(state, action) size: grippers} of the two-arm quaternion checkpoints (adapter.pose6d.message_layout)."""
    from adapter.pose6d import message_layout

    return {(message_layout(g).state_size, message_layout(g).action_size): g for g in (False, True)}


def bimanual_grippers(config):
    """True for a two-arm checkpoint with grippers: state [pose 7, gripper, joints 7] and action [goal 7, gripper] per
    arm, the gripper 0 open .. 1 closed (adapt lerobot --gripper); False for the pose-only layout."""
    poses = pose_layout(config)
    if poses is not None:
        return poses.gripper
    return bimanual_quaternion_sizes().get(
        (config['input_features']['observation.state']['shape'][0], config['output_features']['action']['shape'][0]),
        False,
    )


def state_dims(path, config):
    """For a relative checkpoint, the indices into the 17-D model state it was trained on (written by
    rethought_lerobot's train.py --state_dims as state_dims.json), or None for the full 17."""
    n = config['input_features']['observation.state']['shape'][0]
    file = Path(path) / 'state_dims.json'
    if not file.exists():
        if n != 17:
            raise ValueError(f'{n}-D state without state_dims.json: cannot tell which of the 17 dims it sees')
        return None
    spec = json.loads(file.read_text())
    dims = [int(d) for d in spec['dims']]
    if spec.get('of') != 17 or len(dims) != n or len(set(dims)) != n or not all(0 <= d < 17 for d in dims):
        raise ValueError(f'state_dims.json {spec} does not match a {n}-D state cut from the 17-D one')
    return dims


def load_config(path):
    """The checkpoint's PreTrainedConfig, without the fields this LeRobot doesn't have (a checkpoint
    saved by a newer LeRobot, e.g. `dtype`). A dropped field that isn't null is warned about."""
    import dataclasses
    import tempfile
    import warnings

    import lerobot.policies  # noqa: F401  registers this LeRobot's own policy types
    from lerobot.configs.policies import PreTrainedConfig

    # Registers the "vita" policy type, unless this LeRobot ships its own (the rethought lerobot fork does):
    # draccus refuses a second class under one name.
    if 'vita' not in PreTrainedConfig.get_known_choices():
        import inference.vita  # noqa: F401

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


def check_adapter(policy_type, adapter):
    """An adapter this policy type loads: any on VITA, a LoRA or nudge one on the Multi-Task DiT."""
    from inference import lora

    kind = lora.meta(adapter).get('kind')
    if policy_type == 'vita' or (policy_type == 'multi_task_dit' and kind in (None, 'nudge')):
        return
    raise ValueError(f'{adapter}: a {kind or "LoRA"} adapter is for VITA checkpoints, not {policy_type}')


def record_encoding(encoder, sink):
    """Wrap `encoder.encode` so each call also keeps its first item, as float32 numpy, in `sink.z`."""
    original = encoder.encode

    def encode(batch):
        out = original(batch)
        sink.z = out[0].float().cpu().numpy()
        return out

    encoder.encode = encode


class LeRobotPolicy:
    """Any LeRobot policy (ACT, SmolVLA, ...) through LeRobot's own loading and processors.

    Observation: `observation.images.<key>` (H, W, 3) uint8 RGB and `observation.state` (`state()`).
    Returns the unnormalized (chunk_size, 7) chunk, relative to the TCP (labels.chunk_actions). Without
    LeRobot processor files, normalizes with the checkpoint's normalization_stats.json.

    Layouts, told apart by the checkpoint's feature shapes:
      17-D state, 7-D actions   trained with training/TRAINING.md's transform (ACT, SmolVLA, VITA, MultiTask DiT)
            15-D state, 8-D actions   trained on the dataset as exported (GR00T, kinesthetic VITA): absolute goals
                                [x y z qx qy qz qw trigger] out, made relative to the TCP observed
                28-D state, 14-D actions  raw bimanual pose-only export: absolute left/right poses stay
                30-D state, 16-D actions  the same with each arm's gripper (0 open .. 1 closed) after its pose
                                  absolute for BimanualPolicyNode; no gripper or relative conversion

    With `rtc` (RTCConfig fields): `prev`, the unexecuted actions of the current chunk, is inpainted
    over the first `delay` steps (Real-Time Chunking).
    With `adapter` (a lora.save directory), VITA runs with that LoRA adapter at `alpha` (0: the base
    exactly), on the flow net or the modules its adapter.json names as root; with a weights adapter
    (lora.save_weights: ttt update's full, flow, flow_last), its weights blended with the base's by
    `alpha` (0 the base, 1 the tuned weights exactly); with a head adapter (lora.save_head: ttt update's
    residual, latent_offset), the head's output scaled by `alpha`. A Multi-Task DiT takes a LoRA
    adapter on its denoiser (ttt update on a DiT base).
    With `explore` (inference.explore.Explorer's sigma, seed, noise and record), VITA plans from a seeded
    offset of its latent, its flow optionally stochastic, every plan optionally recorded (plan S7).
    """

    def __init__(
        self,
        model,
        device,
        task='',
        rtc=None,
        revision=None,
        overrides=None,
        adapter=None,
        alpha=1.0,
        explore=None,
    ):
        import torch
        from lerobot.policies import get_policy_class, make_pre_post_processors
        from lerobot.processor import NormalizerProcessorStep

        path = model_dir(model, revision)
        cfg = load_config(path)
        config = model_config(path)
        layout = action_layout(config)
        self.poses = pose_layout(config)  # relative6d: the conversions are adapter.pose6d's
        self.bimanual = layout == 'bimanual_absolute'
        self.grippers = self.bimanual and bimanual_grippers(config)
        self.absolute = layout in ('absolute', 'bimanual_absolute')
        self.state_dims = state_dims(path, config) if layout == 'relative' else None
        if self.absolute and rtc:
            raise ValueError(
                f'{cfg.type} predicts absolute goals; RTC continues TCP-relative chunks: '
                'leave `rtc` out of its inference settings'
            )
        cfg.device, cfg.pretrained_path = device, path
        if cfg.type == 'groot' and device == 'cpu':  # its bf16 autocast mixes dtypes on the CPU
            cfg.use_bf16, cfg.model_params_fp32 = False, True
        for key, value in (overrides or {}).items():  # e.g. num_steps: fewer flow steps, less latency
            setattr(cfg, key, value)
        # Cameras of different shapes, which a policy resizes to one itself (MultiTask DiT's
        # image_resize_shape, by a newer LeRobot): this one requires them equal, so they get that shape
        # here, stretched as the policy would. Equal shapes keep their letterbox (BlueCupToContainer).
        # A checkpoint trained with image_resize_pad (aspect kept, padded after normalization) gets its
        # frames at camera size: the policy pads them itself, as in training; a stretch here would show it
        # shapes it never saw.
        cameras = {tuple(f.shape) for k, f in cfg.input_features.items() if k.startswith('observation.images.')}
        pads = getattr(cfg, 'image_resize_pad', False)
        self.resize = getattr(cfg, 'image_resize_shape', None) if len(cameras) > 1 and not pads else None
        if self.resize:
            for key, feature in cfg.input_features.items():
                if key.startswith('observation.images.'):
                    feature.shape = (feature.shape[0], *self.resize)
        self.policy = get_policy_class(cfg.type).from_pretrained(path, config=cfg)
        if rtc:
            from lerobot.policies.rtc.configuration_rtc import RTCConfig
            from lerobot.rollout.inference.rtc import supports_rtc_inference

            if not supports_rtc_inference(self.policy):
                raise ValueError(f'{cfg.type} does not support RTC: leave `rtc` out of its inference settings')
            from lerobot.configs import RTCAttentionSchedule

            rtc = dict(rtc)
            if 'prefix_attention_schedule' in rtc:
                rtc['prefix_attention_schedule'] = RTCAttentionSchedule[rtc['prefix_attention_schedule'].upper()]
            self.policy.config.rtc_config = RTCConfig(**rtc)
            self.policy.init_rtc_processor()
        self.policy.to(device).eval()
        self.z = None  # MultiTask DiT: the observation encoding of the last plan (its denoiser's conditioning)
        if cfg.type == 'multi_task_dit':
            record_encoding(self.policy.observation_encoder, self)
        self.nudge = None  # inference.nudge.Nudge with a nudge adapter
        if adapter:
            from inference import lora

            check_adapter(cfg.type, adapter)
            if lora.meta(adapter).get('kind') == 'nudge':
                from inference.nudge import Nudge

                self.nudge = Nudge(adapter, self.policy, path, alpha)
            else:
                lora.load_policy(self.policy, adapter, alpha)
        self.explorer = None
        if explore:
            from inference.explore import Explorer

            if cfg.type != 'vita':
                raise ValueError(f'exploration is in a VITA latent, not {cfg.type}')
            self.explorer = Explorer(self.policy.vita, **explore)

        if (path / 'policy_preprocessor.json').exists():
            overrides = {'device_processor': {'device': device}}
            if (path / 'tokenizer').is_dir():  # saved with the checkpoint, named relative to it
                overrides['tokenizer_processor'] = {'tokenizer_name': str(path / 'tokenizer')}
            self.pre, self.post = make_pre_post_processors(cfg, pretrained_path=path, preprocessor_overrides=overrides)
        else:
            stats = json.loads((path / 'normalization_stats.json').read_text())
            stats = {
                k: {s: np.asarray(v, dtype=np.float32) for s, v in st.items() if v is not None}
                for k, st in stats.items()
            }
            self.pre, self.post = make_pre_post_processors(cfg, dataset_stats=stats)
        # for RTC; GR00T normalizes inside its own packing step
        self.normalizer = next((s for s in self.pre.steps if isinstance(s, NormalizerProcessorStep)), None)
        # Per arm, the mean of the training states' quaternions: every training frame lies on its side, so the
        # runtime gives each TCP quaternion that sign (bimanual_policy_node).
        self.quaternion_reference = None
        stats = (self.normalizer.stats or {}).get('observation.state', {}) if self.normalizer is not None else {}
        if self.bimanual and self.poses is None and stats.get('mean') is not None:
            from adapter.pose6d import message_layout

            mean = torch.as_tensor(stats['mean']).detach().cpu().double().numpy()
            stored = message_layout(self.grippers)
            self.quaternion_reference = {
                arm: mean[stored.state_pose(i)][3:] for i, arm in enumerate(stored.arms)
            }  # each arm's quaternion, after its position
        self.torch, self.device, self.task, self.rtc = torch, torch.device(device), task, rtc
        self.type, self.chunk_size = cfg.type, chunk_length(vars(cfg))
        self.n_obs_steps = cfg.n_obs_steps if cfg.type in OBS_HISTORY else 1
        self.features = list(cfg.input_features)
        self.state_size = cfg.input_features['observation.state'].shape[0]  # what state() must return: the model's
        self.image_shapes = {
            k: tuple(f.shape[1:]) for k, f in cfg.input_features.items() if k.startswith('observation.images.')
        }
        self._zero_gripper = False

    def reset(self):
        self.policy.reset()
        self.pre.reset()
        self.post.reset()

    def _inpainted(self, batch, known, weights):
        """The DiT's predict_action_chunk with its first len(weights) actions inpainted toward `known`.
        The sample's steps before the first action (its older observations) take the first known value."""
        from lerobot.processor import TransitionKey, create_transition

        from inference import inpaint

        policy, torch = self.policy, self.torch
        if self.type != 'multi_task_dit' or not hasattr(policy.objective, 'noise_scheduler'):
            raise ValueError(f'inpainting is for diffusion MultiTask DiT checkpoints, not {self.type}')
        for k in batch:  # as predict_action_chunk: the observation history from the queues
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
        """observation.state for this checkpoint's layout."""
        if self._zero_gripper:
            gripper = {'left': 0.0, 'right': 0.0} if getattr(self, 'grippers', False) else 0.0
        if getattr(self, 'poses', None) is not None:
            from adapter.pose6d import Layout, to_current

            stored = Layout(self.poses.arms, self.poses.gripper, legacy=True)
            grip = (lambda a: [gripper[a]]) if self.poses.gripper else (lambda a: [])
            row = np.concatenate([np.r_[tcp_p[a], tcp_q[a], grip(a), joints[a]] for a in self.poses.arms])
            return to_current(stored, state=row)[0].astype(np.float32)
        if getattr(self, 'bimanual', False):
            # Dataset order is [left pose, left joints, right pose, right joints], with grippers [pose, gripper,
            # joints] per arm (`gripper`: {arm: 0 open .. 1 closed}). Signs are made continuous at TCP reception,
            # not forced to qy >= 0.
            if getattr(self, 'grippers', False):
                return np.concatenate([
                    np.r_[tcp_p[a], tcp_q[a], gripper[a], joints[a]] for a in ('left', 'right')
                ]).astype(np.float32)
            return np.concatenate([np.r_[tcp_p[a], tcp_q[a], joints[a]] for a in ('left', 'right')]).astype(np.float32)
        if self.absolute:
            return raw_state(tcp_p, tcp_q, gripper, joints)
        from adapter.labels import model_state

        state = model_state(tcp_p, tcp_q, gripper, joints)
        dims = getattr(self, 'state_dims', None)
        return state if dims is None else state[dims]

    def _batch(self, observation, history=()):
        """The model's input for `observation` (and, for a policy that sees past steps, its `history`
        in the policy's queues), preprocessed as LeRobot's select_action does."""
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
        self.policy.reset()  # its queues hold exactly these observations
        for obs in [*history[-(self.n_obs_steps - 1) :], observation]:
            # cameras stacked, as the queue holds them; no `action` (None here), as select_action
            batch = self.policy._prepare_batch({k: v for k, v in preprocess(obs).items() if k != 'action'})
            self.policy._queues = populate_queues(self.policy._queues, batch)
        return batch

    def encode(self, observation, history=()):
        """The MultiTask DiT's observation encoding (its denoiser's conditioning) for `observation`, as
        __call__ computes it before sampling a plan, without sampling one."""
        if self.type != 'multi_task_dit':
            raise ValueError(f'encode is for MultiTask DiT checkpoints, not {self.type}')
        torch = self.torch
        with torch.inference_mode():
            batch = self._batch(observation, history)
            for k in batch:  # as predict_action_chunk: the observation history from the queues
                if k in self.policy._queues:
                    batch[k] = torch.stack(list(self.policy._queues[k]), dim=1)
            return self.policy.observation_encoder.encode(batch)

    def __call__(self, observation, delay=0, prev=None, tcp=None, history=()):
        """`tcp` (position, quaternion), the TCP observed: absolute goals are made relative to it.
        `history`: for a policy that sees past steps (n_obs_steps), the observations one step apart
        before this one, oldest first; fewer repeat the oldest given, as LeRobot starts an episode.
        `prev` with a diffusion MultiTask DiT and no `rtc`: (known (P, action_dim) unnormalized,
        weights (P,)) for the chunk's first P steps, inpainted as it is denoised (inpaint.py)."""
        from lerobot.processor import TransitionKey, create_transition

        if self.absolute and not getattr(self, 'bimanual', False) and tcp is None:
            raise ValueError(f'{self.type} predicts absolute goals: pass the TCP observed')
        torch = self.torch
        poses = getattr(self, 'poses', None)
        if poses is not None:
            from adapter.pose6d import absolute, from_quaternion_rows, quaternion_rows, relative

            current = np.asarray(observation['observation.state'], dtype=float)
            if prev is not None:  # the plan to continue, absolute quaternion poses, as the model's relative actions
                prev = (relative(poses, from_quaternion_rows(poses, prev[0]), current), prev[1])

        # RTC guidance needs gradients, which inference_mode forbids
        with torch.no_grad() if self.rtc else torch.inference_mode():
            batch = self._batch(observation, history)
            kwargs = {}
            if self.rtc:
                if prev is not None:  # normalized, padded to the horizon, as LeRobot's RTC engine does
                    prev = torch.as_tensor(prev, dtype=torch.float32, device=self.device)
                    prev = self.normalizer(create_transition(action=prev))[TransitionKey.ACTION]
                    horizon = self.policy.config.rtc_config.execution_horizon
                    pad = torch.zeros((horizon, prev.shape[-1]), device=self.device)
                    pad[: min(horizon, len(prev))] = prev[:horizon]
                    prev = pad
                kwargs = {'inference_delay': delay, 'prev_chunk_left_over': prev}
            if prev is not None and not self.rtc:
                actions = self._inpainted(batch, *prev)
            else:
                actions = self.policy.predict_action_chunk(batch, **kwargs)
            actions = self.post(actions)[0].float().cpu().numpy().astype(np.float64)
        if poses is not None:  # absolute quaternion poses, as every server and runtime takes plans
            actions = quaternion_rows(poses, absolute(poses, actions, current))
        if self._zero_gripper and getattr(self, 'grippers', False):
            from adapter.pose6d import message_layout

            sent = message_layout(True)  # the actions as returned: absolute quaternion poses
            actions[:, [sent.action_gripper(i) for i in range(len(sent.arms))]] = 0.0
        elif self._zero_gripper and not getattr(self, 'bimanual', False) and actions.shape[-1] > 6:
            actions[:, 6] = 0.0  # one arm: the trigger (a two-arm pose-only action's column 6 is the left qw)
        if self.absolute and not getattr(self, 'bimanual', False):
            from scipy.spatial.transform import Rotation

            from adapter.labels import relative_actions

            actions = relative_actions(actions[:, :3], Rotation.from_quat(actions[:, 3:7]), actions[:, 7], *tcp)
        if self.nudge is not None:
            actions = self.nudge(actions, observation.get('observation.state'))
        return actions
