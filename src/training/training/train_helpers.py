"""Dataset wrappers, samplers, policy/optimizer builders, checkpoint saving, and evaluation."""

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from lerobot.policies.multi_task_dit.configuration_multi_task_dit import MultiTaskDiTConfig
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig

from adapter.pose6d import RELATIVE

from .compute_stats import compute_stats

STATS_CACHE = Path(os.environ.get('XDG_CACHE_HOME', Path.home() / '.cache')) / 'rethought_ai' / 'stats'
logger = logging.getLogger(__name__)


def _json_stats_to_tensors(stats: dict, device: torch.device) -> dict:
    """Convert {key: {mean, std, min, max: list}} -> the same with Tensors (None entries dropped)."""
    out = {}
    for key, s in stats.items():
        if s.get('mean') is None:
            continue
        out[key] = {
            name: torch.tensor(s[name], dtype=torch.float32, device=device)
            for name in ('mean', 'std', 'min', 'max')
            if s.get(name) is not None
        }
    return out


DEFAULT_CHUNK_SIZE = {'smolvla': 50, 'multi_task_dit': 32}
FPS = 25


def build_policy_config(policy_type: str, chunk_size: int):
    if policy_type == 'smolvla':
        return SmolVLAConfig(
            input_features=None,
            output_features=None,
            n_obs_steps=1,
            chunk_size=chunk_size,
            n_action_steps=chunk_size,
            vlm_model_name='HuggingFaceTB/SmolVLM2-500M-Video-Instruct',
            load_vlm_weights=True,
            freeze_vision_encoder=True,
            train_expert_only=True,
            train_state_proj=True,
            resize_imgs_with_padding=(512, 512),
            max_state_dim=32,
            max_action_dim=32,
            normalization_mapping={
                'VISUAL': 'IDENTITY',
                'STATE': 'MEAN_STD',
                'ACTION': 'MEAN_STD',
            },
            optimizer_lr=1e-4,
            scheduler_warmup_steps=1000,
            scheduler_decay_steps=30000,
        )
    elif policy_type == 'multi_task_dit':
        # Settings follow docs/source/multi_task_dit.mdx (diffusion, DDPM, 100 train timesteps),
        # with the small-dataset transformer size (< 100 episodes: 4 layers).
        return MultiTaskDiTConfig(
            input_features=None,
            output_features=None,
            n_obs_steps=2,
            horizon=chunk_size,  # 32 steps = 1.28 s at 25 fps
            n_action_steps=min(24, chunk_size),
            objective='diffusion',
            noise_scheduler_type='DDPM',
            num_train_timesteps=100,
            num_inference_steps=10,  # docs: faster inference; changeable at deploy time
            num_layers=4,
            hidden_dim=512,
            num_heads=8,
            # Cameras must share one size when stacked.
            # Resize to 240 then random-crop 224 (center crop at inference) for mild augmentation.
            image_resize_shape=(240, 240),
            image_crop_shape=(224, 224),
            image_crop_is_random=True,
        )
    else:
        raise ValueError(f'Unknown policy_type: {policy_type}')


class CorrectionFrames(torch.utils.data.Dataset):
    """Frames of another recording made to look like the training dataset's: each camera resized
    (aspect not kept, as the training frames were made from the cameras) to the training dataset's
    shape, and the features the training dataset lacks (and their padding flags) dropped, so the two
    can share a batch."""

    def __init__(self, dataset, image_shapes: dict, extra: set, human_steps: bool = False):
        """`human_steps`: the loss counts only on the chunk steps a person drove (`intervention` loaded at the
        action offsets), through the padding mask, so a chunk that runs past the hand-back learns nothing from
        the policy's own actions after it."""
        self.dataset, self.image_shapes, self.human_steps = dataset, image_shapes, human_steps
        self.drop = set(extra) | {f'{k}_is_pad' for k in extra}
        self.meta = dataset.meta

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int) -> dict:
        raw = self.dataset[idx]
        sample = {k: v for k, v in raw.items() if k not in self.drop}
        if self.human_steps:
            human = torch.as_tensor(intervention_mask(raw['intervention']))
            sample['action_is_pad'] = raw['action_is_pad'].bool() | ~human
        for k, (h, w) in self.image_shapes.items():
            sample[k] = resize_frames(sample[k], h, w)
        return sample


def image_shape(text: str) -> tuple[int, int]:
    """(h, w) from "SIDE" (a square) or "HxW"."""
    parts = [int(x) for x in str(text).lower().split('x')]
    if len(parts) not in (1, 2) or min(parts) <= 0:
        raise ValueError(f'image size {text!r}: SIDE or HxW')
    return (parts[0], parts[-1])


def resize_frames(x: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """Frames (..., c, H, W) resized to (h, w) the way the policy's ResizeWithPad resizes (bilinear, antialiased),
    keeping uint8 frames uint8."""
    from torch.nn import functional as F

    if tuple(x.shape[-2:]) == (h, w):
        return x
    flat = x.reshape(-1, *x.shape[-3:]).float()
    flat = F.interpolate(flat, size=(h, w), mode='bilinear', antialias=True, align_corners=False)
    if x.dtype == torch.uint8:
        flat = flat.round().clamp(0, 255).to(torch.uint8)
    return flat.reshape(*x.shape[:-2], h, w)


class FitFrames(torch.utils.data.Dataset):
    """Each camera scaled in the DataLoader workers to fit `size` with its aspect ratio kept: the resize half of
    the policy's ResizeWithPad, whose own resize then leaves the frames unchanged and only pads them.

    Augmentation and the copy to the GPU then handle only the pixels the encoder sees, not the cameras' full
    frames. The frames differ from the policy's own resize only by uint8 rounding (at most half a grey level)."""

    def __init__(self, dataset, cameras: list[str], size: tuple[int, int]):
        self.dataset, self.cameras, self.size = dataset, list(cameras), tuple(size)

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int) -> dict:
        sample = self.dataset[idx]
        th, tw = self.size
        for k in self.cameras:
            h, w = sample[k].shape[-2:]
            scale = min(th / h, tw / w)
            sample[k] = resize_frames(sample[k], max(1, round(h * scale)), max(1, round(w * scale)))
        return sample


class FullChunks(torch.utils.data.Dataset):
    """The dataset with every chunk step in the loss (action_is_pad all False), as training without the padding
    mask treats it; used beside CorrectionFrames(human_steps=True), which turns the mask on for the batch."""

    def __init__(self, dataset):
        self.dataset, self.meta = dataset, dataset.meta

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int) -> dict:
        sample = self.dataset[idx]
        sample['action_is_pad'] = torch.zeros_like(sample['action_is_pad'])
        return sample


def split_by_episode(indices: list[int], episode_of, episodes) -> tuple[list[int], list[int]]:
    """`indices` split into those in `episodes` (by `episode_of`, frame index to episode) and the rest, in order."""
    chosen = set(int(e) for e in episodes)
    picked = [i for i in indices if int(episode_of[i]) in chosen]
    return picked, [i for i in indices if int(episode_of[i]) not in chosen]


def share_weight(share: float, n_base: int, n_extra: int) -> float:
    """MixedSampler weight that makes the extra frames `share` of each pass: share = w e / (b + w e)."""
    return share * n_base / ((1 - share) * n_extra)


class MixedSampler(torch.utils.data.Sampler):
    """The training frames once and the correction frames `weight` times per pass, shuffled anew each
    pass. `extra` indexes the concatenated dataset (already offset past the training frames). A fractional
    weight adds that fraction of the correction frames, drawn anew each pass without replacement, so the
    correction share of a pass is extra * weight / (base + extra * weight) for any weight > 0."""

    def __init__(self, base: list[int], extra: list[int], weight: float, seed: int = 42):
        whole = int(weight)
        self.indices = list(base) + list(extra) * whole
        self.extra, self.part = list(extra), round((weight - whole) * len(extra))
        self.seed, self.epoch = seed, 0

    def __len__(self) -> int:
        return len(self.indices) + self.part

    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed + self.epoch)
        self.epoch += 1
        indices = self.indices
        if self.part:
            indices = indices + [
                self.extra[i] for i in torch.randperm(len(self.extra), generator=g)[: self.part].tolist()
            ]
        for i in torch.randperm(len(indices), generator=g).tolist():
            yield indices[i]


def frames_before_interventions(intervention, episode, n_before: int) -> np.ndarray:
    """Mask of the policy's own frames in the `n_before` frames before each intervention starts, per episode.

    These are the moments the operator judged wrong enough to take over, so in a correction rollout they are
    the mistakes being corrected (Sirius, Liu et al. 2023, and RaC, Hu et al. 2025, leave them out of the
    imitation loss). Intervention frames themselves are never masked.
    """
    held = np.asarray(intervention, dtype=float).reshape(-1) > 0.5
    episode = np.asarray(episode).reshape(-1)
    mask = np.zeros(len(held), dtype=bool)
    starts = [i for i in range(len(held)) if held[i] and (i == 0 or not held[i - 1] or episode[i - 1] != episode[i])]
    for s in starts:
        j = s - 1
        while j >= 0 and j >= s - n_before and episode[j] == episode[s] and not held[j]:
            mask[j] = True
            j -= 1
    return mask


def intervention_mask(intervention) -> np.ndarray:
    """Mask of the frames a person drove (intervention 1). A correction rollout is mostly the policy's own frames,
    and imitating those teaches back the behaviour being corrected; training on the intervention frames alone is
    HG-DAgger's aggregation rule (Kelly et al. 2019)."""
    return np.asarray(intervention, dtype=float).reshape(-1) > 0.5


def load_or_compute_stats(
    stats_path: Path,
    repo_id: str,
    dataset_dir: Path | None,
    video_backend: str,
    chunk_size: int,
    action_start: int = 0,
    episodes=None,
    actions: str = 'tcp_relative',
) -> dict:
    if stats_path.exists():
        logger.info(f'Loading cached stats from {stats_path}')
        with open(stats_path) as f:
            return json.load(f)
    logger.info('No cached stats found: computing from training split (this takes a few minutes)...')
    return compute_stats(repo_id, dataset_dir, stats_path, video_backend, chunk_size, action_start, episodes, actions)


def load_optimizer_state(optimizer: torch.optim.Optimizer, state: dict) -> None:
    """`optimizer.load_state_dict(state)`, keeping this optimizer's kernels (fused, foreach).

    load_state_dict restores each param group's saved options, implementation flags included, and places each
    parameter's `step` where the saved kernel kept it: on the CPU for foreach, beside the parameter for fused. A
    state saved by a foreach AdamW would otherwise turn a fused one back to foreach, and switching only the flag
    back leaves `step` on the CPU, which the fused kernel refuses.
    """
    kernels = [{k: g[k] for k in ('fused', 'foreach') if k in g} for g in optimizer.param_groups]
    optimizer.load_state_dict(state)
    for group, flags in zip(optimizer.param_groups, kernels, strict=True):
        group.update(flags)
        if group.get('fused'):
            for p in group['params']:
                st = optimizer.state.get(p, {})
                if torch.is_tensor(st.get('step')):
                    st['step'] = st['step'].to(device=p.device, dtype=torch.float32)


def build_optimizer(policy_type: str, policy: torch.nn.Module, steps: int):
    if policy_type == 'multi_task_dit':
        # The policy's own presets: AdamW + cosine schedule (DiT: CLIP vision encoder at 0.1x LR).
        cfg = policy.config
        optimizer = torch.optim.AdamW(
            policy.get_optim_params(),
            lr=cfg.optimizer_lr,
            betas=cfg.optimizer_betas,
            eps=cfg.optimizer_eps,
            weight_decay=cfg.optimizer_weight_decay,
            fused=next(policy.parameters()).is_cuda,
        )
        scheduler = cfg.get_scheduler_preset().build(optimizer, num_training_steps=steps)
        return optimizer, scheduler
    optimizer = torch.optim.AdamW(
        policy.parameters(),
        lr=1e-4,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=1e-10,
    )
    from torch.optim.lr_scheduler import CosineAnnealingLR

    scheduler = CosineAnnealingLR(optimizer, T_max=steps, eta_min=2.5e-6)
    return optimizer, scheduler


def training_record(step: int, seconds: float, device: torch.device) -> dict:
    """training.json: the steps to a saved model and the wall time they took, from the first training step."""
    return {
        'steps': step,
        'train_seconds': round(seconds, 1),
        'train_minutes': round(seconds / 60, 1),
        'steps_per_second': round(step / seconds, 2) if seconds > 0 else None,
        'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else device.type,
        'saved': datetime.now(timezone.utc).isoformat(timespec='seconds'),
    }


def save_ckpt(
    policy,
    optimizer,
    scheduler,
    step: int,
    output_dir: Path,
    stats: dict,
    plain=None,
    actions: str = RELATIVE,
    trained_on: dict | None = None,
    training: dict | None = None,
    state_names: list[str] | None = None,
) -> Path:
    ckpt_dir = output_dir / 'checkpoints' / f'{step:06d}'
    model_dir = ckpt_dir / 'pretrained_model'
    model_dir.mkdir(parents=True, exist_ok=True)
    policy.save_pretrained(model_dir)

    with open(model_dir / 'normalization_stats.json', 'w') as f:
        json.dump(stats, f, indent=2)
    if actions != 'tcp_relative':
        with open(model_dir / 'actions.json', 'w') as f:
            json.dump({'actions': actions, **({'state_names': list(state_names)} if state_names else {})}, f)

    if trained_on is not None:
        # The datasets and their task prompts: a language-conditioned policy only knows these exact strings.
        with open(model_dir / 'trained_on.json', 'w') as f:
            json.dump(trained_on, f, indent=2)

    if training is not None:
        # How long training took to reach this model, on what: it travels with the model, whatever launched the run.
        with open(model_dir / 'training.json', 'w') as f:
            json.dump(training, f, indent=2)

    # Save optimizer state
    torch.save(optimizer.state_dict(), ckpt_dir / 'optimizer.pt')
    if scheduler is not None:
        torch.save(scheduler.state_dict(), ckpt_dir / 'scheduler.pt')

    torch.save({'step': step}, ckpt_dir / 'training_step.pt')
    logger.info(f'Checkpoint saved to {ckpt_dir}')
    return ckpt_dir


@torch.no_grad()
def evaluate(model, policy, dataloader, preprocessor, device, use_autocast: bool) -> dict:
    """Mean loss (and loss components) over held-out episodes in eval mode with a fixed RNG seed."""
    policy.eval()
    totals: dict[str, float] = {}
    n = 0
    with torch.random.fork_rng(devices=[device] if device.type == 'cuda' else []):
        torch.manual_seed(0)
        for batch in dataloader:
            for k in list(batch.keys()):
                if 'image' in k and batch[k].dtype == torch.uint8:
                    batch[k] = batch[k].to(device, non_blocking=True).to(torch.float32) / 255.0
            batch = preprocessor(batch)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=use_autocast):
                loss, output_dict = model(batch)
            bs = len(batch['action'])
            totals['loss'] = totals.get('loss', 0.0) + loss.item() * bs
            if isinstance(output_dict, dict):
                for k, v in output_dict.items():
                    if isinstance(v, (int, float)):
                        totals[k] = totals.get(k, 0.0) + v * bs
            n += bs
    policy.train()
    return {k: v / max(n, 1) for k, v in totals.items()}
