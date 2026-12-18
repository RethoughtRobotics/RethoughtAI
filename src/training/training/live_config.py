"""Strict configuration dataclass for live continual-correction training runs."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import yaml

# Keys that belong only to offline batch training and are rejected in a live config.
OFFLINE_ONLY_KEYS = frozenset({'steps', 'val_episodes', 'decay_at', 'val_freq'})


@dataclass(frozen=True)
class LiveConfig:
    """Validated settings for a live training run. Unknown or offline-only keys raise ``ValueError``."""

    root: str = './sessions/live'
    serve_config: str = 'configs/baxter.yaml'
    trainer_on: str = 'default'
    trainer_gpu: int = 0
    policy_type: str = 'multi_task_dit'
    vision_encoder: str = 'dinov3'
    vision_model: str = 'facebook/dinov3-vits16plus-pretrain-lvd1689m'
    image_size: int = 160
    n_obs_steps: int = 1
    n_action_steps: int = 20
    batch_size: int = 96
    lr: float = 1.0e-4
    vision_lr_multiplier: float = 0.1
    replay: float = 0.9
    passes: int = 10
    warmup_steps: int = 500
    decay_frac: float = 0.1
    decay_shape: str = 'linear'
    save_freq: int = 500
    num_workers: int = 12
    compile: bool = True
    min_norm_episodes: int = 1
    seed: int = 0

    def __post_init__(self) -> None:
        if not 0.0 <= self.replay < 1.0:
            raise ValueError(f'replay must be in [0, 1), got {self.replay}')
        if self.passes <= 0 or self.batch_size <= 0:
            raise ValueError('passes and batch_size must be positive')
        if self.decay_shape not in ('linear', '1-sqrt'):
            raise ValueError(f"decay_shape must be 'linear' or '1-sqrt', got {self.decay_shape!r}")
        if self.min_norm_episodes <= 0:
            raise ValueError('min_norm_episodes must be positive')

    @classmethod
    def from_dict(cls, data: dict) -> LiveConfig:
        allowed = {f.name for f in fields(cls)}
        unknown = set(data) - allowed
        offline = unknown & OFFLINE_ONLY_KEYS
        if offline:
            raise ValueError(f'Offline-only keys are not allowed in LiveConfig: {sorted(offline)}')
        if unknown:
            raise ValueError(f'Unknown keys in LiveConfig: {sorted(unknown)}')
        return cls(**data)

    @classmethod
    def from_yaml(cls, path: str | Path) -> LiveConfig:
        data = yaml.safe_load(Path(path).read_text()) or {}
        return cls.from_dict(data)

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2) + '\n')

    @classmethod
    def from_json(cls, path: str | Path) -> LiveConfig:
        return cls.from_dict(json.loads(Path(path).read_text()))
