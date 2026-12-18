"""Robot observation and action specification for building and compiling policies without a template dataset."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch


@dataclass(frozen=True)
class RobotSpec:
    """Immutable shape contract for a robot's cameras, state, actions, and control rate.

    Attributes:
        cameras: Mapping from LeRobot image key (e.g. ``observation.images.left``) to ``(C, H, W)``.
        state_dim: Dimensionality of ``observation.state``.
        action_dim: Dimensionality of ``action``.
        chunk_size: Number of action steps per predicted chunk.
        fps: Control frequency in Hz.
        state_names: Optional per-dimension state labels.
        action_names: Optional per-dimension action labels.
    """

    cameras: dict[str, tuple[int, int, int]]
    state_dim: int
    action_dim: int
    chunk_size: int
    fps: float
    state_names: tuple[str, ...] = ()
    action_names: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.state_dim <= 0 or self.action_dim <= 0 or self.chunk_size <= 0 or self.fps <= 0:
            raise ValueError('state_dim, action_dim, chunk_size, and fps must be positive')
        for key, shape in self.cameras.items():
            if len(shape) != 3 or any(d <= 0 for d in shape):
                raise ValueError(f'Camera {key!r} must have positive (C, H, W) shape, got {shape}')

    def features(self) -> tuple[dict[str, dict], dict[str, dict]]:
        """Return ``(input_features, output_features)`` dicts matching LeRobot's feature schema."""
        inputs: dict[str, dict] = {
            'observation.state': {'type': 'STATE', 'shape': [self.state_dim]},
        }
        for key, shape in self.cameras.items():
            inputs[key] = {'type': 'VISUAL', 'shape': list(shape)}
        outputs: dict[str, dict] = {
            'action': {'type': 'ACTION', 'shape': [self.action_dim]},
        }
        return inputs, outputs

    def example_batch(
        self,
        batch_size: int = 1,
        n_obs_steps: int = 1,
        device: str | torch.device = 'cpu',
    ) -> dict[str, torch.Tensor]:
        """Build a zero-filled batch matching this spec for model init and ``torch.compile`` warmup."""
        obs_prefix = (batch_size, n_obs_steps) if n_obs_steps > 1 else (batch_size,)
        batch: dict[str, torch.Tensor] = {
            'observation.state': torch.zeros((*obs_prefix, self.state_dim), dtype=torch.float32, device=device),
            'action': torch.zeros((batch_size, self.chunk_size, self.action_dim), dtype=torch.float32, device=device),
            'action_is_pad': torch.zeros((batch_size, self.chunk_size), dtype=torch.bool, device=device),
        }
        for key, shape in self.cameras.items():
            batch[key] = torch.zeros((*obs_prefix, *shape), dtype=torch.float32, device=device)
        return batch

    def assert_matches(self, other: RobotSpec) -> None:
        """Raise ``ValueError`` if ``other`` differs in cameras, dims, chunk size, or fps."""
        if (
            self.cameras != other.cameras
            or self.state_dim != other.state_dim
            or self.action_dim != other.action_dim
            or self.chunk_size != other.chunk_size
            or self.fps != other.fps
        ):
            raise ValueError(f'RobotSpec mismatch: existing={self}, incoming={other}')

    def to_dict(self) -> dict:
        return {
            'cameras': {k: list(v) for k, v in self.cameras.items()},
            'state_dim': self.state_dim,
            'action_dim': self.action_dim,
            'chunk_size': self.chunk_size,
            'fps': self.fps,
            'state_names': list(self.state_names),
            'action_names': list(self.action_names),
        }

    @classmethod
    def from_dict(cls, data: dict) -> RobotSpec:
        return cls(
            cameras={k: tuple(int(x) for x in v) for k, v in data['cameras'].items()},
            state_dim=int(data['state_dim']),
            action_dim=int(data['action_dim']),
            chunk_size=int(data['chunk_size']),
            fps=float(data['fps']),
            state_names=tuple(data.get('state_names', ())),
            action_names=tuple(data.get('action_names', ())),
        )

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + '\n')

    @classmethod
    def from_json(cls, path: str | Path) -> RobotSpec:
        return cls.from_dict(json.loads(Path(path).read_text()))
