"""Fixed min-max state and action normalizer with range floor protection for continual learning."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


@dataclass(frozen=True)
class FeatureStats:
    """Per-dimension min/max/mean/std statistics for a 1-D vector feature."""

    min: np.ndarray
    max: np.ndarray
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, values: np.ndarray, range_floor: float = 1e-2) -> FeatureStats:
        """Compute statistics over ``(N, D)`` array, enforcing a minimum ``max - min`` span."""
        arr = np.asarray(values, dtype=np.float32)
        if arr.ndim != 2 or len(arr) == 0:
            raise ValueError(f'Expected non-empty 2-D array (N, D), got shape {arr.shape}')
        lo = arr.min(axis=0)
        hi = arr.max(axis=0)
        mean = arr.mean(axis=0)
        std = np.maximum(arr.std(axis=0), range_floor * 0.5)
        span = hi - lo
        narrow = span < range_floor
        if np.any(narrow):
            mid = 0.5 * (lo + hi)
            lo = np.where(narrow, mid - 0.5 * range_floor, lo)
            hi = np.where(narrow, mid + 0.5 * range_floor, hi)
        return cls(
            min=lo.astype(np.float32),
            max=hi.astype(np.float32),
            mean=mean.astype(np.float32),
            std=std.astype(np.float32),
        )

    def to_dict(self) -> dict[str, list[float]]:
        return {
            'min': self.min.tolist(),
            'max': self.max.tolist(),
            'mean': self.mean.tolist(),
            'std': self.std.tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, list[float]]) -> FeatureStats:
        return cls(
            min=np.asarray(data['min'], dtype=np.float32),
            max=np.asarray(data['max'], dtype=np.float32),
            mean=np.asarray(data['mean'], dtype=np.float32),
            std=np.asarray(data['std'], dtype=np.float32),
        )


class Normalizer:
    """Fixed min-max normalizer mapping ``[min, max]`` onto ``[-1, 1]`` for state and action tensors.

    Statistics are computed once from the first N human demonstrations and kept fixed across
    continual-correction rounds so model weights remain aligned with input/output scaling.
    """

    def __init__(self, state: FeatureStats, action: FeatureStats) -> None:
        self.state = state
        self.action = action

    @classmethod
    def fit(cls, states: np.ndarray, actions: np.ndarray, range_floor: float = 1e-2) -> Normalizer:
        """Fit state and action statistics from ``(N, D_s)`` and ``(N, D_a)`` arrays."""
        return cls(
            state=FeatureStats.fit(states, range_floor=range_floor),
            action=FeatureStats.fit(actions, range_floor=range_floor),
        )

    @staticmethod
    def _to_unit(x: torch.Tensor, stats: FeatureStats) -> torch.Tensor:
        lo = torch.as_tensor(stats.min, dtype=x.dtype, device=x.device)
        hi = torch.as_tensor(stats.max, dtype=x.dtype, device=x.device)
        return 2.0 * (x - lo) / (hi - lo) - 1.0

    @staticmethod
    def _from_unit(x: torch.Tensor, stats: FeatureStats) -> torch.Tensor:
        lo = torch.as_tensor(stats.min, dtype=x.dtype, device=x.device)
        hi = torch.as_tensor(stats.max, dtype=x.dtype, device=x.device)
        return 0.5 * (x + 1.0) * (hi - lo) + lo

    def normalize_state(self, state: torch.Tensor) -> torch.Tensor:
        return self._to_unit(state, self.state)

    def normalize_action(self, action: torch.Tensor) -> torch.Tensor:
        return self._to_unit(action, self.action)

    def unnormalize_action(self, action: torch.Tensor) -> torch.Tensor:
        return self._from_unit(action, self.action)

    def to_dict(self) -> dict[str, dict[str, list[float]]]:
        return {
            'observation.state': self.state.to_dict(),
            'action': self.action.to_dict(),
        }

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + '\n')

    @classmethod
    def from_json(cls, path: str | Path) -> Normalizer:
        data = json.loads(Path(path).read_text())
        return cls(
            state=FeatureStats.from_dict(data['observation.state']),
            action=FeatureStats.from_dict(data['action']),
        )
