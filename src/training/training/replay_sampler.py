"""Batch sampler mixing shuffled passes of new frames with uniform replay of old frames."""

import math

import torch


class ReplaySampler(torch.utils.data.Sampler[int]):
    def __init__(self, new, old, replay, passes, batch_size, generator=None):
        if not 0 <= replay < 1:
            raise ValueError(f'replay must be in [0, 1), got {replay}')
        if replay > 0 and not len(old):
            raise ValueError('replay > 0 needs old indices')
        if not len(new) or passes <= 0 or batch_size <= 0:
            raise ValueError('need new indices, passes > 0 and batch_size > 0')
        self.new, self.old = torch.as_tensor(list(new)), torch.as_tensor(list(old))
        self.batch_size = batch_size
        self.per_batch = max(1, round((1 - replay) * batch_size))
        self.steps = math.ceil(passes * len(self.new) / self.per_batch)
        self.generator = generator

    @property
    def passes(self):
        """Passes over the new data the run makes (at least the requested number)."""
        return self.steps * self.per_batch / len(self.new)

    def __len__(self):
        return self.steps * self.batch_size

    def __iter__(self):
        g = self.generator
        need = self.steps * self.per_batch
        rounds = math.ceil(need / len(self.new))
        new = torch.cat([self.new[torch.randperm(len(self.new), generator=g)] for _ in range(rounds)])[:need]
        n_old = self.batch_size - self.per_batch
        old = self.old[torch.randint(len(self.old), (self.steps * n_old,), generator=g)] if n_old else self.new[:0]
        for step in range(self.steps):
            batch = torch.cat([
                new[step * self.per_batch : (step + 1) * self.per_batch],
                old[step * n_old : (step + 1) * n_old],
            ])
            yield from batch[torch.randperm(len(batch), generator=g)].tolist()
