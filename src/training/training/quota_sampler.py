"""Batches for a trainer that keeps running while new data arrives.

The continuous form of ReplaySampler's rule: every frame added is owed `passes` draws, and every batch holds
round((1 - replay) * batch_size) owed draws and the rest replayed, drawn uniformly from every frame trained so far
(added frames included). Owed draws are taken pass by pass, each pass shuffled. With nothing owed the iterator
waits, so the trainer pauses rather than overfit the data it has; the last owed draws of a quota fill the rest of
their batch with replay. Use it as a DataLoader's batch_sampler: the loader iterates it in the main process, so
add() from another thread reaches the next batch, and close() ends the iteration.
"""

import collections
import threading

import torch


class QuotaSampler(torch.utils.data.Sampler[list[int]]):
    def __init__(self, old, replay, batch_size, generator=None):
        if not 0 <= replay < 1:
            raise ValueError(f'replay must be in [0, 1), got {replay}')
        if replay > 0 and not len(old):
            raise ValueError('replay > 0 needs old indices')
        if batch_size <= 0:
            raise ValueError('batch_size must be > 0')
        self.old = torch.as_tensor(list(old), dtype=torch.long)
        self.batch_size, self.generator = batch_size, generator
        self.per_batch = max(1, round((1 - replay) * batch_size))
        self._owed = collections.deque()  # tensors of owed draws, one shuffled pass each, oldest first
        self._ready = threading.Condition()
        self._closed = False

    @property
    def owed(self):
        """Draws still owed to the frames added."""
        with self._ready:
            return sum(len(t) for t in self._owed)

    def add(self, frames, passes):
        """Owe each of `frames` `passes` draws, and replay them from now on."""
        frames = torch.as_tensor(list(frames), dtype=torch.long)
        if not len(frames) or passes <= 0:
            raise ValueError('need frames and passes > 0')
        with self._ready:
            for _ in range(passes):
                self._owed.append(frames[torch.randperm(len(frames), generator=self.generator)])
            self.old = torch.cat([self.old, frames])
            self._ready.notify_all()

    def close(self):
        with self._ready:
            self._closed = True
            self._ready.notify_all()

    def _take(self, n):
        taken = []
        while n and self._owed:
            head = self._owed[0]
            taken.append(head[:n])
            n -= len(taken[-1])
            if len(head) > len(taken[-1]):
                self._owed[0] = head[len(taken[-1]) :]
            else:
                self._owed.popleft()
        return torch.cat(taken)

    def __iter__(self):
        g = self.generator
        while True:
            with self._ready:
                self._ready.wait_for(lambda: self._closed or self._owed)
                if self._closed:
                    return
                new = self._take(self.per_batch)
                n_old = self.batch_size - len(new)
                old = self.old[torch.randint(len(self.old), (n_old,), generator=g)]
            batch = torch.cat([new, old])
            yield batch[torch.randperm(len(batch), generator=g)].tolist()
