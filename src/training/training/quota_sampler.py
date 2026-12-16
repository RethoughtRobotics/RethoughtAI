"""Batches for a trainer that keeps running while new data arrives.

The continuous form of ReplaySampler's rule: every frame added is owed `passes` draws, and every batch holds
round((1 - replay) * batch_size) owed draws and the rest replayed, drawn uniformly from every frame trained so far
(added frames included). Owed draws are taken pass by pass, each pass shuffled; the last owed draws of a quota fill
the rest of their batch with replay. An iteration ends when nothing is owed, so the trainer pauses rather than
overfit the data it has; a later add() and a new iteration carry on. Use it as a DataLoader's batch_sampler.

decay(n) queues n batches of the same mix whose new part is drawn from the frames added since the last decay
(a decay branch continues the data mix it decays from), taken by the next iteration after the owed ones.
"""

import collections

import torch


class QuotaSampler(torch.utils.data.Sampler[list[int]]):
    def __init__(self, old, replay, batch_size, generator=None):
        if not 0 <= replay < 1:
            raise ValueError(f'replay must be in [0, 1), got {replay}')
        if batch_size <= 0:
            raise ValueError('batch_size must be > 0')
        self.old = torch.as_tensor(list(old), dtype=torch.long)
        self.batch_size, self.generator = batch_size, generator
        self.per_batch = max(1, round((1 - replay) * batch_size))
        self._owed = collections.deque()  # tensors of owed draws, one shuffled pass each, oldest first
        self._recent = torch.empty(0, dtype=torch.long)  # frames added since the last decay
        self._decay = 0

    @property
    def owed(self):
        """Draws still owed to the frames added."""
        return sum(len(t) for t in self._owed)

    def add(self, frames, passes):
        """Owe each of `frames` `passes` draws, and replay them from now on."""
        frames = torch.as_tensor(list(frames), dtype=torch.long)
        if not len(frames) or passes <= 0:
            raise ValueError('need frames and passes > 0')
        whole, part = divmod(passes, 1)
        for share in [1.0] * int(whole) + ([part] if part else []):  # a fractional pass draws that share of frames
            order = frames[torch.randperm(len(frames), generator=self.generator)]
            self._owed.append(order[: max(1, round(share * len(frames)))])
        self.old = torch.cat([self.old, frames])
        self._recent = torch.cat([self._recent, frames])

    def revisit(self):
        """Owe one more shuffled pass over every frame trained so far, and count it as new for the next decay."""
        if not len(self.old):
            raise ValueError('nothing to revisit')
        self._owed.append(self.old[torch.randperm(len(self.old), generator=self.generator)])
        self._recent = self.old.clone()

    def decay(self, n):
        """Queue n decay batches: new draws from the frames added since the last decay, the rest replay."""
        if not len(self._recent):
            raise ValueError('nothing added since the last decay')
        self._decay = n

    def state_dict(self):
        """Everything owed and replayed, and the generator's state, to carry the sampler across a restart."""
        state = dict(old=self.old, owed=list(self._owed), recent=self._recent, decay=self._decay)
        return {**state, 'generator': self.generator.get_state() if self.generator is not None else None}

    def load_state_dict(self, state):
        self.old, self._owed = state['old'], collections.deque(state['owed'])
        self._recent, self._decay = state['recent'], state['decay']
        if self.generator is not None and state['generator'] is not None:
            self.generator.set_state(state['generator'])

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

    def _batch(self, new):
        g = self.generator
        old = self.old[torch.randint(len(self.old), (self.batch_size - len(new),), generator=g)]
        batch = torch.cat([new, old])
        return batch[torch.randperm(len(batch), generator=g)].tolist()

    def __iter__(self):
        while self._owed:
            yield self._batch(self._take(self.per_batch))
        while self._decay:
            self._decay -= 1
            if not self._decay:
                recent, self._recent = self._recent, torch.empty(0, dtype=torch.long)
            else:
                recent = self._recent
            yield self._batch(recent[torch.randint(len(recent), (self.per_batch,), generator=self.generator)])
