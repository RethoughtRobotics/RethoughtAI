"""ReplaySampler: python -m pytest tests/test_training_replay_sampler.py"""

import pytest
import torch

from training.replay_sampler import ReplaySampler

NEW, OLD = list(range(100)), list(range(1000, 1900))


def batches(sampler):
    out = list(sampler)
    return [out[i : i + sampler.batch_size] for i in range(0, len(out), sampler.batch_size)]


def test_every_batch_holds_the_new_share():
    s = ReplaySampler(NEW, OLD, replay=0.75, passes=10, batch_size=96, generator=torch.Generator().manual_seed(0))
    for b in batches(s):
        assert sum(i < 1000 for i in b) == 24 and len(b) == 96


def test_passes_set_the_length_and_each_new_frame_is_seen_once_per_pass():
    s = ReplaySampler(NEW, OLD, replay=0.75, passes=12, batch_size=96, generator=torch.Generator().manual_seed(0))
    assert s.steps == 50 and len(s) == 50 * 96 and s.passes == 12
    counts = torch.bincount(torch.tensor([i for i in s if i < 1000]), minlength=100)
    assert counts.min() == counts.max() == 12


def test_a_fractional_last_pass_rounds_up():
    s = ReplaySampler(NEW, OLD, replay=0.5, passes=1, batch_size=64)
    assert s.steps == 4 and s.passes == 1.28


def test_no_replay_is_plain_shuffled_passes():
    s = ReplaySampler(NEW, [], replay=0.0, passes=2, batch_size=10)
    assert sorted(s) == sorted(NEW * 2)


def test_a_dataloader_batch_is_one_sampler_batch():
    data = torch.arange(2000)
    s = ReplaySampler(NEW, OLD, replay=0.9, passes=1, batch_size=20)
    for b in torch.utils.data.DataLoader(data, batch_size=20, sampler=s, drop_last=True):
        assert int((b < 1000).sum()) == 2


@pytest.mark.parametrize('kwargs', [dict(replay=1.0), dict(replay=0.5, old=[]), dict(passes=0)])
def test_bad_arguments_are_refused(kwargs):
    args = dict(new=NEW, old=OLD, replay=0.5, passes=1, batch_size=8) | kwargs
    with pytest.raises(ValueError):
        ReplaySampler(**args)
