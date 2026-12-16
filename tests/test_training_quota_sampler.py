import collections

import pytest
import torch

from training.quota_sampler import QuotaSampler


def take(sampler, n):
    it = iter(sampler)
    return [next(it) for _ in range(n)]


def test_each_added_frame_is_drawn_its_passes_and_batches_hold_the_new_share():
    s = QuotaSampler(old=range(1000), replay=0.9, batch_size=100, generator=torch.Generator().manual_seed(0))
    new = list(range(1000, 1050))
    s.add(new, passes=10)
    batches = take(s, 50)  # 500 owed draws at 10 a batch
    assert all(len(b) == 100 for b in batches)
    counts = collections.Counter(i for b in batches for i in b if i >= 1000)
    # the quota, plus the few replay draws that land on new frames once they are in the replay pool
    assert all(counts[i] >= 10 for i in new)
    assert sum(counts.values()) < 500 + 50 * 90 * 0.06
    assert s.owed == 0


def test_passes_come_in_order_every_frame_once_per_pass():
    s = QuotaSampler(old=[], replay=0.0, batch_size=6, generator=torch.Generator().manual_seed(1))
    s.add(range(100, 112), passes=2)
    first, second, third, fourth = take(s, 4)
    assert sorted(first + second) == list(range(100, 112))  # pass one, each frame once
    assert sorted(third + fourth) == list(range(100, 112))  # then pass two


def test_the_last_owed_draws_fill_their_batch_with_replay():
    s = QuotaSampler(old=range(50), replay=0.5, batch_size=10)
    s.add([100, 101, 102], passes=1)
    (batch,) = take(s, 1)
    assert len(batch) == 10 and {i for i in batch if i >= 100} == {100, 101, 102}  # replay may redraw one


def test_an_iteration_ends_when_nothing_is_owed_and_a_new_one_carries_on():
    s = QuotaSampler(old=range(50), replay=0.9, batch_size=10)
    assert list(s) == []  # nothing owed: the trainer pauses
    s.add([100], passes=1)
    (batch,) = list(s)
    assert 100 in batch and s.owed == 0
    assert list(s) == []


def test_decay_batches_draw_their_new_part_from_the_frames_since_the_last_decay():
    s = QuotaSampler(old=range(50), replay=0.5, batch_size=10, generator=torch.Generator().manual_seed(3))
    s.add([100, 101], passes=1)
    list(s)
    s.decay(4)
    decay = list(s)
    assert len(decay) == 4 and all(sum(i >= 100 for i in b) >= 5 for b in decay)
    with pytest.raises(ValueError):
        s.decay(1)  # nothing added since


def test_fractional_passes_draw_that_share_of_a_last_pass():
    s = QuotaSampler(old=range(5), replay=0.0, batch_size=4)
    s.add(range(100, 120), passes=2.5)
    assert s.owed == 50


def test_revisit_owes_one_pass_over_everything():
    s = QuotaSampler(old=range(10), replay=0.0, batch_size=5, generator=torch.Generator().manual_seed(4))
    s.revisit()
    assert sorted(i for b in s for i in b) == list(range(10))


def test_replay_draws_only_frames_trained_so_far():
    s = QuotaSampler(old=range(5), replay=0.5, batch_size=4, generator=torch.Generator().manual_seed(2))
    s.add([10, 11], passes=50)
    assert {i for b in take(s, 50) for i in b} <= set(range(5)) | {10, 11}


@pytest.mark.parametrize('kwargs', [dict(replay=1.0), dict(replay=-0.1), dict(batch_size=0)])
def test_invalid_arguments(kwargs):
    args = dict(old=range(5), replay=0.5, batch_size=4) | kwargs
    with pytest.raises(ValueError):
        QuotaSampler(**args)


def test_add_needs_frames_and_passes():
    s = QuotaSampler(old=range(5), replay=0.5, batch_size=4)
    with pytest.raises(ValueError):
        s.add([], passes=1)
    with pytest.raises(ValueError):
        s.add([1], passes=0)


def test_a_saved_sampler_draws_the_same_batches_when_loaded():
    a = QuotaSampler(range(10), 0.5, 4, torch.Generator().manual_seed(0))
    a.add(range(10, 20), 3)
    next(iter(a))
    saved = a.state_dict()
    b = QuotaSampler([], 0.5, 4, torch.Generator().manual_seed(1))
    b.load_state_dict(saved)
    assert b.owed == a.owed and list(b) == list(a)
