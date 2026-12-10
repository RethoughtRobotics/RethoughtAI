"""Tests of train.py's correction-frame selection: python -m pytest tests/test_training_corrections_sampling.py"""

import numpy as np
import torch

from training.train import (
    CorrectionFrames,
    FullChunks,
    MixedSampler,
    frames_before_interventions,
    intervention_mask,
    share_weight,
    split_by_episode,
)


def test_intervention_mask_keeps_only_driven_frames():
    assert intervention_mask([0, 1, 1, 0, 1]).tolist() == [False, True, True, False, True]


def test_intervention_mask_reads_column_shapes_and_floats():
    assert intervention_mask(np.array([[0.0], [1.0], [0.4], [0.6]])).tolist() == [False, True, False, True]


def test_intervention_mask_is_disjoint_from_the_skipped_policy_frames():
    intervention = [0, 0, 0, 1, 1, 0, 0]
    skip = frames_before_interventions(intervention, [0] * 7, 2)
    assert not (skip & intervention_mask(intervention)).any()


class _Frames(torch.utils.data.Dataset):
    """Stand-in for a wrapped correction episode: chunk steps 0..3, a person drove steps 0 and 1."""

    meta = None

    def __len__(self):
        return 1

    def __getitem__(self, idx):
        return {
            'action': torch.zeros(4, 2),
            'action_is_pad': torch.tensor([False, False, False, True]),
            'intervention': torch.tensor([[1.0], [1.0], [0.0], [0.0]]),
            'intervention_is_pad': torch.zeros(4),
        }


def test_correction_frames_mask_the_policy_steps_and_drop_the_intervention_column():
    sample = CorrectionFrames(_Frames(), {}, {'intervention'}, human_steps=True)[0]
    assert sample['action_is_pad'].tolist() == [False, False, True, True]
    # the DataLoader stacks it with the demo frames' masks: it must stay a bool tensor
    assert isinstance(sample['action_is_pad'], torch.Tensor) and sample['action_is_pad'].dtype == torch.bool
    demo = FullChunks(_Frames())[0]['action_is_pad']
    torch.utils.data.default_collate([{'m': demo}, {'m': sample['action_is_pad']}])
    assert 'intervention' not in sample and 'intervention_is_pad' not in sample


def test_correction_frames_without_human_steps_keep_the_padding_mask():
    sample = CorrectionFrames(_Frames(), {}, {'intervention'})[0]
    assert sample['action_is_pad'].tolist() == [False, False, False, True]


def test_full_chunks_count_every_step():
    assert FullChunks(CorrectionFrames(_Frames(), {}, {'intervention'}))[0]['action_is_pad'].tolist() == [False] * 4


def test_share_weight_gives_the_share():
    w = share_weight(0.3, 131000, 11024)
    assert abs(w * 11024 / (131000 + w * 11024) - 0.3) < 1e-9


def test_split_by_episode_keeps_order_and_covers_every_frame():
    episode_of = [0, 0, 1, 1, 2, 2]
    new, old = split_by_episode([0, 2, 3, 4, 5], episode_of, [1])
    assert new == [2, 3] and old == [0, 4, 5]


def test_replayed_corrections_are_sampled_once_and_new_ones_get_the_share():
    """The round rule: demos and earlier corrections replayed once per pass, the new corrections `share` of it."""
    demos, old, new = list(range(100)), list(range(100, 110)), list(range(110, 114))
    base = demos + old
    w = share_weight(0.2, len(base), len(new))
    sampler = MixedSampler(base, new, w, seed=0)
    drawn = list(sampler)
    assert sorted(i for i in drawn if i < 110) == base  # every replayed frame exactly once
    assert abs(sum(i >= 110 for i in drawn) / len(drawn) - 0.2) < 0.01
