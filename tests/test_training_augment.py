"""Tests of augment.py: python -m pytest tests/test_training_augment.py"""

import pytest
import torch
import torchvision.transforms.v2.functional as TF

from training.augment import ABCAugment

CAMS = ['observation.images.left', 'observation.images.third_eye']


def batch(b=4, t=2):
    g = torch.Generator().manual_seed(0)
    return {cam: torch.rand(b, t, 3, 36, 64, generator=g) for cam in CAMS} | {'action': torch.zeros(b, 4)}


def test_shapes_range_and_other_keys_kept():
    aug = ABCAugment(CAMS, geometric=[CAMS[1]], generator=torch.Generator().manual_seed(1))
    before = batch()
    after = aug(before)
    for cam in CAMS:
        assert after[cam].shape == before[cam].shape
        assert after[cam].min() >= 0 and after[cam].max() <= 1
        assert not torch.equal(after[cam], before[cam])
    assert torch.equal(after['action'], before['action'])


def test_batches_without_observation_steps():
    aug = ABCAugment(CAMS, geometric=[CAMS[1]], generator=torch.Generator().manual_seed(1))
    x = {cam: torch.rand(3, 3, 36, 64) for cam in CAMS}
    assert all(aug(x)[cam].shape == (3, 3, 36, 64) for cam in CAMS)


def test_one_draw_per_sample_shared_across_observation_steps():
    aug = ABCAugment(CAMS, geometric=[CAMS[1]], generator=torch.Generator().manual_seed(2))
    frame = torch.rand(1, 1, 3, 36, 64)
    after = aug({cam: frame.repeat(3, 2, 1, 1, 1) for cam in CAMS})
    for cam in CAMS:
        assert torch.allclose(after[cam][:, 0], after[cam][:, 1])  # the steps of a sample agree
        assert not torch.allclose(after[cam][0], after[cam][1])  # samples get their own draw


def test_without_geometry_a_flat_grey_image_stays_flat():
    aug = ABCAugment(CAMS, generator=torch.Generator().manual_seed(3))
    after = aug({cam: torch.full((2, 2, 3, 8, 8), 0.5) for cam in CAMS})
    for cam in CAMS:
        for i in range(2):
            assert torch.allclose(after[cam][i], after[cam][i].flatten()[0].expand_as(after[cam][i]))


def test_uint8_frames_are_refused():
    aug = ABCAugment(CAMS)
    with pytest.raises(TypeError, match='float images'):
        aug({cam: torch.zeros(1, 3, 8, 8, dtype=torch.uint8) for cam in CAMS})


def test_no_rotation_and_full_crop_is_the_identity():
    aug = ABCAugment(CAMS, geometric=CAMS, rotate_deg=0.0, crop_frac=1.0)
    x = torch.rand(2, 2, 3, 36, 64)
    assert torch.allclose(aug.geometry(x), x, atol=1e-5)


def test_geometry_matches_torchvision_rotate_then_centre_crop():
    """A fixed 4 degree rotation and a centred 90% crop, against TF.rotate + TF.resized_crop, away from the edges."""
    aug = ABCAugment(CAMS, geometric=CAMS, crop_frac=0.9)
    draws = iter([torch.tensor([4.0]), torch.tensor([0.0]), torch.tensor([0.0])])
    aug._u = lambda lo, hi, n, device: next(draws)
    yy, xx = torch.meshgrid(torch.linspace(0, 1, 60), torch.linspace(0, 1, 80), indexing='ij')
    img = torch.stack([xx, yy, xx * yy]).unsqueeze(0)  # smooth, so bilinear differences stay small
    ours = aug.geometry(img.unsqueeze(0))[0, 0]
    ref = TF.rotate(img, 4.0, interpolation=TF.InterpolationMode.BILINEAR)
    ch, cw = 54, 72
    ref = TF.resized_crop(ref, (60 - ch) // 2, (80 - cw) // 2, ch, cw, [60, 80], antialias=False)[0]
    inner = (slice(8, -8), slice(8, -8))
    assert (ours[:, inner[0], inner[1]] - ref[:, inner[0], inner[1]]).abs().max() < 0.03


def test_unknown_geometric_camera_is_refused():
    with pytest.raises(ValueError, match='not in the dataset'):
        ABCAugment(CAMS, geometric=['observation.images.top'])
