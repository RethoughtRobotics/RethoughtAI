"""Tests of train.py's FitFrames: python -m pytest tests/test_training_fit_frames.py"""

import torch
from lerobot.policies.multi_task_dit.modeling_multi_task_dit import ResizeWithPad

from training.train import FitFrames


class _Frames(torch.utils.data.Dataset):
    """Two uint8 cameras of the robot's shapes (one obs step) and a state."""

    def __init__(self):
        g = torch.Generator().manual_seed(0)
        self.sample = {
            'observation.images.left': torch.randint(0, 256, (1, 3, 400, 640), generator=g, dtype=torch.uint8),
            'observation.images.third_eye': torch.randint(0, 256, (1, 3, 360, 640), generator=g, dtype=torch.uint8),
            'observation.state': torch.arange(4.0),
        }

    def __len__(self):
        return 1

    def __getitem__(self, idx):
        return {k: v.clone() for k, v in self.sample.items()}


CAMERAS = ['observation.images.left', 'observation.images.third_eye']


def test_fit_keeps_aspect_and_dtype():
    out = FitFrames(_Frames(), CAMERAS, (160, 160))[0]
    assert out['observation.images.left'].shape == (1, 3, 100, 160)
    assert out['observation.images.third_eye'].shape == (1, 3, 90, 160)
    assert out['observation.images.left'].dtype == torch.uint8
    assert torch.equal(out['observation.state'], torch.arange(4.0))


def test_policy_sees_the_same_frames():
    """ResizeWithPad of the fitted frames equals ResizeWithPad of the full frames up to uint8 rounding."""
    resize = ResizeWithPad((160, 160))
    full, fitted = _Frames()[0], FitFrames(_Frames(), CAMERAS, (160, 160))[0]
    for k in CAMERAS:
        a = resize(fitted[k].float() / 255)
        b = resize(full[k].float() / 255)
        assert a.shape == b.shape == (1, 3, 160, 160)
        assert (a - b).abs().max() <= 0.5 / 255 + 1e-6


def test_cameras_not_listed_are_untouched():
    out = FitFrames(_Frames(), ['observation.images.left'], (160, 160))[0]
    assert out['observation.images.third_eye'].shape == (1, 3, 360, 640)
