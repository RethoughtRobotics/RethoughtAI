"""Training-time image augmentation, as ABC-DiT does it (Allshire et al. 2026, abc_minimal/preprocess.py
augment_and_normalize), applied to whole batches on the GPU before the policy's normalization.

Every camera: brightness x U(0.7, 1.3), contrast about the image mean x U(0.6, 1.4), saturation about the
grey value x U(0.5, 1.5), clamped to [0, 1]. Cameras in `geometric` (ABC: its fixed scene camera) are also
rotated by U(-5, 5) degrees and cropped to a random 95% window resized back, as one bilinear resample. Each
sample gets its own draw per camera, shared across its observation steps, so the frames of one sample stay
consistent with each other.

It runs on the batch, not in the DataLoader workers: per-item augmentation on the CPU made it the training
bottleneck (about 6x slower loading with 8 workers).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


class ABCAugment:
    def __init__(
        self,
        cameras: list[str],
        geometric: list[str] = (),
        brightness=(0.7, 1.3),
        contrast=(0.6, 1.4),
        saturation=(0.5, 1.5),
        rotate_deg: float = 5.0,
        crop_frac: float = 0.95,
        generator=None,
    ):
        unknown = set(geometric) - set(cameras)
        if unknown:
            raise ValueError(f'geometric augmentation for cameras not in the dataset: {sorted(unknown)}')
        self.cameras, self.geometric = list(cameras), set(geometric)
        self.brightness, self.contrast, self.saturation = brightness, contrast, saturation
        self.rotate_deg, self.crop_frac = rotate_deg, crop_frac
        self.generator = generator

    def _u(self, lo: float, hi: float, n: int, device) -> torch.Tensor:
        """n draws from U(lo, hi), on the generator's device, moved to `device`."""
        gen_device = self.generator.device if self.generator is not None else device
        return (lo + (hi - lo) * torch.rand(n, generator=self.generator, device=gen_device)).to(device)

    def colour(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, 3, h, w) floats in [0, 1]; one draw per sample."""
        b = x.shape[0]

        def draw(r):
            return self._u(*r, b, x.device).view(b, 1, 1, 1, 1)

        x = x * draw(self.brightness)
        mean = x.mean(dim=(-3, -2, -1), keepdim=True)
        x = (x - mean) * draw(self.contrast) + mean
        grey = x.mean(dim=-3, keepdim=True)
        x = grey + (x - grey) * draw(self.saturation)
        return x.clamp(0, 1)

    def geometry(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, 3, h, w); per sample a rotation and a random crop_frac window resized back to (h, w).

        One affine grid does both: an output point u (normalized [-1, 1] coordinates) is the crop point
        f u + c, and the source pixel is that point rotated about the image centre. The rotation is in pixel
        units, so on a non-square image it is scaled by the aspect ratio in normalized coordinates. Outside
        the source is black, as torchvision's rotate fills it.
        """
        b, t, ch, h, w = x.shape
        angle = torch.deg2rad(self._u(-self.rotate_deg, self.rotate_deg, b, x.device))
        cos, sin = torch.cos(angle), torch.sin(angle)
        rot = torch.stack([torch.stack([cos, -sin * h / w], -1), torch.stack([sin * w / h, cos], -1)], -2)
        f = self.crop_frac
        centre = torch.stack([self._u(-(1 - f), 1 - f, b, x.device), self._u(-(1 - f), 1 - f, b, x.device)], -1)
        theta = torch.cat([f * rot, (rot @ centre.unsqueeze(-1))], -1)  # (B, 2, 3)
        theta = theta.repeat_interleave(t, dim=0)
        flat = x.reshape(b * t, ch, h, w)
        grid = F.affine_grid(theta.to(flat.dtype), [b * t, ch, h, w], align_corners=False)
        out = F.grid_sample(flat, grid, mode='bilinear', padding_mode='zeros', align_corners=False)
        return out.view(b, t, ch, h, w)

    def __call__(self, batch: dict) -> dict:
        """batch: camera keys hold (B, 3, h, w) or (B, T, 3, h, w) floats in [0, 1]; other keys pass through."""
        batch = dict(batch)
        for cam in self.cameras:
            x = batch[cam]
            if not x.is_floating_point():
                raise TypeError(f'{cam}: augment float images in [0, 1], not {x.dtype}')
            shape = x.shape
            x = x.reshape(shape[0], -1, *shape[-3:])
            if cam in self.geometric:
                x = self.geometry(x)
            batch[cam] = self.colour(x).reshape(shape)
        return batch
