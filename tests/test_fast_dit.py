import numpy as np
import pytest
import torch
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler

from inference import fast_dit


def scheduler():
    """As LeRobot's DiffusionObjective builds it for the SweepCubes DiTs."""
    return DDPMScheduler(
        num_train_timesteps=100, beta_schedule='squaredcos_cap_v2', clip_sample=True, prediction_type='epsilon'
    )


@pytest.mark.parametrize('steps', [10, 50, 100])
def test_ddpm_step_matches_diffusers_step(steps):
    reference = scheduler()
    rows = fast_dit.ddpm_coefficients(scheduler(), steps)
    reference.set_timesteps(steps)
    assert [row[0] for row in rows] == [int(t) for t in reference.timesteps]
    torch.manual_seed(0)
    x = torch.randn(1, 8, 3)
    ours = x.clone()
    for row, t in zip(rows, reference.timesteps):
        eps = torch.randn(1, 8, 3)  # any model output
        x = reference.step(eps, t, x, generator=torch.Generator().manual_seed(int(t))).prev_sample
        noise = torch.randn(1, 8, 3, generator=torch.Generator().manual_seed(int(t)))
        ours = fast_dit.ddpm_step(ours, eps, row, noise, clip=1.0)
        assert torch.allclose(ours, x, atol=1e-5)


def test_known_part_noise_levels_are_the_next_steps():
    rows = fast_dit.ddpm_coefficients(scheduler(), 10)
    abar = scheduler().alphas_cumprod
    for row, after in zip(rows[:-1], rows[1:]):
        assert row[6] == pytest.approx(float(abar[after[0]] ** 0.5))
        assert row[7] == pytest.approx(float((1 - abar[after[0]]) ** 0.5))
    assert rows[-1][6:] == (1.0, 0.0)


def test_other_schedulers_are_refused():
    with pytest.raises(ValueError, match='epsilon'):
        fast_dit.ddpm_coefficients(DDPMScheduler(num_train_timesteps=100, prediction_type='sample'), 10)


class Objective:
    def __init__(self, steps=10):
        self.noise_scheduler, self.num_inference_steps, self.horizon, self.action_dim = scheduler(), steps, 8, 3


class Model(torch.nn.Module):
    """Predicts noise as if every clean action were `level`."""

    def __init__(self, level=0.5):
        super().__init__()
        self.level = level
        self.abar = torch.nn.Parameter(scheduler().alphas_cumprod.clone(), requires_grad=False)

    def forward(self, x, t, conditioning_vec):
        alpha = self.abar[t].float().reshape(-1, 1, 1)
        return (x - alpha.sqrt() * self.level) / (1 - alpha).sqrt()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA graphs need a GPU')
def test_graphed_sampler_keeps_known_steps_and_samples_the_rest():
    sampler = fast_dit.GraphedSampler(Objective(), Model().cuda())
    conditioning = torch.zeros(1, 4, device='cuda')
    known = torch.full((4, 3), -0.25)
    x = sampler(conditioning, known, np.r_[1.0, 1.0, 0.0, 0.0])
    free = sampler(conditioning)  # the same graph, nothing known
    assert torch.allclose(x[0, :2].cpu(), known[:2], atol=1e-3)
    assert x[0, 4:].sub(0.5).abs().max() < 1e-2  # fp16 model: the policy's own value, to its precision
    assert free[0].sub(0.5).abs().max() < 1e-2
    assert len(sampler.graphs) == 1
