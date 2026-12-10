"""A diffusion Multi-Task DiT's plan at about half the latency: the encoder in fp16, and the whole DDPM
sampling loop (the denoiser in fp16, inpainting included) replayed as one CUDA graph.

On the laptop's RTX 500 Ada (SweepCubes DiT, 3 cameras, 2 observations, 50 of 100 DDPM steps), an
inpainted plan took 290 ms in fp32: 100 ms encoding, 3.5 ms per denoiser call, and per step a
diffusers scheduler step whose previous_timestep() waits on the GPU (a nonzero() over the timesteps).
The denoiser (86 M parameters, one 32-step sequence) is bound by reading its weights, so fp16 weights
halve a call; the encoder's ViT is bound by compute, which fp16 autocast moves to the tensor cores.
The scheduler's per-step coefficients depend only on the step, so they are computed once here
(ddpm_coefficients, checked against diffusers' step in tests/test_fast_dit.py), and the loop has
nothing left that waits on the GPU: it is recorded once and replayed (torch.cuda.graphs).

The sampling state stays float32: only the network runs in fp16.
"""

import torch


def half_encoder(encoder):
    """Wrap `encoder.encode` to run under fp16 autocast and return float32 (the denoiser's conditioning)."""
    original = encoder.encode

    def encode(batch):
        with torch.autocast('cuda', torch.float16):
            return original(batch).float()

    encoder.encode = encode


def check_scheduler(scheduler):
    """The DDPMScheduler settings ddpm_coefficients reproduces; anything else is refused."""
    from diffusers.schedulers.scheduling_ddpm import DDPMScheduler

    config = scheduler.config
    if not isinstance(scheduler, DDPMScheduler):
        raise ValueError(f'fast sampling reproduces DDPM, not {type(scheduler).__name__}')
    if config.prediction_type != 'epsilon' or config.thresholding or config.variance_type != 'fixed_small':
        raise ValueError(
            'fast sampling reproduces DDPM with epsilon prediction, no thresholding and fixed_small variance, '
            f'not {config.prediction_type}, thresholding {config.thresholding}, {config.variance_type}'
        )


def ddpm_coefficients(scheduler, steps):
    """Per denoising step of DDPMScheduler.step with `steps` inference steps, as floats: the timestep t,
    sqrt(abar_t), sqrt(1 - abar_t) (x0 from the predicted noise), the posterior mean's x0 and x_t
    coefficients, its noise scale (0 at t = 0), and sqrt(abar), sqrt(1 - abar) at the next step's level
    (inpainting's known part noised to it; 1, 0 after the last step). DDPM paper (Ho et al. 2020), eqs. 6, 7, 15."""
    check_scheduler(scheduler)
    scheduler.set_timesteps(steps)
    timesteps = [int(t) for t in scheduler.timesteps]
    abar = scheduler.alphas_cumprod
    rows = []
    for i, t in enumerate(timesteps):
        prev = timesteps[i + 1] if i + 1 < len(timesteps) else -1
        a_t = abar[t]
        a_prev = abar[prev] if prev >= 0 else scheduler.one
        current_alpha = a_t / a_prev
        current_beta = 1 - current_alpha
        variance = torch.clamp((1 - a_prev) / (1 - a_t) * current_beta, min=1e-20)
        rows.append((
            t,
            float(a_t**0.5),
            float((1 - a_t) ** 0.5),
            float(a_prev**0.5 * current_beta / (1 - a_t)),
            float(current_alpha**0.5 * (1 - a_prev) / (1 - a_t)),
            float(variance**0.5) if t > 0 else 0.0,
            float(a_prev**0.5) if prev >= 0 else 1.0,
            float((1 - a_prev) ** 0.5) if prev >= 0 else 0.0,
        ))
    return rows


def ddpm_step(x, eps, row, noise, clip):
    """DDPMScheduler.step for one row of ddpm_coefficients: x_{t-1} from x_t and the predicted noise."""
    _, sqrt_a, sqrt_1ma, c0, ct, sigma, _, _ = row
    x0 = ((x - sqrt_1ma * eps) / sqrt_a).clamp(-clip, clip) if clip else (x - sqrt_1ma * eps) / sqrt_a
    mean = c0 * x0 + ct * x
    return mean + sigma * noise if sigma else mean


class GraphedSampler:
    """inference.inpaint.sample for `objective` (LeRobot's DiffusionObjective) and its noise predictor
    `model`, cast to fp16 in place, as one CUDA graph per number of inference steps. Its known part and
    weights span the whole horizon (zero weight past the P given), so one graph serves every P. Build it
    after any adapter is loaded into `model`: the graph holds the weights as they are then."""

    def __init__(self, objective, model):
        check_scheduler(objective.noise_scheduler)
        self.objective, self.model = objective, model.half().eval()
        self.device = next(model.parameters()).device
        self.graphs = {}

    def _sample(self, conditioning, known, weights, rows, timesteps):
        config = self.objective.noise_scheduler.config
        clip = config.clip_sample_range if config.clip_sample else None
        x = torch.randn(known.shape, device=self.device)
        for row, t in zip(rows, timesteps):
            with torch.autocast('cuda', torch.float16):
                eps = self.model(x, t, conditioning_vec=conditioning).float()
            x = ddpm_step(x, eps, row, torch.randn_like(x), clip)
            target = row[6] * known + row[7] * torch.randn_like(known) if row[7] else known
            x = weights * target + (1 - weights) * x
        return x

    def _record(self, steps, conditioning_shape):
        rows = ddpm_coefficients(self.objective.noise_scheduler, steps)
        timesteps = [torch.full((1,), row[0], dtype=torch.long, device=self.device) for row in rows]
        shape = (1, self.objective.horizon, self.objective.action_dim)
        inputs = (
            torch.zeros(conditioning_shape, device=self.device),
            torch.zeros(shape, device=self.device),
            torch.zeros((1, shape[1], 1), device=self.device),
        )
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            self._sample(*inputs, rows, timesteps)
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = self._sample(*inputs, rows, timesteps)
        return graph, inputs, output, timesteps  # the graph reads every tensor it was recorded with: keep them

    @torch.inference_mode()
    def __call__(self, conditioning, known=None, weights=()):
        """A (1, horizon, action_dim) float32 sample; `known` (P, action_dim, normalized) pulled in by
        `weights` (P,) at every step as inpaint.sample does; without them, a plain DDPM sample."""
        steps = self.objective.num_inference_steps
        key = (steps, tuple(conditioning.shape))
        if key not in self.graphs:
            self.graphs[key] = self._record(steps, tuple(conditioning.shape))
        graph, (c, k, w), output, _ = self.graphs[key]
        c.copy_(conditioning)
        k.zero_()
        w.zero_()
        if known is not None and len(weights):
            p = len(weights)
            k[0, :p] = torch.as_tensor(known, dtype=torch.float32, device=self.device)[:p]
            w[0, :p, 0] = torch.as_tensor(weights, dtype=torch.float32, device=self.device)
        graph.replay()
        return output.clone()
