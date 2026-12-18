"""Warm-start tools for train.py.

A warmup-stable-decay schedule with decay branches, PCGrad between the base data and the extra data, and
the per-frame source tag PCGrad needs.

Warmup-stable-decay (WSD): the learning rate ramps up, then stays constant; a short linear decay to zero
branched off a stable checkpoint gives the model a run of that length would give (Hu et al., MiniCPM, 2024;
Wen et al., arXiv 2410.05192). One run therefore yields every step budget it passes.

PCGrad (Yu et al., NeurIPS 2020, arXiv 2001.06782): when the gradients of two losses conflict (negative dot
product), each is projected onto the normal plane of the other before they are summed.
"""

import math
from pathlib import Path

import torch
from safetensors.torch import load_model

SOURCE_KEY = 'frame_source'  # 0: the base dataset, 1: the extra one


class Tagged(torch.utils.data.Dataset):
    """A dataset whose frames carry which source they came from, as `SOURCE_KEY`."""

    def __init__(self, dataset, source: int):
        self.dataset, self.source = dataset, source
        self.meta = dataset.meta

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int) -> dict:
        return {**self.dataset[idx], SOURCE_KEY: torch.tensor(self.source)}


def wsd_lambda(warmup_steps: int):
    """LambdaLR factor of the stable phase: linear warmup, then 1 (the decay runs in `DecayBranch`)."""
    return lambda step: min(1.0, (step + 1) / warmup_steps) if warmup_steps > 0 else 1.0


def subset(batch: dict, mask: torch.Tensor) -> dict:
    """The frames of `batch` where `mask` holds: tensors and lists indexed along the batch dimension."""
    n = mask.shape[0]
    idx = mask.nonzero(as_tuple=True)[0]
    out = {}
    for k, v in batch.items():
        if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == n:
            out[k] = v[idx.to(v.device)]
        elif isinstance(v, list) and len(v) == n:
            out[k] = [v[i] for i in idx.tolist()]
        else:
            out[k] = v
    return out


class DecayBranch:
    """A decay to zero over `steps` steps from the current (stable) learning rates: `shape` "linear", or
    "1-sqrt", lr = peak * (1 - sqrt(progress)), which beats linear (Hagele et al. 2024, arXiv 2405.18392,
    Takeaway 2).

    It runs on a copy of the training state: `run` trains the branch, `save` keeps it, and the stable run
    resumes exactly where it was.
    """

    SHAPES = {'linear': lambda x: 1.0 - x, '1-sqrt': lambda x: 1.0 - math.sqrt(x)}

    def __init__(self, policy, optimizer, steps: int, shape: str = 'linear'):
        self.policy, self.optimizer, self.steps = policy, optimizer, steps
        self.shape = self.SHAPES[shape]

    def run(self, train_step, save) -> None:
        weights = {k: v.detach().clone() for k, v in self.policy.state_dict().items()}
        opt_state = self.optimizer.state_dict()
        opt_state = {
            'state': {
                k: {n: t.clone() if torch.is_tensor(t) else t for n, t in s.items()}
                for k, s in opt_state['state'].items()
            },
            'param_groups': [dict(g) for g in opt_state['param_groups']],
        }
        peaks = [g['lr'] for g in self.optimizer.param_groups]
        try:
            for i in range(self.steps):
                frac = self.shape((i + 1) / self.steps)
                for g, peak in zip(self.optimizer.param_groups, peaks, strict=True):
                    g['lr'] = peak * frac
                train_step()
            save()
        finally:
            self.policy.load_state_dict(weights)
            self.optimizer.load_state_dict(opt_state)
            for g, peak in zip(self.optimizer.param_groups, peaks, strict=True):
                g['lr'] = peak


def load_stable_checkpoint(policy, optimizer, ckpt_dir: Path, device) -> int:
    """Load a train.py checkpoint (checkpoints/NNNNNN: pretrained_model/model.safetensors, optimizer.pt,
    training_step.pt) into `policy` and `optimizer`, so a DecayBranch can run from it as if training had just
    reached it. Returns its step. The optimizer's param groups come back with the learning rates they had,
    the stable ones a decay starts from."""
    ckpt_dir = Path(ckpt_dir)
    load_model(policy, ckpt_dir / 'pretrained_model' / 'model.safetensors', device=str(device))
    optimizer.load_state_dict(torch.load(ckpt_dir / 'optimizer.pt', map_location=device, weights_only=False))
    return int(torch.load(ckpt_dir / 'training_step.pt', weights_only=False)['step'])


def is_training_checkpoint(path: Path) -> bool:
    """A train.py checkpoint folder (checkpoints/NNNNNN: pretrained_model/ and optimizer.pt), which an update can
    continue, as opposed to a bare model folder or Hub model, which it can only start from."""
    path = Path(path)
    return (path / 'pretrained_model').is_dir() and (path / 'optimizer.pt').is_file()


def continue_optimizer(optimizer, ckpt_dir: Path, device) -> None:
    """Load a training checkpoint's optimizer state (Adam's moment estimates, step counts) into `optimizer`, keeping
    the learning rates `optimizer` was built with: an update continues the run's optimizer at its own rate (a step up
    from the base's, say), with the param groups' ratios (the vision encoder's) as built. The loaded `initial_lr` is
    dropped too, or a new LambdaLR would scale the old run's rate instead of this one's."""
    # The configured rate: a scheduler already built on `optimizer` (train.py's policy preset) set `lr` to its
    # warmup's first value, 0, and kept the configured one as `initial_lr`.
    rates = [g.get('initial_lr', g['lr']) for g in optimizer.param_groups]
    optimizer.load_state_dict(torch.load(Path(ckpt_dir) / 'optimizer.pt', map_location=device, weights_only=False))
    for group, lr in zip(optimizer.param_groups, rates, strict=True):
        group['lr'] = lr
        group.pop('initial_lr', None)
