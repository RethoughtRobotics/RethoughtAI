"""load_optimizer_state: a state saved by one AdamW kernel continues in another: python -m pytest tests/test_training_optimizer_state.py"""

import copy

import pytest
import torch

from training.train import load_optimizer_state

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='fused AdamW needs CUDA')


def _trained(fused):
    torch.manual_seed(0)
    model = torch.nn.Linear(4, 3).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2, fused=fused, foreach=None if fused else True)
    for _ in range(3):
        model(torch.randn(8, 4, device='cuda')).square().mean().backward()
        opt.step()
        opt.zero_grad()
    return model, opt


@cuda
def test_a_foreach_state_continues_fused_and_matches_foreach():
    saved_model, saved_opt = _trained(fused=False)
    state, weights = saved_opt.state_dict(), {k: v.clone() for k, v in saved_model.state_dict().items()}
    results = []
    for fused in (False, True):
        model = torch.nn.Linear(4, 3).cuda()
        model.load_state_dict(weights)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-2, fused=fused, foreach=None if fused else True)
        load_optimizer_state(opt, copy.deepcopy(state))  # loading shares the saved tensors, which a step changes
        assert bool(opt.param_groups[0].get('fused')) == fused
        torch.manual_seed(1)
        model(torch.randn(8, 4, device='cuda')).square().mean().backward()
        opt.step()  # fused raised here when `step` stayed on the CPU
        results.append(torch.cat([p.detach().flatten() for p in model.parameters()]))
    torch.testing.assert_close(results[0], results[1], rtol=1e-5, atol=1e-6)
