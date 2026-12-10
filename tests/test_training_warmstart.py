"""Tests of warmstart.py: python -m pytest tests/test_training_warmstart.py"""

import torch

from training.warmstart import (
    SOURCE_KEY,
    DecayBranch,
    continue_optimizer,
    is_training_checkpoint,
    load_stable_checkpoint,
    pcgrad,
    pcgrad_backward,
    subset,
    wsd_lambda,
)


def test_pcgrad_no_conflict_is_the_sum():
    g1, g2 = torch.tensor([1.0, 0.0]), torch.tensor([1.0, 1.0])
    out, cos = pcgrad(g1, g2)
    assert torch.allclose(out, g1 + g2) and cos > 0


def test_pcgrad_conflict_removes_the_opposing_parts():
    g1, g2 = torch.tensor([1.0, 0.0]), torch.tensor([-1.0, 1.0])
    out, cos = pcgrad(g1, g2)
    assert cos < 0
    # each projected gradient is orthogonal to the other's original
    p1 = g1 - g1.dot(g2) / g2.dot(g2) * g2
    p2 = g2 - g1.dot(g2) / g1.dot(g1) * g1
    assert abs(p1.dot(g2)) < 1e-6 and abs(p2.dot(g1)) < 1e-6
    assert torch.allclose(out, p1 + p2)


def test_wsd_warms_up_then_holds():
    f = wsd_lambda(4)
    assert [f(s) for s in range(6)] == [0.25, 0.5, 0.75, 1.0, 1.0, 1.0]
    assert wsd_lambda(0)(0) == 1.0


def test_subset_indexes_tensors_and_lists():
    batch = {'x': torch.arange(4), 'task': list('abcd'), 'scalar': torch.tensor(3)}
    out = subset(batch, torch.tensor([True, False, True, False]))
    assert out['x'].tolist() == [0, 2] and out['task'] == ['a', 'c'] and out['scalar'].item() == 3


class Linear(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.tensor([1.0, -1.0]))

    def forward(self, batch):
        return ((batch['x'] @ self.w - batch['y']) ** 2).mean(), {}


def test_pcgrad_backward_matches_the_plain_step_without_conflict():
    torch.manual_seed(0)
    model = Linear()
    x, y = torch.randn(6, 2), torch.randn(6)
    src = torch.tensor([0, 0, 0, 0, 1, 1])
    # targets from one line: both sources pull the same way
    y = x @ torch.tensor([2.0, 0.5])
    loss, _ = model({'x': x, 'y': y})
    plain = torch.autograd.grad(loss, [model.w])[0]
    _, stats = pcgrad_backward(model, {'x': x, 'y': y, SOURCE_KEY: src}, [model.w], autocast=False)
    assert stats['grad_cos'] > 0
    assert torch.allclose(model.w.grad, plain, atol=1e-6)


def test_decay_branch_restores_the_stable_state():
    model = Linear()
    opt = torch.optim.AdamW(model.parameters(), lr=0.1)
    batch = {'x': torch.randn(4, 2), 'y': torch.randn(4)}

    def step():
        opt.zero_grad()
        model(batch)[0].backward()
        opt.step()

    step()
    before = model.w.detach().clone()
    seen = {}

    def save():
        seen['w'] = model.w.detach().clone()
        seen['lr'] = opt.param_groups[0]['lr']

    DecayBranch(model, opt, steps=5).run(step, save)
    assert not torch.allclose(seen['w'], before)  # the branch trained
    assert seen['lr'] == 0.0  # and ended at zero
    assert torch.equal(model.w, before) and opt.param_groups[0]['lr'] == 0.1  # the stable run is untouched


def test_decay_branch_shapes_follow_the_paper():
    """1-sqrt sits above linear through the branch and both reach zero (Hagele et al. 2024, Section 3.2)."""
    model = torch.nn.Linear(1, 1)
    lrs = {}
    for shape in ('linear', '1-sqrt'):
        opt = torch.optim.SGD(model.parameters(), lr=1.0)
        seen = []
        DecayBranch(model, opt, steps=4, shape=shape).run(lambda: seen.append(opt.param_groups[0]['lr']), lambda: None)
        lrs[shape] = seen
    assert lrs['linear'] == [0.75, 0.5, 0.25, 0.0]
    assert lrs['1-sqrt'] == [1 - 0.25**0.5, 1 - 0.5**0.5, 1 - 0.75**0.5, 0.0]


def test_blend_ends_and_middle():
    from training.interpolate import blend

    base = {'w': torch.zeros(3), 'n': torch.tensor([1])}
    tuned = {'w': torch.ones(3), 'n': torch.tensor([7])}
    assert torch.equal(blend(base, tuned, 0.0)['w'], base['w'])
    assert torch.equal(blend(base, tuned, 1.0)['w'], tuned['w'])
    assert torch.allclose(blend(base, tuned, 0.25)['w'], torch.full((3,), 0.25))
    assert blend(base, tuned, 0.5)['n'].item() == 7  # integer tensors are not blended


def test_load_stable_checkpoint_restores_weights_optimizer_and_step(tmp_path):
    from safetensors.torch import save_model

    torch.manual_seed(0)
    net = torch.nn.Linear(4, 3)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4)
    for _ in range(3):
        opt.zero_grad()
        net(torch.randn(8, 4)).pow(2).mean().backward()
        opt.step()
    ckpt = tmp_path / 'checkpoints' / '015000'
    (ckpt / 'pretrained_model').mkdir(parents=True)
    save_model(net, ckpt / 'pretrained_model' / 'model.safetensors')
    torch.save(opt.state_dict(), ckpt / 'optimizer.pt')
    torch.save({'step': 15000}, ckpt / 'training_step.pt')

    fresh = torch.nn.Linear(4, 3)
    fresh_opt = torch.optim.AdamW(fresh.parameters(), lr=0.0)  # a warmup schedule's first lr, say
    step = load_stable_checkpoint(fresh, fresh_opt, ckpt, 'cpu')
    assert step == 15000
    assert all(torch.equal(a, b) for a, b in zip(net.state_dict().values(), fresh.state_dict().values()))
    assert fresh_opt.param_groups[0]['lr'] == 1e-4
    moments = [s['exp_avg'] for s in opt.state_dict()['state'].values()]
    loaded = [s['exp_avg'] for s in fresh_opt.state_dict()['state'].values()]
    assert all(torch.equal(a, b) for a, b in zip(moments, loaded))


def _trained_checkpoint(tmp_path, lr=1e-4):
    """A train.py-style checkpoint of a small net after a few AdamW steps at `lr`, two param groups (0.1x for one)."""
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 3))
    opt = torch.optim.AdamW([{'params': net[0].parameters(), 'lr': 0.1 * lr}, {'params': net[1].parameters()}], lr=lr)
    torch.optim.lr_scheduler.LambdaLR(opt, wsd_lambda(0))  # sets initial_lr, as the training run's scheduler did
    for _ in range(3):
        opt.zero_grad()
        net(torch.randn(8, 4)).pow(2).mean().backward()
        opt.step()
    ckpt = tmp_path / 'checkpoints' / '005000'
    (ckpt / 'pretrained_model').mkdir(parents=True)
    torch.save(opt.state_dict(), ckpt / 'optimizer.pt')
    return net, opt, ckpt


def test_only_a_folder_with_optimizer_state_is_a_training_checkpoint(tmp_path):
    _, _, ckpt = _trained_checkpoint(tmp_path)
    assert is_training_checkpoint(ckpt)
    assert not is_training_checkpoint(ckpt / 'pretrained_model')
    assert not is_training_checkpoint(tmp_path / 'missing')


def test_continue_optimizer_keeps_adam_state_and_takes_the_new_rate(tmp_path):
    net, opt, ckpt = _trained_checkpoint(tmp_path, lr=1e-4)
    new = torch.optim.AdamW([{'params': net[0].parameters(), 'lr': 3e-5}, {'params': net[1].parameters()}], lr=3e-4)
    # train.py builds the policy's preset schedule first: its warmup sets lr to 0 and keeps the rate as initial_lr
    torch.optim.lr_scheduler.LambdaLR(new, wsd_lambda(1000))
    assert [g['lr'] for g in new.param_groups] == [3e-5 / 1000, 3e-4 / 1000]
    continue_optimizer(new, ckpt, 'cpu')
    assert [g['lr'] for g in new.param_groups] == [3e-5, 3e-4]  # the update's rate, the 0.1x ratio as built
    assert all('initial_lr' not in g for g in new.param_groups)
    old = [s['exp_avg_sq'] for s in opt.state_dict()['state'].values()]
    loaded = [s['exp_avg_sq'] for s in new.state_dict()['state'].values()]
    assert all(torch.equal(a, b) for a, b in zip(old, loaded, strict=True))
    # a schedule built now scales the update's rate: constant from the first step, no warmup
    scheduler = torch.optim.lr_scheduler.LambdaLR(new, wsd_lambda(0))
    assert scheduler.get_last_lr() == [3e-5, 3e-4]
