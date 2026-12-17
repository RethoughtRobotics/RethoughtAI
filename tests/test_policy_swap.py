"""inference.swap: a new checkpoint replaces the served policy without a restart, or is refused and changes nothing."""

import types

from inference.swap import Swap, compatible


def policy(**changed):
    base = dict(
        type='multi_task_dit',
        bimanual=True,
        grippers=True,
        absolute=True,
        poses='layout',
        chunk_size=32,
        n_obs_steps=1,
        state_size=34,
        features=['observation.state'],
        image_shapes={'observation.images.top': (224, 224)},
    )
    return types.SimpleNamespace(**{**base, **changed})


class Server:
    def __init__(self, p):
        self.policy, self.replaced = p, 0

    def replace(self, p):
        self.policy, self.replaced = p, self.replaced + 1


def swapper(build, server):
    logs, announced = [], []
    node = types.SimpleNamespace(
        create_subscription=lambda *a: None,
        get_logger=lambda: types.SimpleNamespace(error=logs.append, info=logs.append),
    )
    swap = Swap.__new__(Swap)
    swap.node, swap.build, swap.servers, swap.announce = node, build, [server], announced.append
    return swap, logs, announced


def test_a_checkpoint_that_plans_alike_is_swapped_in_and_announced():
    new = policy()
    server = Server(policy())
    swap, logs, announced = swapper(lambda path: new, server)
    assert swap.take('/runs/live/served/18/pretrained_model')
    assert server.policy is new and server.replaced == 1
    assert announced == ['/runs/live/served/18/pretrained_model']


def test_a_checkpoint_that_plans_differently_is_refused():
    old = policy()
    server = Server(old)
    swap, logs, announced = swapper(lambda path: policy(state_size=30), server)
    assert not swap.take('/other')
    assert server.policy is old and not announced
    assert 'state_size' in logs[-1]


def test_a_checkpoint_that_fails_to_load_leaves_the_served_one():
    old = policy()
    server = Server(old)

    def broken(path):
        raise FileNotFoundError('model.safetensors')

    swap, logs, announced = swapper(broken, server)
    assert not swap.take('/half/written')
    assert server.policy is old and not announced and 'FileNotFoundError' in logs[-1]


def test_compatible_names_what_differs():
    assert compatible(policy(), policy()) is None
    assert 'chunk_size' in compatible(policy(), policy(chunk_size=16))
    assert compatible(policy(), policy(image_shapes={})) == 'camera shapes differ'
