"""Chunk interpolation, merge modes, lead, and gripper latch invariants."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from adapter.labels import apply_actions, model_state, relative_actions
from inference.runtime import Chunk, Runtime, check_merge

FPS = 25.0
CFG = {
    'arm': 'left',
    'fps': FPS,
    'chunk_size': 100,
    'publish_rate': 100,
    'engage': '/policy/left/engage',
    'engaged': '/policy/left/engaged',
    'chunk': '/policy/left/chunk',
    'arms': {
        'left': {
            'tcp': '/teleop/left/tcp',
            'target': '/policy/left/target',
            'path': '/policy/left/path',
            'trigger': '/policy/left/trigger',
        }
    },
    'deadman': {'topic': 'joy', 'frame_id': 'x', 'button': 0},
}


class FakeNode:
    def __getattr__(self, name):
        return lambda *a, **k: None

    def create_publisher(self, *a, **k):
        return type('Pub', (), {'publish': lambda self, msg: None})()

    def get_logger(self):
        return type('Logger', (), {'info': lambda self, text: None})()


def arm_channel(merge, grippers=True):
    rt = Runtime(FakeNode(), CFG, merge=merge, grippers=grippers)
    return rt.arms['left']


def line(t0, arrival, x0, slope, k=100):
    """A chunk moving along x at `slope` m/s from x0, observed at t0."""
    t = t0 + np.arange(k) / FPS
    positions = np.column_stack([x0 + slope * (t - t0), np.zeros(k), np.zeros(k)])
    return Chunk(t, positions, Rotation.identity(k), np.zeros(k), arrival)


def test_chunk_interpolates_between_steps():
    c = Chunk(
        np.array([0.0, 0.04]),
        np.array([[0, 0, 0], [1, 0, 0]], float),
        Rotation.from_rotvec([[0, 0, 0], [0, 0, 0.1]]),
        np.array([0.0, 1.0]),
        0.0,
    )
    p, R, trigger = c.at(0.01)
    assert np.allclose(p, [0.25, 0, 0]) and trigger == pytest.approx(0.25)
    assert R.as_rotvec() == pytest.approx([0, 0, 0.025], abs=1e-4)


def test_interpolation_takes_the_short_way_across_quaternion_sign_flips():
    q = Rotation.from_rotvec([[0, 0, 3.1], [0, 0, -3.1]]).as_quat()
    q[1] *= -1 if np.dot(q[0], q[1]) > 0 else 1
    c = Chunk(np.array([0.0, 0.04]), np.zeros((2, 3)), Rotation.from_quat(q), None, 0.0)
    assert (c.at(0.02)[1].inv() * Rotation.from_rotvec([0, 0, np.pi])).magnitude() < 1e-3


def test_ramp_reaches_the_new_chunk_without_a_jump_even_when_the_overlap_is_short():
    ch = arm_channel({'type': 'ramp', 'ramp': 40})
    old = line(0.0, 0.0, 0.0, 0.1)
    new = line(3.5, 3.6, 0.05, 0.1)
    ch.chunks = [old, new]
    ts = np.arange(3.6, 3.96, 1 / FPS)
    x = np.array([ch._combine(t)[0][0] for t in ts])
    assert np.diff(x).max() < 0.1 / FPS + 0.05 / 5
    assert ch._combine(old.end)[0][0] == pytest.approx(new.at(old.end)[0][0])


def test_ensemble_of_identical_chunks_is_the_chunk():
    ch = arm_channel({'type': 'ensemble', 'coeff': 0.01})
    ch.chunks = [line(0.0, 0.0, 0.0, 0.1), line(0.04, 0.04, 0.004, 0.1)]
    assert ch._combine(1.0)[0][0] == pytest.approx(0.1)


def test_ensemble_ramp_fades_a_new_chunk_in_instead_of_stepping():
    old = line(0.0, 0.0, 0.0, 0.0)
    new = line(1.0, 1.0, 0.02, 0.0)
    unramped = arm_channel({'type': 'ensemble', 'coeff': -0.5})
    ramped = arm_channel({'type': 'ensemble', 'coeff': -0.5, 'ramp': 4})
    unramped.chunks, ramped.chunks = [old, new], [old, new]
    assert ramped._combine(1.0)[0][0] < unramped._combine(1.0)[0][0] / 2
    x = np.array([ramped._combine(1.0 + k / FPS)[0][0] for k in range(6)])
    assert np.all(np.diff(x) >= -1e-12)
    assert x[-1] == pytest.approx(unramped._combine(1.0 + 5 / FPS)[0][0])


def test_chunks_are_used_only_from_their_arrival():
    ch = arm_channel({'type': 'latest'})
    ch.chunks = [line(0.0, 0.0, 0.0, 0.0), line(0.2, 0.5, 1.0, 0.0)]
    assert ch._combine(0.4)[0][0] == pytest.approx(0.0)
    assert ch._combine(0.5)[0][0] == pytest.approx(1.0)


def test_merge_guards():
    assert check_merge({'type': 'ramp', 'ramp': 40}, 100, every=50) is None
    assert check_merge({'type': 'ramp', 'ramp': 60}, 100, every=50) is not None
    assert check_merge({'type': 'ensemble', 'coeff': -0.5, 'ramp': 4}, 32, every=4) is None
    with pytest.raises(ValueError):
        check_merge({'type': 'ensemble', 'coeff': -0.5, 'ramp': 32}, 32, every=4)
    with pytest.raises(ValueError):
        check_merge({'type': 'ramp', 'ramp': 100}, 100, every=50)
    with pytest.raises(ValueError):
        check_merge({'type': 'latest'}, 100, every=100)


def test_relative_actions_invert_apply_actions():
    rng = np.random.default_rng(0)
    tcp_p, tcp_q = rng.normal(size=3), Rotation.random(random_state=0).as_quat()
    target_p = rng.normal(size=(10, 3))
    target_R = Rotation.random(10, random_state=1)
    actions = relative_actions(target_p, target_R, np.linspace(0, 1, 10), tcp_p, tcp_q)
    out_p, out_R = apply_actions(actions, tcp_p, tcp_q)
    assert np.allclose(out_p, target_p) and np.allclose((out_R.inv() * target_R).magnitude(), 0, atol=1e-7)


def test_model_state_uses_rotation_columns_and_ignores_quaternion_sign():
    p, q, joints = np.array([0.6, 0.1, 0.05]), Rotation.random(random_state=2).as_quat(), np.arange(7, dtype=float)
    a, b = model_state(p, q, 0.8, joints), model_state(p, -q, 0.8, joints)
    assert a.shape == (17,) and np.allclose(a, b)
    R = Rotation.from_quat(q).as_matrix()
    assert np.allclose(a[3:9], np.r_[R[:, 0], R[:, 1]])


def test_reanchored_chunk_keeps_its_plan_relative_to_the_tcp():
    p_obs, R_obs = np.array([0.5, 0.1, 0.2]), Rotation.from_euler('z', 0.2)
    p_now, R_now = np.array([0.6, -0.1, 0.3]), Rotation.from_euler('z', 0.5)
    c = Chunk(
        np.array([0.0, 0.1]), np.array([p_obs, p_obs + [0.05, 0, 0]]), Rotation.concatenate([R_obs, R_obs]), None, 0.0
    )
    shifted = c.reanchored(p_obs, R_obs, p_now, R_now, arrival=1.0)
    assert np.allclose(shifted.positions[0], p_now)
    assert np.allclose(shifted.positions[1] - shifted.positions[0], [0.05, 0, 0])
    assert (shifted.rotations[0].inv() * R_now).magnitude() < 1e-7
    assert shifted.arrival == 1.0


def test_lead_sends_the_pose_planned_ahead_and_the_trigger_on_time():
    ch = arm_channel({'type': 'latest', 'lead': 0.2})
    t = np.arange(50) / FPS
    ch.chunks = [Chunk(t, np.column_stack([t, np.zeros(50), np.zeros(50)]), Rotation.identity(50), t / 2, 0.0)]
    p, _, trigger = ch._combine(0.5)
    assert p[0] == pytest.approx(0.7)
    assert trigger == pytest.approx(0.25)


def test_lead_that_outruns_each_chunk_is_reported():
    assert check_merge({'type': 'latest', 'lead': 1.0}, 31, every=8, fps=25.0) is not None
    assert check_merge({'type': 'latest', 'lead': 0.2}, 31, every=8, fps=25.0) is None


def test_gripper_latch_closes_fully_and_ignores_flicker():
    ch = arm_channel({'type': 'latest', 'gripper_latch': [0.2, 0.7]})
    assert ch._latched(0.5) == 0.0
    assert ch._latched(0.75) == 1.0
    assert ch._latched(0.4) == 1.0
    assert ch._latched(0.15) == 0.0


def test_gripper_lead_sends_the_planned_close_early_and_leaves_the_pose():
    ch = arm_channel({'type': 'latest', 'gripper_lead': 0.2})
    t = np.arange(50) / FPS
    ch.chunks = [Chunk(t, np.column_stack([t, np.zeros(50), np.zeros(50)]), Rotation.identity(50), t / 2, 0.0)]
    p, _, trigger = ch._combine(0.5)
    assert p[0] == pytest.approx(0.5)
    assert trigger == pytest.approx(0.35)
