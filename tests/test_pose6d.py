import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from adapter.pose6d import (
    Layout,
    absolute,
    from_quaternion_rows,
    quaternion_rows,
    relative,
    rot6,
    rotation,
    to_current,
)

TWO = Layout(('left', 'right'))
RNG = np.random.default_rng(0)


def arm_state(p, R, layout=TWO):
    return np.r_[p, rot6(R), [0.3] if layout.gripper else [], RNG.normal(size=7)]


def state_of(poses, layout=TWO):
    return np.concatenate([arm_state(p, R, layout) for p, R in poses])


def chunk_of(k, layout=TWO):
    return np.concatenate(
        [
            np.column_stack([RNG.normal(size=(k, 3)), rot6(Rotation.random(k, random_state=1)), np.ones((k, 1))])
            for _ in layout.arms
        ],
        axis=1,
    )


def test_a_rotation_survives_its_6d_columns():
    R = Rotation.random(50, random_state=2)
    assert np.allclose((rotation(rot6(R)).inv() * R).magnitude(), 0, atol=1e-9)


def test_a_quaternion_and_its_negative_give_the_same_row():
    layout = Layout(('left', 'right'), legacy=True)
    q = Rotation.random(2, random_state=3).as_quat()
    row = np.r_[[1, 2, 3], q[0], [0.5], np.zeros(7), [4, 5, 6], q[1], [0.5], np.zeros(7)]
    flipped = row.copy()
    flipped[3:7] *= -1
    flipped[18:22] *= -1
    assert np.allclose(to_current(layout, state=row)[0], to_current(layout, state=flipped)[0])


def test_relative_then_absolute_is_the_chunk():
    state = state_of([(RNG.normal(size=3), Rotation.random(random_state=4)) for _ in TWO.arms])
    chunk = chunk_of(31)
    assert np.allclose(absolute(TWO, relative(TWO, chunk, state), state), chunk, atol=1e-9)


def test_the_pose_it_starts_from_is_the_identity_in_its_own_frame():
    poses = [(RNG.normal(size=3), Rotation.random(random_state=5)) for _ in TWO.arms]
    chunk = np.concatenate([np.r_[p, rot6(R), [1.0]] for p, R in poses])[None]
    assert np.allclose(relative(TWO, chunk, state_of(poses)), np.tile([0, 0, 0, 1, 0, 0, 0, 1, 0, 1.0], 2))


def test_relative_actions_do_not_change_when_the_whole_scene_turns():
    """Tool-frame relative: the same motion seen from a turned wrist gives the same actions."""
    poses = [(RNG.normal(size=3), Rotation.random(random_state=6)) for _ in TWO.arms]
    chunk = chunk_of(5)
    turn = Rotation.random(random_state=7)

    def turned(rows, width):
        out = rows.copy()
        for arm in range(len(TWO.arms)):
            a = slice(arm * width, arm * width + 9)
            out[..., a.start : a.start + 3] = turn.apply(rows[..., a.start : a.start + 3])
            out[..., a.start + 3 : a.start + 9] = rot6(turn * rotation(rows[..., a.start + 3 : a.start + 9]))
        return out

    state = state_of(poses)
    assert np.allclose(
        relative(TWO, chunk, state),
        relative(TWO, turned(chunk, TWO.action_width), turned(state, TWO.state_width)),
        atol=1e-9,
    )


def test_quaternion_rows_stay_in_one_hemisphere_and_come_back():
    R = Rotation.from_rotvec(np.linspace(0, 3.0, 31)[:, None] * [0, 0, 1.0])  # a turn past 90 deg
    chunk = np.concatenate([np.column_stack([np.zeros((31, 3)), rot6(R), np.zeros((31, 1))])] * 2, axis=1)
    q = quaternion_rows(TWO, chunk)
    assert np.all(np.sum(q[1:, 3:7] * q[:-1, 3:7], axis=1) > 0)
    assert np.allclose(from_quaternion_rows(TWO, q), chunk, atol=1e-9)


@pytest.mark.parametrize('layout', [TWO, Layout(('left',), gripper=False), Layout(('left', 'right'), legacy=True)])
def test_a_layout_is_read_back_from_its_names(layout):
    assert Layout.of(layout.state_names()) == layout
    assert len(layout.state_names()) == layout.state_width * len(layout.arms)
    assert len(layout.action_names()) == layout.action_width * len(layout.arms)
