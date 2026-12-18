"""The pose representation of every dataset, model and plan: the one place it is defined.

A rotation is its matrix's first two columns (6 numbers), mapped back by Gram-Schmidt. Unlike a quaternion it has
no second value for the same rotation (q and -q), so a model never learns, nor blends between, two encodings of one
pose: a quaternion policy turned past its demos flipped sign inside a plan, a 177 deg step in 40 ms.
  Zhou, Barnes, Lu, Yang, Li, "On the Continuity of Rotation Representations in Neural Networks", CVPR 2019.

Datasets store absolute poses. A model sees each action chunk relative to the pose it starts from, in that pose's
own frame (the tool frame): T_t^-1 T_{t+k}, as UMI and its successors train.
  Chi et al., "Universal Manipulation Interface", RSS 2024, relative trajectory actions.

Rows, per arm in order: state [x y z, r1 (3), r2 (3), gripper?, 7 joints], action [x y z, r1, r2, gripper?],
where r1, r2 are the first and second matrix columns. Several arms prefix each name with the arm (left.tcp.x).
Datasets exported before this module store a quaternion [qx qy qz qw] in place of r1 r2 (`Layout.legacy`).
"""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

JOINTS = ('s0', 's1', 'e0', 'e1', 'w0', 'w1', 'w2')
POSE = ('x', 'y', 'z', 'r1x', 'r1y', 'r1z', 'r2x', 'r2y', 'r2z')
QUATERNION_POSE = ('x', 'y', 'z', 'qx', 'qy', 'qz', 'qw')
RELATIVE = 'relative6d'  # the name a checkpoint's actions.json gives this representation
BIMANUAL = ('left', 'right')


def parse_arms(spec) -> tuple[str, ...]:
    """Normalize arm spec ('left', 'right', 'both', 'left,right', or sequence) to canonical tuple."""
    if isinstance(spec, str):
        parts = tuple(p.strip() for p in spec.split(',') if p.strip())
    else:
        parts = tuple(spec)
    if parts == ('both',):
        return BIMANUAL
    if not parts or not set(parts) <= set(BIMANUAL) or len(parts) != len(set(parts)):
        raise ValueError(f"arms must be 'left', 'right', 'both', or 'left,right'; got {spec!r}")
    return parts


# The pose of a plan as servers and runtimes exchange it in ROS messages: [x y z qx qy qz qw, gripper?] per arm, the
# quaternion layout quaternion datasets were stored in.
def message_layout(gripper, arms=BIMANUAL):
    return Layout(tuple(arms), gripper, legacy=True)


def rot6(rotation):
    """(..., 6) first and second columns of each rotation's matrix."""
    m = rotation.as_matrix()
    return np.concatenate([m[..., :, 0], m[..., :, 1]], axis=-1)


def rotation(r6):
    """The Rotation(s) nearest (..., 6) columns, by Gram-Schmidt: the first column normalized, the second made
    orthogonal to it and normalized, the third their cross product."""
    r6 = np.asarray(r6, dtype=float)
    a, b = r6[..., :3], r6[..., 3:6]
    x = a / np.linalg.norm(a, axis=-1, keepdims=True)
    y = b - np.sum(x * b, axis=-1, keepdims=True) * x
    y = y / np.linalg.norm(y, axis=-1, keepdims=True)
    return Rotation.from_matrix(np.stack([x, y, np.cross(x, y)], axis=-1))


@dataclass(frozen=True)
class Layout:
    """Which arms, in order, and whether each has a gripper column; `legacy`: quaternion poses."""

    arms: tuple
    gripper: bool = True
    legacy: bool = False

    @property
    def pose(self):
        return QUATERNION_POSE if self.legacy else POSE

    def _prefix(self, arm):
        return f'{arm}.' if len(self.arms) > 1 else ''

    def state_names(self):
        grip = ['gripper'] if self.gripper else []
        return [
            f'{self._prefix(a)}{n}'
            for a in self.arms
            for n in [f'tcp.{x}' for x in self.pose] + grip + [f'{a}_{j}' for j in JOINTS]
        ]

    def action_names(self):
        grip = ['gripper'] if self.gripper else []
        return [f'{self._prefix(a)}{n}' for a in self.arms for n in [f'goal.{x}' for x in self.pose] + grip]

    @property
    def state_width(self):  # per arm
        return len(self.pose) + self.gripper + len(JOINTS)

    @property
    def action_width(self):
        return len(self.pose) + self.gripper

    @property
    def state_size(self):  # all arms
        return self.state_width * len(self.arms)

    @property
    def action_size(self):
        return self.action_width * len(self.arms)

    def state_pose(self, arm):
        """The columns of arm number `arm`'s pose in a state row."""
        return slice(arm * self.state_width, arm * self.state_width + len(self.pose))

    def action_pose(self, arm):
        """The columns of arm number `arm`'s pose in an action row."""
        return slice(arm * self.action_width, arm * self.action_width + len(self.pose))

    def action_gripper(self, arm):
        """The column of arm number `arm`'s gripper in an action row (layouts with grippers)."""
        return arm * self.action_width + len(self.pose)

    def current(self):
        """This layout with 6-D rotations: what `to_current` makes of its rows."""
        return Layout(self.arms, self.gripper, False)

    @classmethod
    def of(cls, state_names):
        """The layout a dataset's observation.state names spell."""
        names = list(state_names)
        joints = [n.split('.')[-1] for n in names if n.split('.')[-1].endswith('_s0')]
        layout = cls(
            tuple(j[: -len('_s0')] for j in joints),
            gripper=any(n.split('.')[-1] == 'gripper' for n in names),
            legacy=any(n.endswith('tcp.qx') for n in names),
        )
        if layout.state_names() != names:
            raise ValueError(f'observation.state names {names} are not a pose layout')
        return layout


def _columns(layout, rows, arm, width):
    """(position (..., 3), Rotation, rest (..., k)) of one arm's columns in rows (..., width * arms)."""
    a = rows[..., arm * width : (arm + 1) * width]
    if layout.legacy:
        return a[..., :3], Rotation.from_quat(a[..., 3:7].reshape(-1, 4)), a[..., 7:]
    return a[..., :3], rotation(a[..., 3:9].reshape(-1, 6)), a[..., 9:]


def to_current(layout, state=None, action=None):
    """(state, action) rows of `layout` with each quaternion replaced by its 6-D rotation (as given when already
    6-D); either may be None."""
    out = []
    for rows, width in ((state, layout.state_width), (action, layout.action_width)):
        if rows is None or not layout.legacy:
            out.append(rows)
            continue
        rows = np.asarray(rows, dtype=float)
        parts = []
        for arm in range(len(layout.arms)):
            p, R, rest = _columns(layout, rows, arm, width)
            parts += [p, rot6(R).reshape(*p.shape[:-1], 6), rest]
        out.append(np.concatenate(parts, axis=-1))
    return tuple(out)


def relative(layout, chunk, state):
    """Absolute action rows (K, A) as each arm's pose relative to its pose in `state` (S,), in that pose's frame:
    position R_t^T (p - p_t), rotation R_t^T R; the gripper as given. 6-D layout."""
    chunk, state = np.asarray(chunk, dtype=float), np.asarray(state, dtype=float)
    parts = []
    for arm in range(len(layout.arms)):
        p_t, R_t, _ = _columns(layout, state, arm, layout.state_width)
        p, R, rest = _columns(layout, chunk, arm, layout.action_width)
        inverse = R_t[0].inv()
        parts += [inverse.apply(p - p_t), rot6(inverse * R), rest]
    return np.concatenate(parts, axis=-1)


def absolute(layout, chunk, state):
    """Inverse of `relative`: relative action rows (K, A) back to absolute poses from `state` (S,)."""
    chunk, state = np.asarray(chunk, dtype=float), np.asarray(state, dtype=float)
    parts = []
    for arm in range(len(layout.arms)):
        p_t, R_t, _ = _columns(layout, state, arm, layout.state_width)
        p, R, rest = _columns(layout, chunk, arm, layout.action_width)
        parts += [p_t + R_t[0].apply(p), rot6(R_t[0] * R), rest]
    return np.concatenate(parts, axis=-1)


def quaternion_rows(layout, chunk):
    """6-D action rows (K, A) as [x y z qx qy qz qw, gripper?] per arm, for ROS messages: each arm's quaternions in
    one hemisphere along the chunk (consecutive dot products >= 0), the first with qw >= 0."""
    chunk = np.asarray(chunk, dtype=float)
    parts = []
    for arm in range(len(layout.arms)):
        p, R, rest = _columns(layout, chunk, arm, layout.action_width)
        q = R.as_quat()
        q[0] *= 1 if q[0, 3] >= 0 else -1
        for k in range(1, len(q)):
            if q[k] @ q[k - 1] < 0:
                q[k] = -q[k]
        parts += [p, q, rest]
    return np.concatenate(parts, axis=-1)


def from_quaternion_rows(layout, rows):
    """Inverse of `quaternion_rows`: [x y z qx qy qz qw, gripper?] per arm to 6-D action rows."""
    return to_current(Layout(layout.arms, layout.gripper, True), action=rows)[1]


def model_rows(layout, state, chunk=None):
    """What a relative6d model sees of dataset rows in `layout`: (state (S,) or (H, S) with 6-D rotations, the
    action chunk (K, A) relative to the newest state row, or None without `chunk`)."""
    state, chunk = to_current(layout, state=np.asarray(state, dtype=float), action=chunk)
    current = layout.current()
    newest = state if state.ndim == 1 else state[-1]
    return state, None if chunk is None else relative(current, chunk, newest)
