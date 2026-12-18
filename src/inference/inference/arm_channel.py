"""Per-arm chunk merging, pose blending, and ROS 2 target/path publishing."""

from dataclasses import dataclass, replace

import numpy as np
from builtin_interfaces.msg import Time
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path
from scipy.spatial.transform import Rotation
from std_msgs.msg import Float32

TCP_STALE = 0.2  # s
APPROACH_SPEED = (0.05, np.radians(15.0))  # m/s, rad/s toward a start pose
START_TOLERANCE = (0.005, np.radians(2.0))  # m, rad
ENGAGED_JITTER = 1e-6  # m: prevents teleop from treating an unchanged engaged pose as a released clutch
SETTLE = 0.3  # s
MERGES = ('ensemble', 'latest', 'ramp')
ENTRY_RAMP = 1.0  # s
RESUME_RAMP = 0.3  # s


def continuous(q):
    """Ensure consecutive quaternions lie in the same hemisphere for interpolation."""
    q = np.array(q, dtype=float)
    flips = np.cumsum(np.r_[0, np.einsum('ij,ij->i', q[1:], q[:-1]) < 0]) % 2 == 1
    q[flips] *= -1
    return q


@dataclass
class Chunk:
    """TCP targets and optional gripper triggers at times `t` (s, ROS clock)."""

    t: np.ndarray
    positions: np.ndarray
    rotations: Rotation
    triggers: np.ndarray | None
    arrival: float

    def __post_init__(self):
        self.quats = continuous(self.rotations.as_quat())

    @property
    def end(self):
        return self.t[-1]

    def sample(self, t):
        """Return `(position, quaternion, trigger)` at time `t` using linear/nlerp interpolation."""
        i = int(np.clip(np.searchsorted(self.t, t, side='right') - 1, 0, len(self.t) - 2))
        a = float(np.clip((t - self.t[i]) / (self.t[i + 1] - self.t[i]), 0.0, 1.0))
        q = (1 - a) * self.quats[i] + a * self.quats[i + 1]
        trigger = None if self.triggers is None else (1 - a) * self.triggers[i] + a * self.triggers[i + 1]
        return (1 - a) * self.positions[i] + a * self.positions[i + 1], q / np.linalg.norm(q), trigger

    def at(self, t):
        """Return `(position, Rotation, trigger)` at time `t`."""
        p, q, trigger = self.sample(t)
        return p, Rotation.from_quat(q), trigger

    def reanchored(self, p_from, R_from, p_to, R_to, arrival=None):
        """Shift a chunk's anchor from `(p_from, R_from)` to `(p_to, R_to)`."""
        return replace(
            self,
            positions=p_to + (self.positions - p_from),
            rotations=self.rotations * R_from.inv() * R_to,
            arrival=self.arrival if arrival is None else arrival,
        )


def blend(x, y, w):
    """Interpolate `(position, Rotation, trigger)` fraction `w` of the way from `x` to `y`."""
    R = x[1] * Rotation.from_rotvec(w * (x[1].inv() * y[1]).as_rotvec())
    trigger = y[2] if x[2] is None else x[2] if y[2] is None else (1 - w) * x[2] + w * y[2]
    return (1 - w) * x[0] + w * y[0], R, trigger


def check_merge(merge, chunk_size, every=1, fps=25.0):
    """Validate chunk merge settings; return a warning string if risky, else None."""
    kind = merge.get('type', 'ensemble')
    if kind not in MERGES:
        raise ValueError(f'merge type {kind!r}: one of {", ".join(MERGES)}')
    chunk_size = min(chunk_size, int(merge.get('horizon') or chunk_size))
    if every >= chunk_size:
        raise ValueError(f'every ({every}) must be below the chunk size ({chunk_size}), or the chunks leave gaps')
    latch = merge.get('gripper_latch')
    if latch is not None and not (len(latch) == 2 and 0.0 <= latch[0] < latch[1] <= 1.0):
        raise ValueError(f'gripper_latch {latch}: [open below, close above], 0 <= open < close <= 1')
    lead = float(merge.get('lead') or 0.0)
    if lead < 0 or float(merge.get('gripper_lead') or 0.0) < 0:
        raise ValueError(f'lead ({lead}) and gripper_lead must be >= 0')
    if lead and (lead + 0.2) * fps + every > chunk_size:
        return (
            f'lead {lead} s + ~0.2 s latency + every {every} steps exceeds a chunk ({chunk_size} steps): '
            "the arm waits at each chunk's end; predict more often or lower the lead"
        )
    if kind == 'ensemble' and merge.get('ramp') is not None:
        ramp = int(merge['ramp'])
        if not 0 < ramp < chunk_size:
            raise ValueError(f'ensemble ramp ({ramp}) must be in 1 .. chunk size - 1 ({chunk_size - 1})')
    if kind == 'ramp':
        ramp = int(merge['ramp'])
        if not 0 < ramp < chunk_size:
            raise ValueError(f'ramp ({ramp}) must be in 1 .. chunk size - 1 ({chunk_size - 1})')
        if ramp > chunk_size - every:
            return (
                f"ramp ({ramp}) is longer than a chunk's overlap with the next ({chunk_size - every}): "
                'crossfades are cut short'
            )
    return None


class _ArmChannel:
    """Per-arm chunk merger, interpolator, and target/path/trigger publisher."""

    def __init__(self, owner, arm_cfg, cfg, merge, start=None, grippers=False):
        self.owner = owner
        self.node = owner.node
        self.fps = float(cfg['fps'])
        self.dt = 1.0 / self.fps
        self.merge = merge or {
            'type': 'ensemble' if cfg.get('temporal_ensemble_coeff') is not None else 'latest',
            'coeff': cfg.get('temporal_ensemble_coeff'),
        }
        self.horizon = int(self.merge['horizon']) if self.merge.get('horizon') else None
        self.entry_ramp = float(cfg.get('entry_ramp', ENTRY_RAMP))
        self.path_steps = int(cfg.get('path_steps', 16))
        self.tcp = None  # (position, quaternion, receive time)
        self.frozen = None  # (position, quaternion) target held while released
        self.settled = -np.inf
        self.ref = None  # (TCP p, TCP R, target p, target R) at engage
        self.trigger = None
        self.gripper_closed = False
        self.engaged = False
        self.step = 0
        self.chunks = []
        self.accept_after = np.inf
        self.segment = None
        self.hold = None
        self.last_goal = None
        self.entry = None
        self.start = start
        self.approach = None
        self.published = None
        self.jitter = ENGAGED_JITTER
        self.hand, self.hand_held, self.hand_released = None, False, -np.inf

        self.target_pub = self.node.create_publisher(PoseStamped, arm_cfg['target'], 10)
        self.path_pub = self.node.create_publisher(Path, arm_cfg['path'], 10) if arm_cfg.get('path') else None
        self.trigger_pub = (
            self.node.create_publisher(Float32, arm_cfg['trigger'], 10) if grippers and arm_cfg.get('trigger') else None
        )

    def _on_tcp(self, msg):
        p, o = msg.pose.position, msg.pose.orientation
        self.tcp = (np.array([p.x, p.y, p.z]), np.array([o.x, o.y, o.z, o.w]), self.owner._now())

    def _released(self, tcp_fresh):
        if self.engaged:
            self.engaged, self.frozen, self.settled = False, self.published, self.owner._now()
        if self.frozen is None and tcp_fresh:
            self.frozen, self.settled = (self.tcp[0], self.tcp[1]), self.owner._now()
        if self.frozen is not None:
            self._publish(*self.frozen, self.trigger)

    def _approach(self, now):
        p_goal, R_goal = self.start[0], Rotation.from_quat(self.start[1])
        p_tcp, q_tcp, _ = self.tcp
        if self.approach is None:
            self.approach = (now, p_tcp, Rotation.from_quat(q_tcp))
            self.node.get_logger().info(
                f'Moving to the start pose, {1000 * np.linalg.norm(p_goal - p_tcp):.0f} mm away'
            )
        t, p, R = self.approach
        dt = now - t
        step = p_goal - p
        p = p + step * min(1.0, APPROACH_SPEED[0] * dt / max(np.linalg.norm(step), 1e-9))
        turn = (R_goal * R.inv()).as_rotvec()
        R = Rotation.from_rotvec(turn * min(1.0, APPROACH_SPEED[1] * dt / max(np.linalg.norm(turn), 1e-9))) * R
        self.approach = (now, p, R)
        self._publish(p, R.as_quat(), None, engaged=True)
        if self.path_pub is not None:
            gq = R.as_quat()
            path = Path()
            path.header.frame_id = 'base'
            for k in range(self.path_steps):
                wp = PoseStamped()
                wp.header.frame_id = 'base'
                due = now + k * self.dt
                wp.header.stamp = Time(sec=int(due), nanosec=int(round((due % 1.0) * 1e9)) % 1_000_000_000)
                wp.pose.position.x, wp.pose.position.y, wp.pose.position.z = (float(x) for x in p)
                wp.pose.orientation.x, wp.pose.orientation.y, wp.pose.orientation.z, wp.pose.orientation.w = (
                    float(x) for x in gq
                )
                path.poses.append(wp)
            self.path_pub.publish(path)
        if (
            np.linalg.norm(p_tcp - p_goal) < START_TOLERANCE[0]
            and (Rotation.from_quat(q_tcp).inv() * R_goal).magnitude() < START_TOLERANCE[1]
        ):
            self.node.get_logger().info('At the start pose: running the policy')
            self.start, self.hold, self.accept_after = None, (p, R), now

    def _policy_step(self, now):
        t = now if self.segment is None else self.segment[0] + self.dt
        self.chunks = [c for c in self.chunks if c.end >= t]
        if self.merge['type'] != 'ensemble':
            settle = 0.0 if self.merge['type'] == 'latest' else (int(self.merge['ramp']) + 1) * self.dt
            done = [i for i, c in enumerate(self.chunks) if c.arrival + settle <= t]
            self.chunks = self.chunks[done[-1] :] if done else self.chunks
        merged, merged_next = self._combine(t), self._combine(t + self.dt)
        if merged is None:
            self.entry, current = None, (*self.hold, self.trigger)
        else:
            if self.entry is None:
                self.entry = (t, (*self.hold, self.trigger), self.entry_ramp)
            current = self._entered(t, merged)
        following = current if merged is None or merged_next is None else self._entered(t + self.dt, merged_next)
        self.hold = current[:2]
        self.segment = (t, current, following[:2])
        if self.path_pub is not None:
            self._publish_path(t, current, following)
        self.step += 1

    def _publish_path(self, t, current, following):
        goals = [(t, current[:2]), (t + self.dt, following[:2])]
        for k in range(2, self.path_steps):
            merged = self._combine(t + k * self.dt)
            if merged is None:
                break
            goals.append((
                t + k * self.dt,
                (merged if self.entry is None else self._entered(t + k * self.dt, merged))[:2],
            ))
        path = Path()
        path.header.frame_id = 'base'
        for due, (position, rotation) in goals:
            pose = PoseStamped()
            pose.header.frame_id = 'base'
            pose.header.stamp = Time(sec=int(due), nanosec=int(round((due % 1.0) * 1e9)) % 1_000_000_000)
            p, o = pose.pose.position, pose.pose.orientation
            p.x, p.y, p.z = (float(x) for x in position)
            o.x, o.y, o.z, o.w = (float(x) for x in rotation.as_quat())
            path.poses.append(pose)
        self.path_pub.publish(path)

    def _entered(self, t, merged):
        start, hold, ramp = self.entry
        w = (t - start) / ramp if ramp > 0 else 1.0
        return merged if w >= 1.0 else blend(hold, merged, max(w, 0.0))

    def _combine(self, t):
        if not self.owner._covered(t):
            return None
        covering = [c for c in self.chunks if c.t[0] <= t <= c.end and c.arrival <= t + 1e-9]
        if not covering:
            return None
        lead = float(self.merge.get('lead') or 0.0)
        gripper_lead = float(self.merge.get('gripper_lead') or 0.0)

        def sample(c):
            if not lead and not gripper_lead:
                return c.sample(t)
            p, q, _ = c.sample(min(t + lead, c.end))
            return p, q, c.sample(min(t + gripper_lead, c.end))[2]

        def at(c):
            p, q, trigger = sample(c)
            return p, Rotation.from_quat(q), trigger

        kind = self.merge['type']
        if kind == 'latest':
            return at(covering[-1])
        if kind == 'ensemble':
            samples = [sample(c) for c in covering]
            w = np.exp(-float(self.merge['coeff']) * np.arange(len(samples)))
            if self.merge.get('ramp'):
                span = int(self.merge['ramp']) + 1.0
                w = w * [min(1.0, ((t - c.arrival) * self.fps + 1.0) / span) for c in covering]
            w /= w.sum()
            trigger = None if samples[0][2] is None else float(w @ [s[2] for s in samples])
            return (
                w @ np.array([s[0] for s in samples]),
                Rotation.from_quat([s[1] for s in samples]).mean(weights=w),
                trigger,
            )
        samples = [at(c) for c in covering]
        ramp = int(self.merge['ramp'])
        merged = samples[0]
        for older, chunk, sample_val in zip(covering, covering[1:], samples[1:]):
            overlap = (older.end - chunk.arrival) * self.fps
            span = max(1.0, min(ramp + 1.0, overlap))
            merged = blend(merged, sample_val, min(1.0, ((t - chunk.arrival) * self.fps + 1.0) / span))
        return merged

    def _latched(self, trigger):
        latch = self.merge.get('gripper_latch')
        if not latch:
            return trigger
        if trigger >= latch[1]:
            self.gripper_closed = True
        elif trigger <= latch[0]:
            self.gripper_closed = False
        return 1.0 if self.gripper_closed else 0.0

    def _publish(self, position, quaternion, trigger, engaged=False):
        if engaged:
            self.last_goal = (np.array(position, dtype=float), Rotation.from_quat(quaternion))
        if self.hand is not None:
            trigger = self.hand
        position = np.asarray(position, dtype=float)
        if engaged:
            p0, R0, fp, fR = self.ref
            position = position - p0 + fp
            quaternion = (Rotation.from_quat(quaternion) * R0.inv() * fR).as_quat()
            if self.published is not None and np.array_equal(position, self.published[0]):
                self.jitter = -self.jitter
                position = position + [self.jitter, 0.0, 0.0]
        self.published = (position, np.asarray(quaternion, dtype=float))
        msg = PoseStamped()
        sample = self.owner._clock_sample
        stamp = (sample if sample is not None else self.node.get_clock().now()).to_msg()
        msg.header.stamp, msg.header.frame_id = stamp, 'base'
        p, o = msg.pose.position, msg.pose.orientation
        p.x, p.y, p.z = (float(x) for x in position)
        o.x, o.y, o.z, o.w = (float(x) for x in quaternion)
        self.target_pub.publish(msg)
        if trigger is not None and self.trigger_pub is not None:
            self.trigger = self._latched(float(trigger)) if engaged else float(trigger)
            self.trigger_pub.publish(Float32(data=self.trigger))
