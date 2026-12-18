"""Unified N-arm (single-arm or bimanual) ROS 2 policy execution runtime.

Streams merged action chunks to `baxter_teleop` via per-arm pose/path/trigger publishers.
A cuff squeeze pauses execution cleanly without ending the episode; release resumes on fresh chunks.
"""

import pathlib
from dataclasses import dataclass, replace

import numpy as np
from baxter_core_msgs.msg import DigitalIOState
from builtin_interfaces.msg import Time
from geometry_msgs.msg import PoseStamped
from moveit_msgs.msg import RobotTrajectory
from nav_msgs.msg import Path
from rclpy.qos import DurabilityPolicy, QoSProfile
from scipy.spatial.transform import Rotation, Slerp
from sensor_msgs.msg import Joy
from std_msgs.msg import Bool, Empty, Float32
from std_srvs.srv import SetBool

from .claim import Owner
from .stall_push import StallPush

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


class Runtime:
    """Unified engage/deadman gate for single-arm or bimanual pose chunks."""

    def __init__(self, node, cfg, merge=None, start=None, on_start=None, grippers=False):
        selected = cfg.get('arm', 'both')
        if selected == 'both':
            arm_names = ('left', 'right')
        elif selected in ('left', 'right'):
            arm_names = (selected,)
        else:
            raise ValueError(f"arm must be 'left', 'right', or 'both', got {selected!r}")
        if not set(arm_names) <= set(cfg.get('arms', {})):
            raise ValueError(f'runtime requires arm configs for {arm_names}')
        if any(not np.isfinite(float(cfg[key])) or float(cfg[key]) <= 0 for key in ('fps', 'publish_rate')):
            raise ValueError('fps and publish_rate must be finite and positive')

        self.node = node
        self.arm_names = arm_names
        self._clock_sample = None
        self.engaged = self.requested = self.held = self.fresh = False
        self.settled, self.accept_after = -np.inf, np.inf
        deadman = cfg['deadman']
        self.deadman_id = deadman['frame_id']
        self.deadman_button = int(deadman['button'])
        if self.deadman_button < 0:
            raise ValueError('deadman button must be nonnegative')
        self.alive = -np.inf if deadman.get('alive') else np.inf
        self.cuffs = {name: False for name in arm_names}
        self._squeezed = {name: False for name in arm_names}
        self._steering = {name: False for name in arm_names}

        self.offsets = {}
        self.height_correctors = {}
        self.stall_pushes = {}
        for name in arm_names:
            arm_cfg = cfg['arms'][name]
            offset = np.asarray(arm_cfg.get('offset', (0.0, 0.0, 0.0)), dtype=float)
            if offset.shape != (3,) or not np.isfinite(offset).all():
                raise ValueError(f'{name} offset must be three finite numbers (m)')
            self.offsets[name] = offset
            path = arm_cfg.get('height_corrector')
            if path:
                table = np.load(pathlib.Path(__file__).resolve().parents[3] / path)
                z, offsets = np.asarray(table['z'], float), np.asarray(table['offsets'], float)
                if (
                    z.ndim != 1
                    or offsets.shape[0] != len(z)
                    or not (np.diff(z) > 0).all()
                    or not np.isfinite(offsets).all()
                ):
                    raise ValueError(
                        f'{name} height_corrector must hold increasing z and finite (len(z), steps) offsets'
                    )
                self.height_correctors[name] = (z, offsets)
            if arm_cfg.get('stall_push'):
                self.stall_pushes[name] = StallPush(**arm_cfg['stall_push'])

        if isinstance(start, tuple) and len(arm_names) == 1:
            start = {arm_names[0]: start}
        self.arms = {
            name: _ArmChannel(self, cfg['arms'][name], cfg, merge, start=(start or {}).get(name), grippers=grippers)
            for name in arm_names
        }
        self.grippers = bool(grippers)
        self.on_start = on_start
        self.dt = next(iter(self.arms.values())).dt
        if any(arm.horizon is not None and arm.horizon < 2 for arm in self.arms.values()):
            raise ValueError('chunk horizon must contain at least two points')

        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.engaged_pub = node.create_publisher(Bool, cfg['engaged'], latched)
        homes = set()
        for name in arm_names:
            arm_cfg = cfg['arms'][name]
            node.create_subscription(PoseStamped, arm_cfg['tcp'], lambda msg, name=name: self._on_tcp(name, msg), 10)
            if arm_cfg.get('home'):
                homes.add(arm_cfg['home'])
            if arm_cfg.get('cuff'):
                node.create_subscription(
                    DigitalIOState, arm_cfg['cuff'], lambda msg, name=name: self._on_cuff(name, msg), 10
                )
            if arm_cfg.get('steering'):
                node.create_subscription(
                    Bool, arm_cfg['steering'], lambda msg, name=name: self._on_steering(name, msg), 10
                )
            if self.grippers:
                for button, value in (('upper', 1.0), ('lower', 0.0)):
                    topic = arm_cfg.get(f'{button}_button', f'/robot/digital_io/{name}_{button}_button/state')
                    node.create_subscription(
                        DigitalIOState, topic, lambda msg, name=name, value=value: self._on_button(name, value, msg), 10
                    )
        if cfg.get('home'):
            homes.add(cfg['home'])
        for topic in sorted(homes):
            node.create_subscription(Empty, topic, self._on_home, 10)
        node.create_subscription(Joy, deadman['topic'], self._on_joy, 10)
        if deadman.get('alive'):
            node.create_subscription(PoseStamped, deadman['alive'], lambda msg: setattr(self, 'alive', self._now()), 10)
        node.create_subscription(RobotTrajectory, cfg['chunk'], self._on_chunk, 10)
        self.source = Owner(node)
        node.create_service(SetBool, cfg['engage'], self._on_engage)
        node.create_timer(1.0 / float(cfg['publish_rate']), self._tick)
        self._announce()
        self.episodes = None
        if cfg.get('episodes'):
            from recorder.screen import SessionScreen

            from .episodes import Episodes

            screen = SessionScreen(node, cfg['episodes'].get('session')) if cfg['episodes'].get('screen') else None
            self.episodes = Episodes(self, cfg['episodes'], screen)

    @property
    def episode_active(self):
        return self.requested

    @property
    def correcting(self):
        return any(self.cuffs.values())

    def _now(self):
        sample = self._clock_sample
        return (sample if sample is not None else self.node.get_clock().now()).nanoseconds * 1e-9

    @staticmethod
    def _pose(position, quaternion):
        p, q = np.array(position, dtype=float), np.array(quaternion, dtype=float)
        if not np.isfinite(p).all() or not np.isfinite(q).all():
            raise ValueError('nonfinite pose')
        if abs(np.linalg.norm(q) - 1.0) > 1e-5:
            raise ValueError('quaternion must be normalized')
        return p, q

    @staticmethod
    def _seconds(stamp):
        if stamp.sec < 0 or not 0 <= stamp.nanosec < 1_000_000_000:
            raise ValueError('invalid timestamp')
        return (stamp.sec * 1_000_000_000 + stamp.nanosec) * 1e-9

    def _on_tcp(self, name, msg):
        p, q = msg.pose.position, msg.pose.orientation
        arm = self.arms[name]
        try:
            self._pose([p.x, p.y, p.z], [q.x, q.y, q.z, q.w])
        except ValueError:
            arm.tcp = None
            return
        arm._on_tcp(msg)
        if name in self.stall_pushes:
            self.stall_pushes[name].observe(self._now(), p.z)

    def _tcp_fresh(self, now):
        return all(arm.tcp is not None and 0 <= now - arm.tcp[2] < TCP_STALE for arm in self.arms.values())

    def _wanted(self, now):
        return self.requested or (self.held and now - self.alive < TCP_STALE)

    def _on_joy(self, msg):
        if msg.header.frame_id == self.deadman_id and len(msg.buttons) > self.deadman_button:
            self.held = bool(msg.buttons[self.deadman_button])
            if not self._wanted(self._now()):
                self._release(self._now())

    def _on_engage(self, request, response):
        self.requested = bool(request.data)
        if not self._wanted(self._now()):
            self._release(self._now())
        response.success = True
        response.message = 'engage requested' if self.requested else 'released'
        return response

    def _on_home(self, msg):
        self.requested = False
        for arm in self.arms.values():
            arm.hand, arm.hand_held = None, False
            if self.grippers:
                arm.trigger, arm.gripper_closed = 0.0, False
        self._release(self._now(), reset_settle=True)

    def _on_button(self, name, value, msg):
        arm = self.arms[name]
        if msg.state:
            arm.hand, arm.hand_held = value, True
        elif arm.hand_held:
            arm.hand_held, arm.hand_released = False, self._now()

    def _on_cuff(self, name, msg):
        self._squeezed[name] = bool(msg.state)
        self._update_cuffs()

    def _on_steering(self, name, msg):
        self._steering[name] = bool(msg.data)
        self._update_cuffs()

    def _update_cuffs(self):
        previous = any(self.cuffs.values())
        self.cuffs = {name: self._squeezed[name] and not self._steering[name] for name in self.cuffs}
        if previous or any(self.cuffs.values()):
            self._release(self._now(), reset_settle=True)

    def _announce(self):
        self.engaged_pub.publish(Bool(data=self.engaged))

    def _release(self, now, reset_settle=False):
        was_engaged = self.engaged
        self.engaged, self.accept_after = False, np.inf
        if was_engaged or reset_settle:
            self.settled = now
        for arm in self.arms.values():
            arm._released(arm.tcp is not None and 0 <= now - arm.tcp[2] < TCP_STALE)
            arm.chunks, arm.segment, arm.entry, arm.approach = [], None, None, None
            arm.accept_after, arm.ref, arm.last_goal = np.inf, None, None
            arm.settled = self.settled
        for push in self.stall_pushes.values():
            push.reset()
        if was_engaged:
            self._announce()

    def _approach(self, now):
        for arm in self.arms.values():
            if arm.start is not None:
                arm._approach(now)
            else:
                p, R = arm.hold
                arm._publish(p, R.as_quat(), None, engaged=True)
        if all(arm.start is None for arm in self.arms.values()):
            self.accept_after = now
            for arm in self.arms.values():
                arm.chunks, arm.segment, arm.accept_after = [], None, now
            if self.on_start is not None:
                self.on_start()

    def _on_chunk(self, msg):
        if not self.source.accepts(msg):
            return
        now = self._now()
        if any(arm.start is not None for arm in self.arms.values()):
            return
        if not self.engaged or not self._wanted(now) or not self._tcp_fresh(now) or any(self.cuffs.values()):
            return
        trajectory = msg.multi_dof_joint_trajectory
        grippers = msg.joint_trajectory.points
        expected_tcp = [f'{name}_tcp' for name in self.arm_names]
        expected_grip = [f'{name}_gripper' for name in self.arm_names]
        if (
            list(trajectory.joint_names) != expected_tcp
            or len(trajectory.points) < 2
            or (bool(grippers) != self.grippers)
            or (
                grippers
                and (
                    list(msg.joint_trajectory.joint_names) != expected_grip
                    or len(grippers) != len(trajectory.points)
                    or any(len(p.positions) != len(self.arm_names) for p in grippers)
                )
            )
        ):
            return
        try:
            t0 = self._seconds(msg.joint_trajectory.header.stamp)
            other_stamp = self._seconds(trajectory.header.stamp)
            if other_stamp != 0 and other_stamp != t0:
                return
            if t0 < self.accept_after or t0 > now:
                return
            times = t0 + np.array([self._seconds(p.time_from_start) for p in trajectory.points])
            if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
                return
            poses = {name: ([], []) for name in self.arm_names}
            for point in trajectory.points:
                if len(point.transforms) != len(self.arm_names):
                    return
                for name, transform in zip(self.arm_names, point.transforms):
                    p, q = transform.translation, transform.rotation
                    p, q = self._pose([p.x, p.y, p.z], [q.x, q.y, q.z, q.w])
                    poses[name][0].append(p)
                    poses[name][1].append(q)
            triggers = (
                {name: np.clip([p.positions[i] for p in grippers], 0.0, 1.0) for i, name in enumerate(self.arm_names)}
                if grippers
                else None
            )
            if triggers is not None and not all(np.isfinite(v).all() for v in triggers.values()):
                return
            chunks = {}
            for name, arm in self.arms.items():
                n = arm.horizon or len(times)
                if times[:n][-1] < now:
                    return
                p, q = poses[name]
                points = np.array(p[:n]) + self.offsets[name]
                if name in self.height_correctors:
                    z, offsets = self.height_correctors[name]
                    step = np.array([np.interp(arm.tcp[0][2], z, offsets[:, k]) for k in range(offsets.shape[1])])
                    points[:, 2] += step[np.minimum(np.arange(len(points)), len(step) - 1)]
                if name in self.stall_pushes:
                    points[:, 2] -= self.stall_pushes[name].update(now, times[:n], np.array(p[:n])[:, 2])
                trigger = None if triggers is None else triggers[name][:n].copy()
                chunks[name] = Chunk(times[:n].copy(), points, Rotation.from_quat(q[:n]), trigger, now)
        except (ValueError, TypeError, OverflowError):
            return
        for name, arm in self.arms.items():
            arm.chunks.append(chunks[name])
            if arm.hand is not None and not arm.hand_held and t0 > arm.hand_released:
                arm.hand = None

    def _covered(self, t):
        return all(
            any(c.t[0] <= t <= c.end and c.arrival <= t + 1e-9 for c in arm.chunks) for arm in self.arms.values()
        )

    def _tick(self):
        self._clock_sample = self.node.get_clock().now()
        try:
            self._tick_at(self._now())
        finally:
            self._clock_sample = None

    def _tick_at(self, now):
        fresh = self._tcp_fresh(now)
        if fresh and not self.fresh:
            self.settled = max(self.settled, now)
        self.fresh = fresh
        if not fresh or not self._wanted(now) or any(self.cuffs.values()):
            self._release(now)
            return
        if not self.engaged:
            if any(arm.frozen is None for arm in self.arms.values()) or now - self.settled < SETTLE:
                self._release(now)
                return
            self.engaged, self.accept_after = True, now
            for arm in self.arms.values():
                p, q, _ = arm.tcp
                R = Rotation.from_quat(q)
                arm.engaged, arm.accept_after, arm.settled = True, now, self.settled
                arm.ref = (p, R, arm.frozen[0], Rotation.from_quat(arm.frozen[1]))
                arm.hold, arm.last_goal = (p, R), (p, R)
            self._announce()
        if any(arm.start is not None for arm in self.arms.values()):
            self._approach(now)
            return
        if not self._covered(now):
            for arm in self.arms.values():
                arm.hold = arm.last_goal
                arm.segment, arm.entry = None, None
        first = next(iter(self.arms.values()))
        if first.segment is None or now - first.segment[0] >= self.dt:
            for arm in self.arms.values():
                arm._policy_step(now)
        for arm in self.arms.values():
            start, (p0, R0, trigger), (p1, R1) = arm.segment
            a = min((now - start) * arm.fps, 1.0)
            R = Slerp([0.0, 1.0], Rotation.concatenate([R0, R1]))(a)
            arm._publish(p0 + a * (p1 - p0), R.as_quat(), trigger, engaged=True)
