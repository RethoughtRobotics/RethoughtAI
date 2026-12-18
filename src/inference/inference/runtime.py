"""Unified N-arm (single-arm or bimanual) ROS 2 policy execution runtime.

Streams merged action chunks to `baxter_teleop` via per-arm pose/path/trigger publishers.
A cuff squeeze pauses execution cleanly without ending the episode; release resumes on fresh chunks.
"""

import numpy as np
from baxter_core_msgs.msg import DigitalIOState
from geometry_msgs.msg import PoseStamped
from moveit_msgs.msg import RobotTrajectory
from rclpy.qos import DurabilityPolicy, QoSProfile
from scipy.spatial.transform import Rotation, Slerp
from sensor_msgs.msg import Joy
from std_msgs.msg import Bool, Empty
from std_srvs.srv import SetBool

from .arm_channel import (
    APPROACH_SPEED,
    ENGAGED_JITTER,
    ENTRY_RAMP,
    MERGES,
    RESUME_RAMP,
    SETTLE,
    START_TOLERANCE,
    TCP_STALE,
    Chunk,
    _ArmChannel,
    blend,
    check_merge,
    continuous,
)
from .claim import Owner

__all__ = [
    'APPROACH_SPEED',
    'Chunk',
    'ENGAGED_JITTER',
    'ENTRY_RAMP',
    'MERGES',
    'RESUME_RAMP',
    'Runtime',
    'SETTLE',
    'START_TOLERANCE',
    'TCP_STALE',
    '_ArmChannel',
    'blend',
    'check_merge',
    'continuous',
]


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
        for name in arm_names:
            arm_cfg = cfg['arms'][name]
            offset = np.asarray(arm_cfg.get('offset', (0.0, 0.0, 0.0)), dtype=float)
            if offset.shape != (3,) or not np.isfinite(offset).all():
                raise ValueError(f'{name} offset must be three finite numbers (m)')
            self.offsets[name] = offset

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
