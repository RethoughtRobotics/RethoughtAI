"""Atomic two-arm execution using Runtime's merge and teleop mapping: poses, and the grippers for a checkpoint
that plans them.

Only the coordinator owns ROS callbacks and a timer. Arm runtimes never create services, subscriptions or timers,
and create a gripper (trigger) publisher only with `grippers`: Runtime also writes the trigger on its own (open on
stop and home), which must never reach the grippers of a pose-only run. A cuff correction is a release of the whole
run, not Runtime's independent single-arm re-anchoring. While an arm's teleop steers (`steering`, BaxterSDK
run_teleop.sh --steer or --stiffness: a squeeze moves or softens the playing plan, position control kept), its squeeze
is no correction and the run goes on, as Runtime's `correcting` rule.
"""

import pathlib

import numpy as np
from baxter_core_msgs.msg import DigitalIOState
from geometry_msgs.msg import PoseStamped
from moveit_msgs.msg import RobotTrajectory
from nav_msgs.msg import Path
from rclpy.qos import DurabilityPolicy, QoSProfile
from scipy.spatial.transform import Rotation, Slerp
from sensor_msgs.msg import Joy
from std_msgs.msg import Bool, Empty, Float32
from std_srvs.srv import SetBool

from .runtime import SETTLE, TCP_STALE, Chunk, Runtime
from .stall_push import StallPush


class _SilentPublisher:
    def publish(self, msg):
        pass


class _ArmNode:
    """Expose only target output (the pose stream and the timed path) and the coordinator's sampled tick clock."""

    def __init__(self, owner, grippers=False):
        self.owner, self.grippers = owner, grippers

    def create_subscription(self, *args, **kwargs):
        pass

    def create_service(self, *args, **kwargs):
        pass

    def create_timer(self, *args, **kwargs):
        pass

    def create_publisher(self, msg_type, topic, qos):
        if msg_type in (PoseStamped, Path) or (self.grippers and msg_type is Float32):
            return self.owner.node.create_publisher(msg_type, topic, qos)
        return _SilentPublisher()

    def get_logger(self):
        return self.owner.node.get_logger()

    def get_clock(self):
        return self

    def now(self):
        sample = self.owner._clock_sample
        return sample if sample is not None else self.owner.node.get_clock().now()


class _ArmRuntime(Runtime):
    def __init__(self, owner, cfg, merge, start=None, grippers=False):
        self.owner = owner
        self.last_goal = None
        # The operator's gripper (1 closed, 0 open) from the cuff buttons: it replaces the plan's while a button is
        # held and after, until a plan observed after the release arrives (BimanualRuntime._on_button, _on_chunk).
        self.hand, self.hand_held, self.hand_released = None, False, -np.inf
        super().__init__(_ArmNode(owner, grippers), cfg, merge=merge, start=start)

    def _combine(self, t):
        # Coverage is an AND, even if an arm's state accidentally loses a chunk.
        return super()._combine(t) if self.owner._covered(t) else None

    def _publish(self, position, quaternion, trigger, engaged=False):
        if engaged:
            self.last_goal = (np.array(position, dtype=float), Rotation.from_quat(quaternion))
        # A trigger only from a plan that carries grippers (BimanualRuntime._on_chunk); pose-only plans leave it None.
        # The operator's button command wins over it, engaged or released (Runtime._released resends the last one).
        if self.hand is not None:
            trigger = self.hand
        super()._publish(position, quaternion, trigger, engaged=engaged)


class BimanualRuntime:
    """One engage/deadman gate for ['left_tcp', 'right_tcp'] pose chunks.

    Observation stamps use joint_trajectory.header, as in Runtime. An optional
    nonzero multi-DOF header stamp must agree. All poses (including TCP input) must
    have finite coordinates and unit quaternions, within 1e-5. With `grippers`, a plan carries
    joint_trajectory left_gripper/right_gripper (one point per pose point, 0 open .. 1 closed), published as each
    arm's trigger for the teleop to command its gripper (run_teleop.sh without --no-gripper).
    """

    def __init__(self, node, cfg, merge=None, start=None, on_start=None, grippers=False):
        """`grippers`: the checkpoint plans each arm's gripper (policies.bimanual_grippers); without it, gripper points
        are refused and nothing reaches a trigger topic. `start` ({'left': (p, q), 'right': (p, q)}, a shadow rollout's recorded start): once engaged, both arms
        move there first (Runtime._approach), then `on_start` runs (e.g. the episode's cameras start playing),
        and only chunks that arrive after that are played."""
        if cfg.get('arm') != 'both' or set(cfg['arms']) != {'left', 'right'}:
            raise ValueError('bimanual runtime requires arm: both and left/right arms')
        if any(not np.isfinite(float(cfg[key])) or float(cfg[key]) <= 0 for key in ('fps', 'publish_rate')):
            raise ValueError('fps and publish_rate must be finite and positive')
        self.node = node
        self._clock_sample = None
        self.engaged = self.requested = self.held = self.fresh = False
        self.settled, self.accept_after = -np.inf, np.inf
        deadman = cfg['deadman']
        self.deadman_id = deadman['frame_id']
        self.deadman_button = int(deadman['button'])
        if self.deadman_button < 0:
            raise ValueError('deadman button must be nonnegative')
        self.alive = -np.inf if deadman.get('alive') else np.inf
        self.cuffs = {'left': False, 'right': False}  # squeezed and not steered: a correction that releases the run
        self._squeezed = {'left': False, 'right': False}
        self._steering = {'left': False, 'right': False}
        # An arm's `offset` (m, base frame) shifts every plan point: the playback servo stops short of a goal the
        # demonstrator reached by pressing (a brush on the table), so a goal set deeper presses harder.
        self.offsets = {}
        for name in self.cuffs:
            offset = np.asarray(cfg['arms'][name].get('offset', (0.0, 0.0, 0.0)), dtype=float)
            if offset.shape != (3,) or not np.isfinite(offset).all():
                raise ValueError(f'{name} offset must be three finite numbers (m)')
            self.offsets[name] = offset
        # An arm's `height_corrector` (.npz: brush z grid `z` and per-step z offsets `offsets`, m) adds a z offset
        # per plan step, looked up at the arm's height when the plan arrives. Learned from corrections, it undoes
        # the policy's plans lifting the brush off the table (reports/2026-12-08-height-corrector).
        self.height_correctors = {}
        for name in self.cuffs:
            path = cfg['arms'][name].get('height_corrector')
            if path:
                table = np.load(
                    pathlib.Path(__file__).resolve().parents[3] / path
                )  # relative paths: from the repo root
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
        # An arm's `stall_push` ({cap: m, ramp: s}) pushes its plans down while the arm stalls short of them.
        self.stall_pushes = {
            name: StallPush(**cfg['arms'][name]['stall_push'])
            for name in self.cuffs
            if cfg['arms'][name].get('stall_push')
        }
        self.arms = {}
        for name in self.cuffs:
            topics = {key: cfg['arms'][name].get(key) for key in ('tcp', 'target', 'path', 'trigger', 'home', 'cuff')}
            arm_cfg = {**cfg, **topics, 'engaged': None, 'episodes': None}
            self.arms[name] = _ArmRuntime(self, arm_cfg, merge, start=(start or {}).get(name), grippers=grippers)
        self.grippers = grippers
        self.on_start = on_start
        self.dt = self.arms['left'].dt
        if any(arm.horizon is not None and arm.horizon < 2 for arm in self.arms.values()):
            raise ValueError('bimanual chunk horizon must contain at least two points')
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.engaged_pub = node.create_publisher(Bool, cfg['engaged'], latched)
        for name, arm_cfg in cfg['arms'].items():
            node.create_subscription(PoseStamped, arm_cfg['tcp'], lambda msg, name=name: self._on_tcp(name, msg), 10)
            if arm_cfg.get('home'):
                node.create_subscription(Empty, arm_cfg['home'], self._on_home, 10)
            if arm_cfg.get('cuff'):
                node.create_subscription(
                    DigitalIOState, arm_cfg['cuff'], lambda msg, name=name: self._on_cuff(name, msg), 10
                )
            if arm_cfg.get('steering'):
                node.create_subscription(
                    Bool, arm_cfg['steering'], lambda msg, name=name: self._on_steering(name, msg), 10
                )
            if grippers:  # the cuff's dash (upper) closes the gripper, its circle (lower) opens it, as the teleop's
                for button, value in (('upper', 1.0), ('lower', 0.0)):
                    topic = arm_cfg.get(f'{button}_button', f'/robot/digital_io/{name}_{button}_button/state')
                    node.create_subscription(
                        DigitalIOState, topic, lambda msg, name=name, value=value: self._on_button(name, value, msg), 10
                    )
        node.create_subscription(Joy, deadman['topic'], self._on_joy, 10)
        if deadman.get('alive'):
            node.create_subscription(PoseStamped, deadman['alive'], lambda msg: setattr(self, 'alive', self._now()), 10)
        node.create_subscription(RobotTrajectory, cfg['chunk'], self._on_chunk, 10)
        # One server drives the robot: a chunk carries no sender, so two servers on the topic would interleave their
        # plans. The runtime counts the topic's publishers (once a second) and never drives while there are more.
        self.chunk_topic, self.servers, self._servers_at = cfg['chunk'], 1, -np.inf
        node.create_service(SetBool, cfg['engage'], self._on_engage)
        node.create_timer(1.0 / float(cfg['publish_rate']), self._tick)
        self._announce()
        self.episodes = None  # episodes.Episodes: the stick starts, stops and labels runs, as in Runtime
        if cfg.get('episodes'):
            from recorder.screen import SessionScreen

            from .episodes import Episodes

            screen = SessionScreen(node, cfg['episodes'].get('session')) if cfg['episodes'].get('screen') else None
            self.episodes = Episodes(self, cfg['episodes'], screen)

    @property
    def episode_active(self):
        """A run lasts from start to stop (the stick, scripts/start and stop, B): this runtime releases while a
        cuff is squeezed, and that correction belongs to the run, not to a new one."""
        return self.requested

    @property
    def correcting(self):
        """Either cuff squeezed: a correction by hand, as Episodes counts them."""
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
        # Match _now's conversion exactly at the accept_after boundary.
        return (stamp.sec * 1_000_000_000 + stamp.nanosec) * 1e-9

    def _on_tcp(self, name, msg):
        p, q = msg.pose.position, msg.pose.orientation
        arm = self.arms[name]
        try:
            self._pose([p.x, p.y, p.z], [q.x, q.y, q.z, q.w])
        except ValueError:
            arm.tcp = None  # Invalid input must not refresh the safety gate.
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
        # B stops, as Runtime._on_home and scripts/stop: engage again (the stick, scripts/start) to start
        # fresh. With grippers the held trigger goes open, as the teleop opens each gripper to home: the
        # release keeps resending the trigger, and the last plan's (closed) would close it again. A pose-only
        # run has no trigger publisher, so nothing reaches its grippers.
        self.requested = False
        for arm in self.arms.values():
            arm.hand, arm.hand_held = None, False
            if self.grippers:
                arm.trigger, arm.gripper_closed = 0.0, False
        self._release(self._now(), reset_settle=True)

    def _on_button(self, name, value, msg):
        """A cuff gripper button: pressed, the operator owns that arm's gripper; let go, until a later plan."""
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
            # _released preserves the last target, never follows a sagging TCP.
            arm._released(arm.tcp is not None and 0 <= now - arm.tcp[2] < TCP_STALE)
            arm.chunks, arm.segment, arm.entry, arm.approach = [], None, None, None
            arm.accept_after, arm.ref, arm.last_goal = np.inf, None, None
            arm.correcting = arm.squeezed = False
            arm.settled = self.settled
        for push in self.stall_pushes.values():
            push.reset()
        if was_engaged:
            self._announce()

    def _approach(self, now):
        """Both arms toward their start poses; an arm already there holds. Once both are, chunks count again."""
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
        now = self._now()
        if any(arm.start is not None for arm in self.arms.values()):
            return
        if not self.engaged or not self._wanted(now) or not self._tcp_fresh(now) or any(self.cuffs.values()):
            return
        trajectory = msg.multi_dof_joint_trajectory
        grippers = msg.joint_trajectory.points  # a checkpoint with grippers: each arm's, 0 open .. 1 closed
        if (
            list(trajectory.joint_names) != ['left_tcp', 'right_tcp']
            or len(trajectory.points) < 2
            or (bool(grippers) != self.grippers)
            or (
                grippers
                and (
                    list(msg.joint_trajectory.joint_names) != ['left_gripper', 'right_gripper']
                    or len(grippers) != len(trajectory.points)
                    or any(len(p.positions) != 2 for p in grippers)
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
            poses = {name: ([], []) for name in self.arms}
            for point in trajectory.points:
                if len(point.transforms) != 2:
                    return
                for name, transform in zip(self.arms, point.transforms):
                    p, q = transform.translation, transform.rotation
                    p, q = self._pose([p.x, p.y, p.z], [q.x, q.y, q.z, q.w])
                    poses[name][0].append(p)
                    poses[name][1].append(q)
            triggers = (
                {name: np.clip([p.positions[i] for p in grippers], 0.0, 1.0) for i, name in enumerate(self.arms)}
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
                    # Intent is the policy's own plan: the offset and corrector must not read as a stall.
                    points[:, 2] -= self.stall_pushes[name].update(now, times[:n], np.array(p[:n])[:, 2])
                trigger = None if triggers is None else triggers[name][:n].copy()
                chunks[name] = Chunk(times[:n].copy(), points, Rotation.from_quat(q[:n]), trigger, now)
        except (ValueError, TypeError, OverflowError):
            return
        # No arm mutates until the entire message, including beyond horizon, validates.
        for name, arm in self.arms.items():
            arm.chunks.append(chunks[name])
            if arm.hand is not None and not arm.hand_held and t0 > arm.hand_released:
                arm.hand = None  # this plan saw the gripper as the operator left it: the policy has it again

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

    def _count_servers(self, now):
        count = getattr(self.node, 'count_publishers', None)
        if count is None or now - self._servers_at < 1.0:
            return
        self._servers_at = now
        servers = count(self.chunk_topic)
        if servers > 1 and servers != self.servers:
            self.node.get_logger().error(
                f'{servers} servers publish on {self.chunk_topic}: not driving until one is left (ros2 topic info -v)'
            )
        self.servers = servers

    def _tick_at(self, now):
        fresh = self._tcp_fresh(now)
        if fresh and not self.fresh:
            self.settled = max(self.settled, now)
        self.fresh = fresh
        self._count_servers(now)
        if not fresh or not self._wanted(now) or any(self.cuffs.values()) or self.servers > 1:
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
            # Stop an already interpolating segment too, for both on this tick.
            for arm in self.arms.values():
                arm.hold = arm.last_goal
                arm.segment, arm.entry = None, None
        first = self.arms['left']
        if first.segment is None or now - first.segment[0] >= self.dt:
            for arm in self.arms.values():
                arm._policy_step(now)
        for arm in self.arms.values():
            start, (p0, R0, trigger), (p1, R1) = arm.segment
            a = min((now - start) * arm.fps, 1.0)
            R = Slerp([0.0, 1.0], Rotation.concatenate([R0, R1]))(a)
            arm._publish(p0 + a * (p1 - p0), R.as_quat(), trigger, engaged=True)
