"""Nonblocking, generation-gated ROS 2 policy node for N-arm (single-arm or bimanual) policies.

Receive times (ROS clock), not unsynchronized message headers, gate freshness and multi-arm TCP skew.
Only the worker thread calls or resets the model; ROS callbacks never wait for inference.
"""

import os
import threading
import time
from collections import deque

import numpy as np
from baxter_core_msgs.msg import DigitalIOState, EndEffectorState
from builtin_interfaces.msg import Duration
from geometry_msgs.msg import PoseStamped, Transform
from moveit_msgs.msg import RobotTrajectory
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.time import Time
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CompressedImage, Image, JointState
from std_msgs.msg import Bool, Empty
from trajectory_msgs.msg import JointTrajectoryPoint, MultiDOFJointTrajectoryPoint

from adapter.lerobot_export import JOINTS, image_rgb
from adapter.pose6d import message_layout
from inference.claim import Claimed
from inference.inpaint import soft_mask

BLEND = 8  # steps over which a fresh plan leaves the arms' poses for the model's own
STALE = 0.5
MAX_TCP_SKEW = 0.1


def image_type(topic):
    """Return CompressedImage for `/compressed` topics, else Image."""
    return CompressedImage if topic.endswith('/compressed') else Image


def to_stamp(t):
    """Convert float seconds `t` to a ROS builtin_interfaces Time message."""
    return Time(nanoseconds=round(t * 1e9)).to_msg()


def step_duration(step, dt):
    """Build a ROS Duration for `step` intervals of `dt` seconds using integer nanosecond arithmetic."""
    ns = round(step * dt * 1e9)
    return Duration(sec=ns // 1_000_000_000, nanosec=ns % 1_000_000_000)


def make_transform(pos, quat, transform_cls=Transform):
    """Build a geometry_msgs Transform from 3D translation and (x, y, z, w) quaternion."""
    tf = transform_cls()
    tf.translation.x, tf.translation.y, tf.translation.z = map(float, pos)
    tf.rotation.x, tf.rotation.y, tf.rotation.z, tf.rotation.w = map(float, quat)
    return tf


def sample_history(samples, t, n_obs_steps, dt):
    """Return observations 1 .. n_obs_steps - 1 steps before `t`, oldest first."""
    history = []
    for j in range(n_obs_steps - 1, 0, -1):
        target = t - j * dt
        nearest = min(samples, key=lambda s: abs(s[0] - target), default=None)
        if nearest is not None and abs(nearest[0] - target) <= dt / 2:
            history.append(nearest[1])
    return history


def device_lost(exc):
    """True for CUDA/accelerator errors after which the GPU context is unusable."""
    text = str(exc)
    return 'CUDA error' in text or 'cudaError' in text or type(exc).__name__ == 'AcceleratorError'


def unit_quaternion(q):
    """Scale `q` (4,) to unit length, or return None for None."""
    if q is None:
        return None
    q = np.asarray(q, dtype=float).reshape(-1)
    norm = np.linalg.norm(q)
    if q.shape != (4,) or not np.isfinite(norm) or norm < 1e-6:
        raise ValueError('a quaternion reference must be four finite numbers, not all zero')
    return q / norm


class PolicyNode:
    """Unified N-arm ROS 2 policy server: `(node, cfg, images, policy, every=1, inpaint=False)`.

    Supports single-arm (`('left',)` or `('right',)`) and bimanual (`('left', 'right')`) policies.
    Home or cuff press locally releases the gate until `engaged=True` arrives again.
    """

    def __init__(self, node, cfg, images, policy, every=1, inpaint=False):
        if cfg.get('arm') == 'both' or (cfg.get('arm') is None and set(cfg.get('arms', {})) == {'left', 'right'}):
            default_arms = ('left', 'right')
        else:
            default_arms = (cfg.get('arm', 'left'),)
        self.arms = tuple(getattr(policy, 'arms', default_arms))
        if not self.arms or not set(self.arms) <= set(cfg.get('arms', {})):
            raise ValueError(f'policy arms {self.arms} not configured in cfg["arms"]')
        self.fps, self.every = float(cfg['fps']), int(every)
        self.max_tcp_skew = float(cfg.get('max_tcp_skew', MAX_TCP_SKEW))
        self.plan_released = bool(cfg.get('plan_released', False))
        if not np.isfinite(self.fps) or self.fps <= 0:
            raise ValueError('fps must be finite and positive')
        if self.every < 1 or self.every != every:
            raise ValueError('every must be a positive integer')
        if not np.isfinite(self.max_tcp_skew) or self.max_tcp_skew < 0:
            raise ValueError('max_tcp_skew must be finite and nonnegative')
        if not cfg.get('engaged'):
            raise ValueError('an engaged topic is required')
        self.cameras = {c['key']: c['topic'] for c in images if c['key'] in policy.features}
        missing = [k for k in policy.features if k.startswith('observation.images.') and k not in self.cameras]
        if missing:
            raise ValueError(f'no camera topic configured for {", ".join(missing)}')

        self.node, self.policy = node, policy
        self.inpaint = bool(inpaint)
        self.last = None  # (observation time, actions) of the last chunk published, for inpaint
        self.skipped = None
        self._planned_at = self._skip_logged_at = -np.inf
        self._forget = False
        self.latency = 0.0
        self.n_obs_steps = int(getattr(policy, 'n_obs_steps', 1))
        self.samples = deque(maxlen=2 * self.n_obs_steps + 2)
        self.dt = 1.0 / self.fps
        self.joint_names = {arm: [f'{arm}_{j}' for j in JOINTS] for arm in self.arms}
        self.latest = {}
        self.quaternions = {arm: None for arm in self.arms}
        reference = getattr(policy, 'quaternion_reference', None) or {}
        self.references = {arm: unit_quaternion(reference.get(arm)) for arm in self.arms}
        self.cuffs = {arm: False for arm in self.arms}
        self._squeezed = {arm: False for arm in self.arms}
        self.squeezed_at = -np.inf
        self._observed_tcp = None
        self._observed_pose = None
        self._steering = {arm: False for arm in self.arms}
        self.grippers = bool(getattr(policy, 'grippers', False))
        self.sent = message_layout(self.grippers, self.arms)
        self.state_size = int(getattr(policy, 'state_size', self.sent.state_size))
        self.engaged = False
        self.generation = 0
        self._reset_generation = -1
        self.lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()

        for key, topic in self.cameras.items():
            node.create_subscription(image_type(topic), topic, lambda msg, key=key: self._on_image(key, msg), 2)
        for arm in self.arms:
            arm_cfg = cfg['arms'][arm]
            node.create_subscription(PoseStamped, arm_cfg['tcp'], lambda msg, arm=arm: self._on_tcp(arm, msg), 10)
            if arm_cfg.get('cuff'):
                node.create_subscription(
                    DigitalIOState, arm_cfg['cuff'], lambda msg, arm=arm: self._on_cuff(arm, msg), 10
                )
            if arm_cfg.get('steering'):
                node.create_subscription(
                    Bool, arm_cfg['steering'], lambda msg, arm=arm: self._on_steering(arm, msg), 10
                )
            if self.grippers:
                node.create_subscription(
                    EndEffectorState,
                    arm_cfg.get('gripper', f'/robot/end_effector/{arm}_gripper/state'),
                    lambda msg, arm=arm: self._store(
                        f'{arm}_gripper', float(np.clip(1.0 - msg.position / 100.0, 0, 1))
                    ),
                    10,
                )
        homes = {cfg['arms'][arm].get('home') for arm in self.arms}
        homes.add(cfg.get('home'))
        for topic in sorted(homes - {None, ''}):
            node.create_subscription(Empty, topic, self._on_home, 10)
        node.create_subscription(JointState, cfg['joint_states'], self._on_joints, 10)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        node.create_subscription(Bool, cfg['engaged'], self._on_engaged, latched)
        self.chunk_pub = Claimed(node, node.create_publisher(RobotTrajectory, cfg['chunk'], 10))
        if self.n_obs_steps > 1:
            node.create_timer(self.dt / 2, self._sample)
        self.worker = threading.Thread(target=self._run, daemon=True, name='policy-worker')
        self.worker.start()

    def _now(self):
        return self.node.get_clock().now().nanoseconds * 1e-9

    def _invalidate_locked(self):
        self.generation += 1
        self._wake.set()

    def _on_engaged(self, msg):
        with self.lock:
            value = bool(msg.data) and not any(self.cuffs.values())
            if value != self.engaged:
                self.engaged = value
                self._invalidate_locked()

    def _on_home(self, msg):
        with self.lock:
            self._forget = True
            self.engaged = False
            self._invalidate_locked()

    def _on_cuff(self, arm, msg):
        with self.lock:
            self._squeezed[arm] = bool(msg.state)
            if msg.state:
                self.squeezed_at = self._now()
            self._update_cuff_locked(arm)

    def _on_steering(self, arm, msg):
        with self.lock:
            self._steering[arm] = bool(msg.data)
            self._update_cuff_locked(arm)

    def _update_cuff_locked(self, arm):
        value = self._squeezed[arm] and not self._steering[arm]
        if value != self.cuffs[arm]:
            self.cuffs[arm] = value
            if value:
                self.engaged = False
            self._invalidate_locked()

    def _store(self, name, value):
        with self.lock:
            self.latest[name] = (value, self._now())

    def _on_image(self, key, msg):
        try:
            image = np.array(image_rgb(msg), copy=True)
        except (ValueError, TypeError, IndexError):
            with self.lock:
                self.latest.pop(key, None)
            return
        self._store(key, image)

    def _on_tcp(self, arm, msg):
        p, q = msg.pose.position, msg.pose.orientation
        p = np.array([p.x, p.y, p.z], dtype=float)
        q = np.array([q.x, q.y, q.z, q.w], dtype=float)
        norm = np.linalg.norm(q)
        with self.lock:
            key = f'{arm}_tcp'
            if not np.isfinite(p).all() or not np.isfinite(q).all() or not np.isfinite(norm) or abs(norm - 1.0) > 1e-5:
                self.latest.pop(key, None)
                return
            q /= norm
            previous = self.references[arm] if self.references[arm] is not None else self.quaternions[arm]
            if previous is not None and np.dot(previous, q) < 0:
                q = -q
            self.quaternions[arm] = q.copy()
            self.latest[key] = ((p, q), self._now())

    def _on_joints(self, msg):
        try:
            names = list(msg.name)
            required = [name for arm in self.arms for name in self.joint_names[arm]]
            if not set(required) & set(names):
                return
            if any(names.count(name) != 1 for name in required):
                raise ValueError('all required arm joints must appear exactly once')
            joints = {
                arm: np.array([msg.position[names.index(name)] for name in self.joint_names[arm]], dtype=float)
                for arm in self.arms
            }
            if not all(np.isfinite(value).all() for value in joints.values()):
                raise ValueError('nonfinite joints')
        except (ValueError, TypeError, IndexError):
            with self.lock:
                self.latest.pop('joints', None)
            return
        self._store('joints', joints)

    def _ready_locked(self, now):
        return self._unready_locked(now) is None

    def _unready_locked(self, now):
        """Return a short reason why no plan can be made right now, or None when ready."""
        if not (self.engaged or self.plan_released):
            return 'not engaged'
        if self._stop.is_set():
            return 'stopping'
        if not self.plan_released and any(self.cuffs.values()):
            return 'cuff held'
        names = [
            *self.cameras,
            *(f'{arm}_tcp' for arm in self.arms),
            'joints',
            *(f'{arm}_gripper' for arm in self.arms if self.grippers),
        ]
        missing = [name for name in names if name not in self.latest]
        if missing:
            return 'no ' + ', '.join(missing)
        stale = [
            f'{name} {now - self.latest[name][1]:.2f} s old'
            for name in names
            if not 0 <= now - self.latest[name][1] <= STALE
        ]
        if stale:
            return 'stale: ' + ', '.join(stale)
        if len(self.arms) > 1:
            stamps = [self.latest[f'{arm}_tcp'][1] for arm in self.arms]
            skew = max(stamps) - min(stamps)
            if skew > self.max_tcp_skew:
                return f'TCPs {skew:.2f} s apart'
        return None

    def _observation(self):
        """Return `(observation_time, obs_dict, generation)`, or None if not ready."""
        with self.lock:
            t = self._now()
            self.skipped = self._unready_locked(t)
            if self.skipped is not None:
                return None
            generation = self.generation
            tcp_p = {arm: self.latest[f'{arm}_tcp'][0][0].copy() for arm in self.arms}
            tcp_q = {arm: self.latest[f'{arm}_tcp'][0][1].copy() for arm in self.arms}
            joints = {arm: self.latest['joints'][0][arm].copy() for arm in self.arms}
            gripper = {arm: self.latest[f'{arm}_gripper'][0] for arm in self.arms} if self.grippers else None
            obs = {key: self.latest[key][0].copy() for key in self.cameras}
            self._observed_tcp = tcp_p
            self._observed_pose = np.concatenate([
                np.r_[tcp_p[arm], tcp_q[arm], [gripper[arm]] if self.grippers else []] for arm in self.arms
            ])
        state = np.asarray(self.policy.state(tcp_p, tcp_q, gripper, joints), dtype=np.float32)
        if state.shape != (self.state_size,) or not np.isfinite(state).all():
            return None
        obs['observation.state'] = state
        with self.lock:
            if generation != self.generation or not self._ready_locked(self._now()):
                return None
        return t, obs, generation

    def _step(self):
        """Run one worker iteration; never called from a ROS callback."""
        with self.lock:
            generation = self.generation
        if self._reset_generation != generation:
            self.policy.reset()
            self._reset_generation = generation
            if self._forget:
                self.last, self._forget = None, False
        observed = self._observation()
        if observed is None:
            return False
        t, obs, generation = observed
        with self.lock:
            if (
                generation != self.generation
                or self._reset_generation != generation
                or not self._ready_locked(self._now())
            ):
                return False
        known = self._known(t, self._observed_tcp) if self.inpaint else None
        if self.inpaint and known is None and self._observed_pose is not None:
            known = np.repeat(self._observed_pose[None, :], BLEND, axis=0), soft_mask(BLEND, 1, BLEND)
        history = self._history(t) if self.n_obs_steps > 1 else ()
        actions = self.policy(obs, prev=known, history=history)
        published = self._publish(t, actions, generation)
        if published:
            self.last, self.latency = (t, np.asarray(actions, dtype=float)), self._now() - t
        return published

    def _sample(self):
        observed = self._observation()
        if observed is not None:
            with self.lock:
                self.samples.append(observed[:2])

    def _history(self, t):
        with self.lock:
            samples = list(self.samples)
        return sample_history(samples, t, self.n_obs_steps, self.dt)

    def _known(self, t, tcp=None):
        """Return `(known, weights)` for inpainting from the previous chunk, shifted to `tcp` after a squeeze."""
        squeezed = self.last is not None and self.squeezed_at >= self.last[0]
        if self.last is None or squeezed and tcp is None:
            return None
        t0, last = self.last
        steps = (t - t0) / self.dt + np.arange(len(last))
        steps = steps[steps <= len(last) - 1]
        if len(steps) == 0:
            return None if squeezed else (np.repeat(last[-1:], BLEND, axis=0), soft_mask(BLEND, 1, BLEND))
        known = np.stack([np.interp(steps, np.arange(len(last)), last[:, j]) for j in range(last.shape[1])], axis=1)
        if squeezed:
            for i, arm in enumerate(self.arms):
                pose = self.sent.action_pose(i)
                p = slice(pose.start, pose.start + 3)
                known[:, p] += np.asarray(tcp[arm], dtype=float) - known[0, p]
                if self._observed_pose is not None:
                    q = slice(pose.start + 3, pose.stop)
                    observed = Rotation.from_quat(self._observed_pose[q])
                    turned = (
                        observed * Rotation.from_quat(known[0, q]).inv() * Rotation.from_quat(known[:, q])
                    ).as_quat()
                    turned[turned @ self._observed_pose[q] < 0] *= -1
                    known[:, q] = turned
                if self.grippers and self._observed_pose is not None:
                    known[:, self.sent.action_gripper(i)] = self._observed_pose[self.sent.action_gripper(i)]
        frozen = int(np.ceil(self.latency / self.dt)) + 1
        return known, soft_mask(len(known), frozen, len(known))

    def _run(self):
        next_start = 0.0
        while not self._stop.is_set():
            self._wake.wait(max(0.0, next_start - time.monotonic()))
            self._wake.clear()
            if self._stop.is_set():
                return
            started = time.monotonic()
            published = False
            try:
                self.skipped = None
                published = self._step()
            except Exception as exc:
                if device_lost(exc):
                    self.node.get_logger().fatal(f'GPU lost, exiting for a respawn: {exc}')
                    os._exit(75)
                self._reset_generation = -1
                self.skipped = f'inference failed: {exc}'
            if published:
                self._planned_at = started
                next_start = started + self.every * self.dt
                continue
            next_start = started + self.dt
            if self.skipped not in (None, 'not engaged') and started - self._skip_logged_at >= 1.0:
                self._skip_logged_at = started
                self.node.get_logger().warning(f'no plan for {started - self._planned_at:.2f} s: {self.skipped}')

    def replace(self, policy):
        """Hot-swap `policy` between plans, invalidating any in-flight plan."""
        with self.lock:
            self.policy = policy
            self._invalidate_locked()

    def close(self):
        """Request worker exit without blocking a ROS callback."""
        with self.lock:
            self.engaged = False
            self._stop.set()
            self._invalidate_locked()

    def _publish(self, t, actions, generation):
        """Validate the entire chunk before a single atomic, generation-gated publish."""
        try:
            actions = np.array(actions, dtype=float, copy=True)
            if (
                actions.ndim != 2
                or actions.shape[1] != self.sent.action_size
                or len(actions) < 2
                or not np.isfinite(actions).all()
                or not np.isfinite(t)
                or t < 0
            ):
                return False
            for start in (self.sent.action_pose(i).start + 3 for i in range(len(self.arms))):
                q = actions[:, start : start + 4]
                scale = np.max(np.abs(q), axis=1)
                if np.any(scale == 0):
                    return False
                q /= scale[:, None]
                q /= np.linalg.norm(q, axis=1)[:, None]
            stamp = to_stamp(t)
            msg = RobotTrajectory()
            for header in (msg.joint_trajectory.header, msg.multi_dof_joint_trajectory.header):
                header.stamp, header.frame_id = stamp, 'base'
            msg.multi_dof_joint_trajectory.joint_names = [f'{arm}_tcp' for arm in self.arms]
            if self.grippers:
                msg.joint_trajectory.joint_names = [f'{arm}_gripper' for arm in self.arms]
            for k, action in enumerate(actions):
                duration = step_duration(k, self.dt)
                transforms = [
                    make_transform(action[start : start + 3], action[start + 3 : start + 7], Transform)
                    for start in (self.sent.action_pose(i).start for i in range(len(self.arms)))
                ]
                msg.multi_dof_joint_trajectory.points.append(
                    MultiDOFJointTrajectoryPoint(transforms=transforms, time_from_start=duration)
                )
                if self.grippers:
                    msg.joint_trajectory.points.append(
                        JointTrajectoryPoint(
                            positions=[
                                float(np.clip(action[self.sent.action_gripper(i)], 0, 1)) for i in range(len(self.arms))
                            ],
                            time_from_start=duration,
                        )
                    )
        except (ValueError, TypeError, OverflowError):
            return False
        with self.lock:
            now = self._now()
            self.skipped = (
                'reset during inference'
                if generation != self.generation
                else self._unready_locked(now)
                or (f'inference took {now - t:.2f} s' if not 0 <= now - t <= STALE else None)
            )
            if self.skipped is not None:
                return False
            self.chunk_pub.publish(msg)
        return True


class RecordingLight:
    """Keep the robot's recording indicator light on while serving so camera frames match training."""

    def __init__(self, node, light):
        import importlib

        package, name = light['msg_type'].split('/')
        self.msg_type = getattr(importlib.import_module(f'{package}.msg'), name)
        self.name = light['name']
        self.pub = node.create_publisher(self.msg_type, light['topic'], 10)
        self._set(True)
        node.create_timer(1.0, lambda: self._set(True))

    def _set(self, on):
        msg = self.msg_type()
        msg.name, msg.value = self.name, on
        self.pub.publish(msg)

    def off(self):
        self._set(False)
        time.sleep(0.3)
