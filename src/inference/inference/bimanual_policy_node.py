"""Nonblocking, generation-gated inference for absolute, pose-only two-arm policies.

Receive times (ROS clock), not potentially unsynchronized message headers, gate
freshness and TCP skew. Each arm's TCP quaternion takes the sign on the side of the policy's
`quaternion_reference` for that arm, the mean of its training states: a quaternion and its negative
are one rotation, but the model sees them as different inputs, and every training frame lies on the
mean's side. Without a reference, hemispheres are tracked on *every* valid TCP input, starting with
the first incoming sign.
Only the worker calls/reset the model; callbacks never wait for inference.

With `inpaint`, each chunk continues the last one published (inpaint.py): its steps due while it is
computed (the last inference time, plus a step) are frozen to the last chunk and the rest of their
overlap is pulled toward it, so a new chunk does not disagree with the one being played. After a squeeze (a
steered one, which the run plays on) the last chunk is first moved, each arm's positions by one offset, to start
where the arm is: the hand moved the arm off it, and continuing it unmoved plans a swing back to where the arm no
longer is, while a fresh chunk from every observation snapped the target 2 to 21 cm at each plan while the hand
steered (MoveCrate live, episode 5).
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
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Empty
from trajectory_msgs.msg import JointTrajectoryPoint, MultiDOFJointTrajectoryPoint

from adapter.lerobot_export import JOINTS, image_rgb
from adapter.pose6d import message_layout
from inference.claim import Claimed
from inference.inpaint import soft_mask
from inference.policy_node import image_type

BLEND = 8  # steps (0.27 s at 30 Hz) over which a fresh plan leaves the arms' poses for the model's own
STALE = 0.5
MAX_TCP_SKEW = 0.1
ARMS = ('left', 'right')


def device_lost(exc):
    """True for errors after which the GPU context is unusable (unlike a bad frame or shape):
    CUDA launch failures, illegal memory accesses, ECC errors and the like."""
    text = str(exc)
    return 'CUDA error' in text or 'cudaError' in text or type(exc).__name__ == 'AcceleratorError'


def unit_quaternion(q):
    """q (4,) scaled to unit length, or None for None; a reference must be finite and nonzero."""
    if q is None:
        return None
    q = np.asarray(q, dtype=float).reshape(-1)
    norm = np.linalg.norm(q)
    if q.shape != (4,) or not np.isfinite(norm) or norm < 1e-6:
        raise ValueError('a quaternion reference must be four finite numbers, not all zero')
    return q / norm


class BimanualPolicyNode:
    """Interface: ``(node, cfg, images, policy, every=1)``.

    ``cfg['max_tcp_skew']`` overrides the default 0.1 s receive-time skew.
    Home or cuff press locally releases the gate until a shared engaged=True
    arrives again. Every control transition invalidates in-flight work, even a
    release/re-engage pair entirely inside one model call.
    """

    def __init__(self, node, cfg, images, policy, every=1, inpaint=False):
        if set(cfg['arms']) != set(ARMS):
            raise ValueError('bimanual policy requires left/right arms')
        if not getattr(policy, 'bimanual', False) or policy.rtc is not None:
            raise ValueError('bimanual absolute policy with rtc=None required')
        self.fps, self.every = float(cfg['fps']), int(every)
        self.max_tcp_skew = float(cfg.get('max_tcp_skew', MAX_TCP_SKEW))
        # plan_released: plan on while released and while a cuff is squeezed, so a rollout bag records what the
        # policy wanted during each correction. The runtime drops chunks while released, so none is played;
        # each transition still restarts the policy's history.
        self.plan_released = bool(cfg.get('plan_released', False))
        if not np.isfinite(self.fps) or self.fps <= 0:
            raise ValueError('fps must be finite and positive')
        if self.every < 1 or self.every != every:
            raise ValueError('every must be a positive integer')
        if not np.isfinite(self.max_tcp_skew) or self.max_tcp_skew < 0:
            raise ValueError('max_tcp_skew must be finite and nonnegative')
        if not cfg.get('engaged'):
            raise ValueError('a shared engaged topic is required')
        self.cameras = {c['key']: c['topic'] for c in images if c['key'] in policy.features}
        # A camera's `brightness` (topics.images): each pixel times it, clipped, for the policy only (the recordings
        # keep the camera's own image). Unset or 1: the image as it comes.
        self.brightness = {
            c['key']: np.clip(np.arange(256) * float(c['brightness']), 0, 255).astype(np.uint8)
            for c in images
            if c['key'] in self.cameras and float(c.get('brightness', 1.0)) != 1.0
        }
        missing = [k for k in policy.features if k.startswith('observation.images.') and k not in self.cameras]
        if missing:
            raise ValueError(f'no camera topic configured for {", ".join(missing)}')
        self.node, self.policy = node, policy
        self.inpaint = bool(inpaint)
        self.last = None  # (observation time, actions) of the last chunk published, for inpaint
        self.skipped = None  # why the last step made no plan (logged, at most once a second)
        self._planned_at = self._skip_logged_at = -np.inf
        # Kept through the server's resets (a squeeze, its release, re-engaging): the next plan continues it, moved
        # once to the arm after a squeeze (_known), so the torque executor's fade-in eases toward a plan that stays
        # put. A plan older than its own length is never continued (_known), and B (home) drops it.
        self._forget = False
        self.latency = 0.0  # s from observation to publication of the last chunk
        self.n_obs_steps = int(getattr(policy, 'n_obs_steps', 1))
        self.samples = deque(maxlen=2 * self.n_obs_steps + 2)  # (time, observation), every half step
        self.dt = 1.0 / self.fps
        self.joint_names = {arm: [f'{arm}_{j}' for j in JOINTS] for arm in ARMS}
        self.latest = {}
        self.quaternions = {arm: None for arm in ARMS}
        reference = getattr(policy, 'quaternion_reference', None) or {}
        self.references = {arm: unit_quaternion(reference.get(arm)) for arm in ARMS}
        self.cuffs = {arm: False for arm in ARMS}  # squeezed and not steered (BimanualRuntime's rule)
        self._squeezed = {arm: False for arm in ARMS}
        self.squeezed_at = -np.inf  # receive time of the last squeezed cuff state, for inpaint
        self._observed_tcp = None  # each arm's TCP position at the last observation, for inpaint after a squeeze
        self._observed_pose = None  # both arms' poses at the last observation, as one action row
        self._steering = {arm: False for arm in ARMS}
        # A checkpoint with grippers (policies.bimanual_grippers) sees each gripper's measured opening and plans it;
        # its plans carry them as joint_trajectory left_gripper/right_gripper, 0 open .. 1 closed.
        self.grippers = bool(getattr(policy, 'grippers', False))
        # Plans as exchanged in ROS messages (adapter.pose6d.message_layout), and the state the model reads: its own
        # declared size, else the quaternion layout's.
        self.sent = message_layout(self.grippers)
        self.state_size = int(getattr(policy, 'state_size', self.sent.state_size))
        self.engaged = False
        self.generation = 0
        self._reset_generation = -1
        self.lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        for key, topic in self.cameras.items():
            node.create_subscription(image_type(topic), topic, lambda msg, key=key: self._on_image(key, msg), 2)
        for arm in ARMS:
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
            if self.grippers:  # position 0 closed .. 100 open %, as the dataset's 1 - position / 100
                node.create_subscription(
                    EndEffectorState,
                    arm_cfg.get('gripper', f'/robot/end_effector/{arm}_gripper/state'),
                    lambda msg, arm=arm: self._store(
                        f'{arm}_gripper', float(np.clip(1.0 - msg.position / 100.0, 0, 1))
                    ),
                    10,
                )
        # A shared home topic must not register duplicate callbacks.
        homes = {cfg['arms'][arm].get('home') for arm in ARMS}
        homes.add(cfg.get('home'))
        for topic in sorted(homes - {None, ''}):
            node.create_subscription(Empty, topic, self._on_home, 10)
        node.create_subscription(JointState, cfg['joint_states'], self._on_joints, 10)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        node.create_subscription(Bool, cfg['engaged'], self._on_engaged, latched)
        self.chunk_pub = Claimed(node, node.create_publisher(RobotTrajectory, cfg['chunk'], 10))  # one server at a time
        if self.n_obs_steps > 1:  # the frames before each observation, as the policy was trained on
            node.create_timer(self.dt / 2, self._sample)
        self.worker = threading.Thread(target=self._run, daemon=True, name='bimanual-policy')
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
            self._forget = True  # the arms go home: the plan before it is no place to continue from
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
        if key in self.brightness:
            image = self.brightness[key][image]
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
            required = [name for arm in ARMS for name in self.joint_names[arm]]
            if not set(required) & set(names):
                return  # another publisher on the topic (each gripper's finger joint at 20 Hz)
            if any(names.count(name) != 1 for name in required):
                raise ValueError('all fourteen joints required exactly once')
            joints = {
                arm: np.array([msg.position[names.index(name)] for name in self.joint_names[arm]], dtype=float)
                for arm in ARMS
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
        """Why no plan can be made now (a short reason, for the log), or None when one can."""
        if not (self.engaged or self.plan_released):
            return 'not engaged'
        if self._stop.is_set():
            return 'stopping'
        if not self.plan_released and any(self.cuffs.values()):
            return 'cuff held'
        names = [
            *self.cameras,
            'left_tcp',
            'right_tcp',
            'joints',
            *(('left_gripper', 'right_gripper') if self.grippers else ()),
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
        skew = abs(self.latest['left_tcp'][1] - self.latest['right_tcp'][1])
        if skew > self.max_tcp_skew:
            return f'TCPs {skew:.2f} s apart'
        return None

    def _observation(self):
        """Return (observation time, observation, generation), or None.

        Copies isolate the model from callback updates and model-side mutation.
        The wrapper orders state as [p3, q4, joints7] left, then right.
        """
        with self.lock:
            t = self._now()
            self.skipped = self._unready_locked(t)
            if self.skipped is not None:
                return None
            generation = self.generation
            tcp_p = {arm: self.latest[f'{arm}_tcp'][0][0].copy() for arm in ARMS}
            tcp_q = {arm: self.latest[f'{arm}_tcp'][0][1].copy() for arm in ARMS}
            joints = {arm: self.latest['joints'][0][arm].copy() for arm in ARMS}
            gripper = {arm: self.latest[f'{arm}_gripper'][0] for arm in ARMS} if self.grippers else None
            obs = {key: self.latest[key][0].copy() for key in self.cameras}
            self._observed_tcp = tcp_p
            # Each arm's pose as an action ([p3, q4(, gripper)], the labels' TCP hemisphere), for a fresh plan's start.
            self._observed_pose = np.concatenate([
                np.r_[tcp_p[arm], tcp_q[arm], [gripper[arm]] if self.grippers else []] for arm in ARMS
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
        """One worker iteration; never called from a ROS callback."""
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
            # No plan to continue (the first, or one dropped by a squeeze or its release): start from where the arms
            # are, not wherever the model's first step lands; the arm would lunge there.
            # Held over BLEND steps with weights falling from 1 to 0, so the plan leaves the arm smoothly: one pinned
            # step left the model's second step wherever its own plan began, a one-step lurch.
            known = np.repeat(self._observed_pose[None, :], BLEND, axis=0), soft_mask(BLEND, 1, BLEND)
        history = self._history(t) if self.n_obs_steps > 1 else ()
        actions = self.policy(obs, prev=known, history=history)  # RAW absolute [left p3,q4, right p3,q4]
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
        """The observations 1 .. n_obs_steps - 1 steps before t, oldest first: the sample nearest each,
        if one is within half a step of it (none yet after a pause: the policy repeats the oldest)."""
        with self.lock:
            samples = list(self.samples)
        history = []
        for j in range(self.n_obs_steps - 1, 0, -1):
            nearest = min(samples, key=lambda s: abs(s[0] - (t - j * self.dt)), default=None)
            if nearest is not None and abs(nearest[0] - (t - j * self.dt)) <= self.dt / 2:
                history.append(nearest[1])
        return history

    def _known(self, t, tcp=None):
        """(known, weights) for a chunk observed at t: the last chunk at t, t + dt, ... while it lasts,
        frozen over the steps due before this one can be published; after a squeeze since it was observed, moved
        to start at each arm's TCP (`tcp`, arm: position, at t). None without a last chunk, or after a squeeze
        without `tcp`."""
        squeezed = self.last is not None and self.squeezed_at >= self.last[0]
        if self.last is None or squeezed and tcp is None:
            return None
        t0, last = self.last
        steps = (t - t0) / self.dt + np.arange(len(last))
        steps = steps[steps <= len(last) - 1]
        if len(steps) == 0:  # a plan was missed: the runtime holds the last one's end, so the next leaves from there
            return None if squeezed else (np.repeat(last[-1:], BLEND, axis=0), soft_mask(BLEND, 1, BLEND))
        known = np.stack([np.interp(steps, np.arange(len(last)), last[:, j]) for j in range(last.shape[1])], axis=1)
        if squeezed:  # each arm's action is [position 3, quaternion 4(, gripper)]: positions move, the rest stays
            for i, arm in enumerate(ARMS):
                pose = self.sent.action_pose(i)  # [x y z, qx qy qz qw]
                p = slice(pose.start, pose.start + 3)
                known[:, p] += np.asarray(tcp[arm], dtype=float) - known[0, p]
                if self._observed_pose is not None:
                    # Turned as the hand left the wrist: a plan keeping its old orientation snapped the wrist
                    # back after every release. The plan's rotations, relative to its first, now start there.
                    q = slice(pose.start + 3, pose.stop)
                    observed = Rotation.from_quat(self._observed_pose[q])
                    turned = (
                        observed * Rotation.from_quat(known[0, q]).inv() * Rotation.from_quat(known[:, q])
                    ).as_quat()
                    turned[turned @ self._observed_pose[q] < 0] *= -1  # the observed TCP's hemisphere, as exported
                    known[:, q] = turned
                if self.grippers and self._observed_pose is not None:
                    # The gripper as the hand left it: a cuff button's close is the correction, not the plan's open.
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
                    # The CUDA context is gone (e.g. "unspecified launch failure", NVIDIA Xid 45): every
                    # later call fails too. Exit so policy.launch.py respawns a fresh server; the
                    # runtime holds the arm meanwhile and resumes on the new server's chunks.
                    self.node.get_logger().fatal(f'GPU lost, exiting for a respawn: {exc}')
                    os._exit(75)
                # A failed model must not kill the worker or preserve its history.
                self._reset_generation = -1
                self.skipped = f'inference failed: {exc}'
            if published:
                self._planned_at = started
                next_start = started + self.every * self.dt
                continue
            # A missed plan leaves the arm on the end of the last one: try again next step, not a period later.
            next_start = started + self.dt
            if self.skipped not in (None, 'not engaged') and started - self._skip_logged_at >= 1.0:
                self._skip_logged_at = started
                self.node.get_logger().warning(f'no plan for {started - self._planned_at:.2f} s: {self.skipped}')

    def replace(self, policy):
        """Plan with `policy` from the next plan on (inference.swap): a plan the old one is still making is dropped,
        as on any invalidation, and the new one starts reset."""
        with self.lock:
            self.policy = policy
            self._invalidate_locked()

    def close(self):
        """Request worker exit without joining/blocking a ROS callback."""
        with self.lock:
            self.engaged = False
            self._stop.set()
            self._invalidate_locked()

    def _publish(self, t, actions, generation):
        """Validate the ENTIRE chunk before a single atomic, gated publication."""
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
            for start in (self.sent.action_pose(i).start + 3 for i in range(len(ARMS))):  # each quaternion
                q = actions[:, start : start + 4]
                scale = np.max(np.abs(q), axis=1)
                if np.any(scale == 0):
                    return False
                # Scaling avoids overflow/underflow for finite nonzero model quats.
                q /= scale[:, None]
                q /= np.linalg.norm(q, axis=1)[:, None]
            stamp = Time(nanoseconds=round(t * 1e9)).to_msg()
            msg = RobotTrajectory()
            for header in (msg.joint_trajectory.header, msg.multi_dof_joint_trajectory.header):
                header.stamp, header.frame_id = stamp, 'base'
            msg.multi_dof_joint_trajectory.joint_names = ['left_tcp', 'right_tcp']
            if self.grippers:
                msg.joint_trajectory.joint_names = ['left_gripper', 'right_gripper']
            for k, action in enumerate(actions):
                ns = round(k * self.dt * 1e9)
                duration = Duration(sec=ns // 1_000_000_000, nanosec=ns % 1_000_000_000)
                transforms = []
                for start in (self.sent.action_pose(i).start for i in range(len(ARMS))):
                    tf = Transform()
                    tf.translation.x, tf.translation.y, tf.translation.z = map(float, action[start : start + 3])
                    tf.rotation.x, tf.rotation.y, tf.rotation.z, tf.rotation.w = map(
                        float, action[start + 3 : start + 7]
                    )
                    transforms.append(tf)
                msg.multi_dof_joint_trajectory.points.append(
                    MultiDOFJointTrajectoryPoint(transforms=transforms, time_from_start=duration)
                )
                if self.grippers:
                    msg.joint_trajectory.points.append(
                        JointTrajectoryPoint(
                            positions=[float(np.clip(action[7], 0, 1)), float(np.clip(action[15], 0, 1))],
                            time_from_start=duration,
                        )
                    )
        except (ValueError, TypeError, OverflowError):
            return False
        # Control callbacks and the actual publish share this lock. A release
        # that has returned can never be followed by this generation's output.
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
