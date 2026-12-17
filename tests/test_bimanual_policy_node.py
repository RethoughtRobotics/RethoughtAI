"""Offline policy-node tests with real ROS messages; no ROS init or commands."""

import threading
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from baxter_core_msgs.msg import DigitalIOState, EndEffectorState
from geometry_msgs.msg import PoseStamped
from moveit_msgs.msg import RobotTrajectory
from rclpy.qos import DurabilityPolicy
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import Bool, Empty, String

from adapter.lerobot_export import JOINTS
from inference.bimanual_policy_node import ARMS, BLEND, STALE, BimanualPolicyNode
from inference.claim import CLAIM, CLAIM_TOPIC

CFG = {
    'fps': 25,
    'joint_states': '/joints',
    'engaged': '/engaged',
    'chunk': '/chunk',
    'arms': {arm: {key: f'/{arm}/{key}' for key in ('tcp', 'cuff', 'home', 'gripper')} for arm in ARMS},
}
IMAGES = [{'key': f'observation.images.{name}', 'topic': f'/camera/{name}'} for name in ('left', 'right', 'third_eye')]


class FakeNode:
    def __init__(self):
        self.time = 10.0
        self.subscriptions, self.qos, self.types, self.publishers = {}, {}, {}, {}

    def get_clock(self):
        return SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=round(self.time * 1e9)))

    def get_logger(self):
        return SimpleNamespace(warning=lambda text: None)

    def create_subscription(self, cls, topic, callback, qos):
        assert topic not in self.subscriptions
        self.subscriptions[topic], self.qos[topic], self.types[topic] = callback, qos, cls
        return callback

    def create_publisher(self, cls, topic, qos):
        assert (cls, topic) in ((RobotTrajectory, CFG['chunk']), (String, CLAIM_TOPIC))
        self.publishers[topic] = []
        return SimpleNamespace(publish=lambda msg: self.publishers[topic].append(deepcopy(msg)))

    def send(self, topic, msg):
        self.subscriptions[topic](msg)


class FakePolicy:
    bimanual = True
    rtc = None
    n_obs_steps = 1
    features = {'observation.state': {}, **{c['key']: {} for c in IMAGES}}

    def __init__(self):
        self.calls, self.resets, self.prevs = [], 0, []
        self.hook = None

    def state(self, tcp_p, tcp_q, gripper, joints):
        assert gripper is None
        assert list(tcp_p) == list(tcp_q) == list(joints) == list(ARMS)
        return np.concatenate([np.r_[tcp_p[arm], tcp_q[arm], joints[arm]] for arm in ARMS])

    def reset(self):
        self.resets += 1

    def __call__(self, obs, prev=None, history=()):
        self.calls.append(deepcopy(obs))
        self.prevs.append(prev)
        if self.hook:
            self.hook()
        return actions()


def actions(n=4):
    result = np.zeros((n, 14))
    result[:, :3] = [4, 5, 6]  # Deliberately far from TCP: must stay absolute.
    result[:, 7:10] = [7, 8, 9]
    result[:, 6], result[:, 13] = 2.0, -3.0
    return result


def tcp(p=(1, 2, 3), q=(0, 0, 0, 1)):
    msg = PoseStamped()
    msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = map(float, p)
    (msg.pose.orientation.x, msg.pose.orientation.y, msg.pose.orientation.z, msg.pose.orientation.w) = map(float, q)
    return msg


def joint_message():
    names = [f'{arm}_{j}' for arm in ARMS for j in JOINTS]
    values = list(map(float, range(14)))
    # Neither input message order nor cfg insertion order may change state order.
    return JointState(name=names[::-1], position=values[::-1])


def image():
    return Image(height=2, width=3, encoding='rgb8', step=9, data=list(range(18)))


def refresh(node):
    for arm, p in zip(ARMS, ((1, 2, 3), (11, 12, 13))):
        node.send(CFG['arms'][arm]['tcp'], tcp(p))
    node.send(CFG['joint_states'], joint_message())
    for camera in IMAGES:
        node.send(camera['topic'], image())


@pytest.fixture
def make(monkeypatch):
    starts = []
    original_start = threading.Thread.start
    monkeypatch.setattr(threading.Thread, 'start', lambda thread: starts.append(thread))

    def build(cfg=None, policy=None, every=1, ready=True):
        node, policy = FakeNode(), policy or FakePolicy()
        server = BimanualPolicyNode(node, deepcopy(cfg or CFG), IMAGES, policy, every)
        assert starts[-1] is server.worker
        if ready:
            refresh(node)
            node.send(CFG['engaged'], Bool(data=True))
        return server, node, policy

    build.thread_start = original_start
    return build


def test_construction_subscriptions_and_only_one_pose_chunk_publisher(make):
    server, node, _ = make(ready=False)
    assert not server.engaged
    assert set(node.subscriptions) == {
        *(c['topic'] for c in IMAGES),
        CFG['joint_states'],
        CFG['engaged'],
        CLAIM_TOPIC,
        *(CFG['arms'][arm][key] for arm in ARMS for key in ('tcp', 'cuff', 'home')),
    }
    assert set(node.publishers) == {CFG['chunk'], CLAIM_TOPIC}
    assert node.qos[CFG['engaged']].durability == DurabilityPolicy.TRANSIENT_LOCAL
    assert not any('gripper' in topic for topic in (*node.subscriptions, *node.publishers))
    assert node.types[CFG['joint_states']] is JointState


def test_state_order_and_camera_values_are_copied(make):
    cfg = deepcopy(CFG)
    cfg['arms'] = dict(reversed(list(cfg['arms'].items())))
    server, node, _ = make(cfg=cfg)
    t, obs, generation = server._observation()
    assert t == pytest.approx(10) and generation == server.generation
    expected = np.r_[[1, 2, 3, 0, 0, 0, 1], np.arange(7), [11, 12, 13, 0, 0, 0, 1], np.arange(7, 14)]
    np.testing.assert_array_equal(obs['observation.state'], expected)
    assert set(obs) == {'observation.state', *(c['key'] for c in IMAGES)}
    obs[IMAGES[0]['key']][:] = 99
    assert not np.all(server.latest[IMAGES[0]['key']][0] == 99)


@pytest.mark.parametrize('missing', ['left_tcp', 'right_tcp', 'joints', *(c['key'] for c in IMAGES)])
def test_complete_fresh_inputs_required(make, missing):
    server, node, policy = make()
    value, _ = server.latest.pop(missing)
    assert server._observation() is None
    assert not server._step() and not policy.calls
    server.latest[missing] = (value, node.time - STALE - 0.001)
    assert server._observation() is None
    server.latest[missing] = (value, node.time + 0.01)
    assert server._observation() is None
    refresh(node)
    assert server._observation() is not None


def test_skew_uses_receive_times_and_is_configurable(make):
    cfg = deepcopy(CFG)
    cfg['max_tcp_skew'] = 0.05
    server, node, _ = make(cfg=cfg)
    node.time += 0.06
    msg = tcp()
    msg.header.stamp.sec = 999999  # Header clocks are deliberately ignored.
    node.send(CFG['arms']['left']['tcp'], msg)
    assert server._observation() is None
    node.send(CFG['arms']['right']['tcp'], msg)
    assert server._observation() is not None


def test_quaternion_continuity_on_every_tcp_input_without_qy_rule(make):
    server, node, _ = make(ready=False)
    q0 = np.array([0, -0.8, 0, -0.6])
    node.send(CFG['arms']['left']['tcp'], tcp(q=q0))
    np.testing.assert_array_equal(server.latest['left_tcp'][0][1], q0)
    node.send(CFG['arms']['right']['tcp'], tcp(q=-q0))
    np.testing.assert_array_equal(server.latest['right_tcp'][0][1], -q0)
    # Intermediate TCPs must participate even though no observation/prediction occurs.
    for angle in (4.4, 5.2, 6.0, 6.6):
        q = np.array([0, np.sin(angle), 0, np.cos(angle)])
        previous = server.latest['left_tcp'][0][1].copy()
        node.send(CFG['arms']['left']['tcp'], tcp(q=-q))
        current = server.latest['left_tcp'][0][1]
        assert np.dot(previous, current) >= 0
    assert current[1] > 0  # Legitimately crossed qy=0, rather than canonicalized.
    np.testing.assert_array_equal(server.latest['right_tcp'][0][1], -q0)


def test_quaternion_reference_sets_every_sign_not_the_first_one(make):
    policy = FakePolicy()
    policy.quaternion_reference = {'left': [0.0, 0.0, 0.0, 2.0], 'right': [0.0, -1.0, 0.0, 0.0]}
    server, node, _ = make(policy=policy, ready=False)
    # The first sign is the reference's side, not whatever arrived first.
    node.send(CFG['arms']['left']['tcp'], tcp(q=(0, 0, 0, -1)))
    np.testing.assert_array_equal(server.latest['left_tcp'][0][1], [0, 0, 0, 1])
    node.send(CFG['arms']['right']['tcp'], tcp(q=(0, 0.6, 0, 0.8)))
    np.testing.assert_array_equal(server.latest['right_tcp'][0][1], [0, -0.6, 0, -0.8])
    # A rotation turning steadily past 180 degrees: continuity would carry the sign over to w < 0;
    # the reference keeps every quaternion on its side.
    for angle in np.linspace(0.0, 1.8 * np.pi, 19):
        node.send(CFG['arms']['left']['tcp'], tcp(q=(0, np.sin(angle / 2), 0, np.cos(angle / 2))))
        assert server.latest['left_tcp'][0][1][3] >= 0


@pytest.mark.parametrize('reference', [[0, 0, 0], [0, 0, 0, 0], [0, 0, float('nan'), 1]])
def test_quaternion_reference_must_be_a_nonzero_quaternion(make, reference):
    policy = FakePolicy()
    policy.quaternion_reference = {'left': reference}
    with pytest.raises(ValueError, match='quaternion reference'):
        make(policy=policy, ready=False)


@pytest.mark.parametrize('arm', ARMS)
@pytest.mark.parametrize('bad', ['position', 'nonfinite', 'zero', 'nonunit'])
def test_invalid_tcp_removes_previous_valid_input(make, arm, bad):
    server, node, _ = make()
    msg = tcp()
    if bad == 'position':
        msg.pose.position.z = float('inf')
    elif bad == 'nonfinite':
        msg.pose.orientation.x = float('nan')
    else:
        msg.pose.orientation.w = 0.0 if bad == 'zero' else 1.1
    node.send(CFG['arms'][arm]['tcp'], msg)
    assert server._observation() is None


@pytest.mark.parametrize('bad', ['missing', 'short', 'duplicate', 'nonfinite'])
def test_invalid_shared_joints_remove_previous_valid_input(make, bad):
    server, node, _ = make()
    msg = joint_message()
    if bad == 'missing':
        msg.name.pop()
    elif bad == 'short':
        msg.position.pop()
    elif bad == 'duplicate':
        msg.name.append(msg.name[0])
        msg.position.append(0.0)
    else:
        msg.position[0] = float('nan')
    node.send(CFG['joint_states'], msg)
    assert server._observation() is None


def test_messages_without_arm_joints_keep_the_last_valid_joints(make):
    """Baxter's grippers publish their finger joint alone on joint_states."""
    server, node, _ = make()
    node.send(CFG['joint_states'], JointState(name=['l_gripper_l_finger_joint'], position=[0.01]))
    assert server._observation() is not None


def test_absolute_two_transform_chunks_normalized_and_matching_headers(make):
    server, node, policy = make()
    assert server._step()
    assert len(policy.calls) == 1 and policy.resets == 1
    msg = node.publishers[CFG['chunk']][0]
    joint, multi = msg.joint_trajectory, msg.multi_dof_joint_trajectory
    assert joint.header.stamp == multi.header.stamp and multi.header.frame_id == 'base' and joint.header.stamp.sec == 10
    assert joint.header.frame_id == CLAIM  # the sender: the runtime plays only the newest claim's chunks
    assert not joint.points and not joint.joint_names
    assert list(multi.joint_names) == ['left_tcp', 'right_tcp']
    for k, point in enumerate(multi.points):
        assert len(point.transforms) == 2
        assert point.time_from_start.sec + point.time_from_start.nanosec * 1e-9 == pytest.approx(k / 25)
        for tf, p, w in zip(point.transforms, ((4, 5, 6), (7, 8, 9)), (1, -1)):
            assert [tf.translation.x, tf.translation.y, tf.translation.z] == list(p)
            assert [tf.rotation.x, tf.rotation.y, tf.rotation.z, tf.rotation.w] == [0, 0, 0, w]


@pytest.mark.parametrize(
    'bad', ['empty', 'single', 'flat', 'width', 'rank', 'ragged', 'string', 'nan', 'inf', 'left_zero', 'right_zero']
)
def test_entire_malformed_chunk_is_rejected(make, bad):
    server, node, _ = make()
    a = actions()
    if bad == 'empty':
        a = np.zeros((0, 14))
    elif bad == 'single':
        a = a[:1]
    elif bad == 'flat':
        a = a[0]
    elif bad == 'width':
        a = a[:, :13]
    elif bad == 'rank':
        a = a[None]
    elif bad == 'ragged':
        a = [[1], [1, 2]]
    elif bad == 'string':
        a = 'not actions'
    elif bad in ('nan', 'inf'):
        a[-1, -1] = float(bad)
    else:
        start = 3 if bad == 'left_zero' else 10
        a[-1, start : start + 4] = 0
    assert not server._publish(node.time, a, server.generation)
    assert not node.publishers[CFG['chunk']]


def test_extreme_nonzero_model_quaternions_normalize_without_mutating_actions(make):
    server, node, _ = make()
    a = actions()
    a[:, 3:7], a[:, 10:14] = 1e300, 1e-300
    original = a.copy()
    assert server._publish(node.time, a, server.generation)
    np.testing.assert_array_equal(a, original)
    for point in node.publishers[CFG['chunk']][0].multi_dof_joint_trajectory.points:
        for tf in point.transforms:
            assert [tf.rotation.x, tf.rotation.y, tf.rotation.z, tf.rotation.w] == [0.5] * 4


def test_no_inference_disengaged_and_reset_after_both_transitions(make):
    server, node, policy = make(ready=False)
    refresh(node)
    assert not server._step() and not policy.calls
    node.send(CFG['engaged'], Bool(data=True))
    assert server._step()
    generation, resets = server.generation, policy.resets
    node.send(CFG['engaged'], Bool(data=True))
    assert server.generation == generation
    node.send(CFG['engaged'], Bool(data=False))
    assert not server._step() and len(policy.calls) == 1
    assert policy.resets == resets + 1
    node.send(CFG['engaged'], Bool(data=True))
    assert server._step() and policy.resets == resets + 2


@pytest.mark.parametrize(
    'event', ['release', 'release_reengage', 'home_left', 'home_right', 'cuff_left', 'cuff_right', 'close']
)
def test_inflight_generation_discard_and_next_prediction_reset(make, event):
    server, node, policy = make()

    def transition():
        if event.startswith('home'):
            node.send(CFG['arms'][event.split('_')[1]]['home'], Empty())
        elif event.startswith('cuff'):
            arm = event.split('_')[1]
            node.send(CFG['arms'][arm]['cuff'], DigitalIOState(state=1))
            node.send(CFG['arms'][arm]['cuff'], DigitalIOState(state=0))
        elif event == 'close':
            server.close()
        else:
            node.send(CFG['engaged'], Bool(data=False))
        if event == 'release_reengage':
            node.send(CFG['engaged'], Bool(data=True))

    policy.hook = transition  # Executes in the middle of the model call.
    assert not server._step()
    assert not node.publishers[CFG['chunk']]
    policy.hook = None
    assert not server._publish(node.time, actions(), server.generation - 1)
    if event != 'close':
        node.send(CFG['engaged'], Bool(data=True))
        assert server._step() and policy.resets == 2


def test_cuff_blocks_even_if_shared_true_and_release_needs_reengagement(make):
    server, node, policy = make()
    node.send(CFG['arms']['left']['cuff'], DigitalIOState(state=1))
    node.send(CFG['engaged'], Bool(data=True))
    assert not server._step() and not policy.calls
    node.send(CFG['arms']['left']['cuff'], DigitalIOState(state=0))
    assert not server._step()
    node.send(CFG['engaged'], Bool(data=True))
    assert server._step()


def test_plan_released_plans_through_release_and_cuffs(make):
    cfg = deepcopy(CFG)
    cfg['plan_released'] = True
    server, node, policy = make(cfg)
    node.send(CFG['engaged'], Bool(data=False))
    assert server._step()  # released: still plans
    node.send(CFG['arms']['left']['cuff'], DigitalIOState(state=1))
    refresh(node)
    assert server._step()  # a correction under way: still plans


def test_publication_rechecks_inputs_and_observation_age(make):
    server, node, policy = make()
    policy.hook = lambda: setattr(node, 'time', node.time + STALE + 0.01)
    assert not server._step() and not node.publishers[CFG['chunk']]
    refresh(node)
    assert not server._publish(node.time - STALE - 0.01, actions(), server.generation)
    assert not server._publish(node.time + 0.01, actions(), server.generation)


def test_release_between_message_build_and_publish_cannot_publish(make, monkeypatch):
    server, node, _ = make()
    generation = server.generation
    import inference.bimanual_policy_node as module

    real_transform = module.Transform

    def transform():
        node.send(CFG['engaged'], Bool(data=False))
        return real_transform()

    monkeypatch.setattr(module, 'Transform', transform)
    assert not server._publish(node.time, actions(), generation)
    assert not node.publishers[CFG['chunk']]


def test_release_callback_does_not_wait_for_blocked_model(make):
    server, node, policy = make()
    entered, finish, released = threading.Event(), threading.Event(), threading.Event()
    results = []

    def blocked_model():
        entered.set()
        assert finish.wait(2.0)

    def release():
        node.send(CFG['engaged'], Bool(data=False))
        released.set()

    policy.hook = blocked_model
    prediction = threading.Thread(target=lambda: results.append(server._step()))
    callback = threading.Thread(target=release)
    # Only these offline test threads run, never the node's infinite worker.
    make.thread_start(prediction)
    try:
        assert entered.wait(2.0)
        make.thread_start(callback)
        assert released.wait(2.0)  # Must complete before the model unblocks.
    finally:
        finish.set()
        prediction.join(2.0)
        if callback.ident is not None:
            callback.join(2.0)
    assert not prediction.is_alive() and not callback.is_alive()
    assert results == [False] and not node.publishers[CFG['chunk']]


def test_actual_publication_holds_same_lock_as_release_callback(make):
    server, node, _ = make()
    publisher = server.chunk_pub.publish
    checks = []

    def publish(msg):
        acquired = server.lock.acquire(blocking=False)
        if acquired:
            server.lock.release()
        checks.append(not acquired)
        publisher(msg)

    server.chunk_pub.publish = publish
    assert server._step() and checks == [True]


@pytest.mark.parametrize('state', [np.zeros(27), np.zeros((1, 28)), np.full(28, np.nan)])
def test_invalid_wrapper_state_never_reaches_model(make, state):
    server, node, policy = make()
    policy.state = lambda *args: state
    assert server._observation() is None
    assert not server._step() and not policy.calls and not node.publishers[CFG['chunk']]


@pytest.mark.parametrize(
    'key,value',
    [('fps', 0), ('fps', float('nan')), ('max_tcp_skew', -1), ('max_tcp_skew', float('inf')), ('engaged', None)],
)
def test_invalid_configuration(make, key, value):
    cfg = deepcopy(CFG)
    cfg[key] = value
    with pytest.raises(ValueError):
        make(cfg=cfg)


@pytest.mark.parametrize('every', [0, -1, 1.5])
def test_invalid_cadence(make, every):
    with pytest.raises(ValueError):
        make(every=every)


def test_reject_single_arm_rtc_and_missing_feature_camera(make):
    for attr, value in (('bimanual', False), ('rtc', object()), ('features', {'observation.images.missing': {}})):
        policy = FakePolicy()
        setattr(policy, attr, value)
        with pytest.raises(ValueError):
            make(policy=policy)


def test_worker_cadence_without_running_a_thread(make, monkeypatch):
    server, _, _ = make(every=3)
    waits = []
    monkeypatch.setattr(server._wake, 'wait', lambda delay: waits.append(delay))
    monkeypatch.setattr('inference.bimanual_policy_node.time.monotonic', lambda: 100.0)
    calls = []

    def step():
        calls.append(True)
        if len(calls) == 2:
            server._stop.set()
        return True

    monkeypatch.setattr(server, '_step', step)
    server._run()
    assert waits == pytest.approx([0, 3 / 25])


def test_device_lost_recognises_dead_gpu_errors_only():
    from inference.bimanual_policy_node import device_lost

    assert device_lost(RuntimeError('CUDA error: unspecified launch failure'))
    assert device_lost(RuntimeError('CUDA error: an illegal memory access was encountered'))
    assert not device_lost(ValueError('expected 2 observations, got 1'))
    assert not device_lost(RuntimeError('mat1 and mat2 shapes cannot be multiplied'))


class GripperPolicy(FakePolicy):
    """A checkpoint with grippers (policies.bimanual_grippers): state [pose, gripper, joints] and action
    [goal, gripper] per arm."""

    grippers = True

    def state(self, tcp_p, tcp_q, gripper, joints):
        assert set(gripper) == set(ARMS)
        return np.concatenate([np.r_[tcp_p[arm], tcp_q[arm], gripper[arm], joints[arm]] for arm in ARMS])

    def __call__(self, obs, prev=None, history=()):
        self.calls.append(deepcopy(obs))
        poses = actions()
        out = np.zeros((len(poses), 16))
        out[:, 0:7], out[:, 8:15] = poses[:, 0:7], poses[:, 7:14]
        out[:, 7], out[:, 15] = [0.0, 0.4, 0.9, 1.3], [1.0, 0.6, 0.2, -0.1]  # beyond 0..1 is clipped
        return out


def gripper_state(position):
    msg = EndEffectorState()
    msg.position = float(position)
    return msg


def test_gripper_checkpoint_sees_both_grippers_and_plans_them(make):
    server, node, policy = make(policy=GripperPolicy(), ready=False)
    refresh(node)
    node.send(CFG['engaged'], Bool(data=True))
    assert not server._step()  # no gripper state yet: not ready
    node.send(CFG['arms']['left']['gripper'], gripper_state(25.0))  # 25 % open: 0.75 closed
    node.send(CFG['arms']['right']['gripper'], gripper_state(100.0))  # fully open: 0
    assert server._step()
    state = policy.calls[-1]['observation.state']
    assert state.shape == (30,)
    assert state[7] == pytest.approx(0.75) and state[22] == pytest.approx(0.0)
    msg = node.publishers[CFG['chunk']][-1]
    assert list(msg.joint_trajectory.joint_names) == ['left_gripper', 'right_gripper']
    grippers = [list(p.positions) for p in msg.joint_trajectory.points]
    assert np.allclose(grippers, [[0.0, 1.0], [0.4, 0.6], [0.9, 0.2], [1.0, 0.0]])
    assert len(msg.joint_trajectory.points) == len(msg.multi_dof_joint_trajectory.points)
    tf = msg.multi_dof_joint_trajectory.points[0].transforms[1]
    assert [tf.translation.x, tf.translation.y, tf.translation.z] == [7, 8, 9]  # the right pose after the left gripper


def test_camera_brightness_scales_the_policys_image_only_when_set(make):
    images = [dict(c, brightness=2.0) if c['key'].endswith('left') else c for c in IMAGES]
    node, policy = FakeNode(), FakePolicy()
    server = BimanualPolicyNode(node, deepcopy(CFG), images, policy, 1)
    refresh(node)
    left = server.latest['observation.images.left'][0]
    right = server.latest['observation.images.right'][0]
    raw = np.array(range(18), dtype=np.uint8).reshape(2, 3, 3)
    assert np.array_equal(right, raw)  # unset: as it comes
    assert np.array_equal(left, np.clip(raw.astype(int) * 2, 0, 255).astype(np.uint8))


def test_inpaint_continues_the_last_chunk_until_a_squeeze(make):
    server, node, policy = make()
    server.inpaint = True
    assert server._step()
    node.time += 0.04
    refresh(node)
    assert server._known(node.time) is not None
    node.send(CFG['arms']['left']['cuff'], DigitalIOState(state=1))
    node.send(CFG['arms']['left']['cuff'], DigitalIOState(state=0))
    assert server._known(node.time) is None  # the hand moved the arm off the last chunk, and no TCP says where


def test_after_a_squeeze_the_last_chunk_continues_from_where_the_arm_is(make):
    server, node, policy = make()
    server.inpaint = True
    assert server._step()
    node.time += 0.04
    refresh(node)
    node.send(CFG['arms']['left']['cuff'], DigitalIOState(state=1))
    node.send(CFG['arms']['left']['cuff'], DigitalIOState(state=0))
    unmoved = server.last[1]
    tcp = {'left': np.array([0.7, 0.1, 0.2]), 'right': np.array([0.6, -0.3, 0.1])}
    known, weights = server._known(node.time, tcp)
    per = known.shape[1] // 2
    assert np.allclose(known[0, :3], tcp['left']) and np.allclose(known[0, per : per + 3], tcp['right'])
    # its motion is the last chunk's: every position shifted by one offset
    shift = known[:, :3] - unmoved[: len(known), :3]
    assert np.allclose(shift, shift[0])


def test_only_the_newest_server_publishes_chunks(make):
    """The semaphore: a server started later takes the robot and this one falls silent; an older claim changes nothing."""
    server, node, _ = make()
    msg = RobotTrajectory()
    server.chunk_pub.publish(msg)
    assert len(node.publishers[CFG['chunk']]) == 1
    older = f'{float(CLAIM.split()[0]) - 5:.6f} sheep 1'
    node.send(CLAIM_TOPIC, String(data=older))
    server.chunk_pub.publish(msg)
    assert len(node.publishers[CFG['chunk']]) == 2
    newer = f'{float(CLAIM.split()[0]) + 5:.6f} lamb 2'
    node.send(CLAIM_TOPIC, String(data=newer))
    server.chunk_pub.publish(msg)
    assert len(node.publishers[CFG['chunk']]) == 2


def test_a_fresh_plan_starts_where_the_arms_are(make):
    """No plan to continue (the first, or after a squeeze's release reset): the model gets the arms' poses as its
    first step, so the plan cannot start away from the arm and lunge."""
    server, node, policy = make()
    server.inpaint = True
    assert server._step()
    known, weights = policy.prevs[0]
    assert known.shape == (BLEND, 14) and weights[0] == 1.0 and weights[-1] < 0.2
    assert np.all(np.diff(weights) <= 0) and np.allclose(known, known[0])  # held, released smoothly
    tcp = server._observed_tcp
    assert np.allclose(known[0, :3], tcp['left']) and np.allclose(known[0, 7:10], tcp['right'])


def test_a_reset_after_a_squeeze_continues_the_plan_without_moving_it_again(make):
    """Released, the next plan moves once to the arm; a later reset (the runtime re-engaging) keeps continuing that
    plan where it is, so the executor's fade-in eases toward a plan that stays put. B (home) drops it."""
    server, node, policy = make()
    server.inpaint = True
    assert server._step()
    node.time += 0.04
    refresh(node)
    node.send(CFG['arms']['left']['cuff'], DigitalIOState(state=1))
    node.send(CFG['arms']['left']['cuff'], DigitalIOState(state=0))
    node.send(CFG['engaged'], Bool(data=True))  # the runtime engages again after the release: a reset
    node.time += 0.04
    refresh(node)
    assert server._step()  # the plan moved to the arm, once
    anchored = server.last
    with server.lock:
        server._invalidate_locked()  # another reset
    node.time += 0.04
    refresh(node)
    assert server._step()
    known, _ = policy.prevs[-1]
    steps = (node.time - anchored[0]) / server.dt
    expected = np.interp(steps, np.arange(len(anchored[1])), anchored[1][:, 0])
    assert known.shape[0] > 1 and known[0, 0] == pytest.approx(expected)
    node.send(CFG['arms']['left']['home'], Empty())
    node.time += 0.04
    refresh(node)
    server._step()
    assert server.last is None or server.last[0] > anchored[0]  # never continued from before home


def test_a_missed_plan_continues_from_the_last_plans_end(make):
    """The last plan has run out (one was missed): the runtime holds its end, so the next plan leaves from there,
    not from the arm or the model's own start."""
    server, node, policy = make()
    server.inpaint = True
    assert server._step()
    t0, last = server.last
    node.time += 2.0 * len(last) * server.dt
    known, weights = server._known(node.time, {arm: np.zeros(3) for arm in ARMS})
    assert np.allclose(known, last[-1]) and weights[0] == 1.0 and weights[-1] < 0.2


def test_after_a_squeeze_the_plan_keeps_the_gripper_as_the_hand_left_it(make):
    """Closed by a cuff button during a correction: the next plan starts closed, not with the old plan's opening."""
    server, node, policy = make(policy=GripperPolicy(), ready=False)
    refresh(node)
    node.send(CFG['engaged'], Bool(data=True))
    for arm in ARMS:
        node.send(CFG['arms'][arm]['gripper'], gripper_state(100.0))  # open
    server.inpaint = server.plan_released = True  # as served live: planning on through corrections
    assert server._step()
    node.send(CFG['arms']['left']['cuff'], DigitalIOState(state=1))
    node.send(CFG['arms']['left']['gripper'], gripper_state(0.0))  # the cuff button closed it
    node.time += 0.04
    refresh(node)
    server._observation()
    known, _ = server._known(node.time, {arm: np.zeros(3) for arm in ARMS})
    assert np.allclose(known[:, 7], 1.0)  # left: closed throughout
    assert np.allclose(known[:, 15], 0.0)  # right: open, as observed


def test_a_skipped_plan_says_why(make):
    """No plan from a stale input names the input and its age, for the log."""
    server, node, policy = make()
    node.time += 0.6  # every input is now older than STALE
    assert not server._step()
    assert server.skipped.startswith('stale: ') and 'left_tcp 0.60 s old' in server.skipped
    refresh(node)
    assert server._step() and server.skipped is None


def test_after_a_squeeze_the_plan_turns_to_start_at_the_wrist_as_the_hand_left_it(make):
    """The hand turned the wrist: the moved plan starts at the observed orientation and keeps its own turning."""
    from scipy.spatial.transform import Rotation

    server, node, policy = make()
    server.inpaint = server.plan_released = True
    assert server._step()
    node.send(CFG['arms']['left']['cuff'], DigitalIOState(state=1))
    node.time += 0.04
    refresh(node)
    server._observation()
    observed = Rotation.from_quat([0.0, 0.0, np.sin(0.3), np.cos(0.3)])  # turned 0.6 rad about z
    server._observed_pose[3:7] = observed.as_quat()
    t0, last = server.last
    known, _ = server._known(node.time, {arm: np.zeros(3) for arm in ARMS})
    assert (Rotation.from_quat(known[0, 3:7]) * observed.inv()).magnitude() < 1e-9
    planned = Rotation.from_quat(last[0, 3:7]).inv() * Rotation.from_quat(last[-1, 3:7])
    moved = Rotation.from_quat(known[0, 3:7]).inv() * Rotation.from_quat(known[-1, 3:7])
    assert (planned.inv() * moved).magnitude() < 1e-6 or len(known) == 1


def test_a_runtime_plays_only_chunks_from_the_newest_claim():
    """One source of chunks however many servers run: an old server without a claim, or an older claim, is ignored."""
    import types

    from inference.claim import Owner, stamp

    def chunk(sender):
        return types.SimpleNamespace(
            joint_trajectory=types.SimpleNamespace(header=types.SimpleNamespace(frame_id=sender))
        )

    node = types.SimpleNamespace(
        create_subscription=lambda *a, **k: None, get_logger=lambda: types.SimpleNamespace(warning=lambda text: None)
    )
    owner = Owner(node)
    assert not owner.accepts(chunk(CLAIM))  # no claim seen yet
    owner.claims |= {'1.0 sheep 7', CLAIM}
    assert owner.accepts(stamp(chunk('base')))  # this process's own, stamped
    assert not owner.accepts(chunk('base'))  # a server from before claims
    assert not owner.accepts(chunk('1.0 sheep 7'))  # an older claim
    owner.claims.add('9999999999.0 lamb 8')
    assert not owner.accepts(chunk(CLAIM))  # a newer server took the robot
