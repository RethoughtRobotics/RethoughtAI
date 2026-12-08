"""adapter.corrections: each takeover or cuff squeeze of a rollout bag becomes its own episode."""

import json
import shutil

import numpy as np
import pytest

rosbag2_py = pytest.importorskip('rosbag2_py')
from baxter_core_msgs.msg import DigitalIOState  # noqa: E402
from geometry_msgs.msg import PoseStamped  # noqa: E402
from rclpy.serialization import serialize_message  # noqa: E402
from std_msgs.msg import Bool, Float32, String  # noqa: E402

from adapter import corrections  # noqa: E402
from adapter.labels import cuff_targets, handback_targets, load_episode  # noqa: E402

S = 1_000_000_000


def test_spans_run_from_the_first_true_sample_to_the_first_false_one():
    times = [0, 1, 2, 3, 4, 5, 6]
    assert corrections.spans(times, [0, 1, 1, 0, 0, 1, 0]) == [(1, 3), (5, 6)]


def test_a_span_still_on_at_the_end_ends_at_the_last_sample():
    assert corrections.spans([0, 1, 2], [0, 1, 1]) == [(1, 2)]
    assert corrections.spans([0, 1, 2], [0, 0, 0]) == []


def write_bag(path, takeover, engaged=None, events=()):
    """A rollout: the takeover flag at 10 Hz from `takeover` (one bool per 0.1 s), a 100 Hz signal, the
    teleop's config published once at the start; with `engaged` (one bool per 0.1 s) the runtime's
    engaged flag on change, and the stick's episode `events` ((s, event) pairs)."""
    writer = rosbag2_py.SequentialWriter()
    writer.open(rosbag2_py.StorageOptions(uri=str(path), storage_id='mcap'), rosbag2_py.ConverterOptions('', ''))
    topics = [
        ('/teleop/left/takeover', 'std_msgs/msg/Bool'),
        ('/signal', 'std_msgs/msg/Float32'),
        ('/teleop/left/config', 'std_msgs/msg/String'),
        ('/policy/left/engaged', 'std_msgs/msg/Bool'),
        ('/policy/left/episode', 'std_msgs/msg/String'),
    ]
    for i, (name, kind) in enumerate(topics):
        writer.create_topic(rosbag2_py.TopicMetadata(i, name, kind, 'cdr'))
    writer.write('/teleop/left/config', serialize_message(String(data='{}')), 1)
    events = sorted((S + int(s * S), e) for s, e in events)
    for k in range(len(takeover) * 10):
        t = S + k * S // 100
        writer.write('/signal', serialize_message(Float32(data=float(k))), t)
        while events and events[0][0] <= t:
            stamp, event = events.pop(0)
            writer.write('/policy/left/episode', serialize_message(String(data=json.dumps({'event': event}))), stamp)
        if k % 10 == 0:
            writer.write('/teleop/left/takeover', serialize_message(Bool(data=bool(takeover[k // 10]))), t)
            i = k // 10
            if engaged is not None and (i == 0 or engaged[i] != engaged[i - 1]):
                writer.write('/policy/left/engaged', serialize_message(Bool(data=bool(engaged[i]))), t)
    writer.close()


def read(path, topic):
    reader = corrections._reader(path, [topic])
    stamps = []
    while reader.has_next():
        stamps.append(reader.read_next()[2])
    return stamps


def test_each_takeover_is_an_episode_cut_to_its_span(tmp_path):
    # From the flags' start (1 s into the bag): 3 s on at 1 s, 0.5 s at 5 s (too short), on to the end at 8 s
    flags = [0] * 10 + [1] * 30 + [0] * 10 + [1] * 5 + [0] * 25 + [1] * 10
    write_bag(tmp_path / 'rollout', flags)
    rows = corrections.extract([tmp_path / 'rollout'], tmp_path / 'session', min_duration=0.8)

    assert [(r['episode'], r['kind'], r['start_s'], r['duration_s']) for r in rows] == [
        ('episode_000', 'takeover', 2.0, 3.0),
        ('episode_001', 'takeover', 9.0, 0.9),  # on until the last sample, 0.9 s later
    ]
    signal = read(tmp_path / 'session' / 'episode_000', '/signal')
    assert signal[0] == 2 * S and signal[-1] == 5 * S
    assert read(tmp_path / 'session' / 'episode_000', '/teleop/left/config') == [2 * S]  # latched, at its start
    assert json.loads((tmp_path / 'session' / 'corrections.json').read_text()) == rows


def test_a_second_extraction_numbers_on(tmp_path):
    write_bag(tmp_path / 'a', [0] * 5 + [1] * 30)
    write_bag(tmp_path / 'b', [0] * 5 + [1] * 30)
    corrections.extract([tmp_path / 'a'], tmp_path / 'session')
    rows = corrections.extract([tmp_path / 'b'], tmp_path / 'session')
    assert [r['episode'] for r in rows] == ['episode_001']
    assert len(json.loads((tmp_path / 'session' / 'corrections.json').read_text())) == 2


def test_whole_rollouts_skip_the_discarded_and_carry_their_label(tmp_path):
    # Three engaged runs (1 to 3 s, 4 to 6 s, 7 to 9 s from the flags' start), a takeover in each;
    # the first saved, the second discarded, the third never labelled. A label counts for the run
    # that ended before it: the save given during the second run is not the second's.
    engaged = [0] * 10 + ([1] * 20 + [0] * 10) * 3
    takeover = [0] * 10 + ([0] * 5 + [1] * 5 + [0] * 20) * 3
    events = [(3.5, 'save'), (4.5, 'save'), (6.5, 'discard')]
    write_bag(tmp_path / 'rollout', takeover, engaged, events)
    rows = corrections.extract([tmp_path / 'rollout'], tmp_path / 'session', min_duration=0.3, whole=True)

    assert [(r['episode'], r['start_s'], r['duration_s'], r['outcome']) for r in rows] == [
        ('episode_000', 2.0, 2.0, 'success'),
        ('episode_001', 8.0, 2.0, 'unlabelled'),
    ]


def test_numbering_continues_after_the_last_episode_when_some_were_removed(tmp_path):
    for name in 'abc':
        write_bag(tmp_path / name, [0] * 5 + [1] * 30)
    corrections.extract([tmp_path / 'a', tmp_path / 'b'], tmp_path / 'session')
    shutil.rmtree(tmp_path / 'session' / 'episode_000')  # discarded on review
    rows = corrections.extract([tmp_path / 'c'], tmp_path / 'session')
    assert [r['episode'] for r in rows] == ['episode_002']


def _cuff_bag(path):
    """A rollout: the policy's goal follows the arm, then 2 s of squeeze move the arm along y, untracked."""
    writer = rosbag2_py.SequentialWriter()
    writer.open(rosbag2_py.StorageOptions(uri=str(path), storage_id='mcap'), rosbag2_py.ConverterOptions('', ''))
    for i, (topic, kind) in enumerate([
        ('/teleop/left/tcp', 'geometry_msgs/msg/PoseStamped'),
        ('/teleop/left/goal', 'geometry_msgs/msg/PoseStamped'),
        ('/robot/digital_io/left_lower_cuff/state', 'baxter_core_msgs/msg/DigitalIOState'),
    ]):
        writer.create_topic(rosbag2_py.TopicMetadata(i, topic, kind, 'cdr'))

    def pose(y):
        msg = PoseStamped()
        msg.pose.position.x, msg.pose.position.y, msg.pose.orientation.w = 0.5, y, 1.0
        return serialize_message(msg)

    y_at = lambda s: 0.1 * float(np.clip(s - 2.0, 0.0, 2.0))  # noqa: E731  # 10 cm/s while squeezed
    for k in range(600):  # 6 s at 100 Hz
        s, stamp = 0.01 * k, 1_000_000_000 + k * 10_000_000
        writer.write('/teleop/left/tcp', pose(y_at(s)), stamp)
        if not 2.0 <= s < 4.0:  # no goal during a squeeze
            writer.write('/teleop/left/goal', pose(y_at(s)), stamp)
        if k % 5 == 0:
            writer.write(
                '/robot/digital_io/left_lower_cuff/state',
                serialize_message(DigitalIOState(state=int(2.0 <= s < 4.0))),
                stamp,
            )
    del writer


def test_a_squeeze_is_labelled_where_the_hand_goes_not_where_the_arm_is(tmp_path):
    _cuff_bag(tmp_path / 'bag')
    e = load_episode(tmp_path / 'bag')
    assert e.intervention.sum() == pytest.approx(50, abs=2)  # 2 s at 25 Hz
    k = np.nonzero(e.intervention)[0]
    mid = k[10]  # 0.4 s in: the arm moves 10 cm/s, so 0.64 s ahead is 64 mm on
    assert e.target_p[mid, 1] - e.tcp_p[mid, 1] == pytest.approx(0.064, abs=0.003)
    before = k[0] - 10  # the policy's own steps keep its goals
    assert e.target_p[before, 1] == pytest.approx(e.tcp_p[before, 1], abs=1e-6)
    late = k[-1]  # the lead may run into the arm's stop after the release
    assert e.target_p[late, 1] == pytest.approx(0.2, abs=0.003)


def test_a_rollout_without_a_squeeze_keeps_its_labels():
    t = np.arange(5) * 40_000_000
    p, q = np.zeros((5, 3)), np.tile([0.0, 0.0, 0.0, 1.0], (5, 1))
    out, _ = cuff_targets(t, np.zeros(5, bool), p, q, t.astype(float), p + 1.0, q)
    assert np.array_equal(out, p)


def test_a_handback_adds_the_decaying_offset_outside_the_squeeze_only():
    p = np.zeros((3, 3))
    q = np.tile([0.0, 0.0, 0.0, 1.0], (3, 1))
    offset = np.zeros((3, 6))
    offset[:, 0] = 0.1
    offset[:, 5] = np.pi / 2
    out_p, out_q = handback_targets(np.array([True, False, False]), p, q, offset)
    assert np.allclose(out_p[:, 0], [0.0, 0.1, 0.1])
    assert np.allclose(out_q[0], q[0])  # a squeezed step keeps the hand's label
    assert np.allclose(out_q[1], [0.0, 0.0, np.sqrt(0.5), np.sqrt(0.5)])


def test_a_handback_without_an_offset_leaves_the_targets():
    p, q = np.ones((2, 3)), np.tile([0.0, 0.0, 0.0, 1.0], (2, 1))
    out_p, out_q = handback_targets(np.zeros(2, bool), p, q, np.zeros((2, 6)))
    assert np.allclose(out_p, p) and np.allclose(out_q, q)


def write_two_arm_bag(path, cuffs, events):
    """A two-arm rollout: each cuff's state at 10 Hz from `cuffs` ({'left': [...], 'right': [...]}, one
    bool per 0.1 s), a 100 Hz signal, and the stick's `events` ((s, event)) on /policy/both/episode."""
    writer = rosbag2_py.SequentialWriter()
    writer.open(rosbag2_py.StorageOptions(uri=str(path), storage_id='mcap'), rosbag2_py.ConverterOptions('', ''))
    topics = [('/signal', 'std_msgs/msg/Float32'), ('/policy/both/episode', 'std_msgs/msg/String')]
    topics += [(f'/robot/digital_io/{a}_lower_cuff/state', 'baxter_core_msgs/msg/DigitalIOState') for a in cuffs]
    for i, (name, kind) in enumerate(topics):
        writer.create_topic(rosbag2_py.TopicMetadata(i, name, kind, 'cdr'))
    events = sorted((S + int(s * S), e) for s, e in events)
    n = len(next(iter(cuffs.values())))
    for k in range(n * 10):
        t = S + k * S // 100
        writer.write('/signal', serialize_message(Float32(data=float(k))), t)
        while events and events[0][0] <= t:
            stamp, event = events.pop(0)
            writer.write('/policy/both/episode', serialize_message(String(data=json.dumps({'event': event}))), stamp)
        if k % 10 == 0:
            for a, states in cuffs.items():
                msg = DigitalIOState(state=int(states[k // 10]))
                writer.write(f'/robot/digital_io/{a}_lower_cuff/state', serialize_message(msg), t)
    writer.close()


def test_two_arm_rollouts_run_start_to_stop_through_either_cuffs_corrections(tmp_path):
    # Two runs (1 to 4 s, 5 to 8 s from the bag's start); a right squeeze in the first, a left one in the
    # second; each squeeze released the runtime, but the run spans it. The first saved, the second discarded.
    left = [0] * 60 + [1] * 10 + [0] * 20
    right = [0] * 15 + [1] * 10 + [0] * 65
    events = [(0.0, 'start'), (3.0, 'stop'), (3.5, 'save'), (4.0, 'start'), (7.0, 'stop'), (7.5, 'discard')]
    write_two_arm_bag(tmp_path / 'rollout', {'left': left, 'right': right}, events)
    rows = corrections.extract([tmp_path / 'rollout'], tmp_path / 'session', arm='both', min_duration=0.5, whole=True)

    assert [(r['episode'], r['arm'], r['start_s'], r['duration_s'], r['outcome']) for r in rows] == [
        ('episode_000', 'both', 0.0, 3.0, 'success'),
    ]
    assert rows[0]['corrections'] == [[1.5, 2.5, 'right']]


def test_given_runs_replace_a_bags_own_events(tmp_path):
    left = [0] * 20 + [1] * 10 + [0] * 60
    write_two_arm_bag(tmp_path / 'rollout', {'left': left, 'right': [0] * 90}, [(0.0, 'start'), (0.5, 'stop')])
    runs = {str(tmp_path / 'rollout'): [(S + 1 * S, S + 5 * S, 'success')]}
    rows = corrections.extract(
        [tmp_path / 'rollout'], tmp_path / 'session', arm='both', min_duration=0.5, whole=True, runs=runs
    )
    assert [(r['start_s'], r['duration_s'], r['outcome'], r['corrections']) for r in rows] == [
        (1.0, 4.0, 'success', [[1.0, 2.0, 'left']])
    ]
