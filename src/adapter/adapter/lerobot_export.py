"""Teleop session -> LeRobot dataset, on the action definition of labels.py.

Frames are labels.load_episode's steps (`fps`, first to last teleop goal); at each, the cameras,
joints and gripper take their latest message at or before it, by recording time. Per frame:
  observation.images.<key>  each configured camera, RGB
  observation.state         TCP pose (base frame, pose6d: position and 6-D rotation), gripper (0 open .. 1 closed),
                            the arm's 7 joint angles
  action                    the goal the teleop servo chased, a pose6d pose (the TCP while
                            the clutch was released), and the gripper trigger (0 open .. 1 closed);
                            kinesthetic (labels="measured"): the measured TCP and gripper opening
  correction.offset         (intervention, a bag of --takeover nudge) the nudge added to the policy's
                            goal: translation (m) and rotation vector (rad), base frame
  policy.plan, policy.planned  (plans) the policy's plan from this frame's observation as it ran,
                            flattened (steps x [pose6d pose, trigger], absolute), and 1 where
                            one was made (every few frames; labels.load_plans), else zeros and 0
Several arms (kinesthetic, bimanual): both per arm, concatenated, names prefixed with the arm.
Both poses are absolute: a policy's chunk observed at frame t is action[t + k] relative to the TCP
in state[t] (pose6d.relative), which needs both frames, so it is formed at training time.
"""

import json
import math
import os
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message
from scipy.spatial.transform import Rotation

from adapter.labels import load_episode, load_measured, load_plans
from adapter.pose6d import JOINTS, POSE, Layout, rot6

MAX_IMAGE_AGE = 0.15  # s: a frame whose image is older than this is reported (a recording stall)


def fitted_size(h: int, w: int, fit: int) -> tuple[int, int]:
    """(h, w) scaled to fit a `fit` x `fit` square with the aspect ratio kept, rounded as the trainer's FitFrames
    rounds (training.train.FitFrames)."""
    scale = min(fit / h, fit / w)
    return max(1, round(h * scale)), max(1, round(w * scale))


def jpeg_size(data: bytes) -> tuple[int, int]:
    """(height, width) from a JPEG's frame header (SOF0..SOF15 but DHT, JPG and DAC), without decoding it."""
    i = 2
    while i + 9 < len(data):
        if data[i] != 0xFF:
            raise ValueError('not a JPEG marker')
        marker, length = data[i + 1], int.from_bytes(data[i + 2 : i + 4], 'big')
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
            return int.from_bytes(data[i + 5 : i + 7], 'big'), int.from_bytes(data[i + 7 : i + 9], 'big')
        i += 2 + length
    raise ValueError('no JPEG frame header')


# libjpeg decodes at 1/2, 1/4 or 1/8 scale in its inverse DCT, far less work than decoding whole and shrinking
_REDUCED = {2: 'IMREAD_REDUCED_COLOR_2', 4: 'IMREAD_REDUCED_COLOR_4', 8: 'IMREAD_REDUCED_COLOR_8'}


def image_rgb(msg, fit: int | None = None):
    """The image of a camera message as RGB uint8 (H x W x 3). With `fit`, scaled to fit a `fit` x `fit` square
    (fitted_size): a JPEG is decoded at the smallest libjpeg scale still at least that size, then area-resized to
    it."""
    import cv2

    if hasattr(msg, 'format'):  # sensor_msgs/CompressedImage
        data = bytes(msg.data)
        flag = cv2.IMREAD_COLOR
        if fit:
            h, w = jpeg_size(data)
            th, tw = fitted_size(h, w, fit)
            reduce = max((r for r in _REDUCED if h // r >= th and w // r >= tw), default=None)
            flag = getattr(cv2, _REDUCED[reduce]) if reduce else flag
        image = cv2.imdecode(np.frombuffer(data, np.uint8), flag)
        if image is None:
            raise ValueError('Cannot decode compressed camera image')
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    else:
        channels = {'rgb8': 3, 'bgr8': 3, 'rgba8': 4, 'bgra8': 4}[msg.encoding]
        a = np.frombuffer(bytes(msg.data), np.uint8).reshape(msg.height, msg.width, channels)[..., :3]
        image = np.ascontiguousarray(a[..., ::-1] if msg.encoding.startswith('bgr') else a)
    if fit:
        th, tw = fitted_size(*image.shape[:2], fit)
        if image.shape[:2] != (th, tw):
            image = cv2.resize(image, (tw, th), interpolation=cv2.INTER_AREA)
    return image


def _continuous(q):
    """Flip quaternion signs so consecutive rows stay in the same hemisphere."""
    q = q.copy()
    for i in range(1, len(q)):
        if np.dot(q[i], q[i - 1]) < 0:
            q[i] = -q[i]
    return q


def _drop_leading(ep, n):
    """The episode without its first n steps."""
    fields = ('tcp_p', 'tcp_q', 'target_p', 'target_q', 'trigger', 't', 'intervention', 'offset', 'plan', 'planned')
    return replace(ep, **{f: getattr(ep, f)[n:] for f in fields if getattr(ep, f) is not None})


def idle_start(eps, distance, angle):
    """Steps before the last one at which every arm's TCP is still within `distance` (m) and `angle`
    (rad) of its first pose: the wait before a demonstration moves. Nothing observable says how long
    it lasts, so a policy at the start pose learns to wait and, replanning from the same still view,
    waits again (a 1.3 s idle stalled every sim cup base at home)."""
    from scipy.spatial.transform import Rotation

    onsets = []
    for e in eps.values():
        moved = np.linalg.norm(e.tcp_p - e.tcp_p[0], axis=1) > distance
        moved |= (Rotation.from_quat(e.tcp_q) * Rotation.from_quat(e.tcp_q[0]).inv()).magnitude() > angle
        if moved.any():
            onsets.append(int(np.argmax(moved)))
    return max(min(onsets) - 1, 0) if onsets else 0  # an episode that never moves is kept whole


class StillRuns:
    """Keeps only the first frame of each still stretch: every position (TCPs, goals) within `distance`
    (m), every orientation within `angle` (rad) and every gripper value (trigger, measured opening)
    within GRIP of where the stretch began. A scripted demonstration holds still for fixed times (the
    sim expert 1 s after closing the gripper, 0.8 s after opening it, 1.3 s at the start) that nothing
    observable measures; a policy replanning there sees the same view and plans the same wait."""

    GRIP = 0.01  # gripper 0 open .. 1 closed: about 0.4 mm of the stroke

    def __init__(self, distance, angle):
        self.distance, self.angle, self.anchor = float(distance), float(angle), None

    def keep(self, positions, quaternions, grips):
        """Whether the frame with these (lists of) values starts a stretch or moves out of one."""
        from scipy.spatial.transform import Rotation

        frame = (np.asarray(positions), np.asarray(quaternions), np.asarray(grips))
        if self.anchor is not None:
            p, q, g = self.anchor
            turned = (Rotation.from_quat(frame[1]) * Rotation.from_quat(q).inv()).magnitude()
            if (
                np.linalg.norm(frame[0] - p, axis=-1).max() <= self.distance
                and turned.max() <= self.angle
                and np.abs(frame[2] - g).max() <= self.GRIP
            ):
                return False
        self.anchor = frame
        return True


# Every export starts each episode at its first motion (m, rad): the still start before it teaches a policy to wait.
TRIM_IDLE = (0.01, math.radians(1.0))


def features(cameras, arms, image_shapes, gripper=True, intervention=False, plan_steps=0, offset=False):
    """One arm: state tcp.*, gripper, joints; action goal.*, gripper. Several: each name prefixed
    with its arm (left.tcp.x ...), arms in order. Without `gripper`, no gripper in either. With
    `intervention`, a per-frame `intervention` (1 while a person drives the arm, labels.Episode).
    With `plan_steps`, the policy's plan of that many steps as it ran (policy.plan, policy.planned).
    With `offset`, the nudge added to the policy's goal (correction.offset)."""
    arms = [arms] if isinstance(arms, str) else list(arms)
    layout = Layout(tuple(arms), gripper)
    f = {
        f'observation.images.{key}': {
            'dtype': 'video',
            'shape': image_shapes[key],
            'names': ['height', 'width', 'channels'],
        }
        for key in cameras.values()
    }
    state, action = layout.state_names(), layout.action_names()
    f['observation.state'] = {'dtype': 'float32', 'shape': (len(state),), 'names': state}
    f['action'] = {'dtype': 'float32', 'shape': (len(action),), 'names': action}
    if intervention:
        f['intervention'] = {'dtype': 'float32', 'shape': (1,), 'names': ['intervention']}
    if offset:
        names = ['x', 'y', 'z', 'rx', 'ry', 'rz']
        f['correction.offset'] = {'dtype': 'float32', 'shape': (6,), 'names': names}
    if plan_steps:
        names = [f'{k}.{x}' for k in range(plan_steps) for x in [*POSE, 'trigger']]
        f['policy.plan'] = {'dtype': 'float32', 'shape': (len(names),), 'names': names}
        f['policy.planned'] = {'dtype': 'float32', 'shape': (1,), 'names': ['planned']}
    return f


def read_frames(path, arms, cameras, t, gripper=True, capture_time=(), fit=None):
    """Latest camera images, each arm's joints and gripper position at each time in t (ns): per frame
    (images, joints, gripper, image age), joints and gripper concatenated over `arms`; None for the
    leading times before every stream has started (recording began while the clutch was held).
    A camera topic in `capture_time` is timed by its header stamp, when the image was taken, instead of
    when it reached the bag: a camera processed on another machine (live inpainting) arrives hundreds of
    ms after its capture, and each frame then gets the newest image taken at or before it."""
    return list(iter_frames(path, arms, cameras, t, gripper, capture_time, fit))


def _by_capture_time(path, topic):
    """(header stamps in ns, sorted; the serialized messages in that order) of one topic in a bag."""
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(path), storage_id='mcap'), rosbag2_py.ConverterOptions('', ''))
    msg_type = get_message({x.name: x.type for x in reader.get_all_topics_and_types()}[topic])
    reader.set_filter(rosbag2_py.StorageFilter(topics=[topic]))
    stamped = []
    while reader.has_next():
        _, raw, _ = reader.read_next()
        h = deserialize_message(raw, msg_type).header.stamp
        stamped.append((h.sec * 1_000_000_000 + h.nanosec, raw))
    stamped.sort(key=lambda x: x[0])
    return np.array([x[0] for x in stamped], np.int64), [x[1] for x in stamped], msg_type


def iter_frames(path, arms, cameras, t, gripper=True, capture_time=(), fit=None):
    """read_frames, one frame at a time: an episode's decoded images need not all fit in memory."""
    arms = [arms] if isinstance(arms, str) else list(arms)
    joint_topic = '/robot/joint_states'
    grippers = {f'/robot/end_effector/{arm}_gripper/state': arm for arm in arms} if gripper else {}
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(path), storage_id='mcap'), rosbag2_py.ConverterOptions('', ''))
    types = {x.name: x.type for x in reader.get_all_topics_and_types()}
    # Configured camera names remain raw for live inference/viz. Recorded JPEG copies use
    # <topic>/compressed; old raw bags and explicitly compressed configs remain supported.
    cameras = {tp if tp in types else tp + '/compressed': key for tp, key in cameras.items()}
    missing = set(cameras) - types.keys()
    if missing:
        raise ValueError(f'{path}: missing camera topics: {sorted(missing)}')
    wanted = {c.removesuffix('/compressed') for c in capture_time}
    captured = {tp: _by_capture_time(path, tp) for tp in cameras if tp.removesuffix('/compressed') in wanted}
    decoded = {}  # topic -> (index, image) of the last capture-timed image decoded
    reader.set_filter(rosbag2_py.StorageFilter(topics=[*(set(cameras) - set(captured)), joint_topic, *grippers]))
    names = [f'{arm}_{j}' for arm in arms for j in JOINTS]
    latest = {}  # topic -> (time, value)
    k, started = 0, False

    def snapshot():
        nonlocal started
        for tp, (stamps, raws, msg_type) in captured.items():
            i = int(np.searchsorted(stamps, t[k], side='right')) - 1  # newest image taken at or before t[k]
            if i < 0:
                continue
            if decoded.get(tp, (None,))[0] != i:
                decoded[tp] = (i, image_rgb(deserialize_message(raws[i], msg_type), fit))
            latest[tp] = (int(stamps[i]), decoded[tp][1])
        missing = [tp for tp in (*cameras, joint_topic, *grippers) if tp not in latest]
        if missing:
            if started:
                raise ValueError(f'{path}: {missing} missing at frame {k}')
            return None
        started = True
        age = max((t[k] - latest[tp][0]) / 1e9 for tp in cameras)
        grip = [latest[tp][1] for tp in grippers]
        return (
            {cameras[tp]: latest[tp][1] for tp in cameras},
            latest[joint_topic][1],
            grip[0] if len(grip) == 1 else np.array(grip),
            age,
        )  # gripper [] without grippers

    while reader.has_next() and k < len(t):
        topic, raw, stamp = reader.read_next()
        while k < len(t) and stamp > t[k]:  # every frame before this message sees the state so far
            yield snapshot()
            k += 1
        msg = deserialize_message(raw, get_message(types[topic]))
        if topic in cameras:
            latest[topic] = (stamp, image_rgb(msg, fit))
        elif topic == joint_topic:
            if all(n in msg.name for n in names):  # arm messages, not the gripper-only ones
                latest[topic] = (stamp, np.array([msg.position[msg.name.index(n)] for n in names]))
        else:
            latest[topic] = (stamp, 1.0 - float(msg.position) / 100.0)  # 0 open .. 1 closed, as the trigger
    while k < len(t):
        yield snapshot()
        k += 1


SHARD_DONE = 'done.json'  # written last in an episode's shard: present means the shard is complete
WATCH_POLL = 10.0  # s between looks for newly recorded episodes


def recorded(session):
    """The session's finished episodes, in order: a bag still being written has no metadata.yaml yet."""
    episodes = [e for e in Path(session).glob('episode_*') if (e / 'metadata.yaml').exists()]
    return sorted(episodes, key=lambda d: int(d.name.split('_')[1]))


def recording(episode):
    """Which recording `episode` holds: its bag's metadata.yaml time (ns), or None when there is none (discarded).
    A discarded episode's name is reused by the next recording, so the name alone does not say."""
    try:
        return (Path(episode) / 'metadata.yaml').stat().st_mtime_ns
    except FileNotFoundError:
        return None


def exported(shards, episode):
    """The summary of `episode`'s finished shard, or None, also when the shard was made from an earlier recording
    under the same name. Shards written before `recording` was kept are taken as they are."""
    done = Path(shards) / episode.name / SHARD_DONE
    if not done.exists():
        return None
    item = json.loads(done.read_text())
    return item if item.get('recording', recording(episode)) == recording(episode) else None


def _export_shard(episode, shards, repo_id, args):
    """One episode as its own dataset under `shards`, its summary written last (`SHARD_DONE`)."""
    import shutil

    root = Path(shards) / episode.name
    if root.exists():  # an interrupted earlier try, or an earlier recording under this name
        shutil.rmtree(root)
    made_from = recording(episode)
    (item,) = _export_episodes([episode], root=root, log=print, repo_id=f'{repo_id}_{episode.name}', **args)
    if recording(episode) != made_from:  # discarded (or replaced) while it was read: not this shard's to keep
        shutil.rmtree(root, ignore_errors=True)
        raise FileNotFoundError(f'{episode.name} was discarded while it was exported')
    (root / SHARD_DONE).write_text(json.dumps({**item, 'recording': made_from}))
    return item


def _export_or_report(episode, shards, repo_id, args):
    """_export_shard for the watcher: (item, None), or (None, why) instead of raising. One episode must never stop the
    session's export: a discard races its export (the recorder writes the bag's metadata, then deletes the folder)."""
    try:
        return _export_shard(episode, shards, repo_id, args), None
    except Exception as e:  # noqa: BLE001  reported, and the watcher goes on
        why = 'discarded' if recording(episode) is None else f'{type(e).__name__}: {e}'
        return None, why


def _lower_priority():
    os.nice(10)  # in watch mode: the robot's own processes on this machine come first


PR_SET_PDEATHSIG = 1  # linux/prctl.h
LOCK = '.exporter.lock'  # in the shards folder: held by the one exporter writing it


def watch_alone(shards):
    """Make this watching exporter end with the shell that started it and be the only one writing `shards`.

    A teleop pane's shell starts the exporter in the background and stops it (SIGINT, which joins the episodes) when
    the recorder quits; a pane killed instead (a teleop restart) left it running, one more per restart. The kernel now
    sends it SIGINT when its parent ends, however it ends (prctl(2) PR_SET_PDEATHSIG). The returned open lock file
    must be kept: the lock (flock(2)) goes when this process does. Raises RuntimeError if another exporter holds it."""
    import ctypes
    import fcntl
    import signal

    # A shell starts its background jobs with SIGINT ignored (unless set -m): take it back, or the signal is lost.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    parent = os.getppid()
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(PR_SET_PDEATHSIG, signal.SIGINT, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), 'prctl(PR_SET_PDEATHSIG)')
    if os.getppid() != parent:  # the parent ended before the request took hold
        os.kill(os.getpid(), signal.SIGINT)
    lock = open(Path(shards) / LOCK, 'a+')  # noqa: SIM115  kept open while this process lives
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.seek(0)
        holder = lock.read().strip() or '?'
        lock.close()
        raise RuntimeError(f'another exporter (pid {holder}) is writing {shards}') from None
    lock.truncate(0)
    lock.write(str(os.getpid()))
    lock.flush()
    return lock


def export(
    session,
    repo_id,
    root,
    task,
    cameras,
    arm='left',
    fps=25,
    robot_type='baxter',
    log=print,
    arms=None,
    labels='goal',
    lead=1,
    gripper=True,
    workers=1,
    trim_idle=TRIM_IDLE,
    trim_still=None,
    intervention=False,
    plans=False,
    capture_time=(),
    speed_to=None,
    speed_max=1.6,
    fit=None,
    watch=False,
):
    """Write every episode_* of `session` (in order) as one LeRobot dataset at `root`.

    `labels`: "goal", what the teleop servo chased (labels.load_episode, one arm); "measured", the
    measured TCP of each of `arms` `lead` steps later (labels.load_measured), for kinesthetic
    demonstrations. `gripper`: False leaves the gripper out of state and action (tools held fixed).
    `trim_idle` (distance m, angle rad): each episode starts at its last step before any arm's TCP
    moves that far from its first pose (idle_start); None keeps the wait. `trim_still` (distance m,
    angle rad): every still stretch, the start's too, is cut to its first frame (StillRuns).
    Videos are encoded as frames arrive (streaming encoding), not from images written to disk after
    each episode. Each episode is exported as its own dataset (a shard, in `root`.shards), `workers` of
    them in parallel processes, then the shards are joined in order (LeRobot's aggregate_datasets: videos
    and data files concatenated, not re-encoded). A shard already finished is reused, so an interrupted
    export continues where it stopped. With `watch`, episodes are exported as they are recorded, at low
    priority, until Ctrl+C, which joins those finished; the shards are kept for the next run.
    `intervention` adds each frame's intervention flag (goal labels: the policy rollouts of adapt
    corrections --whole, labels.Episode.intervention); `plans` the policy's plans as they ran
    (labels.load_plans), for ttt correction-rows. `speed_to` (m/s, measured labels): each episode is
    played back sped up toward that median moving TCP speed, by at most `speed_max`
    (labels.load_measured); each episode's factor is in the summary. `fit` (px): every camera scaled to fit a
    `fit` x `fit` square (image_rgb), the frames a trainer at that size reads, for small fast shards."""
    import shutil
    import time
    from concurrent.futures import ProcessPoolExecutor
    from contextlib import nullcontext
    from multiprocessing import get_context

    from lerobot.datasets.aggregate import aggregate_datasets

    arms = list(arms or [arm])
    if labels == 'goal' and len(arms) > 1:
        raise ValueError('goal labels are per teleop arm: export one arm, or use measured labels')
    args = dict(
        task=task,
        cameras=cameras,
        capture_time=tuple(capture_time),
        fit=fit,
        fps=fps,
        robot_type=robot_type,
        arms=arms,
        labels=labels,
        lead=lead,
        gripper=gripper,
        trim_idle=trim_idle,
        trim_still=trim_still,
        intervention=intervention,
        plans=plans,
        speed_to=speed_to,
        speed_max=speed_max,
    )
    shards = Path(str(root) + '.shards')
    shards.mkdir(parents=True, exist_ok=True)
    one = partial(_export_or_report if watch else _export_shard, shards=shards, repo_id=repo_id, args=args)
    failed = {}  # episode: the recording that failed to export; tried again only once that changes
    lock = watch_alone(shards) if watch else None  # noqa: F841  held until this process ends
    if watch:
        _lower_priority()
        log(f'Watching {session}: each episode is exported once recorded; Ctrl+C joins them into {root}')
    try:
        with (
            ProcessPoolExecutor(
                workers, mp_context=get_context('spawn'), initializer=_lower_priority if watch else None
            )
            if workers > 1
            else nullcontext()
        ) as pool:
            while True:
                todo = [e for e in recorded(session) if exported(shards, e) is None and failed.get(e) != recording(e)]
                for e, result in zip(todo, (pool.map if pool else map)(one, todo)):
                    item, why = result if watch else (result, None)
                    if item is not None:
                        log(f'{e.name}: {item["frames"]} frames')
                    elif why == 'discarded':
                        log(f'{e.name}: discarded while it was exported, skipped')
                    else:
                        failed[e] = recording(e)
                        log(f'{e.name}: not exported ({why}); tried again if it is recorded again')
                if not watch:
                    break
                time.sleep(WATCH_POLL)
    except KeyboardInterrupt:
        if not watch:
            raise
        log('Stopped watching; joining the finished episodes')
    episodes = [e for e in recorded(session) if exported(shards, e) is not None]
    if not episodes:
        raise RuntimeError(f'no finished episode in {session}')
    summary = [{**exported(shards, e), 'episode_index': i} for i, e in enumerate(episodes)]
    if watch and Path(root).exists():  # a rerun: the dataset is rebuilt from the shards
        shutil.rmtree(root)
    aggregate_datasets(
        [f'{repo_id}_{e.name}' for e in episodes],
        repo_id,
        roots=[shards / e.name for e in episodes],
        aggr_root=Path(root),
    )
    if not watch:
        shutil.rmtree(shards)
    log(f'{len(episodes)} episodes joined into {root}')
    (Path(root) / 'meta' / 'rethoughtai_sources.json').write_text(
        json.dumps(
            {
                'session': str(Path(session).resolve().name),
                'arms': arms,
                'labels': labels,
                'fps': fps,
                **({'lead_steps': lead} if labels == 'measured' else {}),
                **({'speed_to_m_s': speed_to, 'speed_max': speed_max} if speed_to is not None else {}),
                'gripper': gripper,
                **({'trim_idle': list(trim_idle)} if trim_idle else {}),
                **({'trim_still': list(trim_still)} if trim_still else {}),
                'episodes': summary,
            },
            indent=1,
        )
    )


def _export_episodes(
    episodes,
    repo_id,
    root,
    task,
    cameras,
    fps,
    robot_type,
    arms,
    labels,
    lead,
    gripper,
    log,
    trim_idle=TRIM_IDLE,
    trim_still=None,
    intervention=False,
    plans=False,
    capture_time=(),
    speed_to=None,
    speed_max=1.6,
    fit=None,
):
    """`episodes` as one LeRobot dataset at `root`; per episode, a summary of what was written."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    arm = arms[0]

    def load(path):  # arm -> Episode
        if labels == 'measured':
            return load_measured(path, arms, fps, lead, speed_to, speed_max)
        ep = load_episode(path, arm, fps)
        if plans:
            plan, planned = load_plans(path, ep.t, arm)
            ep = replace(ep, plan=plan, planned=planned)
        return {arm: ep}

    first = load(episodes[0])[arms[0]]
    sample = read_frames(episodes[0], arms, cameras, first.t[-1:], gripper, capture_time, fit)[0][
        0
    ]  # last frame: all streams are up
    shapes = {key: img.shape for key, img in sample.items()}
    dataset = LeRobotDataset.create(
        repo_id,
        fps,
        features(
            cameras,
            arms,
            shapes,
            gripper,
            intervention,
            first.plan.shape[1] if plans else 0,
            offset=intervention and first.offset is not None,
        ),
        root=root,
        robot_type=robot_type,
        streaming_encoding=True,
        encoder_threads=2,
    )
    summary = []
    for path in episodes:
        eps = load(path)
        idle = idle_start(eps, *trim_idle) if trim_idle else 0
        eps = {a: _drop_leading(e, idle) for a, e in eps.items()}
        skip, stale, poses, n, k = 0, 0, None, 0, -1
        still = StillRuns(*trim_still) if trim_still else None
        for frame in iter_frames(path, arms, cameras, eps[arms[0]].t, gripper, capture_time, fit):
            if frame is None:  # leading frames before every stream started
                skip += 1
                continue
            if poses is None:
                eps = {a: _drop_leading(e, skip) for a, e in eps.items()}
                poses = {}
                for a, ep in eps.items():
                    tcp_q = _continuous(ep.tcp_q)
                    goal_q = _continuous(ep.target_q)
                    goal_q[np.sum(goal_q * tcp_q, axis=1) < 0] *= -1  # goal in the TCP's hemisphere
                    # 6-D rotations as stored; the sign-continuous quaternions only for StillRuns.
                    poses[a] = (tcp_q, goal_q, rot6(Rotation.from_quat(tcp_q)), rot6(Rotation.from_quat(goal_q)))
            images, joints, opening, age = frame
            k += 1  # the step of eps this frame is
            opening = np.atleast_1d(opening)
            if still is not None and not still.keep(
                [x for a in arms for x in (eps[a].tcp_p[k], eps[a].target_p[k])],
                [x for a in arms for x in (poses[a][0][k], poses[a][1][k])],
                [*opening, *(eps[a].trigger[k] for a in arms)],
            ):
                continue
            stale += age > MAX_IMAGE_AGE
            grip_state = (lambda i: [opening[i]]) if gripper else (lambda i: [])
            grip_action = (lambda a: [eps[a].trigger[k]]) if gripper else (lambda a: [])
            row = {f'observation.images.{key}': img for key, img in images.items()}
            row['observation.state'] = np.concatenate([
                np.concatenate([eps[a].tcp_p[k], poses[a][2][k], grip_state(i), joints[7 * i : 7 * i + 7]])
                for i, a in enumerate(arms)
            ]).astype(np.float32)
            row['action'] = np.concatenate([
                np.concatenate([eps[a].target_p[k], poses[a][3][k], grip_action(a)]) for a in arms
            ]).astype(np.float32)
            if intervention:
                row['intervention'] = np.array([eps[arm].intervention[k]], dtype=np.float32)
            if intervention and first.offset is not None:  # a takeover bag among nudge bags: no nudge
                nudged = eps[arm].offset
                row['correction.offset'] = (np.zeros(6) if nudged is None else nudged[k]).astype(np.float32)
            if plans:
                plan = eps[arm].plan[k, : first.plan.shape[1]]  # (steps, [x y z qx qy qz qw trigger]), zeros if none
                plan6 = np.zeros((len(plan), len(POSE) + 1), dtype=np.float32)
                if eps[arm].planned[k]:
                    plan6[:] = np.column_stack([plan[:, :3], rot6(Rotation.from_quat(plan[:, 3:7])), plan[:, 7:]])
                row['policy.plan'] = plan6.reshape(-1)
                row['policy.planned'] = np.array([eps[arm].planned[k]], dtype=np.float32)
            row['task'] = task
            dataset.add_frame(row)
            n += 1
        dataset.save_episode()
        summary.append({
            'episode_index': len(summary),
            'source': path.name,
            'frames': n,
            'skipped_leading_frames': skip,
            'idle_start_frames': idle,
            **({'still_frames_cut': k + 1 - n} if still is not None else {}),
            'stale_image_frames': int(stale),
            **({'speedup': round(eps[arm].speedup, 3)} if speed_to is not None else {}),
        })
        log(
            f'{path.name}: {n} frames ({n / fps:.1f} s)'
            + (f', {stale} with images older than {MAX_IMAGE_AGE} s' if stale else '')
        )
    dataset.finalize()
    return summary
