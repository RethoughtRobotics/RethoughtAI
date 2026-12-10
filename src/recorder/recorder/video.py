"""A bag's cameras as one video: left wrist | overhead | right wrist, each scaled to one height, at a fixed rate.

At each output frame every panel shows its camera's newest frame, so cameras at different rates line up in time.
Optionally one episode of a rollout bag (its /policy/<arm>/episode start and stop) and the overhead camera's colours
matched to a reference video, such as a dataset's third_eye video (``match_luts``).
"""

import json
import subprocess
from pathlib import Path

import numpy as np

CAMERAS = (
    '/cameras/left_hand_camera/image/compressed',
    '/cameras/third_eye/color/image_raw/compressed',
    '/cameras/right_hand_camera/image/compressed',
)
OVERHEAD = CAMERAS[1]


def _cdf(images, channel):
    counts = sum(np.bincount(im[..., channel].ravel(), minlength=256) for im in images).astype(float)
    return np.cumsum(counts) / counts.sum()


def match_luts(images, reference, white=None):
    """One lookup table per channel mapping ``images``' pooled histogram onto ``reference``'s (exact histogram matching).

    The same tables then apply to every frame, so the correction cannot flicker. ``white`` (rows, cols slices) names a
    region that is white in both, such as the table: a per-channel gain afterwards puts its mean on the reference's,
    since histogram matching alone can leave a white surface tinted.
    """
    luts = np.stack([np.interp(_cdf(images, c), _cdf(reference, c), np.arange(256)) for c in range(3)])
    if white is not None:

        def mean(ims, tables):
            return np.mean(
                [np.stack([tables[c][im[white][..., c]] for c in range(3)], -1).reshape(-1, 3).mean(0) for im in ims], 0
            )

        luts = luts * (mean(reference, np.tile(np.arange(256.0), (3, 1))) / mean(images, luts))[:, None]
    return luts.clip(0, 255).astype(np.uint8)


def apply_luts(image, luts):
    return np.stack([luts[c][image[..., c]] for c in range(3)], -1)


def episode_window(events, episode):
    """(start, stop) stamps of ``episode`` from (stamp, JSON) episode events; the last start before its stop."""
    start = stop = None
    for stamp, text in events:
        e = json.loads(text)
        if e.get('episode') == episode and e.get('event') == 'start':
            start, stop = stamp, None
        elif e.get('episode') == episode and e.get('event') == 'stop' and start is not None:
            stop = stamp
    if start is None or stop is None:
        raise ValueError(f'episode {episode} has no start and stop in the bag')
    return start, stop


def resample(stream, rate):
    """(stamp_s, {camera: newest image}) at ``rate`` Hz from time-ordered (stamp_s, camera, image)."""
    latest, t_next = {}, None
    for t, camera, image in stream:
        if t_next is None:
            t_next = t
        while t >= t_next:
            yield t_next, dict(latest)
            t_next += 1 / rate
        latest[camera] = image


def _read(bag, topics):
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import CompressedImage
    from std_msgs.msg import String

    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=str(bag), storage_id='mcap'), rosbag2_py.ConverterOptions('', ''))
    r.set_filter(rosbag2_py.StorageFilter(topics=list(topics)))
    while r.has_next():
        topic, data, stamp = r.read_next()
        kind = String if topic.endswith('/episode') else CompressedImage
        yield topic, deserialize_message(data, kind), stamp


def render(bag, out, episode=None, match=None, height=480, rate=30, arm='both'):
    """Write the video; returns (seconds, frames). ``match``: a video whose colours the overhead panel takes."""
    import cv2

    bag = Path(bag)
    import rosbag2_py

    names = {t.topic_metadata.name for t in rosbag2_py.Info().read_metadata(str(bag), 'mcap').topics_with_message_count}
    cameras = [c for c in CAMERAS if c in names]
    if OVERHEAD not in cameras:
        raise ValueError(f'{bag} has no {OVERHEAD}')
    window = None
    if episode is not None:
        events = [(s, m.data) for _, m, s in _read(bag, [f'/policy/{arm}/episode'])]
        window = episode_window(events, episode)

    def frames():
        for topic, msg, stamp in _read(bag, cameras):
            if window and not window[0] <= stamp <= window[1]:
                continue
            image = cv2.imdecode(np.frombuffer(bytes(msg.data), np.uint8), cv2.IMREAD_COLOR)
            yield stamp / 1e9, topic, cv2.resize(image, (round(image.shape[1] * height / image.shape[0]), height))

    luts = None
    if match is not None:
        import av

        with av.open(str(match)) as c:
            reference = [f.to_ndarray(format='bgr24') for i, f in enumerate(c.decode(video=0)) if i % 50 == 0][:300]
        overhead = [im for i, (_, _, im) in enumerate(f for f in frames() if f[1] == OVERHEAD) if i % 5 == 0]
        size = overhead[0].shape[1::-1]
        reference = [cv2.resize(im, size) for im in reference]
        rows, cols = size[1], size[0]
        luts = match_luts(
            overhead,
            reference,
            white=(slice(int(rows * 0.72), int(rows * 0.9)), slice(int(cols * 0.4), int(cols * 0.62))),
        )

    ff, count = None, 0
    first = last = None
    for t, latest in resample(frames(), rate):
        if len(latest) < len(cameras):
            continue
        panels = [apply_luts(latest[c], luts) if luts is not None and c == OVERHEAD else latest[c] for c in cameras]
        image = np.hstack(panels)
        image = np.ascontiguousarray(image[:, : image.shape[1] - image.shape[1] % 2])
        if ff is None:
            ff = subprocess.Popen(
                ['ffmpeg', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{image.shape[1]}x{height}', '-r', str(rate),
                 '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', '-movflags', '+faststart', str(out)],
                stdin=subprocess.PIPE,
            )  # fmt: skip
        ff.stdin.write(image.tobytes())
        count += 1
        first = first if first is not None else t
        last = t
    if ff is None:
        raise ValueError('no frame with every camera')
    ff.stdin.close()
    ff.wait()
    return last - first, count
