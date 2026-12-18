"""Delayed image streams: the bag stays open on stop until they have caught up with the stop instant."""

import threading
import time


class StreamTail:
    """The newest capture stamp seen on each delayed image topic.

    A topic marked `time: capture` in the config (the inpainted third_eye) is published some time after its frame
    was captured, and keeps the capture stamp in its header. Frames captured just before stop are still in flight
    when stop is pressed; `wait_past` holds until every such topic has published a frame captured at or after the
    stop instant, so the episode has all its frames, or until `limit` seconds pass (a node that is down).
    """

    def __init__(self, topics, limit: float = 1.0):
        self.topics = list(topics)
        self.limit = limit
        self._newest = dict.fromkeys(self.topics, -1)
        self._cv = threading.Condition()

    def seen(self, topic: str, stamp_ns: int) -> None:
        with self._cv:
            if stamp_ns > self._newest[topic]:
                self._newest[topic] = stamp_ns
                self._cv.notify_all()

    def wait_past(self, stamp_ns: int) -> list[str]:
        """Block until every topic has a frame stamped at or after `stamp_ns`, at most `limit` s. Returns the
        topics that had not caught up."""
        deadline = time.monotonic() + self.limit
        with self._cv:
            while True:
                behind = [t for t in self.topics if self._newest[t] < stamp_ns]
                left = deadline - time.monotonic()
                if not behind or left <= 0:
                    return behind
                self._cv.wait(left)


def attach(node, config: dict, topic_of) -> StreamTail:
    """A StreamTail fed by subscriptions on `node` to the config's capture-time image topics, as recorded
    (`topic_of` maps a config topic to the recorded one)."""
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CompressedImage, Image

    topics = [
        topic_of(i.get('export_topic', i['topic']))
        for i in config['topics'].get('images', [])
        if (i.get('export_time') or i.get('time')) == 'capture'
    ]
    tail = StreamTail(topics)
    for topic in topics:
        kind = CompressedImage if topic.endswith('/compressed') else Image
        node.create_subscription(
            kind,
            topic,
            lambda msg, t=topic: tail.seen(t, msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec),
            qos_profile_sensor_data,
        )
    return tail
