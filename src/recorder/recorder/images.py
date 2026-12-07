"""Colour image transport for recording; live consumers keep using the raw topics."""

import time

import numpy as np

# A compressed copy is published only when no one else supplies that topic: the ZED driver publishes its own
# (JPEG quality 95), and baxter_sdk's compress_images.py may run for a rollout. Two copies of each frame doubled
# every bag and the inpainting node's input. A camera driver always wins; between two compressors the one
# already publishing keeps on. Discovery takes a moment after start, hence the grace; a driver started later
# is noticed within RECHECK_S.
GRACE_S = 1.0
RECHECK_S = 2.0
COMPRESSORS = ('rai_recorder_compression', 'compress_images')


def should_publish(publisher_nodes: list[str], own_node: str, publishing: bool) -> bool:
    """Whether this compressor should publish, given the node names publishing its compressed topic."""
    others = [name for name in publisher_nodes if name != own_node]
    if any(name not in COMPRESSORS for name in others):
        return False  # a camera driver publishes it
    return publishing or not others


def compressed_recording(config: dict) -> bool:
    transport = config.get('recording', {}).get('image_transport', 'raw')
    if transport not in ('raw', 'compressed'):
        raise ValueError('recording.image_transport must be raw or compressed')
    return transport == 'compressed'


def recording_topic(config: dict, topic: str) -> str:
    if compressed_recording(config) and not topic.endswith('/compressed'):
        return topic + '/compressed'
    return topic


def jpeg_bytes(msg, quality: int) -> bytes:
    """Encode an 8-bit colour/mono ROS Image, respecting row stride and channel order.

    Depth and other unsupported encodings are rejected, never silently JPEG-compressed.
    """
    import cv2

    channels = {'rgb8': 3, 'bgr8': 3, 'rgba8': 4, 'bgra8': 4, 'mono8': 1}.get(msg.encoding)
    if channels is None:
        raise ValueError(f'JPEG recording does not support {msg.encoding}')
    if not 1 <= quality <= 100:
        raise ValueError('recording.jpeg_quality must be between 1 and 100')
    if msg.step < msg.width * channels or len(msg.data) != msg.step * msg.height:
        raise ValueError('Invalid image row stride or payload size')
    image = np.ndarray(
        (msg.height, msg.width, channels), dtype=np.uint8, buffer=bytes(msg.data), strides=(msg.step, channels, 1)
    )
    image = image[..., :3] if channels > 1 else image[..., 0]
    if msg.encoding.startswith('rgb'):
        image = image[..., ::-1]
    try:
        ok, encoded = cv2.imencode('.jpg', np.ascontiguousarray(image), [cv2.IMWRITE_JPEG_QUALITY, quality])
    except cv2.error as exc:
        raise ValueError(f'JPEG encoding failed: {exc}') from exc
    if not ok:
        raise ValueError('JPEG encoding failed')
    return encoded.tobytes()


def make_compression_node(config: dict):
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CompressedImage, Image

    quality = int(config.get('recording', {}).get('jpeg_quality', 90))
    if not 1 <= quality <= 100:
        raise ValueError('recording.jpeg_quality must be between 1 and 100')
    node = Node('rai_recorder_compression')
    started = time.monotonic()
    for camera in config['topics']['images']:
        topic = camera['topic']
        if topic.endswith('/compressed'):
            continue  # already supplied by an external publisher
        compressed = recording_topic(config, topic)
        state = {'publisher': None, 'checked': float('-inf'), 'external': False}

        def on_image(msg, state=state, source=topic, compressed=compressed):
            now = time.monotonic()
            if now - started < GRACE_S:
                return
            if now - state['checked'] >= RECHECK_S:
                state['checked'] = now
                nodes = [info.node_name for info in node.get_publishers_info_by_topic(compressed)]
                publish = should_publish(nodes, node.get_name(), state['publisher'] is not None)
                if not publish and not state['external']:
                    node.get_logger().info(f'{compressed} is published by another node: not compressing {source}')
                if not publish and state['publisher'] is not None:
                    node.destroy_publisher(state['publisher'])
                    state['publisher'] = None
                elif publish and state['publisher'] is None:
                    state['publisher'] = node.create_publisher(CompressedImage, compressed, 1)
                state['external'] = not publish
            if state['publisher'] is None:
                return
            try:
                data = jpeg_bytes(msg, quality)
            except (ValueError, RuntimeError) as exc:
                node.get_logger().error(f'Cannot compress {source}: {exc}', throttle_duration_sec=5.0)
                return
            image = CompressedImage()
            image.header = msg.header  # preserve original acquisition timestamp and frame
            encoding = 'mono8' if msg.encoding == 'mono8' else 'bgr8'
            image.format = f'{msg.encoding}; jpeg compressed {encoding}'
            image.data = data
            state['publisher'].publish(image)

        node.create_subscription(Image, topic, on_image, qos_profile_sensor_data)
    return node
