"""Colour image transport for recording; live consumers keep using the raw topics.

The recorder never compresses: each camera's source publishes the one JPEG copy that is recorded (the
ZED driver its own; BaxterSDK's camera_correction_node.py the wrist cameras'; the sim's cameras both).
A second copy doubled every frame in the bags and in the inpainting node's input."""


def compressed_recording(config: dict) -> bool:
    transport = config.get('recording', {}).get('image_transport', 'raw')
    if transport not in ('raw', 'compressed'):
        raise ValueError('recording.image_transport must be raw or compressed')
    return transport == 'compressed'


def recording_topic(config: dict, topic: str) -> str:
    if compressed_recording(config) and not topic.endswith('/compressed'):
        return topic + '/compressed'
    return topic
