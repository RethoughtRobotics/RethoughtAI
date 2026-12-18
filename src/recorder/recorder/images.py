"""Camera topic selection for compressed image recording."""


def compressed_recording(config: dict) -> bool:
    transport = config.get('recording', {}).get('image_transport', 'raw')
    if transport not in ('raw', 'compressed'):
        raise ValueError('recording.image_transport must be raw or compressed')
    return transport == 'compressed'


def recording_topic(config: dict, topic: str) -> str:
    if compressed_recording(config) and not topic.endswith('/compressed'):
        return topic + '/compressed'
    return topic
