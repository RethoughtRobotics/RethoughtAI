"""The recorder's Rerun viewer shows compressed topics (config viz.compressed) without decoding them."""

import types

from recorder import viz


def test_compressed_frames_go_to_rerun_as_encoded_bytes(monkeypatch):
    logged = []
    monkeypatch.setattr(viz.rr, 'log', lambda key, entity: logged.append((key, entity)))
    cb = viz._compressed_cb('viz/third_eye/inpainted')
    cb(types.SimpleNamespace(format='rgb8; jpeg compressed bgr8', data=b'\xff\xd8jpeg'))
    cb(types.SimpleNamespace(format='mono8; png compressed', data=b'\x89PNGpng'))
    assert [key for key, _ in logged] == ['viz/third_eye/inpainted'] * 2
    assert all(isinstance(entity, viz.rr.EncodedImage) for _, entity in logged)


def test_the_viz_section_names_raw_and_inpainted_third_eye():
    import yaml

    config = yaml.safe_load(open('configs/baxter.yaml'))
    topics = [entry['topic'] for entry in config['viz']['compressed']]
    assert '/cameras/third_eye/color/image_raw/compressed' in topics
    assert any('inpainted' in topic for topic in topics)
