"""One compressed copy per camera: the recorder does not duplicate a topic a camera driver or another
compressor already publishes."""

from recorder.images import should_publish

OWN = 'rai_recorder_compression'


def test_a_camera_driver_always_wins():
    assert not should_publish(['zed_node'], OWN, publishing=False)
    assert not should_publish(['zed_node', OWN], OWN, publishing=True)


def test_no_one_else_means_publish():
    assert should_publish([], OWN, publishing=False)
    assert should_publish([OWN], OWN, publishing=True)


def test_a_compressor_already_publishing_keeps_on_and_a_new_one_defers():
    assert should_publish(['compress_images', OWN], OWN, publishing=True)
    assert not should_publish(['compress_images'], OWN, publishing=False)
