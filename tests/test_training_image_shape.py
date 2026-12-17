import pytest

from training.train import image_shape


def test_square_and_rectangle():
    assert image_shape('160') == (160, 160)
    assert image_shape(160) == (160, 160)
    assert image_shape('144x224') == (144, 224)


@pytest.mark.parametrize('bad', ['0', '144x', '1x2x3', 'x'])
def test_rejects_bad_sizes(bad):
    with pytest.raises(ValueError):
        image_shape(bad)
