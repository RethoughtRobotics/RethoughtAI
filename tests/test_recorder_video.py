"""recorder.video: the colour match, the episode window and the resampling (no bag or ffmpeg)."""

import json

import numpy as np
import pytest

from recorder.video import apply_luts, episode_window, match_luts, resample


def test_match_luts_maps_a_tinted_copy_back_to_the_reference():
    rng = np.random.default_rng(0)
    reference = [rng.integers(0, 256, (40, 60, 3), dtype=np.uint8) for _ in range(4)]
    tinted = [(im * [0.5, 0.8, 1.0]).astype(np.uint8) for im in reference]  # orange: blue and green pulled down
    luts = match_luts(tinted, reference)
    back = apply_luts(tinted[0], luts).astype(float)
    assert np.abs(back.mean((0, 1)) - reference[0].mean((0, 1))).max() < 3


def test_white_region_lands_on_the_reference_white():
    reference = [np.full((10, 10, 3), 200, np.uint8)]
    reference[0][:5] = 40
    image = reference[0].copy()
    image[..., 0] //= 2  # blue halved
    region = (slice(5, 10), slice(0, 10))
    luts = match_luts([image], reference, white=region)
    assert np.abs(apply_luts(image, luts)[region].reshape(-1, 3).mean(0) - 200).max() < 2


def test_episode_window_takes_the_last_start_before_the_stop():
    ev = [
        (0, {'episode': 1, 'event': 'start'}),
        (5, {'episode': 3, 'event': 'start'}),
        (7, {'episode': 3, 'event': 'start'}),
        (9, {'episode': 3, 'event': 'stop'}),
    ]
    assert episode_window([(t, json.dumps(e)) for t, e in ev], 3) == (7, 9)
    with pytest.raises(ValueError):
        episode_window([(t, json.dumps(e)) for t, e in ev], 2)


def test_resample_holds_each_cameras_newest_frame():
    stream = [(0.0, 'a', 1), (0.0, 'b', 10), (0.25, 'a', 2), (0.6, 'b', 20), (1.0, 'a', 3)]
    out = list(resample(stream, 2))
    assert [t for t, _ in out] == [0.0, 0.5, 1.0]
    assert out[1][1] == {'a': 2, 'b': 10}  # at 0.5 s: a's frame from 0.25, b's from 0.0
