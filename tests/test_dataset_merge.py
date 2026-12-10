"""adapter.merge: the agreement check and the episode ranges (no dataset files)."""

import json
from pathlib import Path

import pytest

from adapter.merge import RANGES_FILE, DatasetInfo, DatasetMerger, EpisodeRange, MergeError

STATE_30 = {'observation.state': {'dtype': 'float32', 'shape': [30]}, 'action': {'dtype': 'float32', 'shape': [16]}}


def info(name, episodes, features=STATE_30, fps=30):
    return DatasetInfo(f'user/{name}', Path(name), fps, features, episodes)


def test_ranges_follow_source_order():
    merger = DatasetMerger([info('round1', 19), info('round2', 9)])
    assert merger.ranges == [EpisodeRange('user/round1', 0, 18), EpisodeRange('user/round2', 19, 27)]
    assert str(merger.ranges[1]) == 'user/round2: episodes 19-27'


def test_a_different_state_size_is_refused():
    without_grippers = dict(STATE_30, **{'observation.state': {'dtype': 'float32', 'shape': [28]}})
    with pytest.raises(MergeError, match=r'observation.state is \(.float32., \(28,\)\)'):
        DatasetMerger([info('grippers', 3), info('poses', 3, without_grippers)])


def test_a_missing_camera_and_a_different_fps_are_refused():
    camera = dict(STATE_30, **{'observation.images.left': {'dtype': 'video', 'shape': [400, 640, 3]}})
    with pytest.raises(MergeError, match='observation.images.left'):
        DatasetMerger([info('a', 1, camera), info('b', 1)])
    with pytest.raises(MergeError, match='fps 15'):
        DatasetMerger([info('a', 1), info('b', 1, fps=15)])


def test_one_source_is_not_a_merge():
    with pytest.raises(MergeError):
        DatasetMerger([info('a', 1)])


def test_read_ranges_reads_what_write_records(tmp_path):
    (tmp_path / RANGES_FILE).parent.mkdir(parents=True)
    (tmp_path / RANGES_FILE).write_text(json.dumps({'sources': [{'repo_id': 'user/a', 'episodes': [0, 4]}]}))
    assert DatasetMerger.read_ranges(tmp_path) == [EpisodeRange('user/a', 0, 4)]
