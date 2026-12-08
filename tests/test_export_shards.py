"""adapter.lerobot_export: each episode exports as its own shard, finished shards are reused, and --watch
keeps exporting episodes as they are recorded."""

import json

import pytest

pytest.importorskip('rosbag2_py')
from adapter import lerobot_export  # noqa: E402


def _episode(session, n, finished=True):
    ep = session / f'episode_{n:03d}'
    ep.mkdir(parents=True)
    if finished:
        (ep / 'metadata.yaml').write_text('rosbag2_bagfile_information: {}\n')
    return ep


@pytest.fixture
def fake_export(monkeypatch):
    """Record which episodes were exported and joined, without reading bags or writing videos."""
    calls = {'exported': [], 'joined': None}

    def export_episodes(episodes, root, log, repo_id, **args):
        calls['exported'] += [e.name for e in episodes]
        root.mkdir(parents=True)
        return [{'source': e.name, 'frames': 10, 'episode_index': 0} for e in episodes]

    def aggregate(repo_ids, repo_id, roots, aggr_root):
        calls['joined'] = [r.name for r in roots]
        aggr_root.mkdir(parents=True)
        (aggr_root / 'meta').mkdir()

    monkeypatch.setattr(lerobot_export, '_export_episodes', export_episodes)
    monkeypatch.setattr('lerobot.datasets.aggregate.aggregate_datasets', aggregate)
    return calls


def run(session, root, **kw):
    lerobot_export.export(session, 'user/ds', root, 'task', {}, log=lambda *_: None, **kw)


def test_episodes_still_recording_are_left_out(tmp_path):
    session = tmp_path / 'session'
    _episode(session, 10)
    _episode(session, 2)
    _episode(session, 11, finished=False)  # its bag is still being written
    assert [e.name for e in lerobot_export.recorded(session)] == ['episode_002', 'episode_010']


def test_each_episode_is_a_shard_joined_in_order(tmp_path, fake_export):
    session = tmp_path / 'session'
    for n in (1, 0, 2):
        _episode(session, n)
    run(session, tmp_path / 'ds')
    assert fake_export['exported'] == ['episode_000', 'episode_001', 'episode_002']
    assert fake_export['joined'] == ['episode_000', 'episode_001', 'episode_002']
    sources = json.loads((tmp_path / 'ds' / 'meta' / 'rethoughtai_sources.json').read_text())
    assert [e['episode_index'] for e in sources['episodes']] == [0, 1, 2]
    assert not (tmp_path / 'ds.shards').exists()  # removed once joined, outside watch mode


def test_finished_shards_are_reused_and_an_interrupted_one_redone(tmp_path, fake_export):
    session = tmp_path / 'session'
    for n in (0, 1):
        _episode(session, n)
    shards = tmp_path / 'ds.shards'
    (shards / 'episode_000').mkdir(parents=True)
    (shards / 'episode_000' / lerobot_export.SHARD_DONE).write_text(json.dumps({'source': 'episode_000', 'frames': 10}))
    (shards / 'episode_001').mkdir()  # interrupted: no done.json
    run(session, tmp_path / 'ds')
    assert fake_export['exported'] == ['episode_001']
    assert fake_export['joined'] == ['episode_000', 'episode_001']


def test_watch_exports_new_episodes_until_ctrl_c_then_joins_and_keeps_shards(tmp_path, fake_export, monkeypatch):
    session = tmp_path / 'session'
    _episode(session, 0)
    recordings = iter([1, 2])

    def sleep(_):  # between looks, the operator records another episode; then presses Ctrl+C
        n = next(recordings, None)
        if n is None:
            raise KeyboardInterrupt
        _episode(session, n)

    monkeypatch.setattr('time.sleep', sleep)
    monkeypatch.setattr(lerobot_export, '_lower_priority', lambda: None)
    run(session, tmp_path / 'ds', watch=True)
    assert fake_export['exported'] == ['episode_000', 'episode_001', 'episode_002']
    assert fake_export['joined'] == ['episode_000', 'episode_001', 'episode_002']
    assert (tmp_path / 'ds.shards' / 'episode_002' / lerobot_export.SHARD_DONE).exists()  # kept for a rerun
