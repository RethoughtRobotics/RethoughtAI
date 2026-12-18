"""Verify live policy serving always targets the trainer host, mounts its root, and uses a spare GPU."""

from types import SimpleNamespace

import yaml

from training.live import App


def _make_app(tmp_path, *, is_local=False, gpu_text='', trainer_gpu=0, server_settings=None):
    app = App.__new__(App)
    app.cfg = {'trainer_gpu': trainer_gpu}
    if server_settings:
        app.cfg['server_settings'] = server_settings
    app.run = tmp_path / 'run'
    app.trainer = SimpleNamespace(
        is_local=is_local,
        host=None if is_local else 'trainer.example.com',
        root='/data/rai_train',
        gpu=gpu_text,
    )
    return app


def test_server_env_targets_trainer_host_root_and_spare_gpu(tmp_path, monkeypatch):
    from training import live

    monkeypatch.setattr(live, 'AI', tmp_path)
    (tmp_path / 'server.yaml').write_text(
        yaml.safe_dump({'host': 'other.example.com', 'models': '/other/models', 'gpu': 0, 'docker': True})
    )
    gpu_csv = '0, 95 %, 20000 MiB, 49140 MiB, GPU-aaa\n1, 0 %, 500 MiB, 49140 MiB, GPU-bbb\n'
    app = _make_app(tmp_path, gpu_text=gpu_csv, trainer_gpu=0)

    env = app._server_env()
    overlay = yaml.safe_load((tmp_path / 'run' / 'server.yaml').read_text())
    assert env['RAI_SERVER_SETTINGS'] == str(tmp_path / 'run' / 'server.yaml')
    assert overlay['host'] == 'trainer.example.com'
    assert overlay['models'] == '/data/rai_train'
    assert overlay['gpu'] == 1


def test_server_env_noop_for_local_trainer(tmp_path, monkeypatch):
    from training import live

    monkeypatch.setattr(live, 'AI', tmp_path)
    monkeypatch.delenv('RAI_SERVER_SETTINGS', raising=False)
    app = _make_app(tmp_path, is_local=True)
    assert 'RAI_SERVER_SETTINGS' not in app._server_env()


def test_server_env_fills_defaults_for_minimal_single_gpu_server_yaml(tmp_path, monkeypatch):
    from training import live

    monkeypatch.setattr(live, 'AI', tmp_path)
    (tmp_path / 'server.yaml').write_text(
        yaml.safe_dump({'training': {'host': 'trainer.example.com', 'root': '/data'}})
    )
    app = _make_app(tmp_path, gpu_text='0, 50 %, 8000 MiB, 24000 MiB, GPU-aaa\n', trainer_gpu=0)

    app._server_env()
    overlay = yaml.safe_load((tmp_path / 'run' / 'server.yaml').read_text())
    assert overlay['host'] == 'trainer.example.com'
    assert overlay['models'] == '/data/rai_train'
    assert overlay['gpu'] == 0
    assert overlay['repo'] == '~/rethought_ai'
    assert overlay['tunnel_port'] == 47447
    assert overlay['router_port'] == 7447
