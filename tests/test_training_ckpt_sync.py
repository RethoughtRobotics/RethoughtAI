"""Tests of ckpt_sync.py: python -m pytest tests/test_training_ckpt_sync.py"""

from pathlib import Path

from training.ckpt_sync import CheckpointSync


class FakeApi:
    def __init__(self, fail_times: int = 0):
        self.repos, self.uploads, self.fail_times = [], [], fail_times

    def create_repo(self, repo_id, **kw):
        self.repos.append((repo_id, kw['private']))

    def upload_folder(self, folder_path, repo_id, path_in_repo, commit_message):
        if self.fail_times:
            self.fail_times -= 1
            raise ConnectionError('down')
        self.uploads.append((Path(folder_path).name, repo_id, path_in_repo))

    def whoami(self):
        return {'name': 'someone'}


def test_checkpoints_keep_their_relative_paths(tmp_path):
    api = FakeApi()
    sync = CheckpointSync('o/run_ckpt', tmp_path, api=api)
    for d in (tmp_path / 'checkpoints' / '015000', tmp_path / 'decayed' / 'checkpoints' / '016500'):
        d.mkdir(parents=True)
        sync.push(d)
    assert sync.close() == []
    assert api.repos == [('o/run_ckpt', False)]
    assert [u[2] for u in api.uploads] == ['checkpoints/015000', 'decayed/checkpoints/016500']


def test_a_failed_upload_is_retried(tmp_path):
    api = FakeApi(fail_times=2)
    sync = CheckpointSync('o/r', tmp_path, api=api, attempts=3, backoff_s=0)
    (tmp_path / 'checkpoints' / '1').mkdir(parents=True)
    sync.push(tmp_path / 'checkpoints' / '1')
    assert sync.close() == [] and len(api.uploads) == 1


def test_an_upload_that_keeps_failing_is_reported(tmp_path):
    sync = CheckpointSync('o/r', tmp_path, api=FakeApi(fail_times=9), attempts=2, backoff_s=0)
    (tmp_path / 'checkpoints' / '1').mkdir(parents=True)
    sync.push(tmp_path / 'checkpoints' / '1')
    assert sync.close() == ['checkpoints/1']


def test_default_repo_is_the_run_name_under_the_account(tmp_path):
    sync = CheckpointSync.for_run(tmp_path / 'my_run', api=FakeApi())
    assert sync.repo_id == 'someone/my_run_ckpt'
    sync.close()
