"""The task prompt a checkpoint is deployed with: the one it was trained on, from trained_on.json."""

import json

from inference.cli import deploy_task
from inference.policies import trained_tasks


def test_trained_on_json_gives_the_tasks(tmp_path):
    (tmp_path / 'trained_on.json').write_text(json.dumps({'datasets': ['me/cubes'], 'tasks': ['Sweep the cubes']}))
    assert trained_tasks(str(tmp_path)) == ('Sweep the cubes',)


def test_a_trained_task_replaces_another_tasks_configured_prompt(tmp_path):
    (tmp_path / 'trained_on.json').write_text(json.dumps({'datasets': ['me/cubes'], 'tasks': ['Sweep the cubes']}))
    assert deploy_task('Sweep the trash', trained_tasks(str(tmp_path))) == 'Sweep the cubes'


def test_no_record_gives_no_tasks(tmp_path):
    assert trained_tasks(str(tmp_path)) == ()
