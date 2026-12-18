"""training/run.py: offline recipes compile cleanly into train commands."""

import importlib.util
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('training_run', ROOT / 'training' / 'run.py')
run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run)


def base_recipe(**overrides):
    recipe = yaml.safe_load((ROOT / 'training' / 'offline.yaml').read_text())
    recipe['dataset'] = 'owner/demo'
    recipe['revision'] = 'deadbeef'
    recipe['hub_owner'] = 'owner'
    recipe.update(overrides)
    return recipe


def command_of(recipe):
    script, command = run.job_script(recipe, 'RUN', '/root', '/code', '/env', 'uv', [], smoke=False)
    return script, command.split() if isinstance(command, str) else command


def test_a_round_recipe_mixes_by_replay_and_passes_not_by_a_weight():
    recipe = base_recipe(
        init_from='owner/base_model',
        extra={'dataset': 'owner/corrections', 'revision': 'cafebabe'},
    )
    recipe['train'].update({'replay': 0.9, 'passes': 10, 'corrections_interventions_only': True})
    _, command = command_of(recipe)
    text = ' '.join(command)
    assert '--replay 0.9' in text and '--passes 10' in text
    assert '--corrections_weight' not in text
    assert '--corrections_share_episodes' not in text
    assert '--corrections_interventions_only' in text and '--compile' in text


def test_an_update_recipe_keeps_its_fixed_weight():
    recipe = base_recipe(
        init_from='owner/base_model',
        extra={'dataset': 'owner/extra', 'revision': 'cafebabe', 'weight': 2},
    )
    _, command = command_of(recipe)
    assert '--corrections_weight 2' in ' '.join(command)


def test_the_job_uses_the_prebuilt_environment_without_syncing():
    script, _ = command_of(base_recipe())
    code_lines = [line for line in script.splitlines() if not line.lstrip().startswith('#')]
    assert not any('uv sync' in line or 'sync --frozen' in line for line in code_lines)
    assert any('.ready' in line and 'exit 3' in line for line in code_lines)
