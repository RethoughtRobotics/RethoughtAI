"""training/run.py: a round recipe becomes the train command it describes."""

import importlib.util
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('training_run', ROOT / 'training' / 'run.py')
run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run)


def command_of(recipe):
    script, command = run.job_script(recipe, 'RUN', '/root', '/code', '/env', 'uv', [], smoke=False)
    return script, command.split() if isinstance(command, str) else command


def test_a_round_recipe_mixes_by_replay_and_passes_not_by_a_weight():
    recipe = yaml.safe_load((ROOT / 'training' / 'round.yaml').read_text())
    script, command = command_of(recipe)
    text = ' '.join(command)
    assert '--replay 0.9' in text and '--passes 10' in text
    assert '--corrections_weight' not in text
    assert '--corrections_share_episodes' not in text  # empty: the whole extra dataset is new
    assert '--corrections_interventions_only' in text and '--compile' in text


def test_an_update_recipe_keeps_its_fixed_weight():
    recipe = yaml.safe_load((ROOT / 'training' / 'update.yaml').read_text())
    _, command = command_of(recipe)
    assert '--corrections_weight 2' in ' '.join(command)


def test_the_job_brings_the_environment_to_the_lock_before_training():
    recipe = yaml.safe_load((ROOT / 'training' / 'round.yaml').read_text())
    script, _ = command_of(recipe)
    line = next(line for line in script.splitlines() if 'sync --frozen' in line)
    assert '--check' not in line and line.endswith('|| exit 3')
