"""Deployment contracts for relative-6D MultiTaskDiT and SmolVLA (single-arm and bimanual)."""

import json
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner

from adapter.pose6d import RELATIVE, Layout
from inference.cli import deploy_task, main, policy_settings, resolve_arm
from inference.policies import chunk_length, policy_layout, trained_tasks
from inference.runtime import check_merge


def model_cfg(arms=('left', 'right'), gripper=True, kind='multi_task_dit'):
    layout = Layout(arms, gripper=gripper)
    return {
        'type': kind,
        'input_features': {'observation.state': {'type': 'STATE', 'shape': [layout.state_size]}},
        'output_features': {'action': {'type': 'ACTION', 'shape': [layout.action_size]}},
        'n_action_steps': 16,
        'horizon': 32,
        'rethought.actions': {'actions': RELATIVE, 'state_names': layout.state_names()},
    }


def baxter_inference(arm='both'):
    path = Path(__file__).resolve().parents[1] / 'configs/baxter.yaml'
    return resolve_arm(yaml.safe_load(path.read_text())['inference'], arm)


@pytest.mark.parametrize('arm, arms', [('both', ('left', 'right')), ('left', ('left',)), ('right', ('right',))])
def test_dit_schedule_works_for_single_arm_and_bimanual(arm, arms):
    cfg = model_cfg(arms=arms)
    s = policy_settings(baxter_inference(arm), cfg)
    effective = {**cfg, **s['overrides']}
    assert cfg['n_action_steps'] == 16
    assert s['overrides'] == {'num_inference_steps': 10, 'n_action_steps': 31}
    assert chunk_length(effective) == 31 and s['every'] == 8
    assert s['merge'] == {'type': 'latest'} and s.get('inpaint')
    assert check_merge(s['merge'], chunk_length(effective), s['every']) is None


def test_checkpoints_trained_on_lead_labels_get_no_run_time_lead():
    cfg = baxter_inference('both')
    cfg['policies']['multi_task_dit']['merge'] = {'type': 'latest', 'lead': 0.4}
    s = policy_settings(cfg, model_cfg(), 'user/dataset_lead640ms')
    assert s['merge'] == {'type': 'latest'}
    assert policy_settings(cfg, model_cfg())['merge']['lead'] == 0.4


def test_prompt_is_the_task_the_checkpoint_was_trained_on(tmp_path):
    trained = ('Sweep the trash into the dustpan and empty it into the bin',)
    assert deploy_task('Sweep the trash', trained) == trained[0]
    assert deploy_task(trained[0], trained) == trained[0]
    assert deploy_task('Pick up the cup', ()) == 'Pick up the cup'
    assert deploy_task('b', ('a', 'b')) == 'b'
    with pytest.raises(ValueError, match='configure one of'):
        deploy_task('c', ('a', 'b'))
    assert trained_tasks(tmp_path) == ()


@pytest.mark.parametrize('arm', ['left', 'right'])
def test_bimanual_config_requires_complete_arm_topics(arm):
    cfg = baxter_inference('both')
    del cfg['arms'][arm]['tcp']
    with pytest.raises(ValueError, match='topics'):
        policy_settings(cfg, model_cfg())


def test_arm_mismatch_between_checkpoint_and_config_is_rejected():
    with pytest.raises(ValueError, match='trained for arms'):
        policy_settings(baxter_inference('both'), model_cfg(arms=('left',)))
    with pytest.raises(ValueError, match='trained for arms'):
        policy_settings(baxter_inference('left'), model_cfg(arms=('left', 'right')))
    with pytest.raises(ValueError, match='trained for arms'):
        policy_settings(baxter_inference('right'), model_cfg(arms=('left',)))


def test_no_motion_check_supports_single_arm_and_bimanual(tmp_path):
    cfg_path = Path(__file__).resolve().parents[1] / 'configs/baxter.yaml'
    runner = CliRunner()

    for arm, arms in (('left', ('left',)), ('both', ('left', 'right'))):
        model = tmp_path / f'model_{arm}'
        model.mkdir()
        layout = Layout(arms, gripper=True)
        (model / 'config.json').write_text(
            json.dumps({
                'type': 'multi_task_dit',
                'input_features': {'observation.state': {'type': 'STATE', 'shape': [layout.state_size]}},
                'output_features': {'action': {'type': 'ACTION', 'shape': [layout.action_size]}},
                'n_action_steps': 16,
                'horizon': 32,
            })
        )
        (model / 'actions.json').write_text(json.dumps({'actions': RELATIVE, 'state_names': layout.state_names()}))
        result = runner.invoke(main, ['check', str(model), '--config', str(cfg_path), '--arm', arm])
        assert result.exit_code == 0, result.output
        assert 'relative6d' in result.output

    # Mismatched --arm is rejected cleanly
    result = runner.invoke(main, ['check', str(tmp_path / 'model_both'), '--config', str(cfg_path), '--arm', 'left'])
    assert result.exit_code != 0 and 'trained for arms' in result.output
    assert policy_layout(model_cfg(arms=('left',))) == Layout(('left',), gripper=True)
