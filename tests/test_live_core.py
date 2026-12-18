"""Unit tests for the modular live-training core (RobotSpec, EpisodeLedger, Normalizer, LiveConfig)."""

import numpy as np
import pytest
import torch

from training.ledger import EpisodeLedger
from training.live_config import LiveConfig
from training.normalizer import Normalizer
from training.spec import RobotSpec


def _bimanual_spec() -> RobotSpec:
    return RobotSpec(
        cameras={
            'observation.images.left': (3, 160, 160),
            'observation.images.right': (3, 160, 160),
            'observation.images.third_eye': (3, 160, 160),
        },
        state_dim=30,
        action_dim=16,
        chunk_size=20,
        fps=25.0,
    )


def test_robot_spec_features_batch_and_round_trip(tmp_path):
    spec = _bimanual_spec()
    inputs, outputs = spec.features()
    assert inputs['observation.state'] == {'type': 'STATE', 'shape': [30]}
    assert inputs['observation.images.third_eye'] == {'type': 'VISUAL', 'shape': [3, 160, 160]}
    assert outputs['action'] == {'type': 'ACTION', 'shape': [16]}

    batch = spec.example_batch(batch_size=4, n_obs_steps=2)
    assert batch['observation.state'].shape == (4, 2, 30)
    assert batch['observation.images.left'].shape == (4, 2, 3, 160, 160)
    assert batch['action'].shape == (4, 20, 16)
    assert batch['action_is_pad'].shape == (4, 20)

    path = tmp_path / 'spec.json'
    spec.to_json(path)
    loaded = RobotSpec.from_json(path)
    spec.assert_matches(loaded)

    other = RobotSpec(cameras=spec.cameras, state_dim=28, action_dim=14, chunk_size=20, fps=25.0)
    with pytest.raises(ValueError, match='RobotSpec mismatch'):
        spec.assert_matches(other)


def test_episode_ledger_round_trip_and_duplicate_rejection(tmp_path):
    ep1 = tmp_path / 'episode_001'
    ep1.mkdir()
    (ep1 / 'data.bin').write_bytes(b'episode-one-data')

    ep2 = tmp_path / 'episode_002'
    ep2.mkdir()
    (ep2 / 'data.bin').write_bytes(b'episode-two-data')

    ledger_path = tmp_path / 'episodes.jsonl'
    ledger = EpisodeLedger(ledger_path)
    e1 = ledger.add(ep1, frames=100, human_frames=100, outcome='success')
    e2 = ledger.add(ep2, frames=120, human_frames=35, outcome='correction')
    assert e1.name == 'episode_001' and e2.outcome == 'correction'
    assert ledger.total_human_frames() == 135

    with pytest.raises(ValueError, match='already recorded'):
        ledger.add(ep1, frames=100, human_frames=100, outcome='success')

    reloaded = EpisodeLedger(ledger_path)
    assert reloaded.entries() == [e1, e2]
    assert reloaded.seen_hashes() == {e1.sha256, e2.sha256}


def test_normalizer_floor_and_round_trip(tmp_path):
    # Column 1 is constant (zero variance) and must be widened by range_floor so normalization stays finite.
    states = np.array([[0.0, 5.0, -2.0], [2.0, 5.0, 2.0]], dtype=np.float32)
    actions = np.array([[-1.0, 0.0], [1.0, 0.0]], dtype=np.float32)
    norm = Normalizer.fit(states, actions, range_floor=0.1)

    path = tmp_path / 'norm.json'
    norm.to_json(path)
    loaded = Normalizer.from_json(path)

    s_t = torch.tensor(states)
    a_t = torch.tensor(actions)
    s_norm = loaded.normalize_state(s_t)
    a_norm = loaded.normalize_action(a_t)
    assert torch.isfinite(s_norm).all() and torch.isfinite(a_norm).all()
    assert torch.allclose(loaded.unnormalize_action(a_norm), a_t, atol=1e-5)


def test_live_config_rejects_unknown_and_offline_keys(tmp_path):
    cfg = LiveConfig.from_dict({'replay': 0.9, 'passes': 10, 'batch_size': 64})
    path = tmp_path / 'config.json'
    cfg.to_json(path)
    assert LiveConfig.from_json(path) == cfg

    with pytest.raises(ValueError, match='Offline-only keys'):
        LiveConfig.from_dict({'steps': 30000})

    with pytest.raises(ValueError, match='Unknown keys'):
        LiveConfig.from_dict({'typo_flag': True})
