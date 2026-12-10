"""Every saved model carries training.json: its steps and the wall time they took."""

import json

import torch

from training.train import save_ckpt, training_record


class Policy:
    def save_pretrained(self, path):
        (path / 'model.safetensors').write_bytes(b'')


def test_the_record_gives_steps_time_and_rate():
    record = training_record(1500, 600.0, torch.device('cpu'))
    assert record['steps'] == 1500
    assert record['train_seconds'] == 600.0 and record['train_minutes'] == 10.0
    assert record['steps_per_second'] == 2.5
    assert record['gpu'] == 'cpu' and record['saved'].endswith('+00:00')


def test_a_saved_model_carries_its_training_record(tmp_path):
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=0.1)
    record = training_record(40, 8.0, torch.device('cpu'))
    ckpt = save_ckpt(Policy(), optimizer, None, 40, tmp_path, {}, training=record)
    assert json.loads((ckpt / 'pretrained_model' / 'training.json').read_text()) == record


def test_without_a_record_nothing_is_written(tmp_path):
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=0.1)
    ckpt = save_ckpt(Policy(), optimizer, None, 40, tmp_path, {})
    assert not (ckpt / 'pretrained_model' / 'training.json').exists()
