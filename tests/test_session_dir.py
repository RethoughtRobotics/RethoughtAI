"""Tests of recorder.session.make_session_dir: python -m pytest tests/test_session_dir.py"""

import click
import pytest

from recorder.session import make_session_dir


def test_unmounted_drive_link_names_the_link(tmp_path):
    config = tmp_path / 'baxter.yaml'
    config.write_text('{}')
    (tmp_path / 'data').symlink_to(tmp_path / 'unmounted' / 'sessions')
    with pytest.raises(click.ClickException, match='plugged in'):
        make_session_dir(str(tmp_path / 'data'), config, 'S')


def test_session_dir_through_a_live_link(tmp_path):
    config = tmp_path / 'baxter.yaml'
    config.write_text('{}')
    (tmp_path / 'drive').mkdir()
    (tmp_path / 'data').symlink_to(tmp_path / 'drive')
    session = make_session_dir(str(tmp_path / 'data'), config, 'S')
    assert (tmp_path / 'drive' / 'S' / 'baxter.yaml').exists() and session.name == 'S'
