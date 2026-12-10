import inspect
import math

from adapter import lerobot_export
from adapter.cli import lerobot


def test_every_export_trims_the_still_start_by_default():
    """A policy trained on an episode's still start learns to wait at home (Move_The_Pepsi_Box, 2026-12-09)."""
    assert lerobot_export.TRIM_IDLE == (0.01, math.radians(1.0))
    assert inspect.signature(lerobot_export.export).parameters['trim_idle'].default == lerobot_export.TRIM_IDLE
    option = next(p for p in lerobot.params if p.name == 'trim_idle')
    assert tuple(option.default) == (0.01, 1.0)
