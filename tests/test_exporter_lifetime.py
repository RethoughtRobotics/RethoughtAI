"""A watching exporter ends with the shell that started it, and only one writes a dataset (lerobot_export.watch_alone)."""

import os
import signal
import subprocess
import sys
import textwrap
import time

import pytest

from adapter.lerobot_export import watch_alone

CHILD = textwrap.dedent(
    """
    import sys, time
    from adapter.lerobot_export import watch_alone
    lock = watch_alone(sys.argv[1])
    try:
        while True:
            time.sleep(0.05)
    except KeyboardInterrupt:  # what makes a real exporter join its episodes
        open(sys.argv[2], 'w').write('joined')
    """
)


def test_an_exporter_joins_and_ends_when_its_shell_is_killed(tmp_path):
    flag = tmp_path / 'flag'
    shell = subprocess.Popen(['bash', '-c', f'{sys.executable} -c "$0" {tmp_path} {flag} & wait', CHILD])
    deadline = time.time() + 10
    while not (tmp_path / '.exporter.lock').exists() or not (tmp_path / '.exporter.lock').read_text():
        assert time.time() < deadline
        time.sleep(0.05)
    os.kill(shell.pid, signal.SIGKILL)  # the pane closed: no Ctrl+C, no trap
    shell.wait()
    while not flag.exists() or not flag.read_text():
        assert time.time() < deadline, 'the exporter outlived its shell'
        time.sleep(0.05)
    assert flag.read_text() == 'joined'


def test_a_second_exporter_of_one_dataset_is_refused(tmp_path):
    first = watch_alone(tmp_path)
    with pytest.raises(RuntimeError, match=str(os.getpid())):
        watch_alone(tmp_path)
    first.close()
    watch_alone(tmp_path).close()  # free again once the first is gone
