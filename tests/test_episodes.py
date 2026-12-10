"""inference.episodes: the stick held starts, stops and labels policy episodes, once per hold."""

import json
import types

import pytest

pytest.importorskip('rclpy')
from inference.episodes import Episodes  # noqa: E402


class Node:
    def __init__(self):
        self.sent, self.lines = [], []

    def create_publisher(self, kind, topic, qos):
        return types.SimpleNamespace(publish=lambda msg: self.sent.append(json.loads(msg.data)))

    def create_subscription(self, *args):
        pass

    def create_timer(self, *args):
        pass

    def get_logger(self):
        return types.SimpleNamespace(info=self.lines.append)


@pytest.fixture
def run():
    runtime = types.SimpleNamespace(node=Node(), requested=False, engaged=False, correcting=False)
    episodes = Episodes(runtime, {'stick': '/stick', 'topic': '/episode', 'hold': 1.0})
    return runtime, episodes


def hold(episodes, direction, at, held=1.0):
    episodes.on_stick(direction, now=at)
    episodes.check(now=at + held)
    episodes.on_stick('', now=at + held)


def test_a_short_push_does_nothing(run):
    runtime, episodes = run
    hold(episodes, 'north', 0.0, held=0.9)
    assert not runtime.requested


def test_start_stop_save_in_the_stick_layout(run):
    runtime, episodes = run
    hold(episodes, 'north', 0.0)
    assert runtime.requested
    runtime.engaged = True
    episodes.check(now=2.0)
    runtime.correcting = True
    episodes.check(now=3.0)
    runtime.correcting = False
    episodes.check(now=4.0)
    hold(episodes, 'south', 5.0)
    assert not runtime.requested
    runtime.engaged = False
    episodes.check(now=7.0)
    hold(episodes, 'east', 8.0)
    hold(episodes, 'east', 10.0)  # nothing left to save
    assert runtime.node.sent == [
        {'episode': 1, 'event': 'start'},
        {'episode': 1, 'event': 'stop'},
        {'episode': 1, 'event': 'save'},
    ]
    assert any('STOPPED (5.0 s, 1 corrections)' in line for line in runtime.node.lines)


def test_labels_wait_for_the_episode_to_stop(run):
    runtime, episodes = run
    hold(episodes, 'north', 0.0)
    runtime.engaged = True
    episodes.check(now=2.0)
    hold(episodes, 'west', 3.0)  # still running: not discarded
    runtime.requested = runtime.engaged = False
    episodes.check(now=5.0)
    hold(episodes, 'west', 6.0)
    assert [m['event'] for m in runtime.node.sent] == ['start', 'stop', 'discard']


def test_a_hold_fires_once(run):
    runtime, episodes = run
    episodes.on_stick('north', now=0.0)
    episodes.check(now=1.0)
    runtime.requested = False  # e.g. scripts/stop while the stick is still held
    episodes.check(now=2.0)
    assert not runtime.requested


def test_a_nudge_counts_as_a_correction_while_the_policy_drives_on(run):
    runtime, episodes = run
    hold(episodes, 'north', 0.0)
    runtime.engaged = True
    episodes.check(now=2.0)
    episodes.nudging = True  # the teleop's --takeover nudge: the runtime itself is not correcting
    episodes.check(now=3.0)
    episodes.nudging = False
    episodes.check(now=4.0)
    runtime.requested = runtime.engaged = False
    episodes.check(now=5.0)
    assert any('STOPPED (3.0 s, 1 corrections)' in line for line in runtime.node.lines)


def test_after_a_save_or_discard_the_screen_returns_to_idle_on_the_next_episode():
    shown = []
    screen = types.SimpleNamespace(episode=0)
    for state in ('idle', 'recording', 'saving', 'discarding'):
        setattr(screen, state, lambda state=state: shown.append((state, screen.episode)))
    screen.decide = lambda length=None: shown.append(('decide', screen.episode))
    screen.elapsed = lambda seconds: None
    runtime = types.SimpleNamespace(node=Node(), requested=False, engaged=False, correcting=False)
    episodes = Episodes(runtime, {'stick': '/stick', 'topic': '/episode', 'hold': 1.0}, screen)
    for start, label in ((0.0, 'east'), (20.0, 'west'), (40.0, 'east')):
        hold(episodes, 'north', start)
        runtime.engaged = True
        episodes.check(now=start + 2.0)
        runtime.requested = runtime.engaged = False
        episodes.check(now=start + 3.0)
        hold(episodes, label, start + 4.0)  # fires at start + 5
        episodes.check(now=start + 5.9)  # the choice still shown
        episodes.check(now=start + 6.0)
    # a discarded episode gives its number back: the next one records as 2 again
    assert shown == [
        ('idle', 0),
        ('recording', 1),
        ('decide', 1),
        ('saving', 1),
        ('idle', 2),
        ('recording', 2),
        ('decide', 2),
        ('discarding', 2),
        ('idle', 2),
        ('recording', 2),
        ('decide', 2),
        ('saving', 2),
        ('idle', 3),
    ]
    assert [(m['episode'], m['event']) for m in runtime.node.sent if m['event'] in ('save', 'discard')] == [
        (1, 'save'),
        (2, 'discard'),
        (2, 'save'),
    ]


def test_the_screen_shows_each_elapsed_second_once_and_restarts_with_the_episode():
    times = []
    screen = types.SimpleNamespace(
        episode=0,
        idle=lambda: None,
        recording=lambda: None,
        decide=lambda length=None: None,
        saving=lambda: None,
        elapsed=times.append,
    )
    runtime = types.SimpleNamespace(node=Node(), requested=False, engaged=False, correcting=False)
    episodes = Episodes(runtime, {'stick': '/stick', 'topic': '/episode', 'hold': 1.0}, screen)
    hold(episodes, 'north', 0.0)
    runtime.engaged = True
    episodes.check(now=2.0)
    for now in (2.5, 3.0, 3.2, 3.9, 4.1, 6.0):
        episodes.check(now=now)
    assert times == [1, 2, 4]
    runtime.requested = runtime.engaged = False
    episodes.check(now=7.0)
    times.clear()
    episodes.check(now=8.0)  # stopped: the clock no longer runs
    assert times == []
    hold(episodes, 'east', 8.0)
    hold(episodes, 'north', 10.0)
    runtime.engaged = True
    episodes.check(now=12.0)
    episodes.check(now=13.1)
    assert times == [1]


def test_the_recordings_label_goes_on_the_screens_bottom_line():
    shown = []
    screen = types.SimpleNamespace(episode=0, idle=lambda: None, show_footer=shown.append)
    runtime = types.SimpleNamespace(node=Node(), requested=False, engaged=False, correcting=False)
    episodes = Episodes(runtime, {'stick': '/stick', 'topic': '/episode', 'hold': 1.0}, screen)
    episodes.on_label(types.SimpleNamespace(data='SweepCorrections_newbrush'))
    episodes.on_label(types.SimpleNamespace(data=''))  # the recording stopped
    assert shown == ['Recording: SweepCorrections_newbrush', '']


def test_session_screen_redraws_with_its_footer():
    from recorder.screen import SessionScreen

    images = []
    screen = SessionScreen.__new__(SessionScreen)
    screen.session, screen._info, screen.footer, screen._last, screen.episode = 'Policy rollout', [], '', None, 1
    screen._publish = images.append
    screen.idle()
    screen.show_footer('Recording: MoveCrateCorrections_r3')
    assert len(images) == 2
    bottom = slice(540, 600)
    assert (images[1][bottom] < 200).any() and not (images[0][bottom] < 200).any()  # text only on the second


def screen_and_run():
    shown = []
    screen = types.SimpleNamespace(episode=0, show_footer=lambda text: None, elapsed=lambda seconds: None)
    for state in ('idle', 'recording', 'saving', 'discarding'):
        setattr(screen, state, lambda state=state: shown.append((state, screen.episode)))
    screen.decide = lambda length=None: shown.append(('decide', screen.episode))
    runtime = types.SimpleNamespace(node=Node(), requested=False, engaged=False, correcting=False)
    return shown, runtime, Episodes(runtime, {'stick': '/stick', 'topic': '/episode', 'hold': 1.0}, screen)


def one_episode(runtime, episodes, start, label='east'):
    """Start, run, stop and label one episode from `start` (s); the screen is back to idle at start + 6."""
    hold(episodes, 'north', start)
    runtime.engaged = True
    episodes.check(now=start + 2.0)
    runtime.requested = runtime.engaged = False
    episodes.check(now=start + 3.0)
    hold(episodes, label, start + 4.0)
    episodes.check(now=start + 6.0)


def starts(runtime):
    return [m['episode'] for m in runtime.node.sent if m['event'] == 'start']


def test_a_new_recording_counts_its_episodes_from_one_on_a_cleared_screen():
    shown, runtime, episodes = screen_and_run()
    one_episode(runtime, episodes, 0.0)
    one_episode(runtime, episodes, 10.0)
    shown.clear()
    episodes.on_label(types.SimpleNamespace(data='MoveCrate_r3_eval'))
    assert shown == [('idle', 1)]
    one_episode(runtime, episodes, 20.0)
    assert starts(runtime) == [1, 2, 1]


def test_the_label_repeated_every_second_does_not_restart_the_count():
    shown, runtime, episodes = screen_and_run()
    episodes.on_label(types.SimpleNamespace(data='MoveCrate_r3_eval'))
    one_episode(runtime, episodes, 0.0)
    episodes.on_label(types.SimpleNamespace(data='MoveCrate_r3_eval'))
    one_episode(runtime, episodes, 10.0)
    assert starts(runtime) == [1, 2]


def test_a_recording_started_during_an_episode_counts_afresh_once_it_is_labelled():
    shown, runtime, episodes = screen_and_run()
    one_episode(runtime, episodes, 0.0)
    hold(episodes, 'north', 10.0)
    runtime.engaged = True
    episodes.check(now=12.0)
    episodes.on_label(types.SimpleNamespace(data='MoveCrate_r3_eval'))  # mid-episode: it keeps its number
    runtime.requested = runtime.engaged = False
    episodes.check(now=13.0)
    hold(episodes, 'east', 14.0)
    assert [(m['episode'], m['event']) for m in runtime.node.sent if m['event'] == 'save'] == [(1, 'save'), (2, 'save')]
    episodes.check(now=16.0)
    assert shown[-1] == ('idle', 1)
    one_episode(runtime, episodes, 20.0)
    assert starts(runtime) == [1, 2, 1]
