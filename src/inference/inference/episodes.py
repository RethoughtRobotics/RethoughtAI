"""Policy episodes from one VR thumbstick, labelled for the corrections pipeline.

An episode is one engaged stretch of the runtime (/policy/{arm}/engaged true to false), however it
was engaged. The stick drives it as scripts/start and scripts/stop do, a direction held for `hold` s
firing once, in the recorder's layout (configs/baxter.yaml trigger.thumbstick):
  north  start: request engage
  south  stop: release the request
  east   save the last stopped episode (a success)
  west   discard it
Corrections are counted from the runtime (a takeover or cuff squeeze) and, with `nudging`, from the
teleop's nudges (run_teleop.sh --takeover nudge), during which the policy keeps driving.
Each event goes out on `topic` as JSON ({"episode": N, "event": "start" | "stop" | "save" |
"discard"}), so the bag carries it: adapt corrections --whole skips discarded rollouts and marks
saved ones. The terminal and Baxter's head display (the recorder's session screens) show the state, and the
display's bottom line shows the label of a recording running beside it (LABEL, from scripts/record_teleop.sh).
"""

import json
import time

from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import String

ACTIONS = ('start', 'stop', 'save', 'discard')
CHECK = 0.05  # s between checks of the held direction and the runtime's state
SHOWN = 1.0  # s a save or discard stays on the screen before it returns to idle, as the recorder's does
LABEL = '/recorder/label'  # the running recording's label (baxter_sdk record_teleop.sh), latched; empty when it stops


class Episodes:
    def __init__(self, runtime, cfg, screen=None):
        """`runtime` engages through its `requested` flag and reports `engaged` and `correcting`;
        `cfg` is the inference config's `episodes` section; `screen` a recorder.screen screen."""
        self.runtime, self.screen = runtime, screen
        self.hold = float(cfg.get('hold', 1.0))
        self.actions = {cfg.get(a, d): a for a, d in zip(ACTIONS, ('north', 'south', 'east', 'west'))}
        self.episode = 0
        self.running = False
        self.pending = None  # a stopped episode awaiting save or discard
        self.started = None  # monotonic time the running episode started
        self.back_at = None  # monotonic time the screen returns to idle after a save or discard
        self.shown = 0  # whole seconds of the episode on the screen
        self.corrections = 0
        self.direction, self.since, self.fired = '', 0.0, False
        self.correcting = False
        self.nudging = False
        self.label = ''  # the running recording's label (LABEL)
        self.fresh = False  # a new recording started while an episode ran or awaited a label: count afresh at idle
        node = runtime.node
        if cfg.get('nudging'):
            from std_msgs.msg import Bool

            node.create_subscription(Bool, cfg['nudging'], lambda m: setattr(self, 'nudging', bool(m.data)), 10)
        self.pub = node.create_publisher(String, cfg['topic'], 10)
        stick = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)  # published on change
        node.create_subscription(String, cfg['stick'], lambda m: self.on_stick(m.data), stick)
        node.create_timer(CHECK, self.check)
        if self.screen is not None:
            node.create_subscription(String, LABEL, self.on_label, stick)
            self.screen.idle()
        self._log(f'Episodes: right stick held {self.hold:g} s, {self._layout()}')

    def on_label(self, msg):
        """A recording started or stopped beside the run. A new one counts its own episodes from 1, so the
        display's episode is the recording's; the label is republished every second, so only a change counts."""
        if msg.data == self.label:
            return
        self.label = msg.data
        if msg.data:
            self.fresh = True
            if not self.running and self.pending is None:
                self._count_afresh()
        if self.screen is not None and hasattr(self.screen, 'show_footer'):
            self.screen.show_footer(f'Recording: {msg.data}' if msg.data else '')

    def _count_afresh(self):
        """Episode numbers start again at 1, and the display returns to its idle screen for episode 1."""
        self.fresh, self.episode, self.back_at = False, 0, None
        if self.screen is not None:
            self.screen.episode = 1
            self.screen.idle()

    def on_stick(self, direction, now=None):
        if direction != self.direction:
            self.direction, self.since, self.fired = direction, time.monotonic() if now is None else now, False
            action = self.actions.get(direction)
            if action is not None and self._allowed(action):
                self._log(f'{direction} held: {action} in {self.hold:g} s')

    def check(self, now=None):
        """Fire a held direction once; follow the runtime's engaged and correcting state."""
        now = time.monotonic() if now is None else now
        action = self.actions.get(self.direction)
        if action is not None and not self.fired and now - self.since >= self.hold:
            self.fired = True
            if self._allowed(action):
                getattr(self, f'_{action}')()
                if action in ('save', 'discard'):
                    self.back_at = now + SHOWN
        if self.back_at is not None and now >= self.back_at:
            self.back_at = None
            if self.fresh and not self.running:
                self._count_afresh()
            elif self.screen is not None and not self.running:
                self.screen.episode = self.episode + 1  # the episode the next start records
                self.screen.idle()
        if self.running and self.screen is not None and int(now - self.started) != self.shown:
            self.shown = int(now - self.started)
            self.screen.elapsed(self.shown)
        # An episode runs while the runtime is engaged, or, for a runtime that releases while a cuff is
        # squeezed (BimanualRuntime), while its run is requested: a correction then stays in the episode.
        engaged = getattr(self.runtime, 'episode_active', self.runtime.engaged)
        if engaged and not self.running:
            self._began(now)
        elif not engaged and self.running:
            self._ended(now)
        correcting = self.runtime.correcting or self.nudging
        if self.running and correcting != self.correcting:
            self.correcting = correcting
            if self.correcting:
                self.corrections += 1
            self._log(f'  correction {self.corrections} {"started" if self.correcting else "ended"}')

    def _allowed(self, action):
        if action == 'start':
            return not self.runtime.requested
        if action == 'stop':
            return self.runtime.requested or self.running
        return self.pending is not None and not self.running

    def _start(self):
        self.runtime.requested = True

    def _stop(self):
        self.runtime.requested = False

    def _save(self):
        self._label('save', 'SAVED', 'saving')

    def _discard(self):
        self._label('discard', 'DISCARDED', 'discarding')
        self.episode -= 1  # the next episode takes its number; labels match rollouts by time, not number

    def _label(self, event, word, show):
        self._publish(self.pending, event)
        self._log(f'{"✓" if event == "save" else "✗"} EPISODE {self.pending} {word}')
        if self.screen is not None:
            getattr(self.screen, show)()
        self.pending = None

    def _began(self, now):
        if self.pending is not None:
            self._log(f'  episode {self.pending} left unlabelled')
        self.episode += 1
        self.running, self.pending, self.started, self.corrections, self.shown = True, None, now, 0, 0
        self.back_at = None
        self.correcting = False
        self._publish(self.episode, 'start')
        self._log(f'▶ EPISODE {self.episode} STARTED')
        if self.screen is not None:
            self.screen.episode = self.episode
            self.screen.recording()

    def _ended(self, now):
        self.running, self.pending = False, self.episode
        length = now - self.started
        self._publish(self.episode, 'stop')
        self._log(
            f'■ EPISODE {self.episode} STOPPED ({length:.1f} s, {self.corrections} corrections): '
            f'{self._key("save")} save, {self._key("discard")} discard'
        )
        if self.screen is not None:
            self.screen.decide(length)

    def _publish(self, episode, event):
        self.pub.publish(String(data=json.dumps({'episode': episode, 'event': event})))

    def _key(self, action):
        return next(d for d, a in self.actions.items() if a == action)

    def _layout(self):
        return ', '.join(f'{d} {a}' for d, a in self.actions.items())

    def _log(self, text):
        self.runtime.node.get_logger().info(text)
