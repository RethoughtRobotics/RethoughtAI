import time
from pathlib import Path

import cv2
import numpy as np

ASSETS = Path(__file__).resolve().parents[3] / 'assets'
TOPIC = '/robot/xdisplay'
# The live window's mode, latched: 'hand', or in policy mode 'policy loading' (a yellow border and banner),
# 'policy ready' (green: a model is served, the stick starts a rollout) or 'policy' (blue: running, or no model).
MODE_TOPIC = '/live/mode'
MODEL_TOPIC = '/live/model'  # training/live.py's model selector, two lines (picked, served), latched; drawn top right
FONTS = Path('/usr/share/fonts/truetype/liberation')


def fit_text(draw, text, font, width, height, largest=96, smallest=20):
    """(lines, size): `text` wrapped at spaces at the largest font size (`font(px)`) whose lines all fit `width`
    and stack (1.1 x size each) within `height`; at `smallest`, the words that still overflow are cut short."""
    for size in range(largest, smallest - 1, -2):
        f, lines = font(size), []
        for word in text.split():
            if lines and draw.textlength(f'{lines[-1]} {word}', font=f) <= width:
                lines[-1] = f'{lines[-1]} {word}'
            else:
                lines.append(word)
        fits = all(draw.textlength(line, font=f) <= width for line in lines)
        if fits and len(lines) * int(size * 1.1) <= height:
            return lines, size
    return lines[: max(1, height // int(smallest * 1.1))], smallest


class BaxterScreen:
    """Image screens from assets/ (trigger.screen: true)."""

    def __init__(self, node, session=None):
        from rclpy.qos import DurabilityPolicy, QoSProfile
        from sensor_msgs.msg import Image

        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self._pub = node.create_publisher(Image, TOPIC, qos)
        self.episode = 0

    def idle(self):
        self._show('home.jpg')

    def recording(self):
        self._show('recording.jpg')

    def elapsed(self, seconds: float):
        """The image screens have no clock."""

    def decide(self, length=None, frames=None):
        self._show('save_or_discard.jpg')

    def saving(self):
        self._show('saving.jpg')

    def discarding(self):
        self._show('discarding.jpg')

    def _show(self, filename: str) -> None:
        path = ASSETS / filename
        img = cv2.imread(str(path))
        if img is None:
            raise FileNotFoundError(f'Baxter screen asset not found: {path}')
        cv2.putText(
            img, f'Ep {self.episode:03d}', (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 2, cv2.LINE_AA
        )
        self._publish(img)

    def _publish(self, img) -> None:
        from sensor_msgs.msg import Image

        msg = Image()
        msg.height, msg.width = img.shape[:2]
        msg.encoding = 'bgr8'
        msg.is_bigendian = False
        msg.step = img.shape[1] * img.shape[2]
        msg.data = img.tobytes()
        self._pub.publish(msg)


class SessionScreen(BaxterScreen):
    """Drawn screens (trigger.screen: session): the session name, the episode, and the buttons
    for this step; the one the user picked turns green."""

    SIZE = (1024, 600)  # Baxter's display
    GREEN = (46, 158, 68)
    GREY = (100, 100, 100)
    BLUE = (9, 105, 218)
    YELLOW = (240, 190, 0)
    LINE = (70, 70, 70)

    def __init__(self, node, session=None):
        super().__init__(node)
        self.session = session or 'Session'
        self._info = []
        self.footer = ''  # e.g. the running recording's label, along the bottom
        self._last = None  # the last screen's (buttons, selected, info), redrawn when the footer changes
        self._strip = None  # the reviewed episode's cameras, one frame, drawn above the save/discard buttons
        self._review = 0  # bumped by every screen change: a review loop runs only while it is unchanged
        self.model = ''
        from rclpy.qos import DurabilityPolicy, QoSProfile
        from std_msgs.msg import String

        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        node.create_subscription(String, MODEL_TOPIC, lambda m: self.show_model(m.data), qos)
        self.mode = ''
        node.create_subscription(String, MODE_TOPIC, lambda m: self.show_mode(m.data), qos)

    numbering = None  # the recorder's next episode number in the current mode (its folder)
    _strip = None
    _review = 0
    model = ''
    mode = ''

    def show_mode(self, mode):
        self.mode = mode or ''
        if self.numbering is not None and self._last is not None and self._last[0][0] == 'Start':
            self.episode = self.numbering()  # idle: the next episode is the mode's
        if self._last is not None:
            self._draw(*self._last)

    def show_model(self, text):
        self.model = text or ''
        if self._last is not None:
            self._draw(*self._last)

    def show_footer(self, text):
        self.footer = text or ''
        if self._last is not None:
            self._draw(*self._last)

    def idle(self):
        self._end_review()
        self._draw(('Start', 'Stop'))

    def recording(self):
        self._end_review()
        self.elapsed(0)

    def elapsed(self, seconds: float):
        minutes, rest = divmod(int(seconds), 60)
        self._draw(('Start', 'Stop'), selected='Start', info=[f'Time: {minutes}:{rest:02d}'])

    def decide(self, length=None, frames=None):
        info = [
            f'Length: {length:.2f} seconds' if length is not None else None,
            f'Frames: {frames}' if frames is not None else None,
        ]
        self._info = [i for i in info if i]  # kept on the saving/discarding screen
        self._draw(('DISCARD', 'SAVE'), info=self._info)

    def review(self, bag):
        """Loop the stopped episode's three cameras above the save/discard buttons until the next screen."""
        import threading

        self._review += 1
        threading.Thread(target=self._loop, args=(bag, self._review), daemon=True).start()

    def _end_review(self):
        self._review += 1
        self._strip = None

    STRIP = (285, 470)  # the cameras' rows on the review screen
    PLAY = 2  # fps: 1024x600 RGB is 1.8 MB/frame; higher rates saturate Baxter's xdisplay bridge
    REVIEW_STEP = 1.0

    def _loop(self, bag, review):
        import rosbag2_py

        from recorder.video import CAMERAS, _read

        latest, frames, next_t = {}, [], None
        try:
            names = {
                t.topic_metadata.name
                for t in rosbag2_py.Info().read_metadata(str(bag), 'mcap').topics_with_message_count
            }
            # Left wrist, overhead, right wrist, those recorded: each camera's JPEG topic (the wrists' may be
            # .../image/processed/compressed), never an inpainted copy.
            cams = []
            for cam in CAMERAS:
                prefix = '/'.join(cam.split('/')[:3]) + '/'
                found = sorted(
                    n for n in names if n.startswith(prefix) and n.endswith('/compressed') and 'inpaint' not in n
                )
                if found:
                    cams.append(cam if cam in found else found[0])
            height = self.STRIP[1] - self.STRIP[0]
            width = (self.SIZE[0] - 120 - 10 * (len(cams) - 1)) // max(len(cams), 1)
            for topic, msg, stamp in _read(bag, cams):
                if review != self._review:
                    return
                latest[topic] = msg
                t = stamp / 1e9
                next_t = t if next_t is None else next_t
                if t >= next_t and len(latest) == len(cams):  # every camera's newest frame, one instant
                    panels = []
                    for cam in cams:
                        im = cv2.imdecode(np.frombuffer(bytes(latest[cam].data), np.uint8), cv2.IMREAD_COLOR)
                        scale = min(width / im.shape[1], height / im.shape[0])
                        im = cv2.resize(im, (round(im.shape[1] * scale), round(im.shape[0] * scale)))
                        panel = np.full((height, width, 3), 255, np.uint8)
                        y, x = (height - im.shape[0]) // 2, (width - im.shape[1]) // 2
                        panel[y : y + im.shape[0], x : x + im.shape[1]] = im
                        panels.append(panel)
                    gap = np.full((height, 10, 3), 255, np.uint8)
                    frames.append(np.hstack([x for p in panels for x in (p, gap)][:-1]))
                    next_t = t + self.REVIEW_STEP
        except Exception as e:  # no cameras to show: the screen stays as it is
            print(f'review: {e}')
            return
        i = 0
        while frames and review == self._review:
            self._strip = frames[i % len(frames)]
            self._draw(*self._last)
            i += 1
            time.sleep(1 / self.PLAY)

    def saving(self):
        self._end_review()
        self._draw(('DISCARD', 'SAVE'), selected='SAVE', info=self._info)

    def discarding(self):
        self._end_review()
        self._draw(('DISCARD', 'SAVE'), selected='DISCARD', info=self._info)

    _fonts: dict = {}

    def _draw(self, buttons, selected=None, info=()):
        from PIL import Image, ImageDraw, ImageFont

        def font(bold, size):
            key = (bold, size)
            if key not in self._fonts:
                try:
                    self._fonts[key] = ImageFont.truetype(
                        str(FONTS / f'LiberationSans-{"Bold" if bold else "Regular"}.ttf'), size
                    )
                except OSError:
                    self._fonts[key] = ImageFont.load_default(size)
            return self._fonts[key]

        self._last = (buttons, selected, info)
        img = Image.new('RGB', self.SIZE, 'white')
        d = ImageDraw.Draw(img)
        # The session's name is its prompt (underscores for spaces): the largest size, up to 96 px, at which it
        # fits the screen's width in the title's 110 px, wrapped at spaces, so a long prompt is never cut off.
        lines, size = fit_text(d, self.session.replace('_', ' '), lambda px: font(True, px), self.SIZE[0] - 120, 110)
        for i, line in enumerate(lines):
            d.text((60, 50 + int(size * 1.1) * i), line, fill='black', font=font(True, size))
        kind = 'Rollout' if self.mode.startswith('policy') else 'Episode'
        d.text((60, 175), f'{kind} {self.episode:03d}', fill=self.GREY, font=font(True, 64))
        for i, line in enumerate(self.model.splitlines()[:2]):  # right of the episode, within the screen
            size = 40
            while size > 20 and d.textlength(line, font=font(True, size)) > 440:
                size -= 2
            d.text((964, 180 + 50 * i), line, fill='black' if i == 0 else self.GREY, font=font(True, size), anchor='ra')
        strip = self._strip if buttons[0] == 'DISCARD' else None
        if strip is not None:  # the review: cameras above, smaller buttons low, the info beside the episode
            d.text((60, 245), '   '.join(info), fill=self.GREY, font=font(False, 28))
            img.paste(Image.fromarray(cv2.cvtColor(strip, cv2.COLOR_BGR2RGB)), (60, self.STRIP[0]))
            top, bottom = 480, 538
        else:
            for i, line in enumerate(info):
                d.text((64, 270 + 60 * i), line, fill='black', font=font(True, 40))
            top, bottom = 430, 530
        label = font(False, 44)
        for i, name in enumerate(buttons):
            box = (60 + 340 * i, top, 360 + 340 * i, bottom)
            on = name == selected
            d.rectangle(box, fill=self.GREEN if on else 'white', outline=self.GREEN if on else self.LINE, width=3)
            d.text(
                ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2),
                name,
                fill='white' if on else 'black',
                font=label,
                anchor='mm',
            )
        if self.mode.startswith('policy'):  # unmistakable from across the room: the model drives a rollout
            color, banner, ink = {
                'policy loading': (self.YELLOW, 'LOADING MODEL', 'black'),
                'policy ready': (self.GREEN, 'READY', 'white'),
            }.get(self.mode, (self.BLUE, 'POLICY', 'white'))
            d.rectangle((0, 0, self.SIZE[0] - 1, self.SIZE[1] - 1), outline=color, width=14)
            d.rectangle((0, 545, self.SIZE[0], self.SIZE[1]), fill=color)
            d.text((self.SIZE[0] / 2, 572), banner, fill=ink, font=font(True, 40), anchor='mm')
        elif self.footer:
            lines, size = fit_text(d, self.footer, lambda px: font(False, px), self.SIZE[0] - 120, 44, largest=36)
            d.text((60, 552), lines[0], fill=self.GREY, font=font(False, size))
        self._publish(cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR))


def render_previews(out_dir=ASSETS / 'session', session='CupInCube'):
    """Write each SessionScreen state as a PNG (example data), without ROS:
    python -m recorder.screen [out_dir]"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    screen = SessionScreen.__new__(SessionScreen)
    screen.session, screen.episode, screen._info = session, 1, []
    for name, show in [
        ('idle', screen.idle),
        ('recording', lambda: screen.elapsed(83)),
        ('save_or_discard', lambda: screen.decide(45.23, 1200)),
        ('saving', screen.saving),
        ('discarding', screen.discarding),
    ]:
        screen._publish = lambda img, name=name: cv2.imwrite(str(out_dir / f'{name}.png'), img)
        show()


if __name__ == '__main__':
    import sys

    render_previews(*sys.argv[1:2])
