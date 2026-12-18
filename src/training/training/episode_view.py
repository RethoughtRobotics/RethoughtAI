"""One recorded episode in the live window: its camera frames on a time slider, beside what it holds.

The window's camera thumbnails show the live streams; picking an episode in its table plays that episode's
recorded frames in the same thumbnails instead, until Live is pressed.
"""

import bisect
import io
import re
import threading
import time
from pathlib import Path
from tkinter import ttk

import yaml
from PIL import Image, ImageTk

PREVIEW_HZ = 15  # frames kept per camera: enough to review an episode, a fraction of a long rollout's memory
TICK_MS = 50


def bag_topic(live_topic: str, counts: dict) -> str:
    """The bag's topic for a live camera: the same one, or the raw stream when the inpainted one recorded nothing."""
    if counts.get(live_topic):
        return live_topic
    return re.sub(r'_inpainted[^/]*', '', live_topic)


def camera(topic: str) -> str:
    """A camera's short name from its topic: /cameras/left_hand_camera/... is "left hand"."""
    return topic.split('/')[2].removesuffix('_camera').replace('_', ' ')


def bag_info(folder: Path) -> dict:
    """metadata.yaml's start (ns), duration (s) and message count per topic, and the bag's size on disk."""
    info = yaml.safe_load((folder / 'metadata.yaml').read_text())['rosbag2_bagfile_information']
    return {
        'start': info['starting_time']['nanoseconds_since_epoch'],
        'duration': info['duration']['nanoseconds'] / 1e9,
        'counts': {t['topic_metadata']['name']: t['message_count'] for t in info['topics_with_message_count']},
        'bytes': sum(f.stat().st_size for f in folder.glob('*.mcap')),
    }


class Recording:
    """An episode bag's camera frames (JPEG bytes by receive time), read in the background."""

    def __init__(self, folder: Path, topics: list[str]):
        self.frames = {t: ([], []) for t in topics}
        self.done, self.error = False, None
        threading.Thread(target=self._read, args=(folder, topics), daemon=True).start()

    def _read(self, folder, topics):
        try:
            import rosbag2_py
            from rclpy.serialization import deserialize_message
            from sensor_msgs.msg import CompressedImage

            reader = rosbag2_py.SequentialReader()
            reader.open(
                rosbag2_py.StorageOptions(uri=str(folder), storage_id='mcap'), rosbag2_py.ConverterOptions('', '')
            )
            reader.set_filter(rosbag2_py.StorageFilter(topics=topics))
            last = {}
            while reader.has_next():
                topic, data, stamp = reader.read_next()
                if stamp - last.get(topic, 0) < 1e9 / PREVIEW_HZ:
                    continue
                last[topic] = stamp
                stamps, jpegs = self.frames[topic]
                stamps.append(stamp)
                jpegs.append(bytes(deserialize_message(data, CompressedImage).data))
        except Exception as e:  # a bag still being written, or a broken one: say so in the panel
            self.error = str(e)
        self.done = True

    def frame(self, topic: str, stamp: int) -> bytes | None:
        stamps, jpegs = self.frames[topic]
        i = bisect.bisect_right(stamps, stamp) - 1
        return jpegs[i] if i >= 0 else None


class EpisodePanel:
    """The details and playback controls of the picked episode, in the space beside the camera thumbnails."""

    def __init__(self, parent, group, thumbs: dict, thumb_px: int, live_title: str, bold, dim: str):
        self.group, self.thumbs, self.thumb_px, self.live_title = group, thumbs, thumb_px, live_title
        self.recording, self.info, self.topics = None, None, {}
        self.key, self.t, self.playing, self._last = None, 0.0, False, 0.0
        frame = self.frame = ttk.Frame(parent, padding=(12, 0, 0, 0))
        self.heading = ttk.Label(frame, text='Live', font=bold)
        self.heading.grid(row=0, column=0, columnspan=2, sticky='w')
        self.fields = {}
        for row, name in enumerate(('Recorded', 'Kind', 'Length', 'Training', 'Frames', 'Size', 'Folder'), start=1):
            ttk.Label(frame, text=name, foreground=dim).grid(row=row, column=0, sticky='nw', padx=(0, 10))
            value = ttk.Label(frame, text='', wraplength=260, justify='left')
            value.grid(row=row, column=1, sticky='w')
            self.fields[name] = value
        controls = ttk.Frame(frame)
        controls.grid(row=8, column=0, columnspan=2, sticky='we', pady=(8, 0))
        self.play_button = ttk.Button(controls, text='Play', width=7, command=self.toggle, state='disabled')
        self.play_button.pack(side='left')
        self.live_button = ttk.Button(controls, text='Live', width=7, command=self.live, state='disabled')
        self.live_button.pack(side='left', padx=(4, 8))
        self.clock = ttk.Label(controls, text='', foreground=dim)
        self.clock.pack(side='left')
        self.scale = ttk.Scale(frame, from_=0.0, to=1.0, orient='horizontal', command=self.seek, state='disabled')
        self.scale.grid(row=9, column=0, columnspan=2, sticky='we', pady=(4, 0))
        self.hint = ttk.Label(frame, text='Pick a saved episode in the table to review it here.', foreground=dim)
        self.hint.grid(row=10, column=0, columnspan=2, sticky='w', pady=(6, 0))
        frame.columnconfigure(1, weight=1)
        frame.after(TICK_MS, self.tick)

    @property
    def active(self) -> bool:
        """True while an episode, not the live streams, is in the thumbnails."""
        return self.recording is not None

    def open(self, key, folder: Path | None, fields: dict):
        """Show episode KEY (a table row's identity): FOLDER its bag (None: nothing kept), FIELDS its details."""
        if key == self.key:
            return
        self.key, self.playing, self.t = key, False, 0.0
        self.heading.config(text=fields.pop('heading'))
        for name, value in fields.items():
            self.fields[name].config(text=value)
        if folder is None or not (folder / 'metadata.yaml').exists():
            self.recording = None
            for name in ('Frames', 'Size', 'Folder'):
                self.fields[name].config(text='')
            self.hint.config(text='No recording was kept for this episode.')
            self._controls(False)
            self.live_button.config(state='normal')
            return
        self.info = bag_info(folder)
        self.topics = {live: bag_topic(live, self.info['counts']) for live in self.thumbs}
        rate = {t: self.info['counts'].get(t, 0) / max(self.info['duration'], 1e-9) for t in self.topics.values()}
        self.fields['Frames'].config(
            text='\n'.join(f'{camera(t)}: {self.info["counts"].get(t, 0)} ({rate[t]:.0f} Hz)' for t in rate)
        )
        self.fields['Size'].config(text=f'{self.info["bytes"] / 1e9:.2f} GB')
        self.fields['Folder'].config(text=f'{folder.parent.name}/{folder.name}')
        self.recording = Recording(folder, sorted(set(self.topics.values())))
        self.scale.config(to=self.info['duration'])
        self.scale.set(0.0)
        self.group.config(text=f'{fields.get("Kind", "Episode").split()[0].capitalize()} playback')
        self.hint.config(text='Reading the recording...')
        self._controls(True)

    def live(self):
        """Back to the live streams in the thumbnails."""
        self.recording, self.key, self.playing = None, None, False
        self.heading.config(text='Live')
        for value in self.fields.values():
            value.config(text='')
        self.group.config(text=self.live_title)
        self.hint.config(text='Pick a saved episode in the table to review it here.')
        self.clock.config(text='')
        self._controls(False)

    def _controls(self, on: bool):
        state = 'normal' if on else 'disabled'
        for widget in (self.play_button, self.live_button, self.scale):
            widget.config(state=state)
        self.play_button.config(text='Play')

    def toggle(self):
        if self.info and self.t >= self.info['duration'] - 0.05:
            self.t = 0.0
        self.playing = not self.playing
        self.play_button.config(text='Pause' if self.playing else 'Play')
        self._last = time.monotonic()

    def seek(self, value):
        self.t = float(value)
        self.render()

    def tick(self):
        if self.recording is not None:
            if self.recording.done:
                self.hint.config(text=self.recording.error or '')
            if self.playing:
                now = time.monotonic()
                self.t = min(self.t + now - self._last, self.info['duration'])
                self._last = now
                if self.t >= self.info['duration']:
                    self.playing = False
                    self.play_button.config(text='Play')
                self.scale.set(self.t)  # calls seek, which renders
            elif not self.recording.done:
                self.render()  # frames arrive while the bag is read
        self.frame.after(TICK_MS, self.tick)

    def render(self):
        if self.recording is None:
            return
        self.clock.config(text=f'{self.t:5.1f} / {self.info["duration"]:.1f} s')
        stamp = self.info['start'] + int(self.t * 1e9)
        for live, label in self.thumbs.items():
            data = self.recording.frame(self.topics[live], stamp)
            if data is None:
                continue
            image = Image.open(io.BytesIO(data))
            image.thumbnail((self.thumb_px, self.thumb_px))
            photo = ImageTk.PhotoImage(image)
            label.config(image=photo, width=photo.width(), height=photo.height())
            label.image = photo
