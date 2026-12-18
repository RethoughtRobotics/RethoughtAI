"""Episode playback panel: scrubs a recorded bag's camera frames in the thumbnail strip."""

import bisect
import io
import re
import threading
import time
from pathlib import Path
from tkinter import ttk

import yaml
from PIL import Image, ImageTk

PREVIEW_HZ = 15
TICK_MS = 50


def bag_topic(live_topic: str, counts: dict) -> str:
    if counts.get(live_topic):
        return live_topic
    return re.sub(r'_inpainted[^/]*', '', live_topic)


def camera(topic: str) -> str:
    return topic.split('/')[2].removesuffix('_camera').replace('_', ' ')


def bag_info(folder: Path) -> dict:
    info = yaml.safe_load((folder / 'metadata.yaml').read_text())['rosbag2_bagfile_information']
    return {
        'start': info['starting_time']['nanoseconds_since_epoch'],
        'duration': info['duration']['nanoseconds'] / 1e9,
        'counts': {t['topic_metadata']['name']: t['message_count'] for t in info['topics_with_message_count']},
        'bytes': sum(f.stat().st_size for f in folder.glob('*.mcap')),
    }


class Recording:
    """Reads compressed camera frames from an MCAP bag in the background."""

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
        except Exception as e:
            self.error = str(e)
        self.done = True

    def frame(self, topic: str, stamp: int) -> bytes | None:
        stamps, jpegs = self.frames[topic]
        i = bisect.bisect_right(stamps, stamp) - 1
        return jpegs[i] if i >= 0 else None


class EpisodePanel:
    """Compact playback controls and metadata beside the camera strip."""

    def __init__(self, parent, group, thumbs: dict, thumb_px: int, live_title: str, bold, dim: str):
        self.group, self.thumbs, self.thumb_px, self.live_title = group, thumbs, thumb_px, live_title
        self.recording, self.info, self.topics = None, None, {}
        self.key, self.t, self.playing, self._last = None, 0.0, False, 0.0
        frame = self.frame = ttk.Frame(parent, padding=(8, 2, 2, 2))
        self.heading = ttk.Label(frame, text='Live', font=bold)
        self.heading.grid(row=0, column=0, sticky='w')
        self.meta = ttk.Label(frame, text='', foreground=dim, wraplength=240, justify='left')
        self.meta.grid(row=1, column=0, sticky='nw', pady=(2, 4))
        controls = ttk.Frame(frame)
        controls.grid(row=2, column=0, sticky='we', pady=(2, 0))
        self.play_button = ttk.Button(controls, text='Play', width=6, command=self.toggle, state='disabled')
        self.play_button.pack(side='left')
        self.live_button = ttk.Button(controls, text='Live', width=6, command=self.live, state='disabled')
        self.live_button.pack(side='left', padx=(4, 6))
        self.clock = ttk.Label(controls, text='', foreground=dim)
        self.clock.pack(side='left')
        self.scale = ttk.Scale(frame, from_=0.0, to=1.0, orient='horizontal', command=self.seek, state='disabled')
        self.scale.grid(row=3, column=0, sticky='we', pady=(4, 0))
        self.status = ttk.Label(frame, text='', foreground=dim)
        self.status.grid(row=4, column=0, sticky='w', pady=(2, 0))
        frame.columnconfigure(0, weight=1)
        frame.after(TICK_MS, self.tick)

    @property
    def active(self) -> bool:
        return self.recording is not None

    def open(self, key, folder: Path | None, fields: dict):
        if key == self.key:
            return
        self.key, self.playing, self.t = key, False, 0.0
        heading = fields.get('heading', 'Episode')
        self.heading.config(text=heading)
        if folder is None or not (folder / 'metadata.yaml').exists():
            self.recording = None
            self.meta.config(text=f'{fields.get("Kind", "")}  {fields.get("Recorded", "")}')
            self.status.config(text='no bag')
            self._controls(False)
            self.live_button.config(state='normal')
            return
        self.info = bag_info(folder)
        self.topics = {live: bag_topic(live, self.info['counts']) for live in self.thumbs}
        rate = {t: self.info['counts'].get(t, 0) / max(self.info['duration'], 1e-9) for t in self.topics.values()}
        cams = '  '.join(f'{camera(t)} {rate[t]:.0f}Hz' for t in rate)
        size = f'{self.info["bytes"] / 1e9:.2f} GB'
        summary = f'{fields.get("Kind", "")}  {fields.get("Length", "")}  {size}\n{fields.get("Training", "")}\n{cams}'
        self.meta.config(text=summary.strip())
        self.recording = Recording(folder, sorted(set(self.topics.values())))
        self.scale.config(to=self.info['duration'])
        self.scale.set(0.0)
        self.group.config(text=f'Playback: {heading}')
        self.status.config(text='loading...')
        self._controls(True)

    def live(self):
        self.recording, self.key, self.playing = None, None, False
        self.heading.config(text='Live')
        self.meta.config(text='')
        self.group.config(text=self.live_title)
        self.status.config(text='')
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
                self.status.config(text=self.recording.error or '')
            if self.playing:
                now = time.monotonic()
                self.t = min(self.t + now - self._last, self.info['duration'])
                self._last = now
                if self.t >= self.info['duration']:
                    self.playing = False
                    self.play_button.config(text='Play')
                self.scale.set(self.t)
            elif not self.recording.done:
                self.render()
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
