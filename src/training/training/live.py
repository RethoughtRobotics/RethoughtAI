"""Live correction rounds: one window to run a session, watch it and pick the model the robot serves.

    scripts/live_train training/live/crate.yaml

The window starts and stops only the processes it owns (the rollout recorder and the policy). It reads the trainer
on the GPU machine (train.py --live_dir, its status.json and models) over ssh, the robot's topics over ROS: the
stick's labels on /policy/both/episode, the cameras the policy sees, and their rates.
"""

import importlib.util
import io
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import ttk

import yaml
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from PIL import Image, ImageTk

AI = Path(__file__).resolve().parents[3]  # the rethought_ai checkout
SDK = AI.parent / 'baxter_sdk'
EPISODE_TOPIC = '/policy/both/episode'
CAMERAS = {
    'third eye (inpainted)': '/cameras/third_eye/color/image_raw_inpainted_lamb/compressed',
    'left hand': '/cameras/left_hand_camera/image/processed/compressed',
    'right hand': '/cameras/right_hand_camera/image/processed/compressed',
}
RATES = {'joint states': '/robot/joint_states', **CAMERAS}
THUMB = 300  # px wide
FONT = ('DejaVu Sans', 11)
BIG = ('DejaVu Sans', 13, 'bold')
COLORS = {'ok': '#1a7f37', 'busy': '#b08800', 'off': '#8c959f', 'bad': '#cf222e'}
STALE = 10.0  # s without a trainer status update before it shows as stalled


def run_py():
    """training/run.py as a module: its server() and ssh() reach the GPU machine named in server.yaml."""
    spec = importlib.util.spec_from_file_location('run_py', AI / 'training' / 'run.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Owned:
    """A process this window started, in its own process group, stopped by SIGINT to that group."""

    def __init__(self, log: Path):
        self.log, self.proc = log, None

    @property
    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def start(self, command: str, env: dict | None = None) -> None:
        self.log.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log, 'ab') as out:
            self.proc = subprocess.Popen(
                ['bash', '-c', command],
                cwd=AI,
                stdout=out,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                env={**os.environ, **(env or {})},
            )

    def stop(self, timeout: float = 15.0) -> None:
        if not self.running:
            return
        os.killpg(self.proc.pid, signal.SIGINT)
        try:
            self.proc.wait(timeout)
        except subprocess.TimeoutExpired:
            os.killpg(self.proc.pid, signal.SIGTERM)
            self.proc.wait(5)


class Robot:
    """The robot's topics, from a ROS thread: the stick's labels, the latest camera frames and topic rates."""

    def __init__(self):
        import rclpy
        from sensor_msgs.msg import CompressedImage, JointState
        from std_msgs.msg import String

        self.labels = []  # (wall time, label)
        self.frames = {}  # topic -> JPEG bytes
        self.stamps = {t: [] for t in RATES.values()}
        rclpy.init()
        node = rclpy.create_node('live_train_window')
        node.create_subscription(String, EPISODE_TOPIC, lambda m: self.labels.append((time.time(), m.data)), 10)
        for topic in CAMERAS.values():
            node.create_subscription(CompressedImage, topic, lambda m, t=topic: self._frame(t, m), 1)
        node.create_subscription(JointState, RATES['joint states'], lambda m: self._tick(RATES['joint states']), 1)
        threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()

    def _tick(self, topic):
        now = time.time()
        stamps = self.stamps[topic]
        stamps.append(now)
        while stamps and stamps[0] < now - 2.0:
            stamps.pop(0)

    def _frame(self, topic, msg):
        self.frames[topic] = bytes(msg.data)
        self._tick(topic)

    def rate(self, topic) -> float:
        stamps = [t for t in self.stamps[topic] if t > time.time() - 2.0]
        return len(stamps) / 2.0


class Trainer:
    """The live trainer's status, models and GPU, read over ssh every few seconds in a thread."""

    def __init__(self, cfg):
        run = run_py()
        srv = run.server(cfg['trainer_on'])
        self.host, self.ssh, self.name = srv['host'], run.ssh, srv['host'].split('.')[0]
        self.run_dir = f'{srv["root"]}/runs/{cfg["trainer_run"]}'
        self.live = f'{self.run_dir}/live'
        self.starting = None  # the job log's last line until the trainer writes its status
        self.status, self.models, self.gpu, self.error = None, [], '', None
        self.history = []  # (time, step, loss, owed)
        threading.Thread(target=self._poll, daemon=True).start()

    def _poll(self):
        command = (
            f'cat {self.live}/status.json 2>/dev/null || echo; echo ===; cat {self.live}/models/*/info.json 2>/dev/null; echo; '
            'echo ===; nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader; '
            f'echo ===; tail -n 1 {self.run_dir}/job.log 2>/dev/null | cut -c1-160'
        )
        while True:
            try:
                status, models, gpu, log = self.ssh(self.host, command).split('===')
                self.starting = log.strip().split(' INFO ')[-1] or 'job not started'
                if not status.strip():
                    self.gpu, self.error = gpu.strip(), None
                    time.sleep(3)
                    continue
                self.status = json.loads(status)
                self.models = [json.loads(line) for line in models.replace('}{', '}\n{').splitlines() if line.strip()]
                self.gpu, self.error = gpu.strip(), None
                s = self.status
                if not self.history or self.history[-1][1] != s['step']:
                    self.history.append((s['updated'], s['step'], s['loss'], s['owed']))
            except Exception as e:  # a lost connection shows in the window; the next poll retries
                self.error = str(e).splitlines()[-1] if str(e) else type(e).__name__
            time.sleep(3)


class Sender:
    """Sends each demo the session's exporter finishes (a shard with done.json) to the trainer's inbox.

    The shard goes over first and its done.json last, so the trainer never reads a half-sent episode. Shards
    present when the window opens belong to earlier sessions and stay here.
    """

    def __init__(self, cfg, trainer):
        self.trainer = trainer
        self.sent, self.last, self.error = [], None, None
        self.use(cfg['session'])
        threading.Thread(target=self._send, daemon=True).start()

    def use(self, session):
        """Watch SESSION's exports (run_teleop.sh --session SESSION) from now on; earlier ones are not sent."""
        shards = AI / 'recorder' / 'data' / 'datasets' / f'{session}_measured_lead6_inpainted.shards'
        self.old = {d.name for d in shards.glob('*/') if (d / 'done.json').exists()}
        self.session, self.shards = session, shards

    def _finished(self):
        return {d.name for d in self.shards.glob('*/') if (d / 'done.json').exists()}

    def _send(self):
        while True:
            shards, session = self.shards, self.session
            done = {s.removeprefix(f'{session}_') for s in self.sent if s.startswith(f'{session}_')}
            for name in sorted(self._finished() - self.old - done):
                sent = f'{session}_{name}'  # unique on the trainer across sessions
                src, dst = shards / name, f'{self.trainer.host}:{self.trainer.live}/episodes/{sent}/'
                rsync = ['rsync', '-a', '-e', 'ssh -o BatchMode=yes -o ConnectTimeout=20']
                try:
                    subprocess.run([*rsync, '--exclude', 'done.json', f'{src}/', dst], check=True, capture_output=True)
                    subprocess.run([*rsync, str(src / 'done.json'), dst], check=True, capture_output=True)
                    self.sent.append(sent)
                    self.last, self.error = time.time(), None
                except subprocess.CalledProcessError as e:  # shown in the window; the next pass retries
                    self.error = e.stderr.decode().strip().splitlines()[-1] if e.stderr else str(e)
            time.sleep(2)


def dot(parent, text):
    """A coloured status dot with its text."""
    frame = tk.Frame(parent, bg='white')
    light = tk.Label(frame, text='●', font=BIG, bg='white')
    label = tk.Label(frame, text=text, font=FONT, bg='white')
    light.pack(side='left')
    label.pack(side='left', padx=(2, 16))
    return frame, light, label


class App:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.run = Path(cfg['root']) / f'{cfg["name"]}_{datetime.now():%Y%m%d_%H%M}'
        self.recorder = Owned(self.run / 'logs' / 'recorder.log')
        self.policy = Owned(self.run / 'logs' / 'policy.log')
        self.serving = cfg.get('deploy')  # none for a fresh model: nothing is served until it makes one
        self.bags = 0
        self.robot = Robot()
        self.trainer = Trainer(cfg)
        self.sender = Sender(cfg, self.trainer)

        root = self.root = tk.Tk()
        root.title(f'Live training: {cfg["name"]}')
        root.configure(bg='white')
        root.geometry('1500x1000')
        root.protocol('WM_DELETE_WINDOW', self.close)
        style = ttk.Style(root)
        style.theme_use('clam')
        style.configure('Treeview', font=FONT, rowheight=24)
        style.configure('Treeview.Heading', font=('DejaVu Sans', 11, 'bold'))

        top = tk.Frame(root, bg='white')
        top.pack(fill='x', padx=12, pady=(12, 6))
        tk.Label(top, text=cfg['task'], font=('DejaVu Sans', 16, 'bold'), bg='white').pack(side='left')
        for text, command, color in (('■  Stop', self.stop, '#cf222e'), ('●  Start session', self.start, '#1a7f37')):
            tk.Button(
                top,
                text=text,
                font=BIG,
                fg='white',
                bg=color,
                activebackground=color,
                relief='flat',
                padx=16,
                pady=6,
                command=command,
            ).pack(side='right', padx=4)

        bar = tk.Frame(root, bg='white')
        bar.pack(fill='x', padx=12)
        tk.Label(bar, text='Session', font=BIG, bg='white').pack(side='left')
        self.session = tk.StringVar(value=cfg['session'])
        entry = tk.Entry(bar, textvariable=self.session, font=FONT, width=40, relief='solid', bd=1)
        entry.pack(side='left', padx=8)
        entry.bind('<Return>', lambda _: self.use_session())
        tk.Button(bar, text='Use', font=FONT, relief='solid', bd=1, command=self.use_session).pack(side='left')
        self.command_label = tk.Label(bar, font=FONT, bg='white', fg='#57606a')
        self.command_label.pack(side='left', padx=16)
        self.use_session()

        pipeline = tk.LabelFrame(root, text='Pipeline', font=BIG, bg='white', bd=1, relief='solid')
        pipeline.pack(fill='x', padx=12, pady=6)
        self.lights = {}
        for key in ('robot', 'recording', 'policy', 'trainer'):
            frame, light, label = dot(pipeline, key)
            frame.pack(side='left', padx=6, pady=6)
            self.lights[key] = (light, label)

        middle = tk.Frame(root, bg='white')
        middle.pack(fill='x', padx=12, pady=6)
        cams = tk.LabelFrame(middle, text='What the policy sees', font=BIG, bg='white', bd=1, relief='solid')
        cams.pack(side='left', fill='y')
        self.thumbs = {}
        for i, (name, topic) in enumerate(CAMERAS.items()):
            tk.Label(cams, text=name, font=FONT, bg='white').grid(row=0, column=i, padx=6)
            image = tk.Label(cams, bg='#eaeef2', width=THUMB // 8, height=10)
            image.grid(row=1, column=i, padx=6, pady=(0, 6))
            self.thumbs[topic] = image

        tables = tk.Frame(root, bg='white')
        tables.pack(fill='both', expand=True, padx=12, pady=6)
        self.episodes = self.table(
            tables, 'Episodes', ('#', 'time', 'result', 'length', 'training'), (50, 80, 90, 60, 90)
        )
        self.models = self.table(
            tables, 'Models', ('#', 'episodes', 'loss', 'trunk step', 'status'), (40, 90, 80, 90, 110)
        )
        self.models.bind('<<TreeviewSelect>>', lambda _: None)
        self.processes = self.table(
            tables, 'Processes', ('where', 'what', 'state', 'rate', 'note'), (70, 160, 90, 90, 230)
        )

        plots = tk.LabelFrame(root, text='Training', font=BIG, bg='white', bd=1, relief='solid')
        plots.pack(fill='both', expand=True, padx=12, pady=(6, 12))
        self.figure = Figure(figsize=(14, 2.6), dpi=90, facecolor='white')
        self.axes = self.figure.subplots(1, 3)
        self.canvas = FigureCanvasTkAgg(self.figure, plots)
        self.canvas.get_tk_widget().pack(fill='both', expand=True)

        self.refresh()
        self.redraw()

    def table(self, parent, title, columns, widths):
        frame = tk.LabelFrame(parent, text=title, font=BIG, bg='white', bd=1, relief='solid')
        frame.pack(side='left', fill='both', expand=True, padx=(0, 8))
        tree = ttk.Treeview(frame, columns=columns, show='headings', height=9)
        for c, w in zip(columns, widths, strict=True):
            tree.heading(c, text=c)
            tree.column(c, width=w, anchor='w')
        tree.pack(fill='both', expand=True, padx=4, pady=4)
        return tree

    @staticmethod
    def fill(tree, rows):
        tree.delete(*tree.get_children())
        for row in rows:
            tree.insert('', 'end', values=row)

    def start(self):
        if not self.recorder.running:
            self.bags += 1
            bag = self.run / 'bags' / f'{self.bags:03d}'
            self.recorder.start(f'exec {SDK}/scripts/record_teleop.sh', env={'BAG_PATH': str(bag)})
        if self.serving and not self.policy.running and not self.others_serving():
            self.policy.start(f'exec scripts/run_inference --model {self.serving} --config {self.cfg["serve_config"]}')

    def use_session(self):
        name = self.session.get().strip().replace(' ', '_')
        self.session.set(name)
        self.sender.use(name)
        self.command_label.config(
            text=f'record demos with:  scripts/run_teleop.sh --session {name}    (prompt: "{name.replace("_", " ")}")'
        )

    def stop(self):
        self.recorder.stop()
        self.policy.stop(30)

    @staticmethod
    def others_serving() -> bool:
        """A policy this window did not start: two would both drive the arms."""
        out = subprocess.run(['ps', '-eo', 'args'], capture_output=True, text=True).stdout
        return any('inference serve' in line and 'bash -c' not in line for line in out.splitlines())

    def light(self, key, state, text):
        light, label = self.lights[key]
        light.config(fg=COLORS[state])
        label.config(text=f'{key}: {text}')

    def episode_rows(self):
        """The session's demos, newest first: saved ones with how far each got, and the discarded."""
        session = AI / 'recorder' / 'data' / self.sender.session
        trained = {e['name'] for e in (self.trainer.status or {}).get('episodes', [])}
        rows = []
        for d in session.glob('episode_*/'):
            meta = d / 'metadata.yaml'
            if not meta.exists():
                continue  # still recording
            sent = f'{self.sender.session}_{d.name}'
            state = (
                'trained'
                if sent in trained
                else 'sent'
                if sent in self.sender.sent
                else 'exported'
                if (self.sender.shards / d.name / 'done.json').exists()
                else 'exporting'
            )
            ns = re.search(r'duration:\s*nanoseconds:\s*(\d+)', meta.read_text())
            length = f'{int(ns.group(1)) / 1e9:.0f} s' if ns else ''
            rows.append((meta.stat().st_mtime, d.name.removeprefix('episode_'), 'saved', length, state))
        log = session / 'discarded.log'
        for line in log.read_text().splitlines() if log.exists() else []:
            t, name = line.split()
            rows.append((float(t), name.removeprefix('episode_'), 'discarded', '', ''))
        rows.sort(reverse=True)
        return [(n, datetime.fromtimestamp(t).strftime('%H:%M:%S'), *rest) for t, n, *rest in rows]

    def refresh(self):
        r, tr = self.robot, self.trainer
        joints = r.rate(RATES['joint states'])
        self.light('robot', 'ok' if joints > 50 else 'bad', f'{joints:.0f} Hz')
        self.light(
            'recording',
            'ok' if self.recorder.running else 'off',
            f'bag {self.bags:03d}' if self.recorder.running else 'off',
        )
        others = self.others_serving() and not self.policy.running
        self.light(
            'policy',
            'ok' if self.policy.running else 'busy' if others else 'off',
            'running' if self.policy.running else 'started elsewhere' if others else 'off',
        )
        s = tr.status
        if tr.error:
            self.light('trainer', 'bad', f'unreachable ({tr.error})')
        elif s is None:
            self.light('trainer', 'busy', f'starting: {tr.starting}' if tr.starting else 'connecting')
        else:
            age = time.time() - s['updated']
            if s['phase'] == 'compiling':
                self.light('trainer', 'busy', f'compiling the model ({age:.0f} s)')
            elif age > STALE:
                self.light('trainer', 'bad', f'stopped: no update for {age:.0f} s')
            else:
                state = 'ok' if s['phase'] in ('training', 'waiting') else 'busy'
                if s['phase'] == 'waiting' and not s['episodes']:
                    self.light('trainer', 'ok', 'ready: waiting for demo 1 (it sets the normalization)')
                else:
                    self.light('trainer', state, f'{s["phase"]}, step {s["step"]}, {s["owed"]} draws owed')

        rows = self.episode_rows()
        saved = sum(row[2] == 'saved' for row in rows)
        self.fill(self.episodes, rows)
        self.episodes.master.config(text=f'Episodes   saved {saved}   discarded {len(rows) - saved}')
        self.fill(
            self.models,
            [
                (m['model'], len(m['episodes']), f'{m["loss"]:.4f}' if m['loss'] else '', m['trunk_step'], '')
                for m in sorted(tr.models, key=lambda m: -m['model'])
            ],
        )

        processes = [
            ('robot', 'joint states', 'ok' if joints > 50 else 'missing', f'{joints:.0f} Hz', ''),
            ('robot', 'recorder', 'running' if self.recorder.running else 'off', '', ''),
            ('robot', 'policy', 'running' if self.policy.running else 'elsewhere' if others else 'off', '', ''),
        ]
        for name, topic in CAMERAS.items():
            hz = r.rate(topic)
            processes.append((
                'sheep' if 'inpainted' in topic else 'robot',
                name,
                'ok' if hz > 15 else 'slow',
                f'{hz:.0f} Hz',
                '',
            ))
        if s is not None:
            sps = s.get('steps_per_s')
            gpus = (g.split(',') for g in tr.gpu.splitlines())
            usage = '  '.join(f'GPU{g[0]} {g[1].strip()} {int(g[2].split()[0]) / 1024:.0f}G' for g in gpus)
            processes.append((tr.name, 'trainer', s['phase'], f'{sps:.1f} st/s' if sps else '', usage))
        se = self.sender
        ago = f'last {time.time() - se.last:.0f} s ago' if se.last else f'watching {se.shards.name}'
        processes.append((
            'robot',
            f'demo sender to {tr.name}',
            'error' if se.error else 'ok',
            f'{len(se.sent)} sent',
            se.error or ago,
        ))
        rates = [
            (row[1], float(row[3].split()[0]))
            for row in processes
            if row[3].endswith('Hz') and row[1] != 'joint states'
        ]
        if rates:
            slow = min(rates, key=lambda x: x[1])
            processes = [(*row[:4], 'slowest stream' if row[1] == slow[0] else row[4]) for row in processes]
        self.fill(self.processes, processes)

        for topic, label in self.thumbs.items():
            data = r.frames.get(topic)
            if data:
                image = Image.open(io.BytesIO(data))
                image.thumbnail((THUMB, THUMB))
                photo = ImageTk.PhotoImage(image)
                label.config(image=photo, width=photo.width(), height=photo.height())
                label.image = photo
        self.root.after(200, self.refresh)

    def redraw(self):
        tr, (loss, owed, human) = self.trainer, self.axes
        for ax in self.axes:
            ax.clear()
            for side in ('top', 'right'):
                ax.spines[side].set_visible(False)
        h = [x for x in tr.history if x[2] is not None]
        if h:
            loss.plot([x[1] for x in h], [x[2] for x in h], color='black', lw=0.8)
        for e in (tr.status or {}).get('episodes', []):
            loss.axvline(e['at_step'], color='#8c959f', lw=0.6, ls='--')
        for m in tr.models:
            loss.plot(m['trunk_step'], m['loss'] or 0, 'o', color='black', ms=4)
        loss.set_title('training loss (dashed: episode in, dot: model out)', fontsize=10)
        loss.set_xlabel('step')
        if tr.history:
            t0 = tr.history[0][0]
            owed.plot([(x[0] - t0) / 60 for x in tr.history], [x[3] for x in tr.history], color='black', lw=0.8)
        owed.set_title('draws owed (how far the trainer is behind)', fontsize=10)
        owed.set_xlabel('minutes')
        eps = (tr.status or {}).get('episodes', [])
        human.bar(range(1, len(eps) + 1), [e['human'] for e in eps], color='black', width=0.6)
        human.set_title('human frames per episode trained', fontsize=10)
        human.set_xlabel('episode')
        self.figure.tight_layout()
        self.canvas.draw_idle()
        self.root.after(3000, self.redraw)

    def close(self):
        self.stop()
        self.root.destroy()


def main() -> None:
    cfg = yaml.safe_load(Path(sys.argv[1]).read_text())
    app = App(cfg)
    for sig in (signal.SIGINT, signal.SIGTERM):  # stopped from a shell, it still stops what it started
        signal.signal(sig, lambda *_: app.root.after(0, app.close))
    app.root.mainloop()


if __name__ == '__main__':
    main()
