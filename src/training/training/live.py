"""Live correction training GUI (`scripts/live_train`)."""

import importlib.util
import io
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import messagebox, ttk

import yaml
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from PIL import Image, ImageTk

from inference.cli import LOAD_TOPIC
from inference.cli import MODEL_TOPIC as POLICY_MODEL
from training.episode_view import EpisodePanel

AI = Path(__file__).resolve().parents[3]
CAMERAS = {
    'third eye': '/cameras/third_eye/color/image_raw_inpainted/compressed',
    'left hand': '/cameras/left_hand_camera/image/processed/compressed',
    'right hand': '/cameras/right_hand_camera/image/processed/compressed',
}
RATES = {'joint states': '/robot/joint_states', **CAMERAS}
NAVIGATOR = '/robot/navigators/left_navigator/state'
RIGHT_LIGHTS = ('right_inner_light', 'right_outer_light')
LIGHT = 'left_outer_light'
ENGAGED = '/policy/both/engaged'
ENGAGE = '/policy/both/engage'
MODEL_TOPIC = '/live/model'
MODE_TOPIC = '/live/mode'
RECORDING = '/recorder/recording'
HOME = '/vive/right/b_button'

PRESS_GAP = 0.3
UPLOAD_KBPS = 1500
SERVER_LOAD = 180.0
STALE = 10.0
RESET = 'live_reset'
SESSION = 'session.json'

THUMB = 240
FONT = ('DejaVu Sans', 9)
BOLD = ('DejaVu Sans', 9, 'bold')
MONO = ('DejaVu Sans Mono', 9)
WINDOW, PANEL, LINE, DIM, ACCENT = '#efefef', '#ffffff', '#b0b0b0', '#5a5a5a', '#0078d7'


def run_py():
    spec = importlib.util.spec_from_file_location('run_py', AI / 'training' / 'run.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _proc_running(pattern: str) -> bool:
    out = subprocess.run(['ps', '-eo', 'args'], capture_output=True, text=True).stdout
    return any(pattern in line and 'bash -c' not in line for line in out.splitlines())


class Owned:
    """Subprocess in its own process group, stopped cleanly with SIGINT."""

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


class Selector:
    """Model selector driven by the left navigator wheel, OK, and Back buttons."""

    def __init__(self):
        self.choice = None
        self.serving = self.previous = self.wheel = None

    def picked(self, n):
        return min(self.choice, n) if self.choice else n

    def turn(self, wheel, n):
        if self.wheel is not None and n:
            step = (wheel - self.wheel + 128) % 256 - 128
            new = min(max(1, self.picked(n) + step), n)
            self.choice = None if new == n else new
        self.wheel = wheel

    def ok(self, n):
        m = self.picked(n)
        if not m or m == self.serving:
            return None
        self.previous, self.serving = self.serving, m
        return m

    def back(self, n):
        if not self.previous:
            return None
        self.serving, self.previous = self.previous, self.serving
        self.choice = None if self.serving == n else self.serving
        return self.serving


def newest_due(selector, n, busy, rollout):
    """True when newest model N should be served (wheel tracks latest and no rollout/load is active)."""
    return bool(n) and selector.choice is None and selector.serving != n and not busy and not rollout


class Robot:
    """ROS 2 bridge running on a background spin thread."""

    def __init__(self):
        import rclpy
        from baxter_core_msgs.msg import DigitalOutputCommand, NavigatorState
        from rclpy.qos import DurabilityPolicy, QoSProfile
        from sensor_msgs.msg import CompressedImage, JointState
        from std_msgs.msg import Bool, Empty, String
        from std_srvs.srv import SetBool

        self.Command, self.String, self.SetBool = DigitalOutputCommand, String, SetBool
        self.events = []
        self.engaged = False
        self.recording = False
        self._pressed, self._last_press = [False, False, False], 0.0
        self.frames = {}
        self.stamps = {t: [] for t in RATES.values()}
        self.models_announced = set()

        rclpy.init()
        node = rclpy.create_node('live_train_window')
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        for topic in CAMERAS.values():
            node.create_subscription(CompressedImage, topic, lambda m, t=topic: self._frame(t, m), 1)
        node.create_subscription(JointState, RATES['joint states'], lambda _: self._tick(RATES['joint states']), 1)
        node.create_subscription(NavigatorState, NAVIGATOR, self._navigator, 10)
        node.create_subscription(Bool, ENGAGED, lambda m: setattr(self, 'engaged', m.data), 1)
        node.create_subscription(String, POLICY_MODEL, lambda m: self.models_announced.add(m.data), latched)
        node.create_subscription(Empty, HOME, lambda _: self.events.append(('home',)), 10)
        node.create_subscription(Bool, RECORDING, self._recorded, latched)

        self.model_pub = node.create_publisher(String, MODEL_TOPIC, latched)
        self.mode_pub = node.create_publisher(String, MODE_TOPIC, latched)
        self.load_pub = node.create_publisher(String, LOAD_TOPIC, 10)
        self.engage_client = node.create_client(SetBool, ENGAGE)
        self.io = node.create_publisher(DigitalOutputCommand, '/robot/digital_io/command', 10)
        threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()

    def _navigator(self, msg):
        if not self.events or self.events[-1] != ('wheel', msg.wheel):
            self.events.append(('wheel', msg.wheel))
        for i, name in ((0, 'ok'), (1, 'back'), (2, 'show')):
            down = bool(msg.buttons[i])
            if down and not self._pressed[i] and time.time() - self._last_press > PRESS_GAP:
                self.events.append((name,))
                self._last_press = time.time()
            self._pressed[i] = down

    def _recorded(self, msg):
        if bool(msg.data) != self.recording:
            self.recording = bool(msg.data)
            self.events.append(('recording', self.recording))

    def engage(self, on):
        if self.engage_client.service_is_ready():
            self.engage_client.call_async(self.SetBool.Request(data=bool(on)))

    def show_mode(self, mode):
        self.mode_pub.publish(self.String(data=mode))

    def show_model(self, text):
        self.model_pub.publish(self.String(data=text))

    def light(self, on, name=LIGHT):
        self.io.publish(self.Command(name=name, value=bool(on)))

    @property
    def driving(self):
        return self.engaged and self.engage_client.service_is_ready()

    def load(self, path):
        self.load_pub.publish(self.String(data=path))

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
        cutoff = time.time() - 2.0
        return sum(t > cutoff for t in self.stamps[topic]) / 2.0


class Trainer:
    """Polls trainer status, models, and GPU metrics (local or over SSH from server.yaml)."""

    def __init__(self, cfg, run):
        target = cfg.get('trainer_on')
        use_local = target == 'local' or (not target and not (AI / 'server.yaml').exists())
        if use_local:
            self.is_local = True
            self.host, self.name = None, 'local'
            self.root = str((AI / cfg['root'] / 'runs').resolve())
        else:
            mod = run_py()
            try:
                srv = mod.server(None if not target else target)
            except SystemExit:
                srv = mod.server(None)
            self.is_local = False
            self.host, self.name = srv['host'], srv['host'].split('.')[0]
            self.root = srv['root']
        self.use(run)
        threading.Thread(target=self._poll, daemon=True).start()

    def exec(self, command: str, **kwargs):
        if self.is_local:
            return subprocess.run(['bash', '-c', command], **kwargs)
        return subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=20', self.host, command], **kwargs)

    def sync(self, src: str, dst: str, *, to_trainer: bool = True, exclude: str | None = None):
        cmd = ['rsync', '-a']
        if not self.is_local:
            cmd += [f'--bwlimit={UPLOAD_KBPS}', '-e', 'ssh -o BatchMode=yes -o ConnectTimeout=20']
        if exclude:
            cmd += ['--exclude', exclude]
        if self.is_local:
            Path(dst).mkdir(parents=True, exist_ok=True)
            cmd += [src, dst]
        elif to_trainer:
            cmd += [src, f'{self.host}:{dst}']
        else:
            cmd += [f'{self.host}:{src}', dst]
        subprocess.run(cmd, check=True, capture_output=True)

    def use(self, run):
        self.run = run
        self.run_dir = (
            f'{self.root}/runs/{run}' if run and not self.is_local else (f'{self.root}/{run}' if run else None)
        )
        self.live = f'{self.run_dir}/live' if run else None
        self.starting = None
        self.status, self.models, self.gpu, self.error = None, [], '', None
        self.history = []

    def _poll(self):
        while True:
            self._poll_once()
            time.sleep(3)

    def _poll_once(self):
        gpu_cmd = (
            'nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total,uuid --format=csv,noheader 2>/dev/null || true; '
            'echo; nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader 2>/dev/null || true'
        )
        if self.run is None:
            self.starting = 'not started'
            try:
                res = self.exec(gpu_cmd, capture_output=True, text=True, timeout=20)
                if res.returncode == 0:
                    self.gpu, self.error = res.stdout.strip(), None
            except Exception as e:
                self.error = str(e).splitlines()[-1] if str(e) else type(e).__name__
            return
        cmd = (
            f'cat {self.live}/status.json 2>/dev/null || echo; echo ===; cat {self.live}/models/*/info.json 2>/dev/null; echo; '
            f'echo ===; {gpu_cmd}; '
            f'echo ===; tail -n 1 {self.run_dir}/job.log 2>/dev/null | cut -c1-160'
        )
        try:
            run = self.run
            res = self.exec(cmd, capture_output=True, text=True, timeout=20)
            if res.returncode:
                raise RuntimeError(res.stderr.strip() or f'exit {res.returncode}')
            out = res.stdout
            if run != self.run:
                return
            status, models, gpu, log = out.split('===')
            self.starting = log.strip().split(' INFO ')[-1] or 'job not started'
            self.gpu, self.error = gpu.strip(), None
            if not status.strip():
                return
            self.status = json.loads(status)
            self.models = [json.loads(line) for line in models.replace('}{', '}\n{').splitlines() if line.strip()]
            s = self.status
            if not self.history or self.history[-1][0] != s['updated']:
                self.history.append((s['updated'], s['step'], s['loss'], s['owed'], s.get('lr'), s['phase']))
        except Exception as e:
            self.error = str(e).splitlines()[-1] if str(e) else type(e).__name__


class Sender:
    """Syncs finished episode shards (with done.json last) to the trainer inbox."""

    def __init__(self, session, trainer):
        self.trainer = trainer
        self.sent, self.last, self.error = [], None, None
        self.use(session)
        threading.Thread(target=self._send, daemon=True).start()

    def use(self, session):
        datasets = AI / 'recorder' / 'data' / 'datasets'
        self.shards = datasets / f'{session}_measured_lead6_inpainted.shards'
        self.rollout_shards = datasets / f'{session}_rollouts_measured_lead6_inpainted.shards'
        self.session, self.sent = session, []

    def name(self, kind, episode):
        return f'{self.session}_{episode}' if kind == 'demo' else f'{self.session}_{episode.replace("_", "_rollout_")}'

    def _finished(self):
        return {
            (kind, d)
            for kind, root in (('demo', self.shards), ('rollout', self.rollout_shards))
            for d in root.glob('*/')
            if (d / 'done.json').exists()
        }

    def _send(self):
        sent_to = None
        while True:
            if self.trainer.run is None:
                time.sleep(2)
                continue
            if self.trainer.run != sent_to:
                self.sent, sent_to = [], self.trainer.run
            have = {e['name'] for e in (self.trainer.status or {}).get('episodes', [])}
            for kind, src in sorted(self._finished(), key=lambda x: str(x[1])):
                sent = self.name(kind, src.name)
                if sent in self.sent or sent in have:
                    continue
                dst = f'{self.trainer.live}/episodes/{sent}/'
                try:
                    self.trainer.sync(f'{src}/', dst, to_trainer=True, exclude='done.json')
                    self.trainer.sync(str(src / 'done.json'), dst, to_trainer=True)
                    self.sent.append(sent)
                    self.last, self.error = time.time(), None
                except subprocess.CalledProcessError as e:
                    self.error = e.stderr.decode().strip().splitlines()[-1] if e.stderr else str(e)
            time.sleep(2)


def saved_sessions():
    files = sorted((AI / 'recorder' / 'data').glob(f'*/{SESSION}'), key=lambda f: -f.stat().st_mtime)
    return [f.parent.name for f in files]


def read_session(name):
    f = AI / 'recorder' / 'data' / name / SESSION
    return json.loads(f.read_text()) if f.exists() else {}


def session_model(name):
    return read_session(name).get('model', name)


def save_session(name, model, trainer_run=None):
    folder = AI / 'recorder' / 'data' / name
    folder.mkdir(parents=True, exist_ok=True)
    record = {**read_session(name), 'prompt': name.replace('_', ' '), 'model': model}
    if trainer_run:
        record['trainer_run'] = trainer_run
    (folder / SESSION).write_text(json.dumps(record) + '\n')


def theme(root):
    root.configure(bg=WINDOW)
    root.option_add('*tearOff', False)
    root.option_add('*Font', FONT)
    style = ttk.Style(root)
    style.theme_use('clam')
    style.configure(
        '.',
        background=WINDOW,
        foreground='black',
        font=FONT,
        bordercolor=LINE,
        lightcolor=WINDOW,
        darkcolor=LINE,
        troughcolor='#e6e6e6',
        selectbackground=ACCENT,
        selectforeground='white',
        focuscolor=ACCENT,
    )
    style.configure('TButton', padding=(6, 1), background='#e4e4e4', bordercolor='#adadad')
    style.map('TButton', background=[('pressed', '#cce4f7'), ('active', '#e5f1fb')], bordercolor=[('active', ACCENT)])
    style.configure('TLabelframe', bordercolor='#c4c4c4', relief='groove', padding=3)
    style.configure('TLabelframe.Label', font=BOLD)
    style.configure('Treeview', background=PANEL, fieldbackground=PANEL, rowheight=18, bordercolor=LINE, font=MONO)
    style.configure('Treeview.Heading', background='#e8e8e8', relief='flat', padding=(4, 1), font=FONT)
    style.map('Treeview', background=[('selected', ACCENT)], foreground=[('selected', 'white')])
    style.configure('Info.TFrame', background='#fff4ce')
    style.configure('Info.TLabel', background='#fff4ce')
    style.configure('TCombobox', fieldbackground=PANEL, padding=1)


def tip(widget, text: str) -> None:
    """Classic hover tooltip with a short delay."""
    state = {'job': None, 'win': None}

    def hide(_=None):
        if state['job'] is not None:
            widget.after_cancel(state['job'])
            state['job'] = None
        if state['win'] is not None:
            state['win'].destroy()
            state['win'] = None

    def show():
        state['job'] = None
        if state['win'] is not None:
            return
        win = state['win'] = tk.Toplevel(widget)
        win.wm_overrideredirect(True)
        win.wm_geometry(f'+{widget.winfo_pointerx() + 12}+{widget.winfo_pointery() + 18}')
        tk.Label(
            win,
            text=text,
            font=FONT,
            bg='#ffffe1',
            fg='black',
            relief='solid',
            bd=1,
            padx=5,
            pady=2,
            wraplength=300,
            justify='left',
        ).pack()

    def enter(_):
        hide()
        state['job'] = widget.after(350, show)

    widget.bind('<Enter>', enter, add='+')
    widget.bind('<Leave>', hide, add='+')
    widget.bind('<ButtonPress>', hide, add='+')


class App:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        session = (saved_sessions() or ['New_task'])[0]
        self.run = Path(cfg['root']) / f'{session}_{datetime.now():%Y%m%d_%H%M}'
        self.session_recorder = Owned(self.run / 'logs' / 'episode_recorder.log')
        self.demo_exporter = Owned(self.run / 'logs' / 'demo_export.log')
        self.rollout_exporter = Owned(self.run / 'logs' / 'rollout_export.log')

        self.robot = Robot()
        self.trainer = Trainer(cfg, read_session(session).get('trainer_run'))
        self.sender = Sender(session, self.trainer)
        self.selector, self.loading, self.swapping, self.note = Selector(), None, None, ''
        self.server_up = False
        self._session_gen = 0
        self.mode = 'hand'
        self._asked = 0.0
        self.held_off = False
        self._mode_shown = self._right = self._light = self._screen = None
        self.load_started, self.load_seconds = 0.0, 25.0

        root = self.root = tk.Tk()
        root.geometry('1280x820')
        root.protocol('WM_DELETE_WINDOW', self.close)
        theme(root)
        root.bind('<Control-o>', lambda _: self.open_sessions())
        root.bind('<Control-s>', lambda _: self.switch())
        root.bind('<F5>', lambda _: self.start())
        root.bind('<Shift-F5>', lambda _: self.stop())

        bar = ttk.Frame(root, padding=(4, 3))
        bar.pack(fill='x')
        ttk.Label(bar, text='Session:').pack(side='left')
        self.session = tk.StringVar(value=session)
        self.model_name = session_model(session)
        self.picker = ttk.Combobox(bar, textvariable=self.session, width=28, values=saved_sessions())
        self.picker.pack(side='left', padx=(4, 4))
        tip(self.picker, 'Active task/session name. Type a new name or pick a saved session.')
        b_switch = ttk.Button(bar, text='Switch', command=self.switch)
        b_switch.pack(side='left')
        tip(b_switch, 'Save the current session and switch to the selected/typed session (Ctrl+S).')
        b_open = ttk.Button(bar, text='Open...', command=self.open_sessions)
        b_open.pack(side='left', padx=(3, 0))
        tip(b_open, 'Browse saved sessions to resume or review read-only (Ctrl+O).')
        ttk.Separator(bar, orient='vertical').pack(side='left', fill='y', padx=6)
        b_start = ttk.Button(bar, text='Start session', command=self.start)
        b_start.pack(side='left')
        tip(b_start, 'Start or refresh recording for the active session and update the robot head display (F5).')
        b_stop = ttk.Button(bar, text='Stop', command=self.stop)
        b_stop.pack(side='left', padx=(3, 0))
        tip(b_stop, 'Release and stop the currently served policy (Shift+F5).')
        ttk.Separator(bar, orient='vertical').pack(side='left', fill='y', padx=6)
        b_train = ttk.Button(bar, text='Train', command=self.start_trainer)
        b_train.pack(side='left')
        tip(b_train, 'Start a live training run for this session (local GPU or configured server.yaml).')
        b_reset = ttk.Button(bar, text='Reset', command=self.reset)
        b_reset.pack(side='left', padx=(3, 0))
        tip(b_reset, 'Reset model weights to untrained and archive current episodes aside.')
        ttk.Label(bar, text='Min eps:').pack(side='left', padx=(6, 2))
        default_min = int(cfg.get('trainer_set', {}).get('train.live_min_episodes', 10))
        self.min_episodes = tk.IntVar(value=default_min)
        spin = ttk.Spinbox(
            bar, from_=1, to=100, width=3, textvariable=self.min_episodes, command=self._push_min_episodes
        )
        spin.pack(side='left')
        spin.bind('<Return>', lambda _: self._push_min_episodes())
        spin.bind('<FocusOut>', lambda _: self._push_min_episodes())
        tip(spin, 'Minimum episodes required before live training begins (editable while waiting).')
        self.fresh = tk.BooleanVar(value=False)
        chk_new = ttk.Checkbutton(bar, text='New model', variable=self.fresh)
        chk_new.pack(side='left', padx=(6, 0))
        tip(
            chk_new,
            'When switching to a new session name: start an untrained model instead of continuing the current one.',
        )
        ttk.Separator(root).pack(fill='x')

        status = ttk.Frame(root)
        status.pack(side='bottom', fill='x')
        self.status_label = tk.Label(status, font=MONO, bg=WINDOW, fg=DIM, anchor='w', relief='sunken', bd=1)
        self.status_label.pack(side='left', fill='x', expand=True, padx=2, pady=1)

        self.reviewing = None
        self.review_bar = ttk.Frame(root, style='Info.TFrame', padding=(6, 2))
        self.review_label = ttk.Label(self.review_bar, style='Info.TLabel')
        self.review_label.pack(side='left')
        ttk.Button(self.review_bar, text='Back', command=lambda: self.review(None)).pack(side='right')
        self.use_session()

        body = self.tables = ttk.PanedWindow(root, orient='vertical')
        body.pack(fill='both', expand=True, padx=4, pady=4)

        top = ttk.PanedWindow(body, orient='horizontal')
        body.add(top, weight=0)
        cams = ttk.LabelFrame(top, text='Cameras')
        top.add(cams, weight=3)
        self.thumbs = {}
        for i, (name, topic) in enumerate(CAMERAS.items()):
            ttk.Label(cams, text=name, foreground=DIM).grid(row=0, column=i, padx=3, sticky='sw')
            image = tk.Label(cams, bg='black', width=THUMB // 8, height=8, relief='sunken', bd=1)
            image.grid(row=1, column=i, padx=3, pady=(0, 3), sticky='n')
            self.thumbs[topic] = image
        self.episode = EpisodePanel(cams, cams, self.thumbs, THUMB, 'Cameras', BOLD, DIM)
        self.episode.frame.grid(row=0, column=len(CAMERAS), rowspan=2, sticky='nsew')
        cams.columnconfigure(len(CAMERAS), weight=1)
        cams.rowconfigure(1, weight=1)

        gpu = ttk.LabelFrame(top, text='GPUs')
        top.add(gpu, weight=1)
        self.gpu_canvas = tk.Canvas(
            gpu, width=250, height=150, bg=PANEL, highlightthickness=1, highlightbackground=LINE
        )
        self.gpu_canvas.pack(fill='both', expand=True)
        tip(self.gpu_canvas, 'GPU compute and memory usage on the training machine (* marks the active training GPU).')

        tables = ttk.PanedWindow(body, orient='horizontal')
        body.add(tables, weight=1)
        self.episodes = self.table(
            tables, 'Episodes', ('#', 'time', 'kind', 'result', 'length', 'training'), (36, 68, 56, 64, 52, 120)
        )
        self.models = self.table(tables, 'Models', ('#', 'episodes', 'loss', 'step'), (36, 72, 76, 72))
        self.processes = self.table(tables, 'Processes', ('where', 'what', 'state', 'rate'), (68, 120, 115, 76))
        tip(self.episodes, 'Recorded demos and rollouts for this session. Click a saved row to play back in Cameras.')
        tip(self.models, 'Exported model checkpoints produced during live training.')
        tip(
            self.processes,
            'Live status and rates for robot topics, recorder, policy, cameras, trainer, and shard sender.',
        )
        self.episodes.bind('<<TreeviewSelect>>', lambda _: self.pick_episode())

        plots = ttk.LabelFrame(body, text='Training')
        body.add(plots, weight=1)
        self.figure = Figure(figsize=(12, 2.0), dpi=90, facecolor=PANEL)
        self.axes = self.figure.subplots(1, 3)
        self.canvas = FigureCanvasTkAgg(self.figure, plots)
        self.canvas.get_tk_widget().configure(highlightthickness=1, highlightbackground=LINE)
        self.canvas.get_tk_widget().pack(fill='both', expand=True)
        tip(
            self.canvas.get_tk_widget(),
            'Loss (dashed: episode ingested, dot: model saved), learning rate, and human correction frames per episode.',
        )

        self.refresh()
        self.redraw()

    def table(self, parent, title, columns, widths):
        frame = ttk.LabelFrame(parent, text=title)
        parent.add(frame, weight=1)
        tree = ttk.Treeview(frame, columns=columns, show='headings', height=8)
        for c, w in zip(columns, widths, strict=True):
            tree.heading(c, text=c[:1].upper() + c[1:], anchor='w')
            tree.column(c, width=w, anchor='w')
        tree.tag_configure('alt', background='#f4f7fb')
        scroll = ttk.Scrollbar(frame, orient='vertical', command=tree.yview)
        tree.configure(yscrollcommand=scroll.set)
        scroll.pack(side='right', fill='y')
        tree.pack(fill='both', expand=True)
        return tree

    @staticmethod
    def fill(tree, rows):
        picked = {tuple(map(str, tree.item(i, 'values')[:3])) for i in tree.selection()}
        tree.delete(*tree.get_children())
        for i, row in enumerate(rows):
            item = tree.insert('', 'end', values=row, tags=('alt',) if i % 2 else ())
            if tuple(map(str, row[:3])) in picked:
                tree.selection_add(item)

    def pick_episode(self):
        if not self.episodes.selection():
            return
        number, recorded, kind, result, length, training = map(
            str, self.episodes.item(self.episodes.selection()[0], 'values')
        )
        name = self.reviewing or self.sender.session
        session = AI / 'recorder' / 'data' / name
        folder = (session if kind == 'demo' else session / 'rollouts') / f'episode_{number}'
        trained = {e['name']: e for e in (self.trainer.status or {}).get('episodes', [])}.get(
            self.sender.name(kind, folder.name)
        )
        if trained:
            training = f'{training}, step {trained["at_step"]}, {trained["human"]} human'
        self.episode.open(
            (number, recorded, kind),
            folder if result == 'saved' else None,
            {
                'heading': f'Episode {number}',
                'Recorded': recorded,
                'Kind': f'{kind}, {result}',
                'Length': length or 'discarded',
                'Training': training or 'untrained',
            },
        )

    def start(self):
        name = self.session.get().strip().replace(' ', '_')
        if name and name != self.sender.session:
            self.switch()
        else:
            self.start_session_recorder(self.sender.session)
            self._set_status()

    def stop(self):
        self.stop_policy()
        self._set_status()

    def _server_env(self) -> dict:
        env = dict(os.environ)
        if self.cfg.get('server_settings'):
            env['RAI_SERVER_SETTINGS'] = str(self.cfg['server_settings'])
        return env

    def stop_policy(self):
        self._session_gen += 1
        self.robot.engage(False)
        if self.server_up or self.selector.serving:
            teardown = 'source launch/env.sh; scripts/stop; tmux kill-session -t rai_inference'
            if not self.trainer.is_local:
                teardown += '; scripts/server down'
            subprocess.run(['bash', '-c', teardown], cwd=AI, env=self._server_env(), capture_output=True, timeout=60)
        self.selector, self.loading, self.swapping, self.note = Selector(), None, None, ''
        self.server_up = False
        self.mode = 'hand'
        self.robot.show_mode('hand')
        self._mode_shown = 'hand'
        self.robot.show_model('No model yet')
        self._screen = 'No model yet'

    def stop_session_recorder(self):
        self.session_recorder.stop()
        self.demo_exporter.stop()
        self.rollout_exporter.stop()

    def start_session_recorder(self, name: str):
        self.stop_session_recorder()
        if self.others_recording():
            return
        venv_bin = Path(sys.executable).parent
        record_bin, adapt_bin = venv_bin / 'record', venv_bin / 'adapt'
        serve_cfg = self.cfg['serve_config']
        data_dir = AI / 'recorder' / 'data' / name
        rollout_dir = data_dir / 'rollouts'
        datasets_dir = AI / 'recorder' / 'data' / 'datasets'
        for d in (data_dir, rollout_dir, datasets_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.session_recorder.log = self.run / 'logs' / 'episode_recorder.log'
        self.session_recorder.start(
            f'exec {shlex.quote(str(record_bin))} record {shlex.quote(Path(serve_cfg).name)} '
            f'--session {shlex.quote(name)} --no-viz'
        )
        task = name.replace('_', ' ')
        dataset = f'{name}_measured_lead6_inpainted'
        rollouts = f'{name}_rollouts_measured_lead6_inpainted'
        self.demo_exporter.log = datasets_dir / f'{dataset}.export.log'
        self.demo_exporter.start(
            f'exec {shlex.quote(str(adapt_bin))} lerobot {shlex.quote(str(data_dir))} '
            f'--config {shlex.quote(serve_cfg)} --labels measured --lead 6 --gripper '
            f'--task {shlex.quote(task)} --repo-id {shlex.quote(f"local/{dataset}")} '
            f'--output {shlex.quote(str(datasets_dir / dataset))} --watch'
        )
        self.rollout_exporter.log = datasets_dir / f'{rollouts}.export.log'
        self.rollout_exporter.start(
            f'exec {shlex.quote(str(adapt_bin))} lerobot {shlex.quote(str(rollout_dir))} '
            f'--config {shlex.quote(serve_cfg)} --labels measured --lead 6 --gripper --intervention '
            f'--task {shlex.quote(task)} --repo-id {shlex.quote(f"local/{rollouts}")} '
            f'--output {shlex.quote(str(datasets_dir / rollouts))} --watch'
        )

    def _set_status(self):
        name = self.sender.session
        if self.session_recorder.running:
            text = f'session: {name} (record mode)'
        elif self.others_recording():
            text = f'session: {name} (external recorder)'
        else:
            text = f'session: {name}'
        self.status_label.config(text=text)

    def use_session(self):
        name = self.sender.session if self.session.get() == '' else self.session.get().strip().replace(' ', '_')
        self.session.set(name)
        self.sender.use(name)
        save_session(name, self.model_name, self.trainer.run)
        self.picker.config(values=saved_sessions())
        self.root.title(f'{name.replace("_", " ")} - Live training')
        self.start_session_recorder(name)
        self._set_status()

    def reset(self):
        if self.robot.recording:
            messagebox.showinfo('Reset model', 'Stop the active recording first.')
            return
        if not messagebox.askyesno('Reset model', 'Reset model to untrained weights? Previous episodes are archived.'):
            return
        tr = self.trainer
        if tr.live:
            threading.Thread(
                target=lambda: tr.exec(f'touch {tr.live}/reset', capture_output=True, timeout=15), daemon=True
            ).start()
        session = AI / 'recorder' / 'data' / self.session.get()
        stamp = time.strftime('%Y%m%d_%H%M%S')
        for folder in (session, session / 'rollouts', self.sender.shards, self.sender.rollout_shards):
            moved = list(folder.glob('episode_*'))
            if moved:
                aside = folder / f'before_{stamp}'
                aside.mkdir(exist_ok=True)
                for d in moved:
                    d.rename(aside / d.name)
        for folder in (session, session / 'rollouts'):
            if (folder / 'discarded.log').exists():
                (folder / f'before_{stamp}').mkdir(exist_ok=True)
                (folder / 'discarded.log').rename(folder / f'before_{stamp}' / 'discarded.log')
        self.sender.use(self.session.get())
        (session / RESET).write_text(f'{time.time():.0f}\n')
        tr.history.clear()
        tr.models, tr.status = [], None
        self.stop_policy()
        self.start_session_recorder(self.sender.session)

    def _min_eps(self) -> int:
        try:
            return max(1, int(self.min_episodes.get()))
        except (tk.TclError, ValueError):
            return 10

    def _push_min_episodes(self):
        n = self._min_eps()
        self.min_episodes.set(n)
        tr = self.trainer
        if tr.live:
            threading.Thread(
                target=lambda: tr.exec(
                    f'echo {n} > {tr.live}/min_episodes.tmp && mv {tr.live}/min_episodes.tmp {tr.live}/min_episodes',
                    capture_output=True,
                    timeout=15,
                ),
                daemon=True,
            ).start()

    def start_trainer(self):
        if self.trainer.status and time.time() - self.trainer.status.get('updated', 0) < 60:
            if not messagebox.askyesno('Start training', f'Stop {self.trainer.run} and start a fresh trainer?'):
                return
        run = f'live_{self.sender.session.lower()}_{datetime.now():%Y%m%d_%H%M}'
        values = {k: v if isinstance(v, str) else json.dumps(v) for k, v in self.cfg['trainer_set'].items()}
        values['train.live_min_episodes'] = str(self._min_eps())
        log = self.run / 'logs' / f'{run}.log'
        log.parent.mkdir(parents=True, exist_ok=True)
        runs = AI / 'recorder' / 'data' / self.sender.session / 'trainer_runs'
        runs.mkdir(parents=True, exist_ok=True)
        self.stop_policy()
        self.note = f'starting {run}'

        if self.trainer.is_local:
            run_dir = Path(self.trainer.root) / run
            (run_dir / 'live').mkdir(parents=True, exist_ok=True)
            recipe = yaml.safe_load((AI / self.cfg['trainer_recipe']).read_text())
            train_cfg = dict(recipe.get('train', {}))
            for k, v in values.items():
                if k.startswith('train.'):
                    raw = yaml.safe_load(v) if isinstance(v, str) else v
                    train_cfg[k.removeprefix('train.')] = (
                        raw.replace('$RUN_DIR', str(run_dir)) if isinstance(raw, str) else raw
                    )
            command = [sys.executable, '-m', 'training.train', '--output_dir', str(run_dir / 'output')]
            for key, val in train_cfg.items():
                if val is None or val is False:
                    continue
                if val is True:
                    command.append(f'--{key}')
                elif isinstance(val, list):
                    if val:
                        command += [f'--{key}', *map(str, val)]
                else:
                    command += [f'--{key}', str(val)]
            (runs / f'{run}.yaml').write_text(
                yaml.safe_dump({'command': command, 'started': datetime.now().isoformat(timespec='seconds')})
            )

            def _launch_local():
                self.trainer.exec('pkill -TERM -u "$(whoami)" -f "[-]-live_dir"; sleep 2', capture_output=True)
                env = {**os.environ, 'CUDA_VISIBLE_DEVICES': str(self.cfg['trainer_gpu'])}
                with open(run_dir / 'job.log', 'wb') as out:
                    subprocess.Popen(
                        command, cwd=AI, env=env, stdout=out, stderr=subprocess.STDOUT, start_new_session=True
                    )
                self.note = ''
                self.trainer.use(run)
                save_session(self.sender.session, self.model_name, run)

            threading.Thread(target=_launch_local, daemon=True).start()
            return

        sets = [x for key, value in values.items() for x in ('--set', f'{key}={value}')]
        on = self.cfg.get('trainer_on')
        command = [
            sys.executable,
            str(AI / 'training' / 'run.py'),
            'start',
            self.cfg['trainer_recipe'],
            run,
            *(['--on', str(on)] if on else []),
            '--gpu',
            str(self.cfg['trainer_gpu']),
            *sets,
        ]
        (runs / f'{run}.yaml').write_text(
            yaml.safe_dump({'command': command[1:], 'started': datetime.now().isoformat(timespec='seconds')})
        )

        def _launch():
            self.trainer.exec(
                'pkill -TERM -u "$(whoami)" -f "[-]-live_dir"; sleep 5',
                capture_output=True,
                timeout=60,
            )
            with open(log, 'wb') as out:
                done = subprocess.run(command, cwd=AI, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
            if done.returncode:
                self.note = f'trainer failed (logs/{log.name})'
                return
            self.note = ''
            self.trainer.use(run)
            save_session(self.sender.session, self.model_name, run)

        threading.Thread(target=_launch, daemon=True).start()

    def open_sessions(self):
        win = tk.Toplevel(self.root, bg=WINDOW)
        win.title('Open session')
        win.transient(self.root)
        columns = ('task', 'demos', 'rollouts', 'last used', 'training run')
        tree = ttk.Treeview(win, columns=columns, show='headings', height=14)
        for c, w in zip(columns, (300, 70, 70, 140, 240), strict=True):
            tree.heading(c, text=c[:1].upper() + c[1:], anchor='w')
            tree.column(c, width=w, anchor='w')
        tree.tag_configure('alt', background='#f4f7fb')
        for name in saved_sessions():
            folder = AI / 'recorder' / 'data' / name
            used = datetime.fromtimestamp((folder / SESSION).stat().st_mtime).strftime('%Y-%m-%d %H:%M')
            tree.insert(
                '',
                'end',
                iid=name,
                tags=('alt',) if len(tree.get_children()) % 2 else (),
                values=(
                    name.replace('_', ' '),
                    len(list(folder.glob('episode_*/'))),
                    len(list((folder / 'rollouts').glob('episode_*/'))),
                    used,
                    read_session(name).get('trainer_run', ''),
                ),
            )
        tree.pack(fill='both', expand=True, padx=8, pady=8)
        buttons = ttk.Frame(win, padding=(8, 0, 8, 8))
        buttons.pack(fill='x')

        def picked(action):
            if tree.selection():
                name = tree.selection()[0]
                win.destroy()
                action(name)

        def resume(name):
            self.review(None)
            self.session.set(name)
            self.switch()

        ttk.Button(buttons, text='Cancel', command=win.destroy).pack(side='right')
        for text, action in (('Review', self.review), ('Resume', resume)):
            ttk.Button(buttons, text=text, command=lambda a=action: picked(a)).pack(side='right', padx=(0, 6))
        win.bind('<Escape>', lambda _: win.destroy())
        win.bind('<Return>', lambda _: picked(resume))
        tree.bind('<Double-1>', lambda _: picked(resume))

    def review(self, name):
        self.reviewing = None if name == self.sender.session else name
        if self.reviewing:
            self.review_label.config(text=f'Reviewing {name.replace("_", " ")} (read only)')
            self.review_bar.pack(fill='x', before=self.tables)
        else:
            self.review_bar.pack_forget()

    def switch(self):
        name = self.session.get().strip().replace(' ', '_')
        if not name or name == self.sender.session:
            self.session.set(self.sender.session)
            return
        if self.robot.recording:
            messagebox.showinfo('Switch session', 'Stop the active recording first.')
            self.session.set(self.sender.session)
            return
        known = name in saved_sessions()
        model = session_model(name) if known else (name if self.fresh.get() else self.model_name)
        self.stop_policy()
        if model != self.model_name:
            tr = self.trainer
            if tr.live:
                request = json.dumps({'save': self.model_name, 'load': model})
                tr.exec(
                    f'cat > {tr.live}/switch.tmp && mv {tr.live}/switch.tmp {tr.live}/switch',
                    input=request.encode(),
                    capture_output=True,
                    timeout=30,
                )
            tr.history.clear()
            tr.models, tr.status = [], None
        self.model_name = model
        if known:
            run = read_session(name).get('trainer_run')
            if run != self.trainer.run:
                self.trainer.use(run)
        elif self.fresh.get():
            self.trainer.use(None)
        self.run = Path(self.cfg['root']) / f'{name}_{datetime.now():%Y%m%d_%H%M}'
        self.use_session()

    def navigate(self):
        r, sel = self.robot, self.selector
        n = max((m['model'] for m in self.trainer.models), default=0)
        while r.events:
            event = r.events.pop(0)
            if event[0] == 'wheel':
                sel.turn(event[1], n)
            elif event[0] == 'show':
                self.mode = 'hand' if self.mode == 'policy' else 'policy'
                if self.mode == 'hand' and r.engaged:
                    r.engage(False)
            elif event[0] == 'home':
                self.held_off = True
                r.engage(False)
            elif event[0] == 'recording':
                if event[1]:
                    self.held_off = False
                if event[1] and self.mode == 'policy' and not n:
                    self.note = 'no model yet'
                elif event[1] and self.mode == 'policy' and not sel.serving and not self.loading:
                    sel.choice = None
                    self.load(sel.ok(n))
            elif self.loading or self.swapping or r.driving:
                self.note = 'busy loading' if self.loading or self.swapping else 'stop policy first'
            else:
                self.load(sel.ok(n) if event[0] == 'ok' else sel.back(n))

        if newest_due(sel, n, busy=bool(self.loading or self.swapping), rollout=r.recording or r.driving):
            self.load(sel.ok(n))
        want = self.mode == 'policy' and r.recording and bool(sel.serving) and not self.loading and not self.held_off
        if want != r.driving and time.time() - self._asked > 1.0 and r.engage_client.service_is_ready():
            r.engage(want)
            self._asked = time.time()

        blink = n > (sel.serving or 0) and not self.loading
        on = blink and int(time.time() * 2) % 2 == 0
        if on != self._light:
            r.light(on)
            self._light = on

        picked = sel.picked(n)
        if not n:
            text = 'No model yet'
        else:
            if self.loading:
                done = min((time.time() - self.load_started) / self.load_seconds, 0.95)
                served = f'loading {self.loading} [{"#" * round(10 * done)}{"." * (10 - round(10 * done))}]'
            elif self.swapping:
                served = f'serving {sel.previous or "none"}, {self.swapping} next'
            else:
                served = f'serving {sel.serving or "none"}'
            text = f'Model {picked} / {n}  {"latest" if picked == n else "older"}\n{self.note or served}'

        shown = self.mode
        if self.mode == 'policy' and self.loading:
            shown = 'policy loading'
        elif self.mode == 'policy' and sel.serving and not r.driving and not r.recording:
            shown = 'policy ready'
        tick = time.time()
        right = {
            'policy loading': int(tick * 4) % 2 == 0,
            'policy ready': True,
            'policy': int(tick) % 2 == 0,
        }.get(shown, False)
        if right != self._right:
            for name in RIGHT_LIGHTS:
                r.light(right, name)
            self._right = right
        if shown != self._mode_shown:
            r.show_mode(shown)
            self._mode_shown = shown
        if text != self._screen:
            r.show_model(text)
            self._screen = text

    def served_config(self):
        cfg = yaml.safe_load((AI / self.cfg['serve_config']).read_text())
        cfg['inference'].pop('episodes', None)
        cfg['inference']['task'] = self.sender.session.replace('_', ' ')
        path = self.run / 'serve.yaml'
        path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        return path

    def load(self, m):
        gen = self._session_gen
        if m and self.server_up:
            self.note, self.swapping = '', m
            threading.Thread(target=self.serve, args=(m, gen), daemon=True).start()
        elif m:
            self.note, self.loading, self.load_started = '', m, time.time()
            threading.Thread(target=self.serve, args=(m, gen), daemon=True).start()

    def serve(self, m, gen=None):
        if gen is None:
            gen = self._session_gen
        tr, tr_live, log = self.trainer, self.trainer.live, self.run / 'logs' / 'serve.log'
        if not tr_live or gen != self._session_gen:
            return
        local = self.run / 'models' / str(m)
        local.mkdir(parents=True, exist_ok=True)
        log.parent.mkdir(parents=True, exist_ok=True)
        try:
            snap = f'{tr_live}/served/{m}_{time.strftime("%H%M%S")}'
            remote = tr.exec(
                f'set -e; src=$(ls -d {tr_live}/models/{m}/checkpoints/*/pretrained_model | tail -1); '
                f'mkdir -p {snap}; cp -al "$src" {snap}/; echo {snap}/pretrained_model',
                capture_output=True,
                text=True,
                check=True,
                timeout=30,
            ).stdout.split()[-1]
            if gen != self._session_gen:
                return
            if not tr.is_local:
                tr.sync(f'{remote}/', f'{local}/', to_trainer=False, exclude='model.safetensors')
            info = next((x for x in tr.models if x['model'] == m), {})
            tasks = sorted({e.rsplit('_episode_', 1)[0].replace('_', ' ') for e in info.get('episodes', [])})
            if tasks:
                record = json.dumps({'datasets': ['live'], 'tasks': tasks})
                if not tr.is_local:
                    (local / 'trained_on.json').write_text(record)
                tr.exec(
                    f'rm -f {remote}/trained_on.json; cat > {remote}/trained_on.json',
                    input=record.encode(),
                    check=True,
                    capture_output=True,
                    timeout=30,
                )
            if gen != self._session_gen:
                return
            name = '/'.join(remote.rstrip('/').split('/')[-2:])
            if self.swapping and self.swap(remote, name):
                return
            if self.swapping:
                self.server_up, self.swapping, self.loading, self.load_started = False, None, m, time.time()
            serve_cmd = (
                f'exec scripts/run_inference --model {shlex.quote(remote)} --config {shlex.quote(str(self.served_config()))}'
                if tr.is_local
                else f'exec scripts/run_inference --server --model {shlex.quote(str(local))} '
                f'--serve-model {shlex.quote(remote)} --config {shlex.quote(str(self.served_config()))}'
            )
            with open(log, 'ab') as out:
                done = subprocess.run(
                    ['bash', '-c', serve_cmd],
                    cwd=AI,
                    env=self._server_env(),
                    stdout=out,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    timeout=300,
                )
            if done.returncode:
                raise RuntimeError(f'run_inference exited {done.returncode}')
            deadline = time.time() + SERVER_LOAD
            while name not in self.robot.models_announced:
                if gen != self._session_gen:
                    return
                if time.time() > deadline:
                    raise RuntimeError(f'server did not announce {name}')
                time.sleep(0.5)
            if gen != self._session_gen:
                return
            self.load_seconds = time.time() - self.load_started
            self.server_up = True
        except Exception as e:
            if gen == self._session_gen:
                self.note = f'model {m} failed: {str(e).splitlines()[-1][:60] if str(e) else type(e).__name__}'
                self.selector.serving, self.selector.previous = self.selector.previous, None
        finally:
            if gen == self._session_gen:
                self.loading = self.swapping = None

    def swap(self, remote, name):
        self.robot.load(remote)
        deadline = time.time() + SERVER_LOAD
        while name not in self.robot.models_announced:
            if time.time() > deadline:
                return False
            time.sleep(0.5)
        return True

    @staticmethod
    def others_recording() -> bool:
        return _proc_running('record record ')

    @staticmethod
    def others_serving() -> bool:
        return _proc_running('inference serve')

    def episode_rows(self):
        name = self.reviewing or self.sender.session
        session = AI / 'recorder' / 'data' / name
        trained = {} if self.reviewing else {e['name']: e for e in (self.trainer.status or {}).get('episodes', [])}
        datasets = AI / 'recorder' / 'data' / 'datasets'
        rows = []
        for kind, folder, shards in (
            ('demo', session, datasets / f'{name}_measured_lead6_inpainted.shards'),
            ('rollout', session / 'rollouts', datasets / f'{name}_rollouts_measured_lead6_inpainted.shards'),
        ):
            for d in folder.glob('episode_*/'):
                meta = d / 'metadata.yaml'
                if not meta.exists():
                    continue
                sent = self.sender.name(kind, d.name)
                if sent in trained:
                    e = trained[sent]
                    state = 'trained' if kind == 'demo' else f'trained ({e["human"]})'
                else:
                    state = (
                        'sent'
                        if sent in self.sender.sent and not self.reviewing
                        else 'exported'
                        if (shards / d.name / 'done.json').exists()
                        else 'exporting'
                    )
                ns = re.search(r'duration:\s*nanoseconds:\s*(\d+)', meta.read_text())
                length = f'{int(ns.group(1)) / 1e9:.0f} s' if ns else ''
                rows.append((meta.stat().st_mtime, d.name.removeprefix('episode_'), kind, 'saved', length, state))
            log = folder / 'discarded.log'
            for line in log.read_text().splitlines() if log.exists() else []:
                t, ep = line.split()
                rows.append((float(t), ep.removeprefix('episode_'), kind, 'discarded', '', ''))
        mark = session / RESET
        since = float(mark.read_text()) if mark.exists() else 0.0
        rows = sorted((r for r in rows if r[0] > since), reverse=True)
        return [(n, datetime.fromtimestamp(t).strftime('%H:%M:%S'), *rest) for t, n, *rest in rows]

    def draw_gpus(self):
        c, tr = self.gpu_canvas, self.trainer
        c.delete('all')
        cards, apps = [], []
        for line in tr.gpu.splitlines():
            parts = [x.strip() for x in line.split(',')]
            if len(parts) == 5:
                cards.append(parts)
            elif len(parts) == 2:
                apps.append(parts[0])
        if not cards:
            c.create_text(8, 10, text=f'{tr.name}: no reading', anchor='nw', font=FONT, fill=DIM)
            return
        width = max(int(c.winfo_width()), int(c['width'])) - 12
        for i, (index, util, used, total, uuid) in enumerate(cards):
            y = 6 + i * 54
            util, used, total = float(util.split()[0]), float(used.split()[0]), float(total.split()[0])
            shared = apps.count(uuid)
            mine = '*' if index == str(self.cfg['trainer_gpu']) else ''
            c.create_text(6, y, text=f'GPU {index}{mine} ({shared}p)', anchor='nw', font=MONO)
            for row, (label, share, text) in enumerate((
                ('util', util / 100, f'{util:3.0f}%'),
                ('mem ', used / total, f'{used / 1024:.1f}/{total / 1024:.0f}G'),
            )):
                top = y + 16 + row * 17
                c.create_rectangle(6, top, 6 + width, top + 14, fill='#e6e6e6', outline='#bcbcbc')
                color = '#cf222e' if share > 0.9 else '#2da44e'
                c.create_rectangle(7, top + 1, 7 + (width - 2) * min(share, 1.0), top + 14, fill=color, outline='')
                c.create_text(10, top + 7, text=f'{label} {text}', anchor='w', font=MONO)

    def refresh(self):
        r, tr, s = self.robot, self.trainer, self.trainer.status
        self.draw_gpus()
        joints = r.rate(RATES['joint states'])
        rows = self.episode_rows()
        saved = sum(row[3] == 'saved' for row in rows)
        self.fill(self.episodes, rows)
        title = f'Episodes ({self.reviewing.replace("_", " ")})' if self.reviewing else 'Episodes'
        self.episodes.master.config(text=f'{title}  {saved} saved / {len(rows) - saved} discarded')
        self.fill(
            self.models,
            [
                (m['model'], len(m['episodes']), f'{m["loss"]:.4f}' if m['loss'] else '', m['trunk_step'])
                for m in sorted(tr.models, key=lambda m: -m['model'])
            ],
        )

        rec_state = 'recording' if r.recording else 'ready' if self.session_recorder.running else 'off'
        policy_state = (
            f'model {self.selector.serving}'
            if self.server_up and self.selector.serving
            else 'loading'
            if self.loading or self.swapping
            else 'elsewhere'
            if self.others_serving()
            else 'off'
        )
        processes = [
            ('robot', 'joint states', 'ok' if joints > 50 else 'missing', f'{joints:.0f} Hz'),
            ('robot', 'recorder', rec_state, ''),
            ('robot', 'policy', policy_state, ''),
        ]
        for name, topic in CAMERAS.items():
            hz = r.rate(topic)
            processes.append((
                'inpaint' if 'inpainted' in topic else 'robot',
                name,
                'ok' if hz > 15 else 'slow',
                f'{hz:.0f} Hz',
            ))
        if tr.error:
            processes.append((tr.name, 'training', 'unreachable', ''))
        elif s is None:
            processes.append((tr.name, 'training', tr.starting or 'connecting', ''))
        else:
            age = time.time() - s['updated']
            min_eps = s.get('min_episodes', self._min_eps())
            if age > STALE and s['phase'] != 'compiling':
                tr_state = 'stalled'
            elif s['phase'] == 'waiting' and len(s['episodes']) < min_eps:
                tr_state = f'waiting ({len(s["episodes"])}/{min_eps})'
            else:
                tr_state = s['phase']
            sps = s.get('steps_per_s')
            processes.append((tr.name, 'training', tr_state, f'{sps:.1f} st/s' if sps else ''))
        processes.append(('robot', 'sender', 'error' if self.sender.error else 'ok', f'{len(self.sender.sent)} sent'))
        self.fill(self.processes, processes)

        for topic, label in self.thumbs.items() if not self.episode.active else ():
            data = r.frames.get(topic)
            if data:
                image = Image.open(io.BytesIO(data))
                image.thumbnail((THUMB, THUMB))
                photo = ImageTk.PhotoImage(image)
                label.config(image=photo, width=photo.width(), height=photo.height())
                label.image = photo
        self.navigate()
        self.root.after(200, self.refresh)

    def redraw(self):
        tr, (loss, lr, human) = self.trainer, self.axes
        for ax in self.axes:
            ax.clear()
            for side in ('top', 'right'):
                ax.spines[side].set_visible(False)
            for side in ('left', 'bottom'):
                ax.spines[side].set_color(LINE)
            ax.tick_params(labelsize=8, colors=DIM)
            ax.grid(True, color='#e6e6e6', lw=0.6)
            ax.set_axisbelow(True)
        h = [x for x in tr.history if x[2] is not None]
        if h:
            loss.plot([x[1] for x in h], [x[2] for x in h], color='black', lw=0.8)
        for e in (tr.status or {}).get('episodes', []):
            loss.axvline(e['at_step'], color='#8c959f', lw=0.6, ls='--')
        for m in tr.models:
            loss.plot(m['trunk_step'], m['loss'] or 0, 'o', color='black', ms=4)
        loss.set_title('Loss', fontsize=9, loc='left')
        loss.set_xlabel('step', fontsize=8, color=DIM)

        h = [x for x in tr.history if x[4] is not None]
        if h:
            t0 = h[0][0]
            lr.plot([(x[0] - t0) / 60 for x in h], [x[4] for x in h], color='black', lw=0.8, drawstyle='steps-post')
            for x in h:
                if x[5] == 'decaying':
                    lr.axvline((x[0] - t0) / 60, color='#8c959f', lw=0.6)
        lr.set_title('LR', fontsize=9, loc='left')
        lr.set_xlabel('min', fontsize=8, color=DIM)

        eps = (tr.status or {}).get('episodes', [])
        human.bar(range(1, len(eps) + 1), [e['human'] for e in eps], color='black', width=0.6)
        human.set_title('Corrections / episode', fontsize=9, loc='left')
        human.set_xlabel('episode', fontsize=8, color=DIM)

        self.figure.tight_layout()
        self.canvas.draw_idle()
        self.root.after(3000, self.redraw)

    def close(self):
        self.stop_policy()
        self.stop_session_recorder()
        for name in (*RIGHT_LIGHTS, LIGHT):
            self.robot.light(False, name)
        self.robot.show_mode('hand')
        self.root.destroy()


def main() -> None:
    cfg = yaml.safe_load((AI / 'training' / 'live.yaml').read_text())
    app = App(cfg)
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: app.root.after(0, app.close))
    app.root.mainloop()


if __name__ == '__main__':
    main()
