"""Live correction training utility (`scripts/live_train`)."""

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
NAVIGATOR = '/robot/navigators/right_navigator/state'
RIGHT_LIGHTS = ('right_inner_light', 'right_outer_light')
LIGHT = 'left_outer_light'
ENGAGED, ENGAGE = '/policy/both/engaged', '/policy/both/engage'
MODEL_TOPIC, MODE_TOPIC, RECORDING = '/live/model', '/live/mode', '/recorder/recording'
HOME = '/vive/right/b_button'

PRESS_GAP, UPLOAD_KBPS, SERVER_LOAD, STALE = 0.3, 1500, 180.0, 10.0
RESET, SESSION = 'live_reset', 'session.json'

THUMB = 240
FONT, BOLD, MONO = ('DejaVu Sans', 9), ('DejaVu Sans', 9, 'bold'), ('DejaVu Sans Mono', 9)
WINDOW, PANEL, LINE, DIM, ACCENT = '#efefef', '#ffffff', '#b0b0b0', '#5a5a5a', '#0078d7'


def run_py():
    spec = importlib.util.spec_from_file_location('run_py', AI / 'training' / 'run.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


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
        self.choice = self.serving = self.previous = self.wheel = None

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
        self.events, self.engaged, self.recording = [], False, False
        self._pressed, self._last_press = [False, False, False], 0.0
        self.frames, self.stamps, self.models_announced = {}, {t: [] for t in RATES.values()}, set()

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
        if target == 'local' or (not target and not (AI / 'server.yaml').exists()):
            self.is_local, self.host, self.name, self.on = True, None, 'local', None
            self.root = str((AI / cfg['root'] / 'runs').resolve())
        else:
            mod = run_py()
            try:
                on = target or 'default'
                srv = mod.server(on)
            except SystemExit:
                on = None
                srv = mod.server(None)
            self.is_local, self.host, self.name, self.root, self.on = (
                False,
                srv['host'],
                srv['host'].split('.')[0],
                srv['root'],
                on,
            )
        self.use(run)
        threading.Thread(target=self._poll, daemon=True).start()

    def exec(self, command: str, **kwargs):
        prefix = (
            ['bash', '-c'] if self.is_local else ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=20', self.host]
        )
        return subprocess.run([*prefix, command], **kwargs)

    def sync(self, src: str, dst: str, *, to_trainer: bool = True, exclude: str | None = None):
        cmd = ['rsync', '-a']
        if not self.is_local:
            cmd += [f'--bwlimit={UPLOAD_KBPS}', '-e', 'ssh -o BatchMode=yes -o ConnectTimeout=20']
        if exclude:
            cmd += ['--exclude', exclude]
        if self.is_local:
            Path(dst).mkdir(parents=True, exist_ok=True)
            cmd += [src, dst]
        else:
            cmd += [src, f'{self.host}:{dst}'] if to_trainer else [f'{self.host}:{src}', dst]
        subprocess.run(cmd, check=True, capture_output=True)

    def use(self, run):
        self.run = run
        self.run_dir = f'{self.root}/{run}' if (run and self.is_local) else (f'{self.root}/runs/{run}' if run else None)
        self.live = f'{self.run_dir}/live' if run else None
        self.starting, self.status, self.models, self.gpu, self.error, self.history = None, None, [], '', None, []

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
            if not self.starting:
                self.starting = 'not started'
            try:
                res = self.exec(gpu_cmd, capture_output=True, text=True, timeout=20)
                if res.returncode == 0:
                    self.gpu, self.error = res.stdout.strip(), None
            except Exception as e:
                self.error = str(e).splitlines()[-1] if str(e) else type(e).__name__
            return
        need_hist = not self.history
        hist_cmd = f'cat {self.live}/history.jsonl 2>/dev/null || true' if need_hist else ''
        cmd = (
            f'cat {self.live}/status.json 2>/dev/null || echo; echo ===; cat {self.live}/models/*/info.json 2>/dev/null; echo; '
            f'echo ===; {gpu_cmd}; echo ===; tail -n 1 {self.run_dir}/job.log 2>/dev/null | cut -c1-160; '
            f'echo ===; {hist_cmd}'
        )
        try:
            run = self.run
            res = self.exec(cmd, capture_output=True, text=True, timeout=20)
            if res.returncode:
                raise RuntimeError(res.stderr.strip() or f'exit {res.returncode}')
            if run != self.run:
                return
            status, models, gpu, log, hist = res.stdout.split('===')
            self.starting = log.strip().split(' INFO ')[-1] or 'job not started'
            self.gpu, self.error = gpu.strip(), None
            if need_hist and hist.strip():
                self.history = [tuple(json.loads(line)) for line in hist.splitlines() if line.strip()]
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
    """Syncs finished episode shards (done.json last) to the trainer inbox."""

    def __init__(self, session, trainer):
        self.trainer, self.sent, self.last, self.error = trainer, [], None, None
        self.use(session)
        threading.Thread(target=self._send, daemon=True).start()

    def use(self, session):
        datasets = AI / 'recorder' / 'data' / 'datasets'
        self.shards = datasets / f'{session}_measured_lead6_inpainted.shards'
        self.rollout_shards = datasets / f'{session}_rollouts_measured_lead6_inpainted.shards'
        self.session, self.sent = session, []

    def name(self, kind, episode):
        return f'{self.session}_{episode}' if kind == 'demo' else f'{self.session}_{episode.replace("_", "_rollout_")}'

    def _send(self):
        sent_to = None
        while True:
            if self.trainer.run is None:
                time.sleep(2)
                continue
            if self.trainer.run != sent_to:
                self.sent, sent_to = [], self.trainer.run
            have = {e['name'] for e in (self.trainer.status or {}).get('episodes', [])}
            finished = [
                (k, d)
                for k, root in (('demo', self.shards), ('rollout', self.rollout_shards))
                for d in root.glob('*/')
                if (d / 'done.json').exists()
            ]
            for kind, src in sorted(finished, key=lambda x: str(x[1])):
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
    return [
        f.parent.name for f in sorted((AI / 'recorder' / 'data').glob(f'*/{SESSION}'), key=lambda f: -f.stat().st_mtime)
    ]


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
    s = ttk.Style(root)
    s.theme_use('clam')
    s.configure(
        '.',
        background=WINDOW,
        foreground='black',
        font=FONT,
        bordercolor=LINE,
        lightcolor=WINDOW,
        darkcolor=LINE,
        selectbackground=ACCENT,
        selectforeground='white',
    )
    s.configure('TButton', padding=(6, 1), background='#e4e4e4', bordercolor='#adadad')
    s.map('TButton', background=[('pressed', '#cce4f7'), ('active', '#e5f1fb')], bordercolor=[('active', ACCENT)])
    s.configure('TLabelframe', bordercolor='#c4c4c4', relief='groove', padding=3)
    s.configure('TLabelframe.Label', font=BOLD)
    s.configure('Treeview', background=PANEL, fieldbackground=PANEL, rowheight=18, bordercolor=LINE, font=MONO)
    s.configure('Treeview.Heading', background='#e8e8e8', relief='flat', padding=(4, 1), font=FONT)
    s.map('Treeview', background=[('selected', ACCENT)], foreground=[('selected', 'white')])
    s.configure('Info.TFrame', background='#fff4ce')
    s.configure('Info.TLabel', background='#fff4ce')
    s.configure('TCombobox', fieldbackground=PANEL, padding=1)


def tip(widget, text: str) -> None:
    st = {'job': None, 'win': None}

    def hide(_=None):
        if st['job']:
            widget.after_cancel(st['job'])
        if st['win']:
            st['win'].destroy()
        st['job'] = st['win'] = None

    def show():
        st['job'] = None
        w = st['win'] = tk.Toplevel(widget)
        w.wm_overrideredirect(True)
        w.wm_geometry(f'+{widget.winfo_pointerx() + 12}+{widget.winfo_pointery() + 18}')
        tk.Label(
            w,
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

    widget.bind('<Enter>', lambda _: (hide(), st.__setitem__('job', widget.after(350, show))), add='+')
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
        self.server_up, self._session_gen, self.mode, self._asked, self.held_off = False, 0, 'hand', 0.0, False
        self._mode_shown = self._right = self._light = self._screen = None
        self.load_started, self.load_seconds = 0.0, 25.0

        root = self.root = tk.Tk()
        root.geometry('1280x820')
        root.protocol('WM_DELETE_WINDOW', self.close)
        theme(root)
        for key, fn in (
            ('<Control-o>', self.open_sessions),
            ('<Control-s>', self.switch),
            ('<F5>', self.start),
            ('<Shift-F5>', self.stop),
        ):
            root.bind(key, lambda _, f=fn: f())

        bar = ttk.Frame(root, padding=(4, 3))
        bar.pack(fill='x')
        ttk.Label(bar, text='Session:').pack(side='left')
        self.session, self.model_name = tk.StringVar(value=session), session_model(session)
        self.picker = ttk.Combobox(bar, textvariable=self.session, width=28, values=saved_sessions())
        self.picker.pack(side='left', padx=4)
        tip(self.picker, 'Active task/session name. Type a new name or pick a saved session.')

        def btn(label, cmd, help_text, pad=(0, 0)):
            b = ttk.Button(bar, text=label, command=cmd)
            b.pack(side='left', padx=pad)
            tip(b, help_text)
            return b

        btn('Switch', self.switch, 'Save the current session and switch to the selected/typed session (Ctrl+S).')
        btn('Open...', self.open_sessions, 'Browse saved sessions to resume or review read-only (Ctrl+O).', (3, 0))
        ttk.Separator(bar, orient='vertical').pack(side='left', fill='y', padx=6)
        btn(
            'Start session',
            self.start,
            'Start or refresh recording for the active session and update the robot display (F5).',
        )
        btn('Stop', self.stop, 'Release and stop the currently served policy (Shift+F5).', (3, 0))
        ttk.Separator(bar, orient='vertical').pack(side='left', fill='y', padx=6)
        self.train_btn = btn(
            'Train', self.start_trainer, 'Start a live training run (local GPU or configured server.yaml).'
        )
        btn('Reset', self.reset, 'Reset model weights to untrained and archive current episodes aside.', (3, 0))
        ttk.Label(bar, text='Min eps:').pack(side='left', padx=(6, 2))
        self.min_episodes = tk.IntVar(value=int(cfg.get('trainer_set', {}).get('train.live_min_episodes', 10)))
        spin = ttk.Spinbox(
            bar, from_=1, to=100, width=3, textvariable=self.min_episodes, command=self._push_min_episodes
        )
        spin.pack(side='left')
        for ev in ('<Return>', '<FocusOut>'):
            spin.bind(ev, lambda _: self._push_min_episodes())
        tip(spin, 'Minimum episodes required before live training begins (editable while waiting).')
        self.fresh = tk.BooleanVar(value=False)
        chk = ttk.Checkbutton(bar, text='New model', variable=self.fresh)
        chk.pack(side='left', padx=(6, 0))
        tip(chk, 'When switching to a new session: start an untrained model instead of continuing the current one.')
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
            img = tk.Label(cams, bg='black', width=THUMB // 8, height=8, relief='sunken', bd=1)
            img.grid(row=1, column=i, padx=3, pady=(0, 3), sticky='n')
            self.thumbs[topic] = img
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
        tip(self.episodes, 'Recorded demos and rollouts. Click a saved row to play back in Cameras.')
        tip(self.models, 'Exported model checkpoints produced during live training.')
        tip(self.processes, 'Live status and rates for robot topics, recorder, policy, cameras, trainer, and sender.')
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
            'Loss (dashed: episode ingested, dot: model saved), LR, and human intervention % per rollout.',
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
        self._make_copyable(tree)
        return tree

    def _make_copyable(self, tree):
        def copy(items):
            if not items:
                return
            text = '\n'.join('\t'.join(map(str, tree.item(i, 'values'))) for i in items)
            self.root.clipboard_clear()
            self.root.clipboard_append(text)

        menu = tk.Menu(tree, tearoff=False)
        menu.add_command(label='Copy row', command=lambda: copy(tree.selection()))
        menu.add_command(label='Copy all', command=lambda: copy(tree.get_children()))

        def popup(ev):
            if row := tree.identify_row(ev.y):
                if row not in tree.selection():
                    tree.selection_set(row)
            menu.tk_popup(ev.x_root, ev.y_root)

        tree.bind('<Control-c>', lambda _: copy(tree.selection()))
        tree.bind('<Button-3>', popup)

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
        session = AI / 'recorder' / 'data' / (self.reviewing or self.sender.session)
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
        if not self.trainer.is_local and (AI / 'server.yaml').exists():
            srv_cfg = yaml.safe_load((AI / 'server.yaml').read_text()) or {}
            srv_cfg['host'] = self.trainer.host
            srv_cfg['models'] = self.trainer.root
            srv_cfg.setdefault('repo', '~/rethought_ai')
            srv_cfg.setdefault('gpu', int(self.cfg['trainer_gpu']))
            srv_cfg.setdefault('tunnel_port', 47447)
            srv_cfg.setdefault('router_port', 7447)
            srv_cfg.setdefault('clock_tolerance', 0.05)
            gpu_ids = [ln.split(',')[0].strip() for ln in self.trainer.gpu.splitlines() if ln.count(',') == 4]
            other = [g for g in gpu_ids if g != str(self.cfg['trainer_gpu'])]
            if other:
                srv_cfg['gpu'] = int(other[0])
            path = self.run / 'server.yaml'
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(yaml.safe_dump(srv_cfg, sort_keys=False))
            env['RAI_SERVER_SETTINGS'] = str(path)
        return env

    def stop_policy(self):
        self._session_gen += 1
        self.robot.engage(False)
        if self.server_up or self.selector.serving:
            teardown = 'source launch/env.sh; scripts/stop; tmux kill-session -t rai_inference' + (
                '' if self.trainer.is_local else '; scripts/server down'
            )
            subprocess.run(['bash', '-c', teardown], cwd=AI, env=self._server_env(), capture_output=True, timeout=60)
        self.selector, self.loading, self.swapping, self.note = Selector(), None, None, ''
        self.server_up, self.mode, self._mode_shown, self._screen = False, 'hand', 'hand', 'No model yet'
        self.robot.show_mode('hand')
        self.robot.show_model('No model yet')

    def stop_session_recorder(self):
        for proc in (self.session_recorder, self.demo_exporter, self.rollout_exporter):
            proc.stop()

    def start_session_recorder(self, name: str):
        self.stop_session_recorder()
        if _proc_running('record record '):
            return
        venv_bin, serve_cfg = Path(sys.executable).parent, self.cfg['serve_config']
        data_dir, rollout_dir, datasets_dir = (
            AI / 'recorder' / 'data' / name,
            AI / 'recorder' / 'data' / name / 'rollouts',
            AI / 'recorder' / 'data' / 'datasets',
        )
        for d in (data_dir, rollout_dir, datasets_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.session_recorder.log = self.run / 'logs' / 'episode_recorder.log'
        self.session_recorder.start(
            f'exec {shlex.quote(str(venv_bin / "record"))} record {shlex.quote(Path(serve_cfg).name)} --session {shlex.quote(name)} --no-viz'
        )
        task = name.replace('_', ' ')
        for proc, src, ds, extra in (
            (self.demo_exporter, data_dir, f'{name}_measured_lead6_inpainted', ''),
            (self.rollout_exporter, rollout_dir, f'{name}_rollouts_measured_lead6_inpainted', ' --intervention'),
        ):
            proc.log = datasets_dir / f'{ds}.export.log'
            proc.start(
                f'exec {shlex.quote(str(venv_bin / "adapt"))} lerobot {shlex.quote(str(src))} '
                f'--config {shlex.quote(serve_cfg)} --labels measured --lead 6 --gripper{extra} '
                f'--task {shlex.quote(task)} --repo-id {shlex.quote(f"local/{ds}")} --output {shlex.quote(str(datasets_dir / ds))} --watch'
            )

    def _set_status(self):
        name = self.sender.session
        suffix = (
            ' (record mode)'
            if self.session_recorder.running
            else (' (external recorder)' if _proc_running('record record ') else '')
        )
        note = f'  |  {self.note}' if self.note else ''
        self.status_label.config(text=f'session: {name}{suffix}{note}')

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
            return messagebox.showinfo('Reset model', 'Stop the active recording first.')
        if not messagebox.askyesno('Reset model', 'Reset model to untrained weights? Previous episodes are archived.'):
            return
        tr = self.trainer
        if tr.live:
            threading.Thread(
                target=lambda: tr.exec(f'touch {tr.live}/reset', capture_output=True, timeout=15), daemon=True
            ).start()
        session, stamp = AI / 'recorder' / 'data' / self.session.get(), time.strftime('%Y%m%d_%H%M%S')
        for folder in (session, session / 'rollouts', self.sender.shards, self.sender.rollout_shards):
            moved = list(folder.glob('episode_*'))
            if moved:
                aside = folder / f'before_{stamp}'
                aside.mkdir(exist_ok=True)
                for d in moved:
                    d.rename(aside / d.name)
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
        runs = AI / 'recorder' / 'data' / self.sender.session / 'trainer_runs'
        runs.mkdir(parents=True, exist_ok=True)
        self.stop_policy()
        self.train_btn.config(state='disabled', text='Starting...')
        self.note = f'starting {run}...'
        self.trainer.starting = 'starting...'
        self.trainer.error = None
        self._set_status()

        if self.trainer.is_local:
            run_dir = Path(self.trainer.root) / run
            (run_dir / 'live').mkdir(parents=True, exist_ok=True)
            train_cfg = dict(yaml.safe_load((AI / self.cfg['trainer_recipe']).read_text()).get('train', {}))
            for k, v in values.items():
                if k.startswith('train.'):
                    raw = yaml.safe_load(v) if isinstance(v, str) else v
                    train_cfg[k.removeprefix('train.')] = (
                        raw.replace('$RUN_DIR', str(run_dir)) if isinstance(raw, str) else raw
                    )
            cmd = [sys.executable, '-m', 'training.train', '--output_dir', str(run_dir / 'output')]
            for key, val in train_cfg.items():
                if val is True:
                    cmd.append(f'--{key}')
                elif isinstance(val, list) and val:
                    cmd += [f'--{key}', *map(str, val)]
                elif val not in (None, False, []):
                    cmd += [f'--{key}', str(val)]
            (runs / f'{run}.yaml').write_text(
                yaml.safe_dump({'command': cmd, 'started': datetime.now().isoformat(timespec='seconds')})
            )

            def _launch_local():
                try:
                    self.trainer.starting = 'stopping previous...'
                    self.trainer.exec('pkill -TERM -u "$(whoami)" -f "[-]-live_dir"; sleep 2', capture_output=True)
                    self.trainer.starting = 'starting trainer...'
                    with open(run_dir / 'job.log', 'wb') as out:
                        subprocess.Popen(
                            cmd,
                            cwd=AI,
                            env={**os.environ, 'CUDA_VISIBLE_DEVICES': str(self.cfg['trainer_gpu'])},
                            stdout=out,
                            stderr=subprocess.STDOUT,
                            start_new_session=True,
                        )
                    self.note = ''
                    self.trainer.use(run)
                    save_session(self.sender.session, self.model_name, run)
                finally:
                    self.root.after(0, lambda: self.train_btn.config(state='normal', text='Train'))

            threading.Thread(target=_launch_local, daemon=True).start()
            return

        sets = [x for key, value in values.items() for x in ('--set', f'{key}={value}')]
        on = self.trainer.on
        cmd = [
            sys.executable,
            '-u',
            str(AI / 'training' / 'run.py'),
            'start',
            self.cfg['trainer_recipe'],
            run,
            *(['--on', str(on)] if on else []),
            '--gpu',
            str(self.cfg['trainer_gpu']),
            *sets,
        ]
        log = self.run / 'logs' / f'{run}.log'
        log.parent.mkdir(parents=True, exist_ok=True)
        (runs / f'{run}.yaml').write_text(
            yaml.safe_dump({'command': cmd[2:], 'started': datetime.now().isoformat(timespec='seconds')})
        )

        def _launch():
            try:
                self.trainer.starting = 'stopping previous...'
                self.note = 'stopping previous live trainer...'
                self.trainer.exec(
                    'pkill -TERM -u "$(whoami)" -f "[-]-live_dir"; sleep 2', capture_output=True, timeout=60
                )
                self.trainer.starting = 'submitting job...'
                self.note = f'submitting {run}...'
                tail = []
                with open(log, 'w', encoding='utf-8') as out:
                    proc = subprocess.Popen(
                        cmd,
                        cwd=AI,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        stdin=subprocess.DEVNULL,
                        text=True,
                    )
                    assert proc.stdout is not None
                    for line in proc.stdout:
                        out.write(line)
                        out.flush()
                        clean = line.strip()
                        if clean:
                            tail.append(clean)
                            self.trainer.starting = clean[:60]
                            self.note = clean[:120]
                    rc = proc.wait()
                if rc:
                    err = tail[-1][:140] if tail else f'exit {rc}'
                    self.trainer.starting = 'failed'
                    self.trainer.error = err
                    self.note = f'train failed: {err}'
                    self.root.after(0, lambda msg=err: messagebox.showerror('Training failed', f'{msg}\n\nLog: {log}'))
                    return
                self.note = ''
                self.trainer.use(run)
                save_session(self.sender.session, self.model_name, run)
            finally:
                self.root.after(0, lambda: self.train_btn.config(state='normal', text='Train'))

        threading.Thread(target=_launch, daemon=True).start()

    def open_sessions(self):
        win = tk.Toplevel(self.root, bg=WINDOW)
        win.title('Open session')
        win.transient(self.root)
        cols = ('task', 'demos', 'rollouts', 'last used', 'training run')
        tree = ttk.Treeview(win, columns=cols, show='headings', height=14)
        for c, w in zip(cols, (300, 70, 70, 140, 240), strict=True):
            tree.heading(c, text=c[:1].upper() + c[1:], anchor='w')
            tree.column(c, width=w, anchor='w')
        tree.tag_configure('alt', background='#f4f7fb')
        for i, name in enumerate(saved_sessions()):
            folder = AI / 'recorder' / 'data' / name
            used = datetime.fromtimestamp((folder / SESSION).stat().st_mtime).strftime('%Y-%m-%d %H:%M')
            tree.insert(
                '',
                'end',
                iid=name,
                tags=('alt',) if i % 2 else (),
                values=(
                    name.replace('_', ' '),
                    len(list(folder.glob('episode_*/'))),
                    len(list((folder / 'rollouts').glob('episode_*/'))),
                    used,
                    read_session(name).get('trainer_run', ''),
                ),
            )
        tree.pack(fill='both', expand=True, padx=8, pady=8)
        self._make_copyable(tree)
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
            return self.session.set(self.sender.session)
        if self.robot.recording:
            messagebox.showinfo('Switch session', 'Stop the active recording first.')
            return self.session.set(self.sender.session)
        known = name in saved_sessions()
        model = session_model(name) if known else (name if self.fresh.get() else self.model_name)
        self.stop_policy()
        if model != self.model_name:
            tr = self.trainer
            if tr.live:
                tr.exec(
                    f'cat > {tr.live}/switch.tmp && mv {tr.live}/switch.tmp {tr.live}/switch',
                    input=json.dumps({'save': self.model_name, 'load': model}).encode(),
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
            ev = r.events.pop(0)
            if ev[0] == 'wheel':
                sel.turn(ev[1], n)
            elif ev[0] == 'show':
                self.mode = 'hand' if self.mode == 'policy' else 'policy'
                if self.mode == 'hand' and r.engaged:
                    r.engage(False)
            elif ev[0] == 'home':
                self.held_off = True
                r.engage(False)
            elif ev[0] == 'recording':
                if ev[1]:
                    self.held_off = False
                if ev[1] and self.mode == 'policy' and not n:
                    self.note = 'no model yet'
                elif ev[1] and self.mode == 'policy' and not sel.serving and not self.loading:
                    sel.choice = None
                    self.load(sel.ok(n))
            elif self.loading or self.swapping or r.driving:
                self.note = 'busy loading' if self.loading or self.swapping else 'stop policy first'
            else:
                self.load(sel.ok(n) if ev[0] == 'ok' else sel.back(n))

        if newest_due(sel, n, busy=bool(self.loading or self.swapping), rollout=r.recording or r.driving):
            self.load(sel.ok(n))
        want = self.mode == 'policy' and r.recording and bool(sel.serving) and not self.loading and not self.held_off
        if want != r.driving and time.time() - self._asked > 1.0 and r.engage_client.service_is_ready():
            r.engage(want)
            self._asked = time.time()

        on = n > (sel.serving or 0) and not self.loading and int(time.time() * 2) % 2 == 0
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

        shown = (
            'policy loading'
            if (self.mode == 'policy' and self.loading)
            else (
                'policy ready'
                if (self.mode == 'policy' and sel.serving and not r.driving and not r.recording)
                else self.mode
            )
        )
        tick = time.time()
        right = {'policy loading': int(tick * 4) % 2 == 0, 'policy ready': True, 'policy': int(tick) % 2 == 0}.get(
            shown, False
        )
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
        if not m:
            return
        gen = self._session_gen
        if self.server_up:
            self.note, self.swapping = '', m
        else:
            self.note, self.loading, self.load_started = '', m, time.time()
        threading.Thread(target=self.serve, args=(m, gen), daemon=True).start()

    def serve(self, m, gen=None):
        gen = self._session_gen if gen is None else gen
        tr, tr_live, log = self.trainer, self.trainer.live, self.run / 'logs' / 'serve.log'
        if not tr_live or gen != self._session_gen:
            return
        local = self.run / 'models' / str(m)
        local.mkdir(parents=True, exist_ok=True)
        log.parent.mkdir(parents=True, exist_ok=True)
        try:
            snap = f'{tr_live}/served/{m}_{time.strftime("%H%M%S")}'
            remote = tr.exec(
                f'set -e; src=$(ls -d {tr_live}/models/{m}/checkpoints/*/pretrained_model | tail -1); mkdir -p {snap}; cp -al "$src" {snap}/; echo {snap}/pretrained_model',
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
            cfg_path = shlex.quote(str(self.served_config()))
            serve_cmd = (
                f'exec scripts/run_inference --model {shlex.quote(remote)} --config {cfg_path}'
                if tr.is_local
                else f'exec scripts/run_inference --server --model {shlex.quote(str(local))} --serve-model {shlex.quote(remote)} --config {cfg_path}'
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
            if gen == self._session_gen:
                self.load_seconds, self.server_up = time.time() - self.load_started, True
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

    def episode_rows(self):
        name = self.reviewing or self.sender.session
        session, datasets = AI / 'recorder' / 'data' / name, AI / 'recorder' / 'data' / 'datasets'
        trained = {} if self.reviewing else {e['name']: e for e in (self.trainer.status or {}).get('episodes', [])}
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
                    state = 'trained' if kind == 'demo' else f'trained ({trained[sent]["human"]})'
                elif sent in self.sender.sent and not self.reviewing:
                    state = 'sent'
                else:
                    state = 'exported' if (shards / d.name / 'done.json').exists() else 'exporting'
                ns = re.search(r'duration:\s*nanoseconds:\s*(\d+)', meta.read_text())
                rows.append((
                    meta.stat().st_mtime,
                    d.name.removeprefix('episode_'),
                    kind,
                    'saved',
                    f'{int(ns.group(1)) / 1e9:.0f} s' if ns else '',
                    state,
                ))
            log = folder / 'discarded.log'
            for line in log.read_text().splitlines() if log.exists() else []:
                t, ep = line.split()
                rows.append((float(t), ep.removeprefix('episode_'), kind, 'discarded', '', ''))
        mark = session / RESET
        since = float(mark.read_text()) if mark.exists() else 0.0
        return [
            (n, datetime.fromtimestamp(t).strftime('%H:%M:%S'), *rest)
            for t, n, *rest in sorted((r for r in rows if r[0] > since), reverse=True)
        ]

    def draw_gpus(self):
        c, tr = self.gpu_canvas, self.trainer
        c.delete('all')
        parts_list = [[x.strip() for x in line.split(',')] for line in tr.gpu.splitlines()]
        cards, apps = [p for p in parts_list if len(p) == 5], [p[0] for p in parts_list if len(p) == 2]
        if not cards:
            return c.create_text(8, 10, text=f'{tr.name}: no reading', anchor='nw', font=FONT, fill=DIM)
        width = max(int(c.winfo_width()), int(c['width'])) - 12
        sps = (tr.status or {}).get('steps_per_s')
        for i, (index, util, used, total, uuid) in enumerate(cards):
            y, util, used, total = 6 + i * 54, float(util.split()[0]), float(used.split()[0]), float(total.split()[0])
            is_mine = index == str(self.cfg['trainer_gpu'])
            rate = f'  {sps:.1f} st/s' if (is_mine and sps) else ''
            c.create_text(
                6,
                y,
                text=f'GPU {index}{"*" if is_mine else ""} ({apps.count(uuid)}p){rate}',
                anchor='nw',
                font=MONO,
            )
            for row, (label, share, text) in enumerate((
                ('util', util / 100, f'{util:3.0f}%'),
                ('mem ', used / total, f'{used / 1024:.1f}/{total / 1024:.0f}G'),
            )):
                top = y + 16 + row * 17
                c.create_rectangle(6, top, 6 + width, top + 14, fill='#e6e6e6', outline='#bcbcbc')
                c.create_rectangle(
                    7,
                    top + 1,
                    7 + (width - 2) * min(share, 1.0),
                    top + 14,
                    fill='#cf222e' if share > 0.9 else '#2da44e',
                    outline='',
                )
                c.create_text(10, top + 7, text=f'{label} {text}', anchor='w', font=MONO)

    def refresh(self):
        r, tr, s = self.robot, self.trainer, self.trainer.status
        self.draw_gpus()
        joints, rows = r.rate(RATES['joint states']), self.episode_rows()
        saved = sum(row[3] == 'saved' for row in rows)
        self.fill(self.episodes, rows)
        self.episodes.master.config(
            text=f'{"Episodes (" + self.reviewing.replace("_", " ") + ")" if self.reviewing else "Episodes"}  {saved} saved / {len(rows) - saved} discarded'
        )
        self.fill(
            self.models,
            [
                (m['model'], len(m['episodes']), f'{m["loss"]:.4f}' if m['loss'] else '', m['trunk_step'])
                for m in sorted(tr.models, key=lambda m: -m['model'])
            ],
        )

        rec_state = 'recording' if r.recording else ('ready' if self.session_recorder.running else 'off')
        policy_state = (
            f'model {self.selector.serving}'
            if (self.server_up and self.selector.serving)
            else (
                'loading'
                if (self.loading or self.swapping)
                else ('elsewhere' if _proc_running('inference serve') else 'off')
            )
        )
        processes = [
            ('robot', 'joint states', 'ok' if joints > 50 else 'missing', f'{joints:.0f} Hz'),
            ('robot', 'recorder', rec_state, ''),
            ('robot', 'policy', policy_state, ''),
            *(
                (
                    'inpaint' if 'inpainted' in t else 'robot',
                    name,
                    'ok' if r.rate(t) > 15 else 'slow',
                    f'{r.rate(t):.0f} Hz',
                )
                for name, t in CAMERAS.items()
            ),
        ]
        if tr.error:
            processes.append((tr.name, 'training', f'error: {tr.error[:40]}', ''))
        elif s is None:
            processes.append((tr.name, 'training', tr.starting or 'connecting', ''))
        else:
            min_eps = s.get('min_episodes', self._min_eps())
            tr_state = (
                'stalled'
                if (time.time() - s['updated'] > STALE and s['phase'] != 'compiling')
                else (
                    f'waiting ({len(s["episodes"])}/{min_eps})'
                    if (s['phase'] == 'waiting' and len(s['episodes']) < min_eps)
                    else s['phase']
                )
            )
            processes.append((
                tr.name,
                'training',
                tr_state,
                f'{s["steps_per_s"]:.1f} st/s' if s.get('steps_per_s') else '',
            ))
        processes.append(('robot', 'sender', 'error' if self.sender.error else 'ok', f'{len(self.sender.sent)} sent'))
        self.fill(self.processes, processes)

        for topic, label in self.thumbs.items() if not self.episode.active else ():
            if data := r.frames.get(topic):
                image = Image.open(io.BytesIO(data))
                image.thumbnail((THUMB, THUMB))
                photo = ImageTk.PhotoImage(image)
                label.config(image=photo, width=photo.width(), height=photo.height())
                label.image = photo
        self._set_status()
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
        if h := [x for x in tr.history if x[2] is not None]:
            loss.plot([x[1] for x in h], [x[2] for x in h], color='black', lw=0.8)
        for e in (tr.status or {}).get('episodes', []):
            loss.axvline(e['at_step'], color='#8c959f', lw=0.6, ls='--')
        for m in tr.models:
            loss.plot(m['trunk_step'], m['loss'] or 0, 'o', color='black', ms=4)
        loss.set_title('Loss', fontsize=9, loc='left')
        loss.set_xlabel('step', fontsize=8, color=DIM)
        if h := [x for x in tr.history if x[4] is not None]:
            t0 = h[0][0]
            lr.plot([(x[0] - t0) / 60 for x in h], [x[4] for x in h], color='black', lw=0.8, drawstyle='steps-post')
            for x in h:
                if x[5] == 'decaying':
                    lr.axvline((x[0] - t0) / 60, color='#8c959f', lw=0.6)
        lr.set_title('LR', fontsize=9, loc='left')
        lr.set_xlabel('min', fontsize=8, color=DIM)
        rollouts = [e for e in (tr.status or {}).get('episodes', []) if '_rollout_' in e['name']]
        if rollouts:
            pct = [100.0 * e['human'] / max(e['frames'], 1) for e in rollouts]
            human.bar(range(1, len(rollouts) + 1), pct, color='black', width=0.6)
        human.set_ylim(0, 100)
        human.set_title('Intervention % / rollout', fontsize=9, loc='left')
        human.set_xlabel('rollout', fontsize=8, color=DIM)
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
    app = App(yaml.safe_load((AI / 'training' / 'live.yaml').read_text()))
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: app.root.after(0, app.close))
    app.root.mainloop()


if __name__ == '__main__':
    main()
