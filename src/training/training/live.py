"""Live correction rounds: one window to run a session, watch it and pick the model the robot serves.

    scripts/live_train

The task is typed (or picked) in the window: its name is the prompt, the recorder's session and the folder that
keeps the session's files. What every task shares is training/live.yaml.

The window starts and stops only the processes it owns (the rollout recorder and the policy). It reads the trainer
on the GPU machine (train.py --live_dir, its status.json and models) over ssh, the robot's topics over ROS: the
stick's labels on /policy/both/episode, the cameras the policy sees, and their rates.
"""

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
from tkinter import ttk

import yaml
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from PIL import Image, ImageTk

from inference.cli import LOAD_TOPIC
from inference.cli import MODEL_TOPIC as POLICY_MODEL
from training.episode_view import EpisodePanel

AI = Path(__file__).resolve().parents[3]  # the rethought_ai checkout
SDK = AI.parent / 'baxter_sdk'
EPISODE_TOPIC = '/policy/both/episode'
CAMERAS = {
    'third eye (inpainted)': '/cameras/third_eye/color/image_raw_inpainted/compressed',
    'left hand': '/cameras/left_hand_camera/image/processed/compressed',
    'right hand': '/cameras/right_hand_camera/image/processed/compressed',
}
RATES = {'joint states': '/robot/joint_states', **CAMERAS}
NAVIGATOR = '/robot/navigators/left_navigator/state'  # free: the right one's OK homes the arms (run_teleop.sh)
RIGHT_LIGHTS = ('right_inner_light', 'right_outer_light')  # policy mode's state (App.navigate)
LIGHT = 'left_outer_light'  # the inner one is the recorder's recording light
ENGAGED = '/policy/both/engaged'  # the runtime driving the arms: no model is swapped then
PRESS_GAP = 0.3  # s; Baxter's navigator buttons bounce on release
# The policy server's inputs (about 9 MB/s of camera frames and states) share the link to the trainer's machine;
# an episode sent at full rate stalled them all for up to 2 s, longer than a plan.
UPLOAD_KBPS = 1500
RESET = 'live_reset'
SESSION = 'session.json'  # in the session's folder: its prompt and the trainer's model it trains  # in the session's folder: the time of the window's last Reset model; older episodes are hidden
MODEL_TOPIC = '/live/model'  # recorder.screen.MODEL_TOPIC: the screen draws what the selector says
MODE_TOPIC = '/live/mode'  # recorder.screen.MODE_TOPIC: 'policy' draws the policy mode's border and banner
RECORDING = '/recorder/recording'  # recorder.trigger.RECORDING_TOPIC: latched, True while an episode records
ENGAGE = '/policy/both/engage'
SERVER_LOAD = 180.0  # s, the most a served model may take to load before the window calls the load failed
HOME = '/vive/right/b_button'  # B: the policy lets go of the robot until the next rollout starts (the model stays)
THUMB = 300  # px wide
# A desktop utility's look (RQT, WinForms): system grey window, white data panels, one accent, small type.
FONT = ('DejaVu Sans', 10)
BOLD = ('DejaVu Sans', 10, 'bold')
WINDOW, PANEL, LINE, DIM, ACCENT = '#f0f0f0', '#ffffff', '#a0a0a0', '#5a5a5a', '#0078d7'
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


class Selector:
    """Which live model the left navigator picks and which one is served.

    The wheel scrolls through models 1..N, following the newest until turned away from it; OK serves the one
    picked, Back the one served before it. Each returns the model to serve, or None when there is nothing to do.
    """

    def __init__(self):
        self.choice = None  # None: the newest
        self.serving = self.previous = self.wheel = None

    def picked(self, n):
        return min(self.choice, n) if self.choice else n

    def turn(self, wheel, n):
        if self.wheel is not None and n:
            step = (wheel - self.wheel + 128) % 256 - 128  # the wheel's count wraps at 256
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
    """Whether newest model N should go to the server now: the wheel follows the newest, another is served, no load
    or swap is under way, and no rollout runs (a rollout runs one model throughout)."""
    return bool(n) and selector.choice is None and selector.serving != n and not busy and not rollout


class Robot:
    """The robot's topics, from a ROS thread: the stick's labels, the latest camera frames and topic rates."""

    def __init__(self):
        import rclpy
        from baxter_core_msgs.msg import DigitalOutputCommand, NavigatorState
        from rclpy.qos import DurabilityPolicy, QoSProfile
        from sensor_msgs.msg import CompressedImage, JointState
        from std_msgs.msg import Bool, String

        self.Command, self.String = DigitalOutputCommand, String
        self.events = []  # ('wheel', count) | ('ok',) | ('back',), taken by the window
        self.engaged = False
        self._pressed, self._last_press = [False, False, False], 0.0
        self.recording = False
        self.labels = []  # (wall time, label)
        self.frames = {}  # topic -> JPEG bytes
        self.stamps = {t: [] for t in RATES.values()}
        rclpy.init()
        node = rclpy.create_node('live_train_window')
        node.create_subscription(String, EPISODE_TOPIC, lambda m: self.labels.append((time.time(), m.data)), 10)
        for topic in CAMERAS.values():
            node.create_subscription(CompressedImage, topic, lambda m, t=topic: self._frame(t, m), 1)
        node.create_subscription(JointState, RATES['joint states'], lambda m: self._tick(RATES['joint states']), 1)
        node.create_subscription(NavigatorState, NAVIGATOR, self._navigator, 10)
        node.create_subscription(Bool, ENGAGED, lambda m: setattr(self, 'engaged', m.data), 1)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.model_pub = node.create_publisher(String, MODEL_TOPIC, latched)
        self.models_announced = set()  # every server's latched /policy/model (another machine's may be there too)
        node.create_subscription(String, POLICY_MODEL, lambda m: self.models_announced.add(m.data), latched)
        self.mode_pub = node.create_publisher(String, MODE_TOPIC, latched)
        self.load_pub = node.create_publisher(String, LOAD_TOPIC, 10)
        from std_msgs.msg import Empty

        node.create_subscription(Empty, HOME, lambda _: self.events.append(('home',)), 10)
        node.create_subscription(Bool, RECORDING, self._recorded, latched)
        from std_srvs.srv import SetBool

        self.SetBool = SetBool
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
        """Engage or release the policy runtime, as scripts/start and scripts/stop do."""
        if self.engage_client.service_is_ready():
            self.engage_client.call_async(self.SetBool.Request(data=bool(on)))

    def show_mode(self, mode):
        self.mode_pub.publish(self.String(data=mode))

    def show_model(self, text):
        """Two lines on Baxter's head screen, drawn by the recorder's or runtime's screen (recorder.screen)."""
        self.model_pub.publish(self.String(data=text))

    def light(self, on, name=LIGHT):
        self.io.publish(self.Command(name=name, value=bool(on)))

    @property
    def driving(self):
        """Engaged, by a runtime that is running: a stopped runtime's last latched message says nothing."""
        return self.engaged and self.engage_client.service_is_ready()

    def load(self, path):
        """Ask the running policy server to swap to checkpoint `path` (inference.cli.LOAD_TOPIC)."""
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
        stamps = [t for t in self.stamps[topic] if t > time.time() - 2.0]
        return len(stamps) / 2.0


class Trainer:
    """The live trainer's status, models and GPU, read over ssh every few seconds in a thread."""

    def __init__(self, cfg, run):
        srv = run_py().server(cfg['trainer_on'])
        self.host, self.ssh, self.name = srv['host'], run_py().ssh, srv['host'].split('.')[0]
        self.root = srv['root']
        self.use(run)
        threading.Thread(target=self._poll, daemon=True).start()

    def use(self, run):
        """Watch trainer run RUN (None: none yet) from now on."""
        self.run = run
        self.run_dir = f'{self.root}/runs/{run}' if run else None
        self.live = f'{self.run_dir}/live' if run else None
        self.starting = None  # the job log's last line until the trainer writes its status
        self.status, self.models, self.gpu, self.error = None, [], '', None
        self.history = []  # (time, step, loss, owed, lr, phase)

    def _poll(self):
        while True:
            self._poll_once()
            time.sleep(3)

    def _poll_once(self):
        if self.run is None:
            self.starting = 'not started: Start training'
            return
        command = (
            f'cat {self.live}/status.json 2>/dev/null || echo; echo ===; cat {self.live}/models/*/info.json 2>/dev/null; echo; '
            'echo ===; nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total,uuid --format=csv,noheader; '
            'echo; nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader; '
            f'echo ===; tail -n 1 {self.run_dir}/job.log 2>/dev/null | cut -c1-160'
        )
        try:
            run, out = self.run, self.ssh(self.host, command)
            if run != self.run:  # switched to another run while this one was read
                return
            status, models, gpu, log = out.split('===')
            self.starting = log.strip().split(' INFO ')[-1] or 'job not started'
            self.gpu, self.error = gpu.strip(), None
            if not status.strip():
                return
            self.status = json.loads(status)
            self.models = [json.loads(line) for line in models.replace('}{', '}\n{').splitlines() if line.strip()]
            s = self.status
            if not self.history or self.history[-1][0] != s['updated']:  # a decay moves no trunk step
                self.history.append((s['updated'], s['step'], s['loss'], s['owed'], s.get('lr'), s['phase']))
        except Exception as e:  # a lost connection shows in the window; the next poll retries
            self.error = str(e).splitlines()[-1] if str(e) else type(e).__name__


class Sender:
    """Sends each demo the session's exporter finishes (a shard with done.json) to the trainer's inbox.

    The shard goes over first and its done.json last, so the trainer never reads a half-sent episode.
    """

    def __init__(self, session, trainer):
        self.trainer = trainer
        self.sent, self.last, self.error = [], None, None
        self.use(session)
        threading.Thread(target=self._send, daemon=True).start()

    def use(self, session):
        """Send SESSION's exports (run_teleop.sh --session SESSION) the trainer does not have, earlier ones too."""
        datasets = AI / 'recorder' / 'data' / 'datasets'
        self.shards = datasets / f'{session}_measured_lead6_inpainted.shards'
        self.rollout_shards = datasets / f'{session}_rollouts_measured_lead6_inpainted.shards'
        self.session, self.sent = session, []

    def name(self, kind, episode):
        """The trainer's name for a demo or rollout: unique across sessions, the session (its prompt) first."""
        return f'{self.session}_{episode}' if kind == 'demo' else f'{self.session}_{episode.replace("_", "_rollout_")}'

    def _finished(self):
        """(kind, shard) of every finished export: demos whole, rollouts with their corrected frames marked."""
        return {
            (kind, d)
            for kind, root in (('demo', self.shards), ('rollout', self.rollout_shards))
            for d in root.glob('*/')
            if (d / 'done.json').exists()
        }

    def _send(self):
        sent_to = None
        while True:
            if self.trainer.run is None:  # no trainer yet: the episodes wait here
                time.sleep(2)
                continue
            if self.trainer.run != sent_to:  # a new trainer has none of them, whatever went to the one before
                self.sent, sent_to = [], self.trainer.run
            have = {e['name'] for e in (self.trainer.status or {}).get('episodes', [])}
            for kind, src in sorted(self._finished(), key=lambda x: str(x[1])):
                sent = self.name(kind, src.name)
                if sent in self.sent or sent in have:
                    continue
                dst = f'{self.trainer.host}:{self.trainer.live}/episodes/{sent}/'
                rsync = ['rsync', '-a', f'--bwlimit={UPLOAD_KBPS}', '-e', 'ssh -o BatchMode=yes -o ConnectTimeout=20']
                try:
                    subprocess.run([*rsync, '--exclude', 'done.json', f'{src}/', dst], check=True, capture_output=True)
                    subprocess.run([*rsync, str(src / 'done.json'), dst], check=True, capture_output=True)
                    self.sent.append(sent)
                    self.last, self.error = time.time(), None
                except subprocess.CalledProcessError as e:  # shown in the window; the next pass retries
                    self.error = e.stderr.decode().strip().splitlines()[-1] if e.stderr else str(e)
            time.sleep(2)


def saved_sessions():
    """The sessions saved so far (recorder/data/NAME/session.json), newest first."""
    files = sorted((AI / 'recorder' / 'data').glob(f'*/{SESSION}'), key=lambda f: -f.stat().st_mtime)
    return [f.parent.name for f in files]


def read_session(name):
    """A session's session.json ({} if unsaved): its prompt, the trainer's model it trains, the trainer run."""
    f = AI / 'recorder' / 'data' / name / SESSION
    return json.loads(f.read_text()) if f.exists() else {}


def session_model(name):
    """The trainer's model a session trains: its session.json's, or one named after the session."""
    return read_session(name).get('model', name)


def save_session(name, model, trainer_run=None):
    folder = AI / 'recorder' / 'data' / name
    folder.mkdir(parents=True, exist_ok=True)
    record = {**read_session(name), 'prompt': name.replace('_', ' '), 'model': model}
    if trainer_run:
        record['trainer_run'] = trainer_run
    (folder / SESSION).write_text(json.dumps(record) + '\n')


def theme(root):
    """ttk's clam theme dressed as a desktop utility: flat grey chrome, sunken white panels, square corners."""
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
    style.configure('TButton', padding=(10, 2), background='#e1e1e1', bordercolor='#adadad')
    style.map('TButton', background=[('pressed', '#cce4f7'), ('active', '#e5f1fb')], bordercolor=[('active', ACCENT)])
    style.configure('TLabelframe', bordercolor='#c4c4c4', relief='groove', padding=4)
    style.configure('TLabelframe.Label', font=BOLD)
    style.configure('Treeview', background=PANEL, fieldbackground=PANEL, rowheight=20, bordercolor=LINE)
    style.configure('Treeview.Heading', background='#e9e9e9', relief='raised', padding=(4, 1))
    style.map('Treeview', background=[('selected', ACCENT)], foreground=[('selected', 'white')])
    style.configure('Status.TLabel', relief='sunken', padding=(6, 1), foreground=DIM)
    style.configure('Info.TFrame', background='#fff4ce')
    style.configure('Info.TLabel', background='#fff4ce')
    style.configure('TCombobox', fieldbackground=PANEL, padding=1)


class WindowTitle:
    """The session's name, in the window's title bar (a desktop utility has no banner heading)."""

    def __init__(self, root):
        self.root = root

    def config(self, text):
        self.root.title(f'{text} - Live training')


class App:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        session = (saved_sessions() or ['New_task'])[0]  # the last task worked on
        self.run = Path(cfg['root']) / f'{session}_{datetime.now():%Y%m%d_%H%M}'
        self.recorder = Owned(self.run / 'logs' / 'recorder.log')
        self.session_recorder = Owned(self.run / 'logs' / 'episode_recorder.log')
        self.demo_exporter = Owned(self.run / 'logs' / 'demo_export.log')
        self.rollout_exporter = Owned(self.run / 'logs' / 'rollout_export.log')
        self.policy = Owned(self.run / 'logs' / 'policy.log')
        self.serving = None  # nothing is served until the trainer makes a model and one is picked
        self.bags = 0
        self.robot = Robot()
        # The run the session last trained on (Start trainer records it), else the config's.
        self.trainer = Trainer(cfg, read_session(session).get('trainer_run'))
        self.sender = Sender(session, self.trainer)
        self.selector, self.loading, self.note = Selector(), None, ''
        # A server this window started is up: a new model goes to it as a swap (inference.swap), which nobody
        # waits for; `swapping` is the model on its way while the one before keeps serving.
        self.server_up, self.swapping = False, None
        self._session_gen = 0  # bumped on session/model reset so stale background serve() threads abort
        self.mode = 'hand'  # 'policy': starting an episode engages the served model (the left navigator's Show)
        self._asked = 0.0  # when the window last asked the runtime to engage or release
        self.held_off = False  # B was pressed: no engaging until the next rollout starts
        self._mode_shown = None
        self._right = None  # the right arm's lights as last set
        self.load_started, self.load_seconds = 0.0, 25.0  # the bar's estimate: the last load's duration
        self._light, self._screen = None, None

        root = self.root = tk.Tk()
        root.geometry('1500x1000')
        root.protocol('WM_DELETE_WINDOW', self.close)
        theme(root)
        self.title = WindowTitle(root)

        menu = tk.Menu(root)
        session_menu, robot_menu, trainer_menu = tk.Menu(menu), tk.Menu(menu), tk.Menu(menu)
        menu.add_cascade(label='Session', menu=session_menu, underline=0)
        menu.add_cascade(label='Robot', menu=robot_menu, underline=0)
        menu.add_cascade(label='Training', menu=trainer_menu, underline=0)
        session_menu.add_command(label='Open session...', accelerator='Ctrl+O', command=self.open_sessions)
        session_menu.add_command(label='Save and switch', accelerator='Ctrl+S', command=self.switch)
        session_menu.add_command(label='Back to this session', command=lambda: self.review(None))
        session_menu.add_separator()
        session_menu.add_command(label='Exit', command=self.close)
        robot_menu.add_command(label='Start session', accelerator='F5', command=self.start)
        robot_menu.add_command(label='Stop', accelerator='Shift+F5', command=self.stop)
        trainer_menu.add_command(label='Start training...', command=self.start_trainer)
        trainer_menu.add_command(label='Reset model...', command=self.reset)
        root.config(menu=menu)
        root.bind('<Control-o>', lambda _: self.open_sessions())
        root.bind('<Control-s>', lambda _: self.switch())
        root.bind('<F5>', lambda _: self.start())
        root.bind('<Shift-F5>', lambda _: self.stop())

        bar = ttk.Frame(root, padding=(6, 4))
        bar.pack(fill='x')
        ttk.Button(bar, text='Start session', command=self.start).pack(side='left')
        ttk.Button(bar, text='Stop', command=self.stop).pack(side='left', padx=(4, 0))
        ttk.Separator(bar, orient='vertical').pack(side='left', fill='y', padx=8)
        ttk.Button(bar, text='Start training...', command=self.start_trainer).pack(side='left')
        ttk.Button(bar, text='Reset model...', command=self.reset).pack(side='left', padx=(4, 0))
        ttk.Separator(bar, orient='vertical').pack(side='left', fill='y', padx=8)
        ttk.Label(bar, text='Session:').pack(side='left')
        self.session = tk.StringVar(value=session)
        self.model_name = session_model(session)  # the trainer's model: named by the session it began in
        # A saved session to pick, or a new name typed in: the next task.
        self.picker = ttk.Combobox(bar, textvariable=self.session, width=36, values=saved_sessions())
        self.picker.pack(side='left', padx=(4, 8))
        self.fresh = tk.BooleanVar(value=False)
        for text, value in (('Continue this model', False), ('New model', True)):
            ttk.Radiobutton(bar, text=text, variable=self.fresh, value=value).pack(side='left', padx=(0, 6))
        ttk.Button(bar, text='Save and switch', command=self.switch).pack(side='left', padx=(2, 4))
        ttk.Button(bar, text='Open session...', command=self.open_sessions).pack(side='left')
        ttk.Separator(root).pack(fill='x')

        status = ttk.Frame(root)
        status.pack(side='bottom', fill='x')
        self.command_label = tk.Label(status, font=FONT, bg=WINDOW, fg=DIM, anchor='w', relief='sunken', bd=1)
        self.command_label.pack(side='left', fill='x', expand=True, padx=(2, 0), pady=2)

        self.reviewing = None  # a session whose episodes the table shows, read only, instead of this one's
        self.review_bar = ttk.Frame(root, style='Info.TFrame', padding=(8, 3))
        self.review_label = ttk.Label(self.review_bar, style='Info.TLabel')
        self.review_label.pack(side='left')
        ttk.Button(self.review_bar, text='Back', command=lambda: self.review(None)).pack(side='right')
        self.use_session()

        body = self.tables = ttk.PanedWindow(root, orient='vertical')
        body.pack(fill='both', expand=True, padx=6, pady=6)

        top = ttk.PanedWindow(body, orient='horizontal')
        body.add(top, weight=0)
        cams = ttk.LabelFrame(top, text='Policy input')
        top.add(cams, weight=3)
        self.thumbs = {}
        for i, (name, topic) in enumerate(CAMERAS.items()):
            ttk.Label(cams, text=name, foreground=DIM).grid(row=0, column=i, padx=4, sticky='sw')
            image = tk.Label(cams, bg='black', width=THUMB // 8, height=10, relief='sunken', bd=1)
            image.grid(row=1, column=i, padx=4, pady=(0, 4), sticky='n')
            self.thumbs[topic] = image
        self.episode = EpisodePanel(cams, cams, self.thumbs, THUMB, 'Policy input', BOLD, DIM)
        self.episode.frame.grid(row=0, column=len(CAMERAS), rowspan=2, sticky='nsew')
        cams.columnconfigure(len(CAMERAS), weight=1)
        cams.rowconfigure(1, weight=1)
        side = ttk.Frame(top)
        top.add(side, weight=1)
        pipeline = ttk.LabelFrame(side, text='Pipeline')
        pipeline.pack(fill='x')
        self.lights = {}
        for row, key in enumerate(('robot', 'recording', 'policy', 'trainer')):
            light = tk.Label(pipeline, text='\u25a0', font=BOLD, bg=WINDOW, fg=COLORS['off'])
            light.grid(row=row, column=0, sticky='w')
            ttk.Label(pipeline, text=key.replace('trainer', 'training').capitalize(), width=10).grid(
                row=row, column=1, sticky='w'
            )
            label = ttk.Label(pipeline, text='', foreground=DIM)
            label.grid(row=row, column=2, sticky='w')
            self.lights[key] = (light, label)
        gpu = ttk.LabelFrame(side, text='Training GPUs')
        gpu.pack(fill='both', expand=True, pady=(6, 0))
        self.gpu_canvas = tk.Canvas(
            gpu, width=300, height=170, bg=PANEL, highlightthickness=1, highlightbackground=LINE
        )
        self.gpu_canvas.pack(fill='both', expand=True)

        tables = ttk.PanedWindow(body, orient='horizontal')
        body.add(tables, weight=1)
        self.episodes = self.table(
            tables, 'Episodes', ('#', 'time', 'kind', 'result', 'length', 'training'), (40, 70, 60, 75, 60, 150)
        )
        self.models = self.table(
            tables, 'Models', ('#', 'episodes', 'loss', 'trunk step', 'status'), (40, 90, 80, 90, 110)
        )
        self.episodes.bind('<<TreeviewSelect>>', lambda _: self.pick_episode())
        self.models.bind('<<TreeviewSelect>>', lambda _: None)
        self.processes = self.table(
            tables, 'Processes', ('where', 'what', 'state', 'rate', 'note'), (70, 160, 90, 90, 230)
        )

        plots = ttk.LabelFrame(body, text='Training')
        body.add(plots, weight=1)
        self.figure = Figure(figsize=(14, 2.6), dpi=90, facecolor=PANEL)
        self.axes = self.figure.subplots(1, 3)
        self.canvas = FigureCanvasTkAgg(self.figure, plots)
        self.canvas.get_tk_widget().configure(highlightthickness=1, highlightbackground=LINE)
        self.canvas.get_tk_widget().pack(fill='both', expand=True)

        self.refresh()
        self.redraw()
        self.check_recorder()

    def table(self, parent, title, columns, widths):
        frame = ttk.LabelFrame(parent, text=title)
        parent.add(frame, weight=1)
        tree = ttk.Treeview(frame, columns=columns, show='headings', height=9)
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
        """Replace TREE's rows, keeping the picked row (same first three columns) picked."""
        picked = {tuple(map(str, tree.item(i, 'values')[:3])) for i in tree.selection()}
        tree.delete(*tree.get_children())
        for i, row in enumerate(rows):
            item = tree.insert('', 'end', values=row, tags=('alt',) if i % 2 else ())
            if tuple(map(str, row[:3])) in picked:
                tree.selection_add(item)

    def pick_episode(self):
        """The picked episode's frames and details in the panel beside the camera thumbnails."""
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
            training = f'{training}, at step {trained["at_step"]}, {trained["human"]} human frames'
        self.episode.open(
            (number, recorded, kind),
            folder if result == 'saved' else None,
            {
                'heading': f'Episode {number}',
                'Recorded': recorded,
                'Kind': f'{kind}, {result}',
                'Length': length or 'not kept',
                'Training': training or 'not trained',
            },
        )

    def start(self):
        name = self.session.get().strip().replace(' ', '_')
        if name and name != self.sender.session:
            self.switch()
        else:
            self.start_session_recorder(self.sender.session)
            self.command_label.config(text=self._recorder_status_text(self.sender.session), fg=DIM)
        if not self.recorder.running:
            self.bags += 1
            bag = self.run / 'bags' / f'{self.bags:03d}'
            self.recorder.start(f'exec {SDK}/scripts/record_teleop.sh', env={'BAG_PATH': str(bag)})
        if self.serving and not self.policy.running and not self.others_serving():
            self.policy.start(f'exec scripts/run_inference --model {self.serving} --config {self.cfg["serve_config"]}')

    def reset(self):
        """The trainer starts over (train.py live: untrained weights, no episodes, same normalization), compiled."""
        from tkinter import messagebox

        if self.robot.recording:
            messagebox.showinfo('Reset model', 'An episode is recording: stop it (and save or discard) first.')
            return
        if not messagebox.askyesno(
            'Reset model',
            'Start the model over from untrained weights? Episodes and models '
            'so far are set aside on the training machine, not deleted.',
        ):
            return
        tr = self.trainer
        subprocess.Popen(['ssh', '-o', 'BatchMode=yes', tr.host, f'touch {tr.live}/reset'])
        # The session starts over too: its bags and exports move to before_<time> folders (kept), so the recorder
        # numbers the next episode 000 (it rescans its folder at every start) and the exporter starts afresh.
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
        # The window: no plots, no model picked or served.
        (session / RESET).write_text(f'{time.time():.0f}\n')
        tr.history.clear()
        tr.models, tr.status = [], None
        self.stop_policy()
        self.start_session_recorder(self.sender.session)

    def stop_session_recorder(self):
        """Stop the episode recorder and live exporters started by this window."""
        self.session_recorder.stop()
        self.demo_exporter.stop()
        self.rollout_exporter.stop()

    def start_session_recorder(self, name: str):
        """Start the episode recorder (which switches Baxter's head screen to record mode) and live exporters."""
        self.stop_session_recorder()
        if self.others_recording():
            return
        venv_bin = Path(sys.executable).parent
        record_bin = venv_bin / 'record'
        adapt_bin = venv_bin / 'adapt'
        serve_cfg = self.cfg['serve_config']
        cfg_name = Path(serve_cfg).name
        data_dir = AI / 'recorder' / 'data' / name
        rollout_dir = data_dir / 'rollouts'
        datasets_dir = AI / 'recorder' / 'data' / 'datasets'
        data_dir.mkdir(parents=True, exist_ok=True)
        rollout_dir.mkdir(parents=True, exist_ok=True)
        datasets_dir.mkdir(parents=True, exist_ok=True)
        self.session_recorder.log = self.run / 'logs' / 'episode_recorder.log'
        self.session_recorder.start(
            f'exec {shlex.quote(str(record_bin))} record {shlex.quote(cfg_name)} --session {shlex.quote(name)} --no-viz'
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

    def _recorder_status_text(self, name: str) -> str:
        if self.session_recorder.running:
            return f'recording session: {name} (robot screen in record mode)'
        if self.others_recording():
            return f'external recorder active for session: {name}'
        return f'record with:  ros2 launch baxter_bringup robot.launch.py mode:=hand session:={name}'

    def use_session(self):
        """Send this session's episodes to the trainer, start the episode recorder, and switch the robot screen."""
        name = self.sender.session if self.session.get() == '' else self.session.get().strip().replace(' ', '_')
        self.session.set(name)
        self.sender.use(name)
        save_session(name, self.model_name, self.trainer.run)
        self.picker.config(values=saved_sessions())
        self.title.config(text=name.replace('_', ' '))
        self.start_session_recorder(name)
        self.command_label.config(text=self._recorder_status_text(name), fg=DIM)

    def check_recorder(self):
        """Say so in red when the newest recording is in another session's folder than this task's."""
        data = AI / 'recorder' / 'data'
        newest = max(
            ((d.stat().st_mtime, d.parent.name) for d in data.glob('*/episode_*/') if d.parent.name != 'datasets'),
            default=None,
        )
        if newest and newest[1] != self.sender.session and time.time() - newest[0] < 3600:
            self.command_label.config(
                text=f'recording goes to {newest[1]}, not {self.sender.session}: '
                f'record with session:={self.sender.session}, or pick {newest[1]} here',
                fg='#cf222e',
            )
        else:
            self.command_label.config(text=self._recorder_status_text(self.sender.session), fg=DIM)
        self.root.after(10_000, self.check_recorder)

    def start_trainer(self):
        """Start a fresh live trainer on the GPU machine (training/run.py, the config's recipe) and watch it."""
        from tkinter import messagebox

        if self.trainer.status and time.time() - self.trainer.status.get('updated', 0) < 60:
            if not messagebox.askyesno(
                'Start training',
                f'{self.trainer.run} is training now. Stop it and start a new trainer (an untrained model)? '
                'Its models are kept.',
            ):
                return
        run = f'live_{self.sender.session.lower()}_{datetime.now():%Y%m%d_%H%M}'
        values = {k: v if isinstance(v, str) else json.dumps(v) for k, v in self.cfg['trainer_set'].items()}  # YAML
        sets = [x for key, value in values.items() for x in ('--set', f'{key}={value}')]
        command = [
            sys.executable,
            str(AI / 'training' / 'run.py'),
            'start',
            self.cfg['trainer_recipe'],
            run,
            '--on',
            self.cfg['trainer_on'],
            '--gpu',
            str(self.cfg['trainer_gpu']),
            *sets,
        ]
        log = self.run / 'logs' / f'{run}.log'
        log.parent.mkdir(parents=True, exist_ok=True)
        # The session's own record of this run: the exact settings it started with.
        runs = AI / 'recorder' / 'data' / self.sender.session / 'trainer_runs'
        runs.mkdir(parents=True, exist_ok=True)
        (runs / f'{run}.yaml').write_text(
            yaml.safe_dump({'command': command[1:], 'started': datetime.now().isoformat(timespec='seconds')})
        )
        self.stop_policy()
        self.note = f'starting training {run}'

        def start():
            # One trainer at a time: any live trainer of ours on that machine stops first (two halve each other's
            # speed). The bracket keeps the pattern from matching this command's own shell.
            subprocess.run(
                [
                    'ssh',
                    '-o',
                    'BatchMode=yes',
                    self.trainer.host,
                    'pkill -TERM -u "$(whoami)" -f "[-]-live_dir"; sleep 5',
                ],
                capture_output=True,
                timeout=60,
            )
            with open(log, 'wb') as out:
                done = subprocess.run(command, cwd=AI, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
            if done.returncode:
                self.note = f'training {run} failed to start (logs/{log.name})'
                return
            self.note = f'training {run} started'
            self.trainer.use(run)
            save_session(self.sender.session, self.model_name, run)

        threading.Thread(target=start, daemon=True).start()

    def open_sessions(self):
        """Every saved session, newest first: Resume one (it becomes this session, with its model and trainer) or
        Review it (its episodes in the table, read only; training and the robot carry on as they are)."""
        win = tk.Toplevel(self.root, bg=WINDOW)
        win.title('Open session')
        win.transient(self.root)
        columns = ('task', 'demos', 'rollouts', 'last used', 'training run')
        tree = ttk.Treeview(win, columns=columns, show='headings', height=14)
        for c, w in zip(columns, (320, 70, 70, 150, 260), strict=True):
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
        """Show session NAME's episodes, read only (None: back to this session's)."""
        self.reviewing = None if name == self.sender.session else name
        if self.reviewing:
            self.review_label.config(text=f'Reviewing {name.replace("_", " ")}: read only. This session carries on.')
            self.review_bar.pack(fill='x', before=self.tables)
        else:
            self.review_bar.pack_forget()

    def switch(self):
        """Keep this session and go to the picked one: a saved session comes back with its model; a new name starts
        a task on this model (continue) or on an untrained one (new model). The trainer keeps the model it leaves."""
        from tkinter import messagebox

        name = self.session.get().strip().replace(' ', '_')
        if not name or name == self.sender.session:
            self.session.set(self.sender.session)
            return
        if self.robot.recording:
            messagebox.showinfo('Switch session', 'An episode is recording: stop it (and save or discard) first.')
            self.session.set(self.sender.session)
            return
        known = name in saved_sessions()
        model = session_model(name) if known else (name if self.fresh.get() else self.model_name)
        self.stop_policy()  # never keep serving the previous session's model or task prompt
        if model != self.model_name:  # the trainer keeps this model and brings back (or starts) the other
            tr = self.trainer
            if tr.live:
                request = json.dumps({'save': self.model_name, 'load': model})
                subprocess.Popen(
                    [
                        'ssh',
                        '-o',
                        'BatchMode=yes',
                        tr.host,
                        f'cat > {tr.live}/switch.tmp && mv {tr.live}/switch.tmp {tr.live}/switch',
                    ],
                    stdin=subprocess.PIPE,
                ).communicate(request.encode())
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

    def stop_policy(self):
        """Release and tear down any served model so the robot never serves a previous session's model."""
        self._session_gen += 1
        self.robot.engage(False)
        self.policy.stop(30)
        if self.server_up or self.selector.serving:
            subprocess.run(
                [
                    'bash',
                    '-c',
                    'source launch/env.sh; scripts/stop; tmux kill-session -t rai_inference; scripts/server down',
                ],
                cwd=AI,
                env={**os.environ, 'RAI_SERVER_SETTINGS': 'server.live.yaml'},
                capture_output=True,
                timeout=60,
            )
        self.selector, self.loading, self.swapping, self.note = Selector(), None, None, ''
        self.server_up = False
        self.mode = 'hand'
        self.robot.show_mode('hand')
        self._mode_shown = 'hand'
        self.robot.show_model('No model yet')
        self._screen = 'No model yet'

    def stop(self):
        self.recorder.stop()
        self.stop_policy()

    def navigate(self):
        """The left navigator's wheel and buttons pick and serve a live model; the head screen and light show it."""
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
                print(f'{time.strftime("%T")} B: policy released until the next rollout', flush=True)
                r.engage(False)
            elif event[0] == 'recording':  # the stick started or stopped an episode (the recorder's light)
                if event[1]:
                    self.held_off = False
                print(
                    f'{time.strftime("%T")} recording {event[1]} (mode {self.mode}, serving {sel.serving})', flush=True
                )
                if event[1] and self.mode == 'policy' and not n:
                    self.note = 'no model yet: record a demo first'
                elif event[1] and self.mode == 'policy' and not sel.serving and not self.loading:
                    sel.choice = None  # nothing served: load the newest; the check below engages it once loaded
                    self.load(sel.ok(n))
            elif self.loading or self.swapping or r.driving:
                self.note = 'busy loading' if self.loading or self.swapping else 'the policy is driving: stop it first'
            else:
                self.load(sel.ok(n) if event[0] == 'ok' else sel.back(n))
        # The newest model is always served when the wheel follows it: started once, then swapped in between
        # rollouts (never during one: a rollout runs one model throughout).
        if newest_due(sel, n, busy=bool(self.loading or self.swapping), rollout=r.recording or r.driving):
            self.load(sel.ok(n))
        # The model drives exactly while a rollout records in policy mode with a model loaded. Asked again each
        # second while the runtime disagrees: a request can be lost (a runtime still starting) or overtaken.
        want = self.mode == 'policy' and r.recording and bool(sel.serving) and not self.loading and not self.held_off
        if want != r.driving and time.time() - self._asked > 1.0 and r.engage_client.service_is_ready():
            print(f'{time.strftime("%T")} engage {want} (engaged {r.engaged})', flush=True)
            r.engage(want)
            self._asked = time.time()
        blink = n > (sel.serving or 0) and not self.loading  # a model newer than the one served is ready
        on = blink and int(time.time() * 2) % 2 == 0
        if on != self._light:
            r.light(on)
            self._light = on
        picked = sel.picked(n)
        if not n:
            text = 'No model yet'
        else:
            if self.loading:  # a bar from the last load's duration, so the wait is visible on the head screen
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
        # The right arm's lights, seen from where the operator stands: off in hand mode; in policy mode a fast blink
        # while a model loads, steady when ready, a slow blink while a rollout runs (or no model is loaded).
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
        """The serve config without the runtime's own stick episodes: the recorder owns the stick and the episodes,
        and the window engages the policy when one starts in policy mode."""
        cfg = yaml.safe_load((AI / self.cfg['serve_config']).read_text())
        cfg['inference'].pop('episodes', None)
        cfg['inference']['task'] = self.sender.session.replace('_', ' ')  # the prompt this session's episodes carry
        path = self.run / 'serve.yaml'
        path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        return path

    def load(self, m):
        """Serve model M (nothing for None) in the background."""
        gen = self._session_gen
        if m and self.server_up:
            self.note, self.swapping = '', m
            threading.Thread(target=self.serve, args=(m, gen), daemon=True).start()
        elif m:
            self.note, self.loading, self.load_started = '', m, time.time()
            threading.Thread(target=self.serve, args=(m, gen), daemon=True).start()

    def serve(self, m, gen=None):
        """Serve live model M on the trainer's machine; this machine's runtime gets a copy of its config files."""
        if gen is None:
            gen = self._session_gen
        tr, tr_live, log = self.trainer, self.trainer.live, self.run / 'logs' / 'serve.log'
        if not tr_live or gen != self._session_gen:
            return
        local = self.run / 'models' / str(m)
        local.mkdir(parents=True, exist_ok=True)
        log.parent.mkdir(parents=True, exist_ok=True)
        try:
            # A snapshot of hard links, made at once: the trainer replaces model M every --save_freq steps, which
            # must not pull its files from under a server still loading them.
            snap = f'{tr_live}/served/{m}_{time.strftime("%H%M%S")}'
            remote = subprocess.run(
                [
                    'ssh',
                    '-o',
                    'BatchMode=yes',
                    tr.host,
                    f'set -e; src=$(ls -d {tr_live}/models/{m}/checkpoints/*/pretrained_model | tail -1); '
                    f'mkdir -p {snap}; cp -al "$src" {snap}/; echo {snap}/pretrained_model',
                ],
                capture_output=True,
                text=True,
                check=True,
                timeout=30,
            ).stdout.split()[-1]
            if gen != self._session_gen:
                return
            subprocess.run(
                ['rsync', '-a', '--exclude', 'model.safetensors', f'{tr.host}:{remote}/', f'{local}/'],
                check=True,
                capture_output=True,
                timeout=60,
            )
            # The prompts it learned: its episodes' sessions (SESSION_episode_NNN, the prompt with underscores).
            # The trainer's own record can name the dataset it took its shapes from instead.
            info = next((x for x in tr.models if x['model'] == m), {})
            tasks = sorted({e.rsplit('_episode_', 1)[0].replace('_', ' ') for e in info.get('episodes', [])})
            if tasks:
                record = json.dumps({'datasets': ['live'], 'tasks': tasks})
                (local / 'trained_on.json').write_text(record)
                subprocess.run(
                    [
                        'ssh',
                        '-o',
                        'BatchMode=yes',
                        tr.host,
                        f'rm -f {remote}/trained_on.json; cat > {remote}/trained_on.json',
                    ],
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
            if self.swapping:  # the running server did not take it: start one for it, as the first time
                self.server_up, self.swapping, self.loading, self.load_started = False, None, m, time.time()
            with open(log, 'ab') as out:
                done = subprocess.run(
                    [
                        'bash',
                        '-c',
                        f'exec scripts/run_inference --server --model {local} --serve-model {remote} '
                        f'--config {self.served_config()}',
                    ],
                    cwd=AI,
                    env={**os.environ, 'RAI_SERVER_SETTINGS': 'server.live.yaml'},
                    stdout=out,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    timeout=300,
                )
            if done.returncode:
                raise RuntimeError(f'run_inference exited {done.returncode} (logs/serve.log)')
            # run_inference returns once the server starts; it plans only when it has loaded the model, and then it
            # announces the model (served_name: the last two folders) on /policy/model. Ready means that.
            deadline = time.time() + SERVER_LOAD
            while name not in self.robot.models_announced:
                if gen != self._session_gen:
                    return
                if time.time() > deadline:
                    raise RuntimeError(f'the server did not announce {name} within {SERVER_LOAD:.0f} s')
                time.sleep(0.5)
            if gen != self._session_gen:
                return
            self.load_seconds = time.time() - self.load_started
            self.server_up = True
        except Exception as e:  # shown on the head screen and in the window; the one served before stays
            if gen == self._session_gen:
                self.note = f'model {m} failed: {str(e).splitlines()[-1][:60] if str(e) else type(e).__name__}'
                self.selector.serving, self.selector.previous = self.selector.previous, None
        finally:
            if gen == self._session_gen:
                self.loading = self.swapping = None

    def swap(self, remote, name):
        """Hand checkpoint `remote` (a path on the server's machine) to the running server (inference.swap); True
        once it announces `name`, False if it does not within SERVER_LOAD s (refused: its log says why)."""
        self.robot.load(remote)
        deadline = time.time() + SERVER_LOAD
        while name not in self.robot.models_announced:
            if time.time() > deadline:
                return False
            time.sleep(0.5)
        return True

    @staticmethod
    def others_recording() -> bool:
        """An episode recorder this window did not start: two would fight over the buttons and head screen."""
        out = subprocess.run(['ps', '-eo', 'args'], capture_output=True, text=True).stdout
        return any('record record ' in line and 'bash -c' not in line for line in out.splitlines())

    @staticmethod
    def others_serving() -> bool:
        """A policy this window did not start: two would both drive the arms."""
        out = subprocess.run(['ps', '-eo', 'args'], capture_output=True, text=True).stdout
        return any('inference serve' in line and 'bash -c' not in line for line in out.splitlines())

    def light(self, key, state, text):
        light, label = self.lights[key]
        light.config(fg=COLORS[state])
        label.config(text=text)

    def episode_rows(self):
        """The session's demos and rollouts, newest first: saved ones with how far each got (a rollout's
        corrected frames once trained), and the discarded."""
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
                    continue  # still recording
                sent = self.sender.name(kind, d.name)
                if sent in trained:
                    e = trained[sent]
                    state = 'trained' if kind == 'demo' else f'trained ({e["human"]} corrected)'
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
                t, name = line.split()
                rows.append((float(t), name.removeprefix('episode_'), kind, 'discarded', '', ''))
        mark = session / RESET
        since = float(mark.read_text()) if mark.exists() else 0.0
        rows = sorted((r for r in rows if r[0] > since), reverse=True)
        return [(n, datetime.fromtimestamp(t).strftime('%H:%M:%S'), *rest) for t, n, *rest in rows]

    def draw_gpus(self):
        """The trainer machine's GPUs: a bar each for compute and memory, and how many processes share it."""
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
            c.create_text(8, 10, text=f'{tr.name}: no reading yet', anchor='nw', font=FONT, fill=DIM)
            return
        width = int(c['width']) - 16
        for i, (index, util, used, total, uuid) in enumerate(cards):
            y = 8 + i * 80
            util, used, total = float(util.split()[0]), float(used.split()[0]), float(total.split()[0])
            shared = apps.count(uuid)
            mine = ' (training)' if index == str(self.cfg['trainer_gpu']) else ''
            c.create_text(
                8,
                y,
                text=f'{tr.name} GPU {index}{mine}: {shared} process{"es" * (shared != 1)}',
                anchor='nw',
                font=FONT,
            )
            for row, (label, share, text) in enumerate((
                ('compute', util / 100, f'{util:.0f} %'),
                ('memory', used / total, f'{used / 1024:.1f} / {total / 1024:.0f} GB'),
            )):
                top = y + 22 + row * 24
                c.create_rectangle(8, top, 8 + width, top + 18, fill='#e6e6e6', outline='#bcbcbc')
                color = COLORS['bad'] if share > 0.9 else '#06b025'
                c.create_rectangle(9, top + 1, 9 + (width - 2) * min(share, 1.0), top + 18, fill=color, outline='')
                c.create_text(12, top + 9, text=f'{label}  {text}', anchor='w', font=FONT)

    def refresh(self):
        r, tr = self.robot, self.trainer
        self.draw_gpus()
        joints = r.rate(RATES['joint states'])
        self.light('robot', 'ok' if joints > 50 else 'bad', f'{joints:.0f} Hz')
        rec_active = self.session_recorder.running or self.recorder.running
        rec_state = 'busy' if r.recording else 'ok' if rec_active else 'off'
        rec_text = (
            'recording episode'
            if r.recording
            else f'bag {self.bags:03d}'
            if self.recorder.running
            else 'ready (record mode)'
            if self.session_recorder.running
            else 'off'
        )
        self.light('recording', rec_state, rec_text)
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
                min_eps = s.get('min_episodes', self.cfg.get('trainer_set', {}).get('train.live_min_episodes', 1))
                if s['phase'] == 'waiting' and len(s['episodes']) < min_eps:
                    if min_eps <= 1:
                        self.light('trainer', 'ok', 'ready: waiting for demo 1 (it sets the normalization)')
                    else:
                        self.light(
                            'trainer', 'ok', f'ready: waiting for {min_eps} episodes ({len(s["episodes"])} / {min_eps})'
                        )
                else:
                    self.light('trainer', state, f'{s["phase"]}, step {s["step"]}, {s["owed"]} draws owed')

        rows = self.episode_rows()
        saved = sum(row[3] == 'saved' for row in rows)
        self.fill(self.episodes, rows)
        title = f'Episodes of {self.reviewing.replace("_", " ")}' if self.reviewing else 'Episodes'
        self.episodes.master.config(text=f'{title}   saved {saved}   discarded {len(rows) - saved}')
        self.fill(
            self.models,
            [
                (m['model'], len(m['episodes']), f'{m["loss"]:.4f}' if m['loss'] else '', m['trunk_step'], '')
                for m in sorted(tr.models, key=lambda m: -m['model'])
            ],
        )

        processes = [
            ('robot', 'joint states', 'ok' if joints > 50 else 'missing', f'{joints:.0f} Hz', ''),
            (
                'robot',
                'recorder',
                'recording' if r.recording else 'ready' if rec_active else 'off',
                '',
                self.sender.session if self.session_recorder.running else '',
            ),
            ('robot', 'policy', 'running' if self.policy.running else 'elsewhere' if others else 'off', '', ''),
        ]
        for name, topic in CAMERAS.items():
            hz = r.rate(topic)
            processes.append((
                'inpaint' if 'inpainted' in topic else 'robot',
                name,
                'ok' if hz > 15 else 'slow',
                f'{hz:.0f} Hz',
                '',
            ))
        if s is not None:
            sps = s.get('steps_per_s')
            gpus = (g.split(',') for g in tr.gpu.splitlines() if g.count(',') == 4)
            usage = '  '.join(f'GPU{g[0]} {g[1].strip()} {int(g[2].split()[0]) / 1024:.0f}G' for g in gpus)
            processes.append((tr.name, 'training', s['phase'], f'{sps:.1f} st/s' if sps else '', usage))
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
        loss.set_title('training loss (dashed: episode in, dot: model out)', fontsize=9, loc='left')
        loss.set_xlabel('step', fontsize=8, color=DIM)
        h = [x for x in tr.history if x[4] is not None]
        if h:
            t0 = h[0][0]
            lr.plot([(x[0] - t0) / 60 for x in h], [x[4] for x in h], color='black', lw=0.8, drawstyle='steps-post')
            for x in h:
                if x[5] == 'decaying':
                    lr.axvline((x[0] - t0) / 60, color='#8c959f', lw=0.6)
        lr.set_title('learning rate (dips: a decay making a model)', fontsize=9, loc='left')
        lr.set_xlabel('minutes', fontsize=8, color=DIM)
        eps = (tr.status or {}).get('episodes', [])
        human.bar(range(1, len(eps) + 1), [e['human'] for e in eps], color='black', width=0.6)
        human.set_title('human frames per episode trained', fontsize=9, loc='left')
        human.set_xlabel('episode', fontsize=8, color=DIM)
        self.figure.tight_layout()
        self.canvas.draw_idle()
        self.root.after(3000, self.redraw)

    def close(self):
        self.stop()
        self.stop_session_recorder()
        for name in (*RIGHT_LIGHTS, LIGHT):  # the arm's lights say nothing once the window is gone
            self.robot.light(False, name)
        self.robot.show_mode('hand')
        self.root.destroy()


def main() -> None:
    cfg = yaml.safe_load((AI / 'training' / 'live.yaml').read_text())
    app = App(cfg)
    for sig in (signal.SIGINT, signal.SIGTERM):  # stopped from a shell, it still stops what it started
        signal.signal(sig, lambda *_: app.root.after(0, app.close))
    app.root.mainloop()


if __name__ == '__main__':
    main()
