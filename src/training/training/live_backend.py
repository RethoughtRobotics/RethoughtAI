"""ROS 2, SSH trainer, episode sender, and session state helpers for live training."""

import importlib.util
import json
import os
import signal
import subprocess
import threading
import time
from pathlib import Path

from inference.cli import LOAD_TOPIC
from inference.cli import MODEL_TOPIC as POLICY_MODEL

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
