"""Session management: episode bag lifecycle and the main recording loop."""

import shutil
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path

import click

from recorder.images import recording_topic


def provenance(*args, timeout=30):
    """Run BaxterSDK's baxter_tools.provenance (what was running: commits, patches, processes); its
    stdout, or '' when the BaxterSDK workspace is not sourced. Never fails a recording."""
    try:
        out = subprocess.run(
            ['python3', '-m', 'baxter_tools.provenance', *args], capture_output=True, text=True, timeout=timeout
        )
    except (OSError, subprocess.TimeoutExpired):
        return ''
    return out.stdout.strip() if out.returncode == 0 else ''


def make_session_dir(output: str, config_path: Path, name: str | None = None) -> Path:
    """Create the session directory (output/<name>, or a timestamped one) and copy the config into it.
    A named session that already exists is reused: its new episodes continue the numbering."""
    name = name or 'session_' + datetime.now().strftime('%Y_%m_%d_%H_%M_%S')
    session_dir = Path(output) / name
    for part in (Path(output), *Path(output).parents):
        # A link to a drive that is not mounted (recorder/data -> /media/...) makes mkdir fail with a bare
        # FileExistsError; name the link and its target instead.
        if part.is_symlink() and not part.exists():
            raise click.ClickException(
                f'{part} links to {part.readlink()}, which does not exist: is that drive plugged in and mounted?'
            )
    session_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(config_path, session_dir / config_path.name)
    return session_dir


class EpisodeBag:
    """One ros2 bag record process per episode.

    SIGTERM triggers a clean shutdown (cache flush + metadata write).
    A 5-second timeout followed by SIGKILL guards against hung processes.
    custom_data (key=value strings) goes into the bag's metadata.yaml; provenance.yaml, with the
    command lines running now, is written into the episode folder in the background.
    """

    def __init__(self, episode_dir: Path, topics: list[str], custom_data: list[str] = ()) -> None:
        self._dir = episode_dir
        # Lossless MCAP compression for all messages; colour images can already be JPEG
        # (recording.image_transport). Raw-image compression ratios do not apply to JPEG.
        self._proc = subprocess.Popen([
            'ros2',
            'bag',
            'record',
            '--storage',
            'mcap',
            '--storage-preset-profile',
            'zstd_fast',
            '--compression-queue-size',
            '10',
            '--compression-threads',
            '2',
            '--output',
            str(episode_dir),
            *(['--custom-data', *custom_data] if custom_data else []),
            '--topics',
            *topics,
        ])
        self._provenance = threading.Thread(target=self._write_provenance, daemon=True)
        self._provenance.start()

    def _write_provenance(self):
        for _ in range(150):  # the recorder creates the folder within a second or two
            if self._dir.exists():
                provenance('write', str(self._dir))
                return
            time.sleep(0.2)

    def _terminate(self):
        """SIGTERM with 5 s timeout, then SIGKILL."""
        self._proc.terminate()
        try:
            self._proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self._proc.kill()
            self._proc.wait()

    def stop(self):
        self._terminate()

    def discard(self):
        """Stop recording (if still running) and delete the bag directory asynchronously."""
        self._terminate()
        with open(self._dir.parent / 'discarded.log', 'a') as log:
            log.write(f'{time.time():.0f} {self._dir.name}\n')
        target = self._dir
        trash = self._dir.with_name(f'.discarding_{self._dir.name}_{time.monotonic_ns()}')
        if target.exists():
            try:
                target.rename(trash)
                target = trash
            except OSError:
                pass

        def _cleanup(prov=self._provenance, path=target):
            prov.join(timeout=40)
            if path.exists():
                shutil.rmtree(path, ignore_errors=True)

        threading.Thread(target=_cleanup, daemon=True).start()

    def frames(self, image_topic: str | None) -> int | None:
        """Messages recorded on image_topic, from the stopped bag's metadata; None if unknown."""
        import yaml

        try:
            info = yaml.safe_load((self._dir / 'metadata.yaml').read_text())['rosbag2_bagfile_information']
        except (OSError, KeyError, TypeError, yaml.YAMLError):
            return None
        return next(
            (
                t['message_count']
                for t in info.get('topics_with_message_count', [])
                if t['topic_metadata']['name'] == image_topic
            ),
            None,
        )


def run_session(session_dir: Path, config: dict, topics: list[str], viz: bool) -> None:
    """Run an interactive session until Ctrl+C, recording one bag per episode.

    The active bag is always terminated on exit, even mid-episode, to
    prevent orphaned ros2 bag record processes from leaking memory.
    """
    trig = config['trigger']
    episode = _next_episode(session_dir)
    saved = 0
    images = config['topics'].get('images') or [{}]
    image_topic = images[0].get('topic')  # its message count is the episode's frame count
    if image_topic:
        image_topic = recording_topic(config, image_topic)
    start_evt, stop_evt, success_evt, discard_evt = (threading.Event() for _ in range(4))

    # The short form (commits, host, containers) is the same for the whole session: once, not per episode.
    custom_data = provenance('custom-data').split()
    if not custom_data:
        click.echo('Note: no provenance (source the BaxterSDK workspace): bags will not record what ran.')
    ros_started, trigger, screen = _setup(
        trig, config, start_evt, stop_evt, success_evt, discard_evt, viz, session_dir.name
    )
    trigger.start()
    tail = _stream_tail(config) if ros_started else None

    def folder():
        """Where the next episode goes: SESSION, or SESSION/rollouts in the live window's policy mode (a rollout,
        exported apart and trained on its corrected frames only)."""
        return session_dir / 'rollouts' if getattr(screen, 'mode', '').startswith('policy') else session_dir

    if screen is not None and hasattr(screen, 'mode'):
        screen.numbering = lambda: _next_episode(folder())  # the screen's number follows a mode change

    click.echo(f'Session: {session_dir}')
    click.echo('Press record to begin. Ctrl+C to end session.\n')
    episode = _next_episode(folder())
    if screen:
        screen.episode = episode
        screen.idle()
    _set_title(episode, 'idle')

    bag = None
    try:
        while True:
            # Clear stale signals from the previous episode before waiting.
            for e in (stop_evt, success_evt, discard_evt):
                e.clear()
            start_evt.wait()
            start_evt.clear()

            into = folder()
            into.mkdir(exist_ok=True)
            episode = _next_episode(into)  # rescan: episodes may have been removed or renumbered
            if screen:
                screen.episode = episode
                screen.recording()
            bag = EpisodeBag(into / f'episode_{episode:03d}', topics, custom_data)
            started = time.monotonic()
            _set_title(episode, 'recording')
            click.echo(f'[episode {episode:03d}] Recording. Press record again to stop.')

            stop_evt.wait()
            stopped_ns = time.time_ns()  # camera stamps are this clock
            # Only a save/discard made after stopping counts, not one pressed while recording.
            success_evt.clear()
            discard_evt.clear()
            length = time.monotonic() - started
            if screen:
                screen.decide(length)
            if tail is not None:  # frames captured before stop that a delayed stream has not published yet
                for topic in tail.wait_past(stopped_ns):
                    click.secho(
                        f'{topic} had not caught up {tail.limit:.0f} s after stop: its last frames are missing.',
                        fg='yellow',
                    )
            bag.stop()  # the episode ends at stop, not when it is saved or discarded
            if screen:
                screen.decide(length, bag.frames(image_topic))
                if hasattr(screen, 'review'):
                    screen.review(bag._dir)
            _set_title(episode, 'save or discard?')
            click.echo(f'[episode {episode:03d}] Stopped: save or discard.')

            while not success_evt.is_set() and not discard_evt.is_set():
                time.sleep(0.02)

            done = episode
            if success_evt.is_set():
                if screen:
                    screen.saving()
                _set_title(done, 'saving')
                bag = None
                saved += 1
                click.echo(f'[episode {done:03d}] Saved.\n')
            else:
                if screen:
                    screen.discarding()
                _set_title(done, 'discarding')
                bag.discard()
                bag = None
                click.echo(f'[episode {done:03d}] Discarded.\n')
            time.sleep(0.35)  # brief confirmation before returning to idle
            # Only a record press after the decision starts the next episode: drop one made while
            # deciding (or a button bounce), which would otherwise start recording at once.
            trigger.idle()
            start_evt.clear()
            episode = _next_episode(folder())
            if screen:
                screen.episode = episode
                screen.idle()
            _set_title(episode, 'idle')

    except KeyboardInterrupt:
        click.echo(f'\nSession ended: {saved} episode(s) saved, {episode} in {session_dir.name}.')
    finally:
        if bag is not None:
            bag.discard()
        if ros_started:
            import rclpy

            rclpy.shutdown()


def _stream_tail(config):
    """A StreamTail on its own spinning node for the config's capture-time image topics, or None without any."""
    if not any((i.get('export_time') or i.get('time')) == 'capture' for i in config['topics'].get('images', [])):
        return None
    import rclpy

    from recorder.tail import attach
    from recorder.trigger import _spin_node

    node = rclpy.create_node('rai_recorder_tail')
    tail = attach(node, config, lambda topic: recording_topic(config, topic))
    threading.Thread(target=_spin_node, args=(node,), daemon=True).start()
    return tail


def _warn_unpublished(topics, wait=3.0):
    """Name, in red, each camera topic to record that has no publisher after `wait` s of discovery: the
    recorder never makes images, so a camera or its source (the wrist cameras' correction node) not
    running would leave every episode without that camera."""
    import rclpy

    node = rclpy.create_node('rai_recorder_camera_check')
    try:
        deadline = time.monotonic() + wait
        missing = topics
        while missing and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
            missing = [topic for topic in topics if not node.count_publishers(topic)]
    finally:
        node.destroy_node()
    for topic in missing:
        click.secho(f'No publisher on {topic}: episodes will not have this camera.', fg='red', bold=True)
    return missing


def _setup(trig, config, start_evt, stop_evt, success_evt, discard_evt, viz, session=None):
    """Init trigger backend, ROS2 nodes, and optional viz. Returns (ros_started, trigger, screen)."""
    from recorder.trigger import KeyboardTrigger, RecorderTriggerNode, _spin_node

    cameras = [recording_topic(config, image['topic']) for image in config['topics'].get('images', [])]
    needs_ros = trig['type'] == 'digital_io' or viz or bool(cameras)
    if needs_ros:
        try:
            import rclpy
        except ImportError:
            raise RuntimeError('rclpy not found - source your ROS2 workspace first.')
        rclpy.init()

    if cameras:
        _warn_unpublished(cameras)

    def start_viz():
        from recorder.viz import init_rerun, make_viz_node

        init_rerun()
        threading.Thread(target=_spin_node, args=(make_viz_node(config),), daemon=True).start()

    if trig['type'] == 'keyboard':
        if viz:
            start_viz()
        return needs_ros, KeyboardTrigger(trig, start_evt, stop_evt, success_evt, discard_evt), None

    trigger = RecorderTriggerNode(trig, start_evt, stop_evt, success_evt, discard_evt)
    screen = None
    if trig.get('screen'):  # "session": drawn screens; true: the image screens in assets/
        from recorder.screen import BaxterScreen, SessionScreen

        screen = (SessionScreen if trig['screen'] == 'session' else BaxterScreen)(trigger.node, session)
    if viz:
        start_viz()
    return True, trigger, screen


def _next_episode(session_dir: Path) -> int:
    """One past the highest existing episode_NNN, so a reused session resumes after its last episode."""
    return 1 + max(
        (int(d.name.split('_')[-1]) for d in session_dir.glob('episode_*') if d.name.split('_')[-1].isdigit()),
        default=-1,
    )


def _set_title(episode: int, state: str) -> None:
    """Update the terminal window title with current episode and state."""
    click.echo(f'\033]0;RAI: Ep {episode:03d} | {state}\007', nl=False)
