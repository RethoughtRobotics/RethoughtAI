from pathlib import Path

import click
import yaml

from inference import __version__

MODEL_TOPIC = '/policy/model'
LOAD_TOPIC = '/policy/load'


def resolve_config(path: str) -> Path:
    p = Path(path)
    if p.exists():
        return p
    fallback = Path('configs') / p.name
    if fallback.exists():
        return fallback
    raise click.BadParameter(f'Config not found: {path}')


def resolve_arm(cfg: dict, arm: str | None = None) -> dict:
    """Resolve `inference` config for `arm` ('left', 'right', or 'both')."""
    selected = arm or cfg.get('arm', 'both')
    if selected not in ('left', 'right', 'both'):
        raise ValueError(f"inference.arm must be 'left', 'right', or 'both', got {selected!r}")
    out = dict(cfg)
    out['arm'] = selected
    if selected != cfg.get('arm'):
        out['chunk'] = f'/policy/{selected}/chunk'
        out['engage'] = f'/policy/{selected}/engage'
        out['engaged'] = f'/policy/{selected}/engaged'
        if isinstance(out.get('episodes'), dict):
            out['episodes'] = {**out['episodes'], 'topic': f'/policy/{selected}/episode'}
    return out


def configured_arms(cfg: dict) -> tuple[str, ...]:
    """Return tuple of active arm names for resolved `cfg['arm']`."""
    selected = cfg.get('arm', 'both')
    return ('left', 'right') if selected == 'both' else (selected,)


def policy_settings(cfg, model_cfg, label_lead=None):
    """Validate checkpoint layout against `cfg` and return its `inference.policies` settings."""
    from inference.policies import policy_layout

    cfg = resolve_arm(cfg)
    poses = policy_layout(model_cfg)
    arms = configured_arms(cfg)
    if poses.arms != arms:
        raise ValueError(
            f'checkpoint was trained for arms {poses.arms}, but config selects {arms}; '
            f'pass --arm {"both" if len(poses.arms) == 2 else poses.arms[0]} or set inference.arm'
        )
    if not set(arms) <= set(cfg.get('arms', {})):
        raise ValueError(f'missing inference.arms entries for {arms}')
    topics = ('tcp', 'target', 'trigger', 'cuff', 'home')
    for name in arms:
        if any(not cfg['arms'][name].get(key) for key in topics):
            raise ValueError(f'{name} arm needs {", ".join(topics)} topics')
    if len(arms) > 1:
        for key in ('tcp', 'target'):
            if cfg['arms']['left'][key] == cfg['arms']['right'][key]:
                raise ValueError(f'bimanual arms must have distinct {key} topics')
    if not all(cfg.get(key) for key in ('chunk', 'engage', 'engaged')):
        raise ValueError('runtime needs chunk, engage, and engaged topics')
    kind = model_cfg['type']
    if kind not in cfg.get('policies', {}):
        raise click.UsageError(
            f'no inference.policies.{kind} in the config (have: {", ".join(cfg.get("policies", {}))})'
        )
    settings = cfg['policies'][kind]
    if label_lead and settings['merge'].get('lead'):
        settings = {**settings, 'merge': {k: v for k, v in settings['merge'].items() if k != 'lead'}}
    return settings


def deploy_task(configured, tasks):
    """Return the task prompt to condition on, validating against the checkpoint's trained tasks."""
    if not tasks or configured in tasks:
        return configured or ''
    if len(tasks) == 1:
        return tasks[0]
    raise ValueError(f'task {configured!r} is not one the checkpoint was trained on: configure one of {list(tasks)}')


def spin(name, setup, on_exit=None):
    """Spin a ROS 2 node initialized by `setup(node)` until Ctrl+C."""
    import rclpy
    from rclpy.signals import SignalHandlerOptions

    rclpy.init(signal_handler_options=SignalHandlerOptions.ALL if on_exit is None else SignalHandlerOptions.NO)
    node = rclpy.create_node(name)
    setup(node)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if on_exit is not None:
            on_exit()
        node.destroy_node()
        rclpy.try_shutdown()


def served_name(model, revision=None):
    """Short display name for a checkpoint without machine-specific paths."""
    name = '/'.join(Path(model).parts[-2:])
    return f'{name}@{revision}' if revision else name


@click.group()
@click.version_option(__version__)
def main():
    """RAI Inference: deploy trained policies to ROS 2 robots."""


@main.command()
@click.argument('model')
@click.option('--config', default='baxter.yaml', show_default=True)
@click.option('--arm', default=None, type=click.Choice(['left', 'right', 'both']), help='Override inference.arm')
@click.option('--revision', default=None, help='Pinned Hub branch, tag or commit')
def check(model, config, arm, revision):
    """Check deployment compatibility without loading weights, starting ROS, or moving a robot."""
    from inference.policies import chunk_length, model_config, policy_layout, trained_lead, trained_tasks
    from inference.runtime import check_merge

    full = yaml.safe_load(resolve_config(config).read_text())
    cfg = resolve_arm(full['inference'], arm)
    model_cfg = model_config(model, revision)
    label_lead = trained_lead(model, revision)
    tasks = trained_tasks(model, revision)
    try:
        settings = policy_settings(cfg, model_cfg, label_lead)
        poses = policy_layout(model_cfg)
        task = deploy_task(cfg.get('task'), tasks)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    effective = {**model_cfg, **settings.get('overrides', {})}
    length, every = chunk_length(effective), settings.get('every', 1)
    horizon = min(length, int(settings['merge'].get('horizon') or length))
    if not 0 < every < horizon:
        raise click.ClickException(f'every ({every}) must be below the executable chunk length ({horizon})')
    configured = {c['key'] for c in full['topics']['images']}
    missing = {k for k in model_cfg['input_features'] if k.startswith('observation.images.')} - configured
    if missing:
        raise click.ClickException(f'Missing camera topics: {", ".join(sorted(missing))}')
    click.echo(
        f'Compatible: {model_cfg["type"]}, relative6d ({", ".join(poses.arms)}, '
        f'{"grippers" if poses.gripper else "pose-only"}); '
        f'{length} targets, predict every {every} frames, merge {settings["merge"]}; '
        + (
            f"no run-time lead: {label_lead}'s labels already lead"
            if label_lead
            else f'pose lead {settings["merge"].get("lead") or 0} s'
        )
        + f', gripper lead {settings["merge"].get("gripper_lead") or 0} s; task {task!r}'
        + ('' if tasks else " (configured: the training dataset's tasks are unreadable)")
    )
    warning = check_merge(settings['merge'], length, every, cfg['fps'])
    if warning:
        click.echo(f'Warning: {warning}')


@main.command()
@click.argument('config')
@click.option('--model', required=True, help='LeRobot checkpoint: Hub repo (user/name) or local directory')
@click.option('--arm', default=None, type=click.Choice(['left', 'right', 'both']), help='Override inference.arm')
@click.option('--device', default='cuda', show_default=True)
@click.option('--revision', default=None, help='Hub branch, tag or commit of --model (e.g. step-005000)')
@click.option(
    '--replay',
    'episode',
    type=click.Path(exists=True, file_okay=False),
    default=None,
    help="Serve a recorded episode's chunks in place of the network",
)
@click.option('--no-gripper', is_flag=True, default=False, help='Zero out the gripper action')
def serve(config, model, arm, device, revision, episode, no_gripper):
    """Run a policy on the robot's topics, publishing action chunks for `run`."""
    full = yaml.safe_load(resolve_config(config).read_text())
    cfg = resolve_arm(full['inference'], arm)

    from inference.policies import LeRobotPolicy, ReplayPolicy, chunk_length, model_config, trained_lead, trained_tasks
    from inference.runtime import check_merge

    model_cfg = model_config(model, revision)
    settings = policy_settings(cfg, model_cfg, trained_lead(model, revision))
    task = deploy_task(cfg.get('task'), trained_tasks(model, revision))
    if episode:
        arms = configured_arms(cfg)
        policy = ReplayPolicy(episode, arms, cfg['fps'], chunk_length({**model_cfg, **settings.get('overrides', {})}))
        start = {a: [round(float(v), 3) for v in p] for a, p in policy.start.items()}
        click.echo(
            f'Replaying {episode}: {len(policy)} steps ({len(policy) / cfg["fps"]:.1f} s), starting with TCPs '
            f'at {start} m (base); scripts/start runs it once arms are within '
            f'{policy.START_RADIUS * 100:.0f} cm'
        )
    else:

        def build(path, rev=revision):
            built = LeRobotPolicy(path, device, task, rev, settings.get('overrides'))
            built._zero_gripper = no_gripper
            return built

        policy = build(model)

    check_merge(settings['merge'], policy.chunk_size, settings.get('every', 1))
    click.echo(
        f'Serving {model} ({policy.type}, arms={policy.arms}, chunks of {policy.chunk_size}) '
        f'on {device}: every {settings.get("every", 1)} step(s), task {task!r}, chunks on {cfg["chunk"]}'
    )

    from rclpy.qos import DurabilityPolicy, QoSProfile
    from std_msgs.msg import String

    from inference.policy_node import PolicyNode, RecordingLight

    lights, servers, names = [], [], []

    def setup(node):
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        names.append(node.create_publisher(String, MODEL_TOPIC, latched))
        names[0].publish(String(data=served_name(model, revision)))
        if not episode:
            from inference.swap import Swap

            Swap(
                node,
                LOAD_TOPIC,
                lambda path: build(path, None),
                servers,
                lambda path: names[0].publish(String(data=served_name(path))),
            )
        servers.append(
            PolicyNode(
                node,
                cfg,
                full['topics']['images'],
                policy,
                settings.get('every', 1),
                settings.get('inpaint', False),
            )
        )
        if full.get('trigger', {}).get('light'):
            lights.append(RecordingLight(node, full['trigger']['light']))

    def shutdown():
        for server in servers:
            server.close()
        for light in lights:
            light.off()

    spin('policy_server', setup, on_exit=shutdown)


@main.command()
@click.argument('config')
@click.option('--model', required=True, help="Execute this checkpoint's chunks from `serve` (its merge settings)")
@click.option(
    '--start-at',
    type=click.Path(exists=True, file_okay=False),
    help="First move to this recorded episode's start pose (shadow rollout)",
)
@click.option(
    '--player',
    default=None,
    help='With --start-at: paused `ros2 bag play` node (e.g. /rosbag2_player) to seek and resume once at start',
)
@click.option('--arm', default=None, type=click.Choice(['left', 'right', 'both']), help='Override inference.arm')
@click.option('--revision', default=None, help='Hub branch, tag or commit of --model (e.g. step-005000)')
def run(config, model, start_at, player, arm, revision):
    """Execute action chunks from `serve` on the robot through `baxter_teleop`."""
    if player and not start_at:
        raise click.UsageError('--player needs --start-at')
    cfg = resolve_arm(yaml.safe_load(resolve_config(config).read_text())['inference'], arm)

    from inference.policies import chunk_length, model_config, policy_layout, trained_lead
    from inference.runtime import Runtime, check_merge

    model_cfg = model_config(model, revision)
    poses = policy_layout(model_cfg)
    settings = policy_settings(cfg, model_cfg, trained_lead(model, revision))
    effective = {**model_cfg, **settings.get('overrides', {})}
    warning = check_merge(settings['merge'], chunk_length(effective), settings.get('every', 1), cfg['fps'])
    if warning:
        click.echo(f'Warning: {warning}')
    cfg = {**cfg, 'chunk_size': chunk_length(effective)}
    start, first = None, None
    if start_at:
        from adapter.labels import load_measured

        recorded = load_measured(start_at, configured_arms(cfg), cfg['fps'])
        start = {a: (r.tcp_p[0], r.tcp_q[0]) for a, r in recorded.items()}
        first = min(int(r.t[0]) for r in recorded.values())
        click.echo(
            f'Shadow rollout of {start_at}: moving to its start pose '
            + ', '.join(f'{a} {p.round(3).tolist()}' for a, (p, _) in start.items())
            + ' m (base) first'
            + (f', then playing {player}' if player else '')
        )
    click.echo(
        f'Executing {model_cfg["type"]} chunks from {cfg["chunk"]}, merge {settings["merge"]}. Engage with '
        f'the deadman or `ros2 service call {cfg["engage"]} std_srvs/srv/SetBool "{{data: true}}"`.'
    )

    def setup(node):
        on_start = start_player(node, player, first) if player else None
        Runtime(node, cfg, merge=settings['merge'], start=start, on_start=on_start, grippers=poses.gripper)

    spin('policy_runtime', setup)


def start_player(node, player, t_ns):
    """Return `on_start` callback that seeks and resumes a paused `ros2 bag play` node."""
    from rclpy.time import Time
    from rosbag2_interfaces.srv import Resume, Seek

    seek = node.create_client(Seek, f'{player}/seek')
    resume = node.create_client(Resume, f'{player}/resume')

    def go():
        if not (seek.service_is_ready() and resume.service_is_ready()):
            node.get_logger().error(f'{player} has no seek/resume services: is `ros2 bag play --start-paused` running?')
            return
        future = seek.call_async(Seek.Request(time=Time(nanoseconds=t_ns).to_msg()))
        future.add_done_callback(lambda _: resume.call_async(Resume.Request()))
        node.get_logger().info(f"Playing the episode's cameras from {player}")

    return go
