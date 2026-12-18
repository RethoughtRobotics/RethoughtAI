import re
from pathlib import Path

import click
import yaml

from recorder import __version__
from recorder.images import recording_topic
from recorder.session import make_session_dir, run_session


def resolve_config(path: str) -> Path:
    p = Path(path)
    if p.exists():
        return p
    fallback = Path('configs') / p.name
    if fallback.exists():
        return fallback
    raise click.BadParameter(f'Config not found: {path}')


def exclude_topics(config: dict, patterns: tuple[str, ...]) -> dict:
    """Drop configured topics matching any regex in patterns (e.g. 'right' for a left-arm task).
    `operator` topics are kept: VR controllers can drive the other side's arm."""

    def keep(topic):
        return not any(re.search(p, topic) for p in patterns)

    t = config['topics']
    t['images'] = [i for i in t['images'] if keep(i['topic'])]
    t['state'] = [s for s in t['state'] if keep(s['topic'])]
    t['extra'] = [e for e in t.get('extra', []) if keep(e)]
    return config


def all_topics(config: dict) -> list[str]:
    t = config['topics']
    image_topics = []
    for i in t['images']:
        for raw in (i['topic'], i.get('export_topic')):
            if raw:
                rec = recording_topic(config, raw)
                if rec not in image_topics:
                    image_topics.append(rec)
    return image_topics + [s['topic'] for s in t['state']] + t.get('extra', []) + t.get('operator', [])


@click.group()
@click.version_option(__version__)
def main():
    """RAI record_cli: collect robot demonstrations."""
    pass


@main.command()
@click.argument('config')
@click.option('--output', default='./recorder/data', show_default=True, help='Output directory')
@click.option('--no-viz', is_flag=True, help='Disable Rerun visualization')
@click.option(
    '--session',
    default=None,
    help='Session name: episodes go to <output>/<session>/ (reused if it exists). Default: session_<timestamp>',
)
@click.option(
    '--exclude',
    multiple=True,
    metavar='REGEX',
    help='Skip configured topics matching REGEX (repeatable), e.g. --exclude right',
)
def record(config, output, no_viz, session, exclude):
    """Start a recording session.

    \b
    Examples:
      record_cli record baxter.yaml
      record_cli record baxter.yaml --output ./my_recordings --no-viz
      record_cli record baxter.yaml --session CupInCube
      record_cli record baxter.yaml --session CupInCube --exclude right
    """
    config_path = resolve_config(config)
    cfg = exclude_topics(yaml.safe_load(config_path.read_text()), exclude)
    if exclude:
        click.echo(f'Excluding topics matching {list(exclude)}')
    session_dir = make_session_dir(output, config_path, session)
    run_session(session_dir, cfg, all_topics(cfg), viz=not no_viz)


@main.command()
@click.argument('config')
@click.option(
    '--exclude',
    multiple=True,
    metavar='REGEX',
    help='Skip configured topics matching REGEX (repeatable), e.g. --exclude right',
)
def view(config, exclude):
    """Stream the configured topics to Rerun without recording (beside another recorder, e.g. a rollout bag).

    \b
    Examples:
      record_cli view baxter.yaml
    """
    import rclpy

    from recorder.viz import init_rerun, make_viz_node

    cfg = exclude_topics(yaml.safe_load(resolve_config(config).read_text()), exclude)
    rclpy.init()
    init_rerun()
    try:
        rclpy.spin(make_viz_node(cfg))
    except KeyboardInterrupt:
        pass


@main.command()
@click.argument('bag', type=click.Path(exists=True, file_okay=False))
@click.argument('out', type=click.Path(dir_okay=False))
@click.option('--episode', type=int, default=None, help='Only this episode of a rollout bag (its start to its stop)')
@click.option('--arm', default='both', show_default=True, help='Whose /policy/<arm>/episode marks the episodes')
@click.option(
    '--match',
    type=click.Path(exists=True, dir_okay=False),
    default=None,
    help="Give the overhead camera this video's colours, e.g. a dataset's videos/observation.images.third_eye/.../file-000.mp4",
)
def video(bag, out, episode, arm, match):
    """A bag's cameras side by side (left wrist | overhead | right wrist, 480 px high, 30 fps) as one video.

    \b
    Examples:
      record_cli video data/rollouts/<rollout_bag> ~/Downloads/run.mp4 --episode 3
    """
    from recorder.video import render

    seconds, frames = render(bag, out, episode=episode, match=match, arm=arm)
    click.echo(f'{out}: {frames} frames, {seconds:.1f} s')
