"""A policy on the arm: the policy server and the runtime, which waits for `scripts/start`.

  ros2 launch launch/policy.launch.py model:=models/multi_task_dit_task/step-050000
  ros2 launch launch/policy.launch.py model:=... episode:=recorder/data/task/episode_004
  ros2 launch launch/policy.launch.py model:=... config:=configs/baxter_bimanual.yaml replay:=data/bags/<demo>

With `episode` (a shadow rollout), the policy watches that episode's recorded cameras: the arm
first moves to the episode's start pose, then the bag plays from its first step.
With `replay` (a two-arm config), a kinesthetic recording is served in the network's place, as
`model` would run (inference serve --replay).
Bring the arm and teleop up first (BaxterSDK: ros2 launch baxter_bringup robot.launch.py mode:=policy).
"""

from pathlib import Path

import yaml

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction, SetEnvironmentVariable
from launch.substitutions import EnvironmentVariable, LaunchConfiguration


def processes(context):
    model, episode, config, device, revision, replay, serve, no_gripper = (
        LaunchConfiguration(n).perform(context)
        for n in (
            'model',
            'episode',
            'config',
            'device',
            'revision',
            'replay',
            'serve',
            'no_gripper',
        )
    )
    rev = ['--revision', revision] if revision else []
    shadow = ['--start-at', episode, '--player', '/rosbag2_player'] if episode else []
    recording = ['--replay', replay] if replay else []
    gripper = ['--no-gripper'] if no_gripper == 'true' else []
    actions = [
        # Respawned if it dies (e.g. it exits on a lost GPU context, bimanual_policy_node.device_lost):
        # the runtime holds the arm and resumes on the new server's chunks.
        ExecuteProcess(
            cmd=[
                *('uv', 'run', 'inference', 'serve', config, '--model', model, '--device', device),
                *rev,
                *recording,
                *gripper,
            ],
            name='serve',
            output='screen',
            respawn=True,
            respawn_delay=1.0,
        ),
        ExecuteProcess(
            cmd=['uv', 'run', 'inference', 'run', config, '--model', model, *shadow, *rev], name='run', output='screen'
        ),
    ]
    if serve == 'false':  # on a GPU machine (scripts/server)
        actions.pop(0)
    if episode:
        cameras = [c['topic'] for c in yaml.safe_load(Path(config).read_text())['topics']['images']]
        # A camera the bag holds only compressed (a robot rollout's wrist cameras) plays as recorded and is
        # republished raw on the topic the policy reads (image_transport's compressed decoder).
        recorded = {t['topic_metadata']['name'] for t in bag_topics(episode)}
        played = []
        for topic in cameras:
            if topic in recorded or f'{topic}/compressed' not in recorded:
                played.append(topic)
                continue
            played.append(f'{topic}/compressed')
            actions.append(
                ExecuteProcess(
                    cmd=[
                        *('ros2', 'run', 'image_transport', 'republish', '--ros-args'),
                        *('-p', 'in_transport:=compressed', '-p', 'out_transport:=raw'),
                        *('-r', f'in/compressed:={topic}/compressed', '-r', f'out:={topic}'),
                    ],
                    name='decompress',
                    output='screen',
                )
            )
        actions.append(
            ExecuteProcess(
                cmd=['ros2', 'bag', 'play', episode, '--start-paused', '--topics', *played],
                name='cameras',
                output='screen',
            )
        )
    return actions


def bag_topics(bag):
    """The topics in a bag directory's metadata.yaml."""
    return yaml.safe_load((Path(bag) / 'metadata.yaml').read_text())['rosbag2_bagfile_information'][
        'topics_with_message_count'
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('model', description='LeRobot checkpoint: Hub repo or local directory'),
        DeclareLaunchArgument('episode', default_value='', description='recorded episode to shadow (bag directory)'),
        DeclareLaunchArgument('config', default_value='configs/baxter.yaml'),
        DeclareLaunchArgument(
            'replay', default_value='', description='two-arm kinesthetic recording served in place of the network'
        ),
        DeclareLaunchArgument('device', default_value='cuda'),
        DeclareLaunchArgument('serve', default_value='true', description='false: chunks come from scripts/server'),
        DeclareLaunchArgument('revision', default_value='', description='Hub branch/tag/commit of the model'),
        DeclareLaunchArgument('no_gripper', default_value='false', description='zero out the gripper action'),
        # the robot stack's middleware, unless the shell sets one
        SetEnvironmentVariable(
            'RMW_IMPLEMENTATION', EnvironmentVariable('RMW_IMPLEMENTATION', default_value='rmw_zenoh_cpp')
        ),
        SetEnvironmentVariable('PYTHONUNBUFFERED', '1'),  # logs as they happen, not at exit
        OpaqueFunction(function=processes),
    ])
