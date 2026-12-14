<div align="center">

# RethoughtAI

Record, adapt and run robot learning policies on ROS 2.

<a href="https://andnet-deboer.github.io/assets/images/projects/bringbackbaxter/overview-web.mp4"><img src="assets/overview.jpg" alt="Project overview video: teaching Baxter by hand, live inpainting, policy rollouts and corrections" width="100%" /></a>

<sub>Click to watch the project overview video, or read the <a href="https://andnet-deboer.github.io/projects/baxter-continual-learning/">project page</a>.</sub>

</div>

RethoughtAI records teleoperated demonstrations to MCAP, converts them to [LeRobot](https://github.com/huggingface/lerobot) v3 datasets, trains policies (ACT, SmolVLA, VITA, Multi-Task DiT, GR00T, pi0.5) and runs them back on the robot. It is built for Baxter with [baxter_sdk](https://github.com/RethoughtRobotics/BaxterSDK) and also has configs for Sawyer and any ROS 2 robot.

## Install

Requires [uv](https://docs.astral.sh/uv/) and ROS 2.

```bash
git clone https://github.com/RethoughtRobotics/RethoughtAI.git
cd RethoughtAI
uv sync
```

## Pipeline

### 1. Record

```bash
uv run record record configs/baxter.yaml --session CupToContainer
```

Episodes are started and saved with the robot's buttons (Baxter) or the keyboard (`configs/generic.yaml`). See [src/recorder](src/recorder/README.md).

### 2. Adapt

```bash
uv run adapt lerobot recorder/data/CupToContainer --repo-id <user>/CupToContainer \
    --task "Pick up the blue cup and place it in the red container"
uv run adapt push datasets/CupToContainer --repo-id <user>/CupToContainer
```

See [src/adapter](src/adapter/README.md).

### 3. Train

```bash
training/run.py start training/base.yaml RUN
```

See [training](training/README.md).

### 4. Run

Start the teleop in `baxter_sdk` first, then the policy here:

```bash
../baxter_sdk/scripts/run_teleop.sh --left --policy
scripts/run_inference --model <user>/<model>
scripts/start
```

`scripts/stop` holds the arm and `scripts/home` sends it home. For two arms, use `run_teleop.sh --both --policy` and pass `--config configs/baxter_bimanual.yaml`.

## Configs

| Robot | Config |
|---|---|
| Baxter, one arm | [configs/baxter.yaml](configs/baxter.yaml) |
| Baxter, two arms | [configs/baxter_bimanual.yaml](configs/baxter_bimanual.yaml) |
| Sawyer | [configs/sawyer.yaml](configs/sawyer.yaml) |
| Any ROS 2 robot | [configs/generic.yaml](configs/generic.yaml) |

## License

See [LICENSE](LICENSE).
