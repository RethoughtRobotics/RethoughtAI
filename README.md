<div align="center">

# RethoughtAI

Record demonstrations, export LeRobot v3 datasets, train policies (offline or live continual correction), and deploy them on ROS 2 robots.

<a href="https://andnet-deboer.github.io/assets/images/projects/bringbackbaxter/overview-web.mp4"><img src="assets/overview.jpg" alt="Project overview video: teaching Baxter by hand, live inpainting, policy rollouts and corrections" width="100%" /></a>

<sub>Click to watch the project overview video, or read the <a href="https://andnet-deboer.github.io/projects/baxter-continual-learning/">project page</a>.</sub>

</div>

RethoughtAI records teleoperated and hand-guided demonstrations to MCAP, converts them to [LeRobot](https://github.com/huggingface/lerobot) v3 datasets, trains **Multi-Task DiT** and **SmolVLA** policies with unified **relative 6D** actions (single-arm `left`/`right` or bimanual `both`), and deploys them on ROS 2 robots with [BaxterSDK](https://github.com/RethoughtRobotics/BaxterSDK) or [SawyerSDK](https://github.com/RethoughtRobotics/SawyerSDK).

## Install

Requires [uv](https://docs.astral.sh/uv/) and ROS 2 (Jazzy, Kilted, or Lyrical).

```bash
git clone https://github.com/RethoughtRobotics/RethoughtAI.git
cd RethoughtAI
uv sync
```

For remote GPU serving or training, copy [server.example.yaml](server.example.yaml) to `server.yaml` (gitignored) and set your GPU host.

## Pipeline

### 1. Start Live Inpainting (optional, before recording)

If you want operator/object removal on the overhead camera (`export_topic` in `configs/baxter.yaml`), start [ros2_inpaint](https://github.com/RethoughtRobotics/ros2_inpaint) before recording demonstrations:

```bash
cd ../ros2_inpaint
scripts/run_inpaint /cameras/third_eye/color/image_raw/compressed            # local GPU
scripts/run_inpaint /cameras/third_eye/color/image_raw/compressed --server   # remote GPU (cp server.example.yaml server.yaml)
```

### 2. Record

```bash
uv run record record configs/baxter.yaml --session MyTask
```

Episodes are started, stopped, saved, or discarded using the VR thumbstick or robot buttons. See [src/recorder](src/recorder/README.md).

### 3. Adapt (Export to LeRobot v3 and Push to Hugging Face)

Export a recorded session to a LeRobot v3 dataset:

```bash
uv run adapt lerobot recorder/data/MyTask \
    --config configs/baxter.yaml \
    --labels measured --lead 6 --gripper \
    --repo-id <user>/MyTask \
    --task "<task description>"
```

Push the exported dataset to Hugging Face Hub (one-time login with `uv run hf auth login`; `adapt push` uses resumable `hf upload-large-folder` and tags the commit with the LeRobot format version so `LeRobotDataset` can load it directly):

```bash
uv run hf auth login
uv run adapt push datasets/MyTask --repo-id <user>/MyTask            # private by default
uv run adapt push datasets/MyTask --repo-id <user>/MyTask --public   # public dataset
```

Datasets exported during `scripts/live_train` live in `recorder/data/datasets/<Session>_measured_lead6_inpainted` (and `..._rollouts_measured_lead6_inpainted`) and can be pushed the same way:

```bash
uv run adapt push recorder/data/datasets/MyTask_measured_lead6_inpainted --repo-id <user>/MyTask
```

Download a dataset back from the Hub:

```bash
uv run hf download <user>/MyTask --repo-type dataset --local-dir datasets/MyTask
```

`configs/baxter.yaml` defines raw camera topics for low-latency inference and optional `export_topic` / `export_time: capture` topics for inpainted training frames. See [src/adapter](src/adapter/README.md).

### 4. Train (Offline or Live)

```bash
# Offline training (from scratch, or fine-tune with --set init_from=... --set extra.dataset=...)
training/run.py start training/offline.yaml RUN --set dataset=<user>/MyTask --set revision=<commit>
training/run.py finish RUN

# Live continual-correction training
scripts/live_train
```

Every run writes its immutable trace to `training/history/<run>/meta.json`. See [training/README.md](training/README.md).

### 5. Deploy

Start Baxter in policy mode via `baxter_bringup`, then launch the policy server and runtime:

```bash
ros2 launch baxter_bringup robot.launch.py mode:=policy arm:=both
scripts/run_inference --model <user>/<model>
scripts/start
```

`scripts/stop` holds the arms and `scripts/home` sends them home. Set `inference.arm` in `configs/baxter.yaml` to `both` (default), `left`, or `right` (or pass `--arm left|right|both` to `inference`).

## Configuration

| File | Purpose |
|---|---|
| [configs/baxter.yaml](configs/baxter.yaml) | Single-source robot config (`arm: both` default, or `left` / `right`; raw + `export_topic` cameras; policy presets) |
| [training/offline.yaml](training/offline.yaml) | Offline training recipe (from scratch or fine-tuning) |
| [training/live.yaml](training/live.yaml) | Live continual-correction training defaults |
| [server.example.yaml](server.example.yaml) | Remote GPU serving and training host template (`server.yaml` gitignored) |

## Ecosystem

- [BaxterSDK](https://github.com/RethoughtRobotics/BaxterSDK) and [baxter-zenoh](https://github.com/RethoughtRobotics/baxter-zenoh)
- [SawyerSDK](https://github.com/RethoughtRobotics/SawyerSDK) and [sawyer_zenoh](https://github.com/RethoughtRobotics/sawyer_zenoh)
- [ros2_inpaint](https://github.com/RethoughtRobotics/ros2_inpaint) for real-time operator/object removal on overhead camera streams

## License

See [LICENSE](LICENSE).
