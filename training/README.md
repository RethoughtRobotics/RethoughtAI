# Training

Trains a policy on a dataset made by [`adapter`](../src/adapter/). The trained model runs with [`inference`](../src/inference/).

## Recipes

```
training/run.py start training/base.yaml RUN [--set train.vision_encoder=dinov3 ...]   # from scratch
training/run.py start training/update.yaml RUN [--set extra.weight=4 ...]              # from a model, plus extra data
training/run.py start ... --smoke      # 20 steps on server.yaml's smoke block; nothing pushed, no record
training/run.py finish RUN             # copy the finished record into git
```

| File | Contents |
|---|---|
| `base.yaml`, `update.yaml` | recipe values, one comment each |
| `server.yaml` (gitignored, template `../server.example.yaml`) | `training` block: where runs go |
| `history/RUN/meta.json` | run record: resolved recipe, `train.py` command, code and dataset versions, server and job, final loss, models. Committed at start, completed by `finish`, uploaded next to each model on the Hub |

## Per-policy launcher

`train.py` launches the policies below. It runs in a checkout of rethought-lerobot (LeRobot fork) and its `.venv`.

```
training/
├── train.py                compose a run from YAML and launch it (print / run / tmux / queue)
├── pipeline.py             queue supervisor: GPU wait, retries, OOM/stall/NaN watchdog, upload
├── tmux_train.sh           run a command in a detached tmux session on one GPU, logged
├── upload_checkpoints.py   push checkpoints to a HF model repo (step-* branches + main)
├── defaults.yaml           shared settings: paths, HF/W&B accounts, validation, seed
├── datasets/               one YAML per dataset (repo id, episodes, optional eval_repo_id)
├── dit_sweep/              config.yaml for DiT with lerobot-train
└── <policy>/               act, smolvla, multi_task_dit, vita, groot, pi05
    ├── config.yaml         backend, steps, batch size, GPU memory, policy arguments
    ├── train.sh            training/<policy>/train.sh [train.py options]
    └── README.md           settings and measured cost
```

### Setup

```bash
git clone <rethought-lerobot> ~/rethought-lerobot && cd ~/rethought-lerobot && uv sync --locked --extra all
cd ~/RethoughtAI && uv sync
huggingface-cli login && wandb login
```

Set `lerobot_dir`, `output_root`, `hub_owner` and the W&B entity in `defaults.yaml`. The fork needs held-out validation
(`dataset.eval_split`, `eval_steps`) and PEFT `rank_pattern` (pi0.5). A dataset with `eval_repo_id` needs
`dataset.eval_repo_id` (rethought-lerobot branch `sweep-experiments`).

### Policies

One RTX 6000 Ada (48 GB), Baxter cup datasets:

| Policy | Backend | Batch | Steps | Speed | Peak memory | Wall clock |
|---|---|---|---|---|---|---|
| [ACT](act/) | task | 8 | 100k | 17 steps/s | small | ~2 h |
| [SmolVLA](smolvla/) | task | 64 | 30k | 2.8 steps/s | | ~3 h |
| [VITA](vita/) | task | 128 | 100k | 4.8 steps/s | | ~6 h |
| [Multi-Task DiT](multi_task_dit/) | task | 96 | 30k | 1.4 steps/s | ~39 GB | ~6 h |
| [GR00T N1.7](groot/) | lerobot | 64 | 20k | 1.38 s/step | 36 GB | ~8 h |
| [pi0.5 (LoRA)](pi05/) | lerobot | 32 | 60k | 8.4 s/step | 30.5 GB | ~6 days |

| Backend | Command | Policies | Episodes |
|---|---|---|---|
| `lerobot` | `lerobot-train` | GR00T, pi0.5, any LeRobot policy | selectable |
| `task` | `train` (`src/training`) | ACT, SmolVLA, Multi-Task DiT, VITA | all |

Both push to HF.

### Configure

Layers, later ones win (dicts merge, other values replace):

1. `defaults.yaml`
2. `datasets/<name>.yaml`, picked by the policy config or `--dataset <name>`
3. `<policy>/config.yaml`
4. `--set key=value` (dotted keys, values parsed as YAML)

Keys under `args:` are passed to the backend as flags: `--set args.policy.chunk_size=50` (lerobot),
`--set args.cameras=[observation.images.left]` (task).

Names: run `<name>_<short_name>`; output `<output_root>/<run>/`; log `<output_root>/logs/<run>.log`; HF repo
`<hub_owner>/<hub_name or name>_<short_name><hub_suffix>`; W&B project `rethoughtai-<wandb_name or name>`.

New dataset: `datasets/<name>.yaml` with `repo_id`, `short_name`, `episodes` (`null` for all). New policy:
`<policy>/config.yaml`, `train.sh`, `README.md`.

### Launch

Without `--mode`, `train.py` prints the command.

```bash
training/pi05/train.sh                                  # print the command
training/act/train.sh --mode run --gpu 0                # foreground
training/smolvla/train.sh --mode tmux --gpu 1           # tmux session <run>
uv run python training/train.py groot pi05 --mode queue --cron   # GR00T, then pi0.5
```

`--mode queue` writes `pipeline.json` to `<output_root>/pipeline_<date>_<policies>/` and starts `pipeline.py`, which
for each job:

1. waits for the previous job
2. runs `precheck` until it passes
3. waits for a GPU with `gpu_mem_mib` free
4. launches the job in tmux
5. watches the log for success, crash, OOM, stall (`stall_minutes`), NaN loss
6. after OOM, retries with the next `retry_batch_sizes` entry
7. uploads the `upload_steps` checkpoints

`--cron` adds a watchdog that restarts the supervisor. Alerts go to `alerts.log` and to W&B (`watchdog_wandb_project`).
One supervisor runs per pipeline directory.

To change a queued job:

```bash
S=<output_root>/pipeline_...;  touch $S/PAUSED;  kill $(cat $S/supervisor.pid);  tmux kill-session -t <run>
# edit $S/pipeline.json, move the old output dir away, delete $S/state.json, then:
rm $S/PAUSED     # cron restarts it within 10 min, or:
setsid nohup ~/rethought-lerobot/.venv/bin/python training/pipeline.py $S/pipeline.json >> $S/supervisor.out 2>&1 &
```

### Monitor

- W&B: `train/*` every `log_freq` steps, `eval/*` every `val.every` steps. The lerobot backend holds out the last 10%
  of episodes per task.
- Logs: `tail -f <output_root>/logs/<run>.log` or `tmux attach -t <run>`.
- Pipeline: `pipeline.log`, `alerts.log`, `state.json` in the pipeline directory.

### Checkpoints

Saved to `<output_root>/<run>/checkpoints/<step>/pretrained_model/` every `save_freq` steps; the final one is pushed
to HF (private). `upload_checkpoints.py` adds steps as `step-XXXXXX` branches and adds the repo to `hub_collection`:

```bash
~/rethought-lerobot/.venv/bin/python training/upload_checkpoints.py <output_root>/<run> <hub_repo> --only_steps 10000,20000
```

LoRA runs (pi0.5) save `adapter_model.safetensors` and the trained modules; loading one also loads `lerobot/pi05_base`.
