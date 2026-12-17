# Live training: design plan

Status: proposal (2026-12-17), not built. Replaces the live path inside `src/training/training/train.py`
(`live_rounds`, `demo_set`, the `--live_*` flags) with a small set of objects, each with one job, each tested.

## What Stanford's Live Imitation does well (github.com/Aneeshers/live-imitation, read at 4352f4c)

- **One server, swappable algorithms.** `learner/server.py` owns transport, the episode ledger, normalization and
  checkpoints. A method is a class with a fixed interface (`add`, `infer`, `train_block`, `state`/`restore`), and
  `live_imitation.py`, `idql.py` and `residual.py` all plug into the same server (strategy pattern).
- **Shapes come from the robot, not a dataset.** The robot's hello (rate, chunk, dim, image shape, bounds) is
  stored once as `spec.json`, and the model is built and compiled from it. A run that changes robot settings is
  refused.
- **Data is a table of decoded rows in RAM** (`learner/data.py` `Rows`): one row per human step (image, state,
  action chunk, valid mask), appended per episode, sampled uniformly. No video decoding in the training loop.
- **Chunks stop at the hand-back** (`episode.action_windows`): the valid mask is 0 after the operator's segment
  ends, so the policy never learns its own actions.
- **Normalization from the first N successful demos**, with a std floor so a joint that barely moved in early demos
  does not blow up later.
- **An append-only ledger** (`episodes.jsonl`): every episode, its outcome and human share, in arrival order.

What we keep from our own system, deliberately different from theirs: decay branches as the only deployed models
(robot-tested), the pass quota with replay (QuotaSampler), pretrained DINOv3, a remote trainer, and the correction
bank across sessions.

## Components

Each is a class with a narrow interface, constructed from its own config, tested on its own.

| Component | Job | Interface | Replaces |
|---|---|---|---|
| `RobotSpec` | cameras and sizes, state dim, action dim, chunk, rate | dataclass; `.features()` gives LeRobot `input_features`/`output_features`; `.example_batch(n)` gives zeros for compiling | the Pepsi template dataset |
| `EpisodeLedger` | append-only record of episodes: name, content hash, frames, human frames, outcome | `add(path) -> Entry`, `entries()`, persisted as `episodes.jsonl` | scanning `live/episodes`, the `dataset` field in `meta.json` |
| `FrameTable` (optional) | decoded training rows in host RAM at the encoder's size (uint8), with action chunks and a valid mask | `add(episode) -> row indices`, `gather(indices) -> batch` | DataLoader video decoding per sample |
| `Sampler` | which rows go in each batch | `add(rows, passes)`, `next_batch() -> indices`, `state_dict()`; `QuotaSampler` (ours) and `UniformSampler` (theirs) both implement it | unchanged, behind the interface |
| `Normalizer` | stats from the first N human episodes, std floor | `fit(episodes)`, `to_json()` | `restat`, `--live_stats` |
| `Learner` | policy, optimizer, schedule; one block of steps | `train_block(sampler, table) -> metrics`, `state()`/`restore()` | the loop in `live_rounds` |
| `Publisher` | turns the trunk into a deployable model | `publish(learner) -> model dir`; `DecayPublisher` (ours) | the decay block in `live_rounds` |
| `LiveTrainer` | composes the above: watch the ledger, train, publish, checkpoint, report status | `run()` | `live_rounds` |
| `LiveConfig` | everything a live run reads, nothing else | strict dataclass: unknown or unused keys are errors | `--live_*` flags, `fast.yaml` + `trainer_set` |

## The run record

A live run directory holds `spec.json`, `norm.json`, `config.json` (the resolved `LiveConfig`), `episodes.jsonl`
(what it actually trained on, with hashes) and `models/N`. No dataset name, no step count.

## Order of work

One component per branch, each measured or tested before the next. Training keeps running between steps.

1. `FrameTable` is not needed for speed: with 12 DataLoader workers the loader waits 0.2 ms a step (torch.profiler,
   2026-12-17), and the step is GPU-bound (94 of 105 ms). It stays in the design only if the component split wants
   it; build it last, or not at all.
2. `RobotSpec` and compiling from it: drops the template dataset.
3. `EpisodeLedger` and `Normalizer`: the honest record.
4. `Sampler` interface around QuotaSampler (no behaviour change; existing tests pass).
5. `Learner` + `DecayPublisher` + `LiveTrainer`, with `LiveConfig`; the old live path is deleted in the same change.

Tests per component: shapes and masks (`FrameTable`, chunks stop at the hand-back), sampler quotas, a ledger
round trip, `LiveConfig` rejecting an offline field, and one end-to-end run on a recorded session with a tiny
model on CPU.
