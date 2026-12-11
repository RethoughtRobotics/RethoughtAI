# RunPod runs of 2026-12-09

The scripts that trained the 2026-12-09 sweep correction rounds and the Pepsi box base, as run on the pod (H200,
`runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`, a network volume at /workspace holding the Python 3.12
environment `venv312`, `HF_HOME=/workspace/hf` with DINOv3, datasets and outputs; `HF_TOKEN` from a RunPod secret).
Each script downloads its data and starting weights from the Hub and trains with rethought_lerobot
`tasks/cup_to_container/train.py` at efdb34b (`--corrections_share_episodes`).

| Script | Models (andnetdeboer/...) |
|---|---|
| round2.sh, round2_queue.sh | multitaskdit_SweepCubesKin151_wristaug_r2lift10_replay{90,75,50}_1500_s0(_d1650): 10 lift corrections, 1,500 steps from round 1's 12k weights, replay 90/75/50% |
| round3.sh | multitaskdit_SweepCubesKin151_wristaug_r3trash40_replay75_15700_s0(_d17270, _d5500, _d11000): 40 trash demos at 25% (10 passes) from replay 90's weights; the d5500/d11000 branches by --decay_from |
| pepsi.sh | the Pepsi box from scratch (the sweep base's recipe, 1k warmup); died at step 5000 when the volume quota filled |
| pepsi_cont.sh, pepsi_cont_push.py, relaunch_cont.sh | multitaskdit_Move_The_Pepsi_Box_wsd1e4lin_dinov3abc_wristaug_vlr01_30k_s0_from5k(_d6000, _d30000): continued from pepsi.sh's step 5000 weights |

Mixing rule (round 2 on): the new data gets a share by passes, passes = share x steps x 96 / frames; all earlier data
is replayed once per pass. Models are pushed from the pod as each is saved, and checked against the local file size.

Evening runs:

| Script | Models (andnetdeboer/...) |
|---|---|
| round4.sh, round4_push.py, launch4.sh | multitaskdit_SweepCubesKin151_wristaug_r4corr16_replay90_6000_s0(_d6600): 16 corrections at 10% (10 passes) from round 3's 10k weights |
| pepsi_grip.sh, pepsi_grip_push.py, launch_grip.sh | multitaskdit_Move_The_Pepsi_Box_gripper(_trim)_wsd1e4lin_dinov3abc_wristaug_vlr01_20k_s0(_d11000, _d22000): the crate with both grippers from scratch; the _trim run on the re-exported dataset with the still starts cut (the pod's copy renamed its R and dataset, as the commit says) |
| crate.sh, crate_push.py, crate_queue.sh | multitaskdit_MoveCrate_r1corr19_replay75_5500_s0 and _replay90_13900_s0: the crate's 19 corrections, 10 passes, fast (25%) and slow (10%) |
| crate_r2.sh, crate_r2_push.py, crate_r2_launch.sh | multitaskdit_MoveCrate_r2corr9_replay75_p10_s0 (and its decayed _d<step>): round 2 from round 1 fast's stable weights, 9 new corrections, --replay 0.75 --passes 10 (rethought_lerobot d48202a3) |
| crate_r2b.sh, crate_r2b_push.py, crate_r2b_launch.sh | multitaskdit_MoveCrate_r2corr9_replay90_p10_s0 (and its decayed _d<step>): round 2 at --replay 0.9 --passes 10, after 0.75 made the approach worse on the robot (rethought_lerobot d48202a3) |
| crate_r3.sh, crate_r3_push.py, crate_r3_launch.sh | multitaskdit_MoveCrate_r3corr7_replay90_p10_s0 (and its decayed _d<step>): round 3 from round 2b's stable weights, 7 new corrections (episodes 28-34 of MoveCrateCorrections_r1r2r3), --replay 0.9 --passes 10 (rethought_lerobot d48202a3) |
| crate_chain.sh, crate_chain_push.py, crate_chain_launch.sh | multitaskdit_MoveCrate_rule_r{2corr9,3corr7,4corr9}_replay90_p10_s0 (and decayed _d<step>): rounds 2 to 4 retrained by one rule (10% new, 10 passes) on round 1 slow, each from the previous stable weights, with the merged dataset ending at that round (r1r2, r1r2r3, r1r2r3r4) |

Training time per model (from the log's `Schedule:` line, training starting, to the checkpoint's save; pod startup,
downloads and pushes not included). Each model also carries it on the Hub as training.json, written by the trainer
from rethought_ai 8bcce28 on and backfilled for these by backfill_training_json.py:

| Run | Steps | Minutes |
|---|---|---|
| crate r1 fast, replay 75% (_d6050) | 5,500 (6,050) | 24.2 (26.5) |
| crate r1 slow, replay 90% (_d15290) | 13,900 (15,290) | 58.4 (64.1) |
| crate r2, replay 75%, 10 passes (_d1690) | 1,536 (1,690) | 8.1 (8.8) |
| crate r2b, replay 90%, 10 passes (_d4055) | 3,686 (4,055) | 16.6 (18.2) |
| crate r3, replay 90%, 10 passes (_d2090) | 1,900 (2,090) | 9.7 (10.5) |
| Pepsi gripper base 20k (_d11000, _d22000) | 20,000 (11,000, 22,000) | 88.4 (46.6, 96.5) |
| Pepsi gripper trim base 20k (_d11000, _d22000) | 20,000 (11,000, 22,000) | 88.6 (46.8, 96.8) |
| sweep round 3, trash 40 (_d17270) | 15,700 (17,270) | 63.4 (69.7) |
| sweep round 4, 16 corrections (_d6600) | 6,000 (6,600) | 26.3 (28.7) |
