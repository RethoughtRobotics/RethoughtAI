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
