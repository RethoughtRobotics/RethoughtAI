#!/bin/bash
# Move-crate correction round 2b: round 2 at 90% replay (75% made the approach worse on the robot), from round 1
# fast's stable weights (multitaskdit_MoveCrate_r1corr19_replay75_5500_s0),
# the 9 new corrections (MoveCrateCorrections_round2, episodes 19-27 of the merged r1r2 set) with 90% of each batch
# replaying the 30 demos and round 1's corrections, 10 passes over the new data (--replay/--passes set the steps).
# Trainer: rethought_lerobot d48202a3 (ReplaySampler).
set -euo pipefail
export WANDB_MODE=offline
W=/workspace
export PATH=$W/venv312/bin:$PATH HF_HOME=$W/hf
F=$W/lerobot-d48202a
D=$W/datasets/Move_The_Pepsi_Box_gripper_measured_lead6_inpainted
C=$W/datasets/MoveCrateCorrections_r1r2_measured_lead6_inpainted
INIT=$(python - <<PY
from huggingface_hub import snapshot_download
snapshot_download('andnetdeboer/Move_The_Pepsi_Box_gripper_measured_lead6_inpainted', repo_type='dataset', local_dir='$D', max_workers=16)
snapshot_download('andnetdeboer/MoveCrateCorrections_r1r2_measured_lead6_inpainted', repo_type='dataset', local_dir='$C', max_workers=16)
print(snapshot_download('andnetdeboer/multitaskdit_MoveCrate_r1corr19_replay75_5500_s0'))
PY
)
R=multitaskdit_MoveCrate_r2corr9_replay90_p10_s0
echo "run $R init $INIT"
cd $F/tasks/cup_to_container
python train.py --dataset_repo_id andnetdeboer/Move_The_Pepsi_Box_gripper_measured_lead6_inpainted --dataset_dir $D \
  --corrections_repo_id andnetdeboer/MoveCrateCorrections_r1r2_measured_lead6_inpainted --corrections_dir $C \
  --corrections_interventions_only --corrections_share_episodes 19 20 21 22 23 24 25 26 27 --replay 0.9 --passes 10 \
  --init_from "$INIT" --policy_type multi_task_dit --actions raw --augment abc \
  --augment_geometric observation.images.third_eye observation.images.left observation.images.right \
  --warmup_steps 250 --lr 0.0003 --batch_size 96 --seed 0 --save_freq 100000 --val_freq 500 \
  --log_freq 100 --num_workers 10 --schedule wsd --decay_frac 0.1 --decay_shape linear \
  --vision_lr_multiplier 0.1 --video_backend torchcodec --output_dir /root/outputs/$R \
  --wandb_project rethoughtai-dit-measured --wandb_name $R --no_ckpt_push --compile
