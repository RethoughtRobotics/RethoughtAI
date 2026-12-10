#!/bin/bash
# Move-crate correction round 3: from round 2b's stable weights (multitaskdit_MoveCrate_r2corr9_replay90_p10_s0),
# the 7 round 3 corrections (MoveCrateCorrections_round3, episodes 28-34 of the merged r1r2r3 set) with 90% of each
# batch replaying the 30 demos and rounds 1 and 2, 10 passes over the new data (--replay/--passes set the steps).
# Trainer: rethought_lerobot d48202a3 (ReplaySampler), as rounds 2 and 2b.
set -euo pipefail
export WANDB_MODE=offline
W=/workspace
export PATH=$W/venv312/bin:$PATH HF_HOME=$W/hf
F=$W/lerobot-d48202a
D=$W/datasets/Move_The_Pepsi_Box_gripper_measured_lead6_inpainted
C=$W/datasets/MoveCrateCorrections_r1r2r3_measured_lead6_inpainted
INIT=$(python - <<PY
from huggingface_hub import snapshot_download
snapshot_download('andnetdeboer/Move_The_Pepsi_Box_gripper_measured_lead6_inpainted', repo_type='dataset', local_dir='$D', max_workers=16)
snapshot_download('andnetdeboer/MoveCrateCorrections_r1r2r3_measured_lead6_inpainted', repo_type='dataset', local_dir='$C', max_workers=16)
print(snapshot_download('andnetdeboer/multitaskdit_MoveCrate_r2corr9_replay90_p10_s0'))
PY
)
R=multitaskdit_MoveCrate_r3corr7_replay90_p10_s0
echo "run $R init $INIT"
cd $F/tasks/cup_to_container
python train.py --dataset_repo_id andnetdeboer/Move_The_Pepsi_Box_gripper_measured_lead6_inpainted --dataset_dir $D \
  --corrections_repo_id andnetdeboer/MoveCrateCorrections_r1r2r3_measured_lead6_inpainted --corrections_dir $C \
  --corrections_interventions_only --corrections_share_episodes 28 29 30 31 32 33 34 --replay 0.9 --passes 10 \
  --init_from "$INIT" --policy_type multi_task_dit --actions raw --augment abc \
  --augment_geometric observation.images.third_eye observation.images.left observation.images.right \
  --warmup_steps 250 --lr 0.0003 --batch_size 96 --seed 0 --save_freq 100000 --val_freq 500 \
  --log_freq 100 --num_workers 10 --schedule wsd --decay_frac 0.1 --decay_shape linear \
  --vision_lr_multiplier 0.1 --video_backend torchcodec --output_dir /root/outputs/$R \
  --wandb_project rethoughtai-dit-measured --wandb_name $R --no_ckpt_push --compile
