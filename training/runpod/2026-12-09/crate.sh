#!/bin/bash
# Move-crate correction round 1: from the trimmed Pepsi gripper model's 20k weights, the 19 crate corrections
# (MoveCrateCorrections_r2, recorded on its d11000) at NEW of each batch, the 30 demos replayed. Both runs give the
# corrections 10 passes (13,317 driven frames): B fast (25%, 5,500 steps), A slow (10%, 13,900 steps).
# Outputs on the container disk (the volume is near its quota); each model is pushed as soon as it is saved.
# RUN=B|A
# shellcheck disable=SC2086  # every expanded value is one word
set -euo pipefail
export WANDB_MODE=offline
W=/workspace
export PATH=$W/venv312/bin:$PATH HF_HOME=$W/hf
F=$W/lerobot-efdb34b
D=$W/datasets/Move_The_Pepsi_Box_gripper_measured_lead6_inpainted
C=$W/datasets/MoveCrateCorrections_r2_measured_lead6_inpainted
python - <<PY
from huggingface_hub import snapshot_download
snapshot_download('andnetdeboer/Move_The_Pepsi_Box_gripper_measured_lead6_inpainted', repo_type='dataset', local_dir='$D', max_workers=16)
snapshot_download('andnetdeboer/MoveCrateCorrections_r2_measured_lead6_inpainted', repo_type='dataset', local_dir='$C', max_workers=16)
PY
INIT=$W/outputs/multitaskdit_Move_The_Pepsi_Box_gripper_trim_wsd1e4lin_dinov3abc_wristaug_vlr01_20k_s0/checkpoints/020000/pretrained_model
if [ "$RUN" = B ]; then NEW=0.25 STEPS=5500 REPLAY=75; else NEW=0.10 STEPS=13900 REPLAY=90; fi
R=multitaskdit_MoveCrate_r1corr19_replay${REPLAY}_${STEPS}_s0
echo "run $R new share $NEW steps $STEPS init $INIT"
cd $F/tasks/cup_to_container
python train.py --dataset_repo_id andnetdeboer/Move_The_Pepsi_Box_gripper_measured_lead6_inpainted --dataset_dir $D \
  --corrections_repo_id andnetdeboer/MoveCrateCorrections_r2_measured_lead6_inpainted --corrections_dir $C \
  --corrections_interventions_only --corrections_share $NEW \
  --init_from $INIT --policy_type multi_task_dit --actions raw --augment abc \
  --augment_geometric observation.images.third_eye observation.images.left observation.images.right \
  --steps $STEPS --warmup_steps 250 --lr 0.0003 --batch_size 96 --seed 0 --save_freq $STEPS --val_freq 500 \
  --log_freq 100 --num_workers 10 --schedule wsd --decay_at $STEPS --decay_frac 0.1 --decay_shape linear \
  --vision_lr_multiplier 0.1 --video_backend torchcodec --output_dir /root/outputs/$R \
  --wandb_project rethoughtai-dit-measured --wandb_name $R --no_ckpt_push --compile
