#!/bin/bash
# shellcheck disable=SC2086  # kept as run on the pod: every expanded value is one word
# Move The Pepsi Box with both grippers (16-D actions: pose + gripper per arm), from scratch, the sweep base's recipe
# (DINOv3, ABC jitter + rotate/crop on all cameras, lr 1e-4 after a 1k warmup, vision 0.1x, WSD, batch 96).
# 30k steps over 23,445 frames; decay branches at 10k (41 passes, the base's dose) and 30k (123 passes).
set -euo pipefail
export WANDB_MODE=offline
W=/workspace
export PATH=$W/venv312/bin:$PATH HF_HOME=$W/hf
F=$W/lerobot-efdb34b
D=$W/datasets/Move_The_Pepsi_Box_gripper_measured_lead6_inpainted
python - <<PY
from huggingface_hub import snapshot_download
snapshot_download('andnetdeboer/Move_The_Pepsi_Box_gripper_measured_lead6_inpainted', repo_type='dataset', local_dir='$D', max_workers=16)
PY
R=multitaskdit_Move_The_Pepsi_Box_gripper_wsd1e4lin_dinov3abc_wristaug_vlr01_30k_s0
echo "run $R"
cd $F/tasks/cup_to_container
python train.py --dataset_repo_id andnetdeboer/Move_The_Pepsi_Box_gripper_measured_lead6_inpainted --dataset_dir $D \
  --policy_type multi_task_dit --actions raw --vision_encoder dinov3 --augment abc \
  --augment_geometric observation.images.third_eye observation.images.left observation.images.right \
  --warmup_steps 1000 --lr 0.0001 --vision_lr_multiplier 0.1 --schedule wsd --decay_at 10000 30000 --decay_frac 0.1 --decay_shape linear \
  --steps 30000 --batch_size 96 --seed 0 --save_freq 10000 --val_freq 2000 --log_freq 100 --num_workers 10 \
  --video_backend torchcodec --output_dir $W/outputs/$R \
  --wandb_project rethoughtai-dit-measured --wandb_name $R --no_ckpt_push --compile
