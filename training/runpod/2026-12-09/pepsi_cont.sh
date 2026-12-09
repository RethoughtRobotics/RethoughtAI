#!/bin/bash
# Move The Pepsi Box, continued from the from-scratch run's step 5000 weights (its optimizer file was cut off by a full
# volume; AdamW restarts with a 250-step warmup). Same recipe as pepsi.sh: DINOv3, ABC + geometric, lr 1e-4, vision 0.1x.
# 25k more steps (30k total); decay branches at +5k (10k total, 1k decay) and +25k (30k total, 5k decay).
set -euo pipefail
export WANDB_MODE=offline
W=/workspace
export PATH=$W/venv312/bin:$PATH HF_HOME=$W/hf
F=$W/lerobot-efdb34b
D=$W/datasets/Move_The_Pepsi_Box_measured_lead6_inpainted
python - <<PY
from huggingface_hub import snapshot_download
snapshot_download('andnetdeboer/Move_The_Pepsi_Box_measured_lead6_inpainted', repo_type='dataset', local_dir='$D', max_workers=16)
PY
R=multitaskdit_Move_The_Pepsi_Box_wsd1e4lin_dinov3abc_wristaug_vlr01_30k_s0_from5k
INIT=$W/outputs/multitaskdit_Move_The_Pepsi_Box_wsd1e4lin_dinov3abc_wristaug_vlr01_30k_s0_died5000/checkpoints/005000/pretrained_model
echo "run $R"
cd $F/tasks/cup_to_container
python train.py --dataset_repo_id andnetdeboer/Move_The_Pepsi_Box_measured_lead6_inpainted --dataset_dir $D \
  --policy_type multi_task_dit --actions raw --vision_encoder dinov3 --augment abc \
  --augment_geometric observation.images.third_eye observation.images.left observation.images.right \
  --init_from $INIT --warmup_steps 250 --lr 0.0001 --vision_lr_multiplier 0.1 --schedule wsd --decay_at 5000 25000 --decay_frac 0.2 --decay_shape linear \
  --steps 25000 --batch_size 96 --seed 0 --save_freq 5000 --val_freq 2000 --log_freq 100 --num_workers 10 \
  --video_backend torchcodec --output_dir $W/outputs/$R \
  --wandb_project rethoughtai-dit-measured --wandb_name $R --no_ckpt_push --compile
