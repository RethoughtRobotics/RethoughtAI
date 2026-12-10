#!/bin/bash
# shellcheck disable=SC2086  # kept as run on the pod: every expanded value is one word
# Round 4 (16 sweep corrections, recorded on the full round 3 model): from round 3's step 10000 weights, 6,000 steps
# at 3e-4 (250 warmup, 600 decay). Corrections50 + trash 40 + the 16 new merged (106 episodes); the new episodes
# 90-105 get 10% of each batch (10 passes over 5,807 driven frames); everything earlier is replayed (90%).
# Fork tasks/ at efdb34b (--corrections_share_episodes). Option B, agreed 2026-12-09 evening.
set -euo pipefail
export WANDB_MODE=offline
W=/workspace
# The environment built on the volume last night (from the rai-train image's uv.lock); any CUDA image runs it.
export PATH=$W/venv312/bin:$PATH HF_HOME=${HF_HOME_DIR:-$W/hf}
python -c "import sys, torch; print('python', sys.version.split()[0], torch.__version__, torch.cuda.is_available())"
F=$W/lerobot-efdb34b
[ -d $F ] || git clone -q https://github.com/RethoughtRobotics/lerobot.git $F
git -C $F fetch -q origin feat/corrections-share-episodes
git -C $F checkout -q efdb34b0
D=$W/datasets/SweepCubesKin151_measured_lead6_inpainted@de1046c43cc9b52bd0bedf23bbff0fed31207bd0
C=$W/datasets/SweepCubesCorrections50Trash40R4_measured_lead6_inpainted
INIT=$(python - <<PY | tail -1
from huggingface_hub import snapshot_download
snapshot_download('andnetdeboer/SweepCubesKin151_measured_lead6_inpainted', repo_type='dataset',
                  revision='de1046c43cc9b52bd0bedf23bbff0fed31207bd0', local_dir='$D', max_workers=16)
snapshot_download('andnetdeboer/SweepCubesCorrections50Trash40R4_measured_lead6_inpainted', repo_type='dataset', local_dir='$C', max_workers=16)
print('/workspace/outputs/multitaskdit_SweepCubesKin151_wristaug_r3trash40_replay75_15700_s0/checkpoints/010000/pretrained_model')
PY
)
R=multitaskdit_SweepCubesKin151_wristaug_r4corr16_replay90_6000_s0
NEW=0.10
echo "run $R new share $NEW init $INIT"
cd $F/tasks/cup_to_container
python train.py --dataset_repo_id andnetdeboer/SweepCubesKin151_measured_lead6_inpainted --dataset_dir $D \
  --corrections_repo_id andnetdeboer/SweepCubesCorrections50Trash40R4_measured_lead6_inpainted --corrections_dir $C \
  --corrections_interventions_only --corrections_share $NEW --corrections_share_episodes $(seq -s " " 90 105) \
  --init_from $INIT --policy_type multi_task_dit --actions raw --augment abc \
  --augment_geometric observation.images.third_eye observation.images.left observation.images.right \
  --steps 6000 --warmup_steps 250 --lr 0.0003 --batch_size 96 --seed 0 --save_freq 6000 --val_freq 500 \
  --log_freq 100 --num_workers 10 --schedule wsd --decay_at 6000 --decay_frac 0.1 --decay_shape linear \
  --vision_lr_multiplier 0.1 --video_backend torchcodec --output_dir $W/outputs/$R \
  --wandb_project rethoughtai-dit-measured --wandb_name $R --no_ckpt_push --compile
