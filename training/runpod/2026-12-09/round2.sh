#!/bin/bash
# shellcheck disable=SC2086  # kept as run on the pod: every expanded value is one word
# Round 2 (lift corrections): from round 1's stable weights (corr40hg_share3 at 12k), 1,500 steps at 3e-4 (250 warmup,
# 150 decay). The 50 merged corrections, loss on the human-driven chunk steps; episodes 40-49 (the 10 new lift
# corrections) get NEW of each batch, the 151 demos and the 40 earlier corrections are replayed once per pass.
# Fork tasks/ at efdb34b (--corrections_share_episodes). NEW=0.10|0.25|0.50 (replay 90|75|50%).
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
C=$W/datasets/SweepCubesCorrections50_measured_lead6_inpainted
INIT=$(python - <<PY | tail -1
from huggingface_hub import snapshot_download
snapshot_download('andnetdeboer/SweepCubesKin151_measured_lead6_inpainted', repo_type='dataset',
                  revision='de1046c43cc9b52bd0bedf23bbff0fed31207bd0', local_dir='$D', max_workers=16)
snapshot_download('andnetdeboer/SweepCubesCorrections50_measured_lead6_inpainted', repo_type='dataset', local_dir='$C', max_workers=16)
print(snapshot_download('andnetdeboer/multitaskdit_SweepCubesKin151_wristaug_vlr01_60k_update_corr40hg_share3_3e4_12k_s0',
                        cache_dir='$W/hub'))
PY
)
R=multitaskdit_SweepCubesKin151_wristaug_vlr01_60k_corr40hg_share3_round2_lift10_replay${REPLAY}_3e4_1500_s0
NEW=$(python -c "print(round(1 - $REPLAY / 100, 2))")
echo "run $R new share $NEW init $INIT"
cd $F/tasks/cup_to_container
python train.py --dataset_repo_id andnetdeboer/SweepCubesKin151_measured_lead6_inpainted --dataset_dir $D \
  --corrections_repo_id andnetdeboer/SweepCubesCorrections50_measured_lead6_inpainted --corrections_dir $C \
  --corrections_interventions_only --corrections_share $NEW --corrections_share_episodes $(seq -s ' ' 40 49) \
  --init_from $INIT --policy_type multi_task_dit --actions raw --augment abc \
  --augment_geometric observation.images.third_eye observation.images.left observation.images.right \
  --steps 1500 --warmup_steps 250 --lr 0.0003 --batch_size 96 --seed 0 --save_freq 1500 --val_freq 500 \
  --log_freq 100 --num_workers 10 --schedule wsd --decay_at 1500 --decay_frac 0.1 --decay_shape linear \
  --vision_lr_multiplier 0.1 --video_backend torchcodec --output_dir $W/outputs/$R \
  --wandb_project rethoughtai-dit-measured --wandb_name $R --no_ckpt_push --compile
