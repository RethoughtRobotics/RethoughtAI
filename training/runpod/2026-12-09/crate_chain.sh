#!/bin/bash
# Move-crate rounds 2 to 4 retrained by one rule, on round 1 slow (10% new, 10 passes: the rule's round 1).
# Each round starts from the previous round's stable weights; its own corrections take 10% of each batch
# (--replay 0.9 --passes 10) and the replay holds the 30 demos and every earlier round's corrections, through the
# merged dataset that ends at that round. The corrections are the ones recorded on the original chain (r1 fast, r2b, r3).
# Trainer: rethought_lerobot d48202a3 (ReplaySampler), as the original rounds.
set -euo pipefail
export WANDB_MODE=offline
W=/workspace
export PATH="$W/venv312/bin:$PATH" HF_HOME="$W/hf"
F=$W/lerobot-d48202a
D=$W/datasets/Move_The_Pepsi_Box_gripper_measured_lead6_inpainted

fetch() {  # a Hub repo into $W/datasets or the hub cache; prints its local path
  python - "$@" <<'PY'
import sys
from huggingface_hub import snapshot_download
repo, kind = sys.argv[1], sys.argv[2]
local = f'/workspace/datasets/{repo.split("/")[1]}' if kind == 'dataset' else None
print(snapshot_download(repo, repo_type=kind, local_dir=local, max_workers=16))
PY
}

round() {  # R  INIT  CORRECTIONS  NEW-EPISODES...
  local R="$1" INIT="$2" C="$3"; shift 3
  local CD; CD=$(fetch "andnetdeboer/$C" dataset | tail -1)
  echo "=== $R from $INIT, new episodes $*"
  cd "$F/tasks/cup_to_container"
  python train.py --dataset_repo_id andnetdeboer/Move_The_Pepsi_Box_gripper_measured_lead6_inpainted --dataset_dir "$D" \
    --corrections_repo_id "andnetdeboer/$C" --corrections_dir "$CD" \
    --corrections_interventions_only --corrections_share_episodes "$@" --replay 0.9 --passes 10 \
    --init_from "$INIT" --policy_type multi_task_dit --actions raw --augment abc \
    --augment_geometric observation.images.third_eye observation.images.left observation.images.right \
    --warmup_steps 250 --lr 0.0003 --batch_size 96 --seed 0 --save_freq 100000 --val_freq 500 \
    --log_freq 100 --num_workers 10 --schedule wsd --decay_frac 0.1 --decay_shape linear \
    --vision_lr_multiplier 0.1 --video_backend torchcodec --output_dir "/root/outputs/$R" \
    --wandb_project rethoughtai-dit-measured --wandb_name "$R" --no_ckpt_push --compile
}

stable() {  # the stable (undecayed) final checkpoint of run R
  find "/root/outputs/$1/checkpoints" -mindepth 2 -maxdepth 2 -name pretrained_model | sort | tail -1
}

fetch andnetdeboer/Move_The_Pepsi_Box_gripper_measured_lead6_inpainted dataset > /dev/null
R1=$(fetch andnetdeboer/multitaskdit_MoveCrate_r1corr19_replay90_13900_s0 model | tail -1)
round multitaskdit_MoveCrate_rule_r2corr9_replay90_p10_s0 "$R1" MoveCrateCorrections_r1r2_measured_lead6_inpainted $(seq 19 27)
round multitaskdit_MoveCrate_rule_r3corr7_replay90_p10_s0 "$(stable multitaskdit_MoveCrate_rule_r2corr9_replay90_p10_s0)" \
  MoveCrateCorrections_r1r2r3_measured_lead6_inpainted $(seq 28 34)
round multitaskdit_MoveCrate_rule_r4corr9_replay90_p10_s0 "$(stable multitaskdit_MoveCrate_rule_r3corr7_replay90_p10_s0)" \
  MoveCrateCorrections_r1r2r3r4_measured_lead6_inpainted $(seq 35 43)
