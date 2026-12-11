#!/bin/bash
# Sweep correction round by the one rule (training/round.yaml): from the base's stable 60k weights, the 10 base trash
# corrections (all new: 10% of each batch, 10 passes) beside the 151 base demos replayed.
# Trainer: rethought_lerobot d48202a3 (ReplaySampler), as the crate rule chain.
set -euo pipefail
export WANDB_MODE=offline
W=/workspace
export PATH="$W/venv312/bin:$PATH" HF_HOME="$W/hf"
F=$W/lerobot-d48202a
R=multitaskdit_SweepCubesKin151_wristaug_base_trashcorr10_replay90_p10_s0

fetch() {  # REPO KIND REVISION: into $W/datasets or the hub cache; prints its local path
  python - "$@" <<'PY'
import sys
from huggingface_hub import snapshot_download
repo, kind, rev = sys.argv[1:4]
local = f'/workspace/datasets/{repo.split("/")[1]}' if kind == 'dataset' else None
print(snapshot_download(repo, repo_type=kind, revision=rev, local_dir=local, max_workers=16))
PY
}

D=$(fetch andnetdeboer/SweepCubesKin151_measured_lead6_inpainted dataset de1046c43cc9b52bd0bedf23bbff0fed31207bd0 | tail -1)
C=$(fetch andnetdeboer/SweepCorrections_base_trash_nogripper_measured_lead6_inpainted dataset \
  56d910a80fb757b8283569d7b6c326e301f0dc7e | tail -1)
INIT=$(fetch andnetdeboer/multitaskdit_SweepCubesKin151_inpainted_wsd1e4lin_dinov3abc_wristaug_vlr01_60k_runpod2_s0 model \
  000464c4a0142232c401bf966bd105a153dad286 | tail -1)
echo "=== $R from $INIT"
cd "$F/tasks/cup_to_container"
python train.py --dataset_repo_id andnetdeboer/SweepCubesKin151_measured_lead6_inpainted --dataset_dir "$D" \
  --corrections_repo_id andnetdeboer/SweepCorrections_base_trash_nogripper_measured_lead6_inpainted \
  --corrections_dir "$C" --corrections_interventions_only --replay 0.9 --passes 10 \
  --init_from "$INIT" --policy_type multi_task_dit --actions raw --augment abc \
  --augment_geometric observation.images.third_eye observation.images.left observation.images.right \
  --warmup_steps 250 --lr 0.0003 --batch_size 96 --seed 0 --save_freq 100000 --val_freq 500 \
  --log_freq 100 --num_workers 10 --schedule wsd --decay_frac 0.1 --decay_shape linear \
  --vision_lr_multiplier 0.1 --video_backend torchcodec --output_dir "/root/outputs/$R" \
  --wandb_project rethoughtai-dit-measured --wandb_name "$R" --no_ckpt_push --compile
