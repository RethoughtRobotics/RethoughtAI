#!/bin/bash
# A sweep correction round by the one rule (training/round.yaml): from INIT's stable weights, the extra dataset's new
# episodes at 10% of each batch for 10 passes; the 151 base demos and the extra dataset's other episodes replayed.
#   bash sweep_round.sh RUN INIT INIT_REVISION EXTRA EXTRA_REVISION [NEW_EPISODES...]  (none: all of EXTRA is new)
# Rounds run:
#   base trash:  multitaskdit_SweepCubesKin151_wristaug_base_trashcorr10_replay90_p10_s0 from the base 60k (000464c4),
#                SweepCorrections_base_trash_nogripper (56d910a8), all new
#   tools B:     multitaskdit_SweepCubesKin151_wristaug_corr40_toolsBcorr10_replay90_p10_s0 from the 40-correction
#                model (corr40hg_share3_3e4_12k_s0), SweepCubesCorrections40ToolsB10, episodes 40-49 new
# Trainer: rethought_lerobot d48202a3 (ReplaySampler), as the crate rule chain.
set -euo pipefail
export WANDB_MODE=offline
W=/workspace
export PATH="$W/venv312/bin:$PATH" HF_HOME="$W/hf"
F=$W/lerobot-d48202a
R=$1 INIT_REPO=$2 INIT_REV=$3 EXTRA=$4 EXTRA_REV=$5
shift 5
SHARE=()
[[ $# -gt 0 ]] && SHARE=(--corrections_share_episodes "$@")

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
C=$(fetch "andnetdeboer/$EXTRA" dataset "$EXTRA_REV" | tail -1)
INIT=$(fetch "andnetdeboer/$INIT_REPO" model "$INIT_REV" | tail -1)
echo "=== $R from $INIT, extra $EXTRA, new episodes ${*:-all}"
cd "$F/tasks/cup_to_container"
python train.py --dataset_repo_id andnetdeboer/SweepCubesKin151_measured_lead6_inpainted --dataset_dir "$D" \
  --corrections_repo_id "andnetdeboer/$EXTRA" --corrections_dir "$C" --corrections_interventions_only \
  "${SHARE[@]}" --replay 0.9 --passes 10 \
  --init_from "$INIT" --policy_type multi_task_dit --actions raw --augment abc \
  --augment_geometric observation.images.third_eye observation.images.left observation.images.right \
  --warmup_steps 250 --lr 0.0003 --batch_size 96 --seed 0 --save_freq 100000 --val_freq 500 \
  --log_freq 100 --num_workers 10 --schedule wsd --decay_frac 0.1 --decay_shape linear \
  --vision_lr_multiplier 0.1 --video_backend torchcodec --output_dir "/root/outputs/$R" \
  --wandb_project rethoughtai-dit-measured --wandb_name "$R" --no_ckpt_push --compile
