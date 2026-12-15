#!/bin/bash
# Raw-frame ablation: the crate and new-brush sweep correction chains retrained on the raw third-eye camera instead of
# the inpainted one, every other setting as the original runs except batch 64 (batch 96 does not fit a 48 GB card).
# Fixed-step runs scale their steps by 96/64 to keep the passes over the data; rounds by --passes rescale themselves.
#   training/chains/raw_ablation.sh crate   (lamb GPU 1)    training/chains/raw_ablation.sh sweep   (sheep GPU 0)
# Each run starts once the previous one has finished and pushed its stable model, which the next one starts from.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-../rethought_ai/.venv/bin/python}
LOCK=/tmp/raw_ablation_git.lock  # both chains commit to this checkout
A=andnetdeboer

hubsha() {  # REPO KIND: the repo's current commit on the Hub
  $PY -c "from huggingface_hub import HfApi; a = HfApi(); print(getattr(a, '$2_info')('$1').sha)"
}

start() {  # ON GPU RECIPE RUN --set...
  local on=$1 gpu=$2 recipe=$3 run=$4
  shift 4
  if [ -e "training/history/$run" ]; then echo "$run already started"; return; fi
  flock "$LOCK" bash -c "$PY training/run.py start $recipe $run --on $on --gpu $gpu $(printf "'%s' " "$@") && git push -q"
}

wait_done() {  # HOST RUN: poll until the job has pushed its models (DONE, after the upload), record it; stop if it failed
  local host=$1 run=$2 root=/data/users/kmy2091/rai_train
  if grep -q '"finished"' "training/history/$run/meta.json"; then return; fi
  # shellcheck disable=SC2029  # run and root are meant to expand here
  until ssh "$host" "grep -q '^DONE $run exit' $root/runs/$run/job.log"; do sleep 300; done
  flock "$LOCK" bash -c "$PY training/run.py finish $run; git push -q" || true
  grep -q '"exit_code": 0' "training/history/$run/meta.json" || { echo "$run failed: chain stopped"; exit 1; }
}

common=(--set train.batch_size=64 --set train.compile=true)
cams='[observation.images.third_eye, observation.images.left, observation.images.right]'

crate() {
  local host=lamb.mech.northwestern.edu on=lab gpu=1
  local D=$A/Move_The_Pepsi_Box_gripper_measured_lead6 DR
  DR=$(hubsha $D dataset)
  local B=multitaskdit_Move_The_Pepsi_Box_gripper_raw_wsd1e4lin_dinov3abc_wristaug_vlr01_b64_30k_s0
  start $on $gpu training/base.yaml $B "${common[@]}" --set dataset=$D --set revision="$DR" \
    --set train.vision_encoder=dinov3 --set train.augment=abc --set "train.augment_geometric=$cams" \
    --set train.lr=1.0e-4 --set train.warmup_steps=1000 --set train.vision_lr_multiplier=0.1 \
    --set 'train.decay_at=[15000, 30000]' --set train.steps=30000 --set train.save_freq=15000 \
    --set train.val_freq=3000 --set train.num_workers=10
  wait_done $host $B
  # Round 1 as the original (fixed 10% share, 13,900 steps at batch 96), from the base's stable weights.
  local R1=multitaskdit_MoveCrate_raw_b64_r1corr19_share10_20850_s0 X=$A/MoveCrateCorrections_r2_measured_lead6
  start $on $gpu training/round.yaml $R1 "${common[@]}" --set dataset=$D --set revision="$DR" \
    --set init_from=$A/$B --set init_revision="$(hubsha $A/$B model)" \
    --set extra.dataset=$X --set extra.revision="$(hubsha $X dataset)" \
    --set train.replay=null --set train.passes=null --set train.corrections_share=0.1 \
    --set train.steps=20850 --set 'train.decay_at=[20850]'
  wait_done $host $R1
  # Rounds 2 to 4 by the rule (10% new, 10 passes), each on the merged corrections ending at that round.
  local prev=$R1 n set eps
  for n in 2 3 4; do
    case $n in
      2) set=r1r2 eps='[19, 20, 21, 22, 23, 24, 25, 26, 27]' run=multitaskdit_MoveCrate_raw_b64_rule_r2corr9_replay90_p10_s0 ;;
      3) set=r1r2r3 eps='[28, 29, 30, 31, 32, 33, 34]' run=multitaskdit_MoveCrate_raw_b64_rule_r3corr7_replay90_p10_s0 ;;
      4) set=r1r2r3r4 eps='[35, 36, 37, 38, 39, 40, 41, 42, 43]' run=multitaskdit_MoveCrate_raw_b64_rule_r4corr9_replay90_p10_s0 ;;
    esac
    X=$A/MoveCrateCorrections_${set}_measured_lead6
    start $on $gpu training/round.yaml "$run" "${common[@]}" --set dataset=$D --set revision="$DR" \
      --set init_from="$A/$prev" --set init_revision="$(hubsha "$A/$prev" model)" \
      --set extra.dataset=$X --set extra.revision="$(hubsha $X dataset)" \
      --set "train.corrections_share_episodes=$eps"
    wait_done $host "$run"
    prev=$run
  done
}

sweep() {
  local host=sheep.mech.northwestern.edu on=sheep gpu=0
  local D=$A/SweepCubesKin151_measured_lead6 DR
  DR=$(hubsha $D dataset)
  local B=multitaskdit_SweepCubesKin151_raw_wsd1e4lin_dinov3abc_wristaug_vlr01_b64_90k_s0
  start $on $gpu training/base.yaml $B "${common[@]}" --set dataset=$D --set revision="$DR" \
    --set train.vision_encoder=dinov3 --set train.augment=abc --set "train.augment_geometric=$cams" \
    --set train.lr=1.0e-4 --set train.vision_lr_multiplier=0.1 \
    --set 'train.decay_at=[45000, 90000]' --set train.steps=90000 --set train.save_freq=7500 \
    --set train.val_freq=3000 --set train.num_workers=8
  wait_done $host $B
  # The 40 corrections as the original (HG-DAgger mask, fixed 30% share, 12k steps at batch 96).
  local C=multitaskdit_SweepCubesKin151_raw_b64_corr40hg_share3_3e4_18k_s0 X=$A/SweepCubesCorrections40_measured_lead6
  start $on $gpu training/round.yaml $C "${common[@]}" --set dataset=$D --set revision="$DR" \
    --set init_from=$A/$B --set init_revision="$(hubsha $A/$B model)" \
    --set extra.dataset=$X --set extra.revision="$(hubsha $X dataset)" \
    --set train.replay=null --set train.passes=null --set train.corrections_share=0.3 \
    --set train.steps=18000 --set 'train.decay_at=[18000]' --set train.num_workers=12
  wait_done $host $C
  # Tools B then real trash, by the rule (10% new, 10 passes).
  local T=multitaskdit_SweepCubesKin151_raw_b64_corr40_toolsBcorr10_replay90_p10_s0
  X=$A/SweepCubesCorrections40ToolsB10_measured_lead6
  start $on $gpu training/round.yaml $T "${common[@]}" --set dataset=$D --set revision="$DR" \
    --set init_from=$A/$C --set init_revision="$(hubsha $A/$C model)" \
    --set extra.dataset=$X --set extra.revision="$(hubsha $X dataset)" \
    --set 'train.corrections_share_episodes=[40, 41, 42, 43, 44, 45, 46, 47, 48, 49]'
  wait_done $host $T
  local R=multitaskdit_SweepCubesKin151_raw_b64_toolsB_realtrashcorr10_replay90_p10_s0
  X=$A/SweepCubesCorrections40ToolsB10RealTrash10_measured_lead6
  start $on $gpu training/round.yaml $R "${common[@]}" --set dataset=$D --set revision="$DR" \
    --set init_from=$A/$T --set init_revision="$(hubsha $A/$T model)" \
    --set extra.dataset=$X --set extra.revision="$(hubsha $X dataset)" \
    --set 'train.corrections_share_episodes=[50, 51, 52, 53, 54, 55, 56, 57, 58, 59]'
  wait_done $host $R
}

"$1"
echo "CHAIN $1 DONE"
