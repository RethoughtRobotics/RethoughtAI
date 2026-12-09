#!/bin/bash
# The three replay levels one after another; the laptop copies and pushes each model, then stops the pod.
cd /workspace || exit 1
for r in 75 90 50; do
  echo "=== start replay $r $(date -u +%H:%M)" >> round2.log
  REPLAY=$r bash round2.sh > train_round2_replay$r.log 2>&1
  echo "=== done replay $r exit $? $(date -u +%H:%M)" >> round2.log
done
echo "ROUND2_DONE $(date -u +%H:%M)" >> round2.log
