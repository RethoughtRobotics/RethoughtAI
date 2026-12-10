#!/bin/bash
# The two crate runs one after another, B (fast) first.
cd /workspace || exit 1
for r in B A; do
  echo "=== start $r $(date -u +%H:%M)" >> crate.log
  RUN=$r bash crate.sh > "train_crate_$r.log" 2>&1
  echo "=== done $r exit $? $(date -u +%H:%M)" >> crate.log
done
echo "CRATE_DONE $(date -u +%H:%M)" >> crate.log
