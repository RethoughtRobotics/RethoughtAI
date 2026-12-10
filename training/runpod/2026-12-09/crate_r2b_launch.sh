#!/bin/bash
# Crate round 2b (90% replay), detached, with its pusher.
cd /workspace || exit 1
rm -f crate_r2b.log
(bash crate_r2b.sh > train_crate_r2b.log 2>&1; echo "=== exit $? $(date -u +%H:%M)" >> crate_r2b.log) &
/workspace/venv312/bin/python crate_r2b_push.py > crate_r2b_push.log 2>&1 &
