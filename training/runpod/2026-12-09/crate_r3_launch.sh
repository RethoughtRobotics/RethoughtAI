#!/bin/bash
# Crate round 3 (90% replay), detached, with its pusher.
cd /workspace || exit 1
rm -f crate_r3.log
(bash crate_r3.sh > train_crate_r3.log 2>&1; echo "=== exit $? $(date -u +%H:%M)" >> crate_r3.log) &
/workspace/venv312/bin/python crate_r3_push.py > crate_r3_push.log 2>&1 &
