#!/bin/bash
# Crate round 2, detached, with its pusher.
cd /workspace || exit 1
rm -f crate_r2.log
(bash crate_r2.sh > train_crate_r2.log 2>&1; echo "=== exit $? $(date -u +%H:%M)" >> crate_r2.log) &
/workspace/venv312/bin/python crate_r2_push.py > crate_r2_push.log 2>&1 &
