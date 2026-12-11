#!/bin/bash
# Crate rounds 2 to 4 by one rule, detached, with its pusher.
cd /workspace || exit 1
rm -f crate_chain.log
(bash crate_chain.sh > train_crate_chain.log 2>&1; echo "=== exit $? $(date -u +%H:%M)" >> crate_chain.log) &
/workspace/venv312/bin/python crate_chain_push.py > crate_chain_push.log 2>&1 &
