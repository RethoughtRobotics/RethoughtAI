#!/bin/bash
# A sweep round, detached, with its pusher (2 models: stable and decayed). Arguments: those of sweep_round.sh.
cd /workspace || exit 1
rm -f sweep_round.log
(bash sweep_round.sh "$@" > train_sweep_round.log 2>&1; echo "=== exit $? $(date -u +%H:%M)" >> sweep_round.log) &
/workspace/venv312/bin/python push_models.py train_sweep_round.log sweep_round.log 2 > sweep_round_push.log 2>&1 &
