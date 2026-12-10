#!/bin/bash
cd /workspace || exit 1
rm -f round4.log round4_push.log
# shellcheck disable=SC2016  # $? and $(date) expand in the inner bash, after the run
setsid nohup bash -c 'bash round4.sh > train_round4.log 2>&1; echo "ROUND4 exit $? $(date -u +%H:%M)" >> round4.log' > /dev/null 2>&1 < /dev/null &
setsid nohup /workspace/venv312/bin/python round4_push.py > round4_push.log 2>&1 < /dev/null &
