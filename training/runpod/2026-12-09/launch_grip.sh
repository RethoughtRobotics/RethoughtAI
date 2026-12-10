#!/bin/bash
cd /workspace || exit 1
rm -f pepsi.log pepsi_push.log
[ -f train_pepsi.log ] && mv train_pepsi.log train_pepsi_from5k_stopped.log
# shellcheck disable=SC2016  # $? and $(date) expand in the inner bash, after the run
setsid nohup bash -c 'bash pepsi_grip.sh > train_pepsi.log 2>&1; echo "PEPSI exit $? $(date -u +%H:%M)" >> pepsi.log' > /dev/null 2>&1 < /dev/null &
setsid nohup /workspace/venv312/bin/python pepsi_grip_push.py > pepsi_push.log 2>&1 < /dev/null &
