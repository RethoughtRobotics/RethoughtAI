#!/bin/bash
cd /workspace || exit 1
rm -f pepsi.log pepsi_push.log
mv train_pepsi.log train_pepsi_restart_stopped.log 2>/dev/null
[ -d outputs/multitaskdit_Move_The_Pepsi_Box_wsd1e4lin_dinov3abc_wristaug_vlr01_30k_s0 ] && mv outputs/multitaskdit_Move_The_Pepsi_Box_wsd1e4lin_dinov3abc_wristaug_vlr01_30k_s0 outputs/multitaskdit_Move_The_Pepsi_Box_wsd1e4lin_dinov3abc_wristaug_vlr01_30k_s0_restart_stopped
# shellcheck disable=SC2016  # $? and $(date) expand in the inner bash, after the run
setsid nohup bash -c 'bash pepsi_cont.sh > train_pepsi.log 2>&1; echo "PEPSI exit $? $(date -u +%H:%M)" >> pepsi.log' > /dev/null 2>&1 < /dev/null &
setsid nohup /workspace/venv312/bin/python pepsi_cont_push.py > pepsi_push.log 2>&1 < /dev/null &
