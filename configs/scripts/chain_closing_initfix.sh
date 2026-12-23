#!/bin/bash
# [closing 2026-11-24] 1213 PALoc with corrected start position: relax gate (as official) and strict gate. livo2 container, sequential.
RES=/root/data/results/livo_ros2; rm -f $RES/CHAIN_CLOSING_INITFIX.done
B=/root/data/bags_ros2/1213th_floor_livo_ol100_palocin; Y=/root/config/livo_ros2/params_ros2
bash /root/config/livo_ros2/run_paloc_ros2.sh r2closing_1213_initfix_relax $Y/urop_1213_initfix_relax_loopfit015.yaml $B >> $RES/chain_closing_initfix.log 2>&1
bash /root/config/livo_ros2/run_paloc_ros2.sh r2closing_1213_initfix_strict $Y/urop_1213_initfix_strict_loopfit015.yaml $B >> $RES/chain_closing_initfix.log 2>&1
touch $RES/CHAIN_CLOSING_INITFIX.done
