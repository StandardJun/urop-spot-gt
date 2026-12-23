#!/bin/bash
# usage (inside paloc container): run_btc.sh <cfg_name> <tag> seq...
source /opt/ros/noetic/setup.bash
CFG=$1; TAG=$2; shift 2
for s in "$@"; do
  d=/root/data/results/btc_eval/$s
  n=$(ls $d/submaps | wc -l)
  /root/btc_build/btc_offline /root/config/btc/$CFG.yaml $d/submaps $n $d/loops_$TAG.csv > $d/log_$TAG.txt 2>&1
  echo "$s $TAG rc=$? rows=$(wc -l < $d/loops_$TAG.csv)"
done
