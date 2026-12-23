#!/bin/bash
# [BTC 2026-12-01] waits for arm B, then arm C (tuned BTC + gates) and arm A (original radius loop, same binary). livo2 container, sequential.
E=/root/data/results/btc_eval; M=$E/CHAIN_BTC_TUNED.done; rm -f $M
until [ -f $E/CHAIN_BTC_RAW.done ]; do sleep 20; done
Y=/root/config/livo_ros2/params_ros2; B=/root/data/bags_ros2; R=/root/config/livo_ros2/run_paloc_ros2.sh; L=$E/chain_btc_tuned.log
bash $R r2btc_tuned_corri  $Y/btc_corri_btctuned.yaml  $B/CorriLoop_palocin >> $L 2>&1
bash $R r2btc_tuned_bicorr $Y/btc_bicorr_btctuned.yaml $B/BiCorridor_palocin >> $L 2>&1
bash $R r2btc_tuned_12f    $Y/btc_12f_btctuned.yaml    $B/12th_floor_livo_ol100_palocin >> $L 2>&1
bash $R r2btc_tuned_1213   $Y/btc_1213_btctuned.yaml   $B/1213th_floor_livo_ol100_palocin >> $L 2>&1
touch $M
bash $R r2btc_base_corri  $Y/corriloop_std.yaml  $B/CorriLoop_palocin >> $L 2>&1
bash $R r2btc_base_bicorr $Y/bicorridor_std.yaml $B/BiCorridor_palocin >> $L 2>&1
bash $R r2btc_base_12f    $Y/urop_12f_std_extlevel.yaml $B/12th_floor_livo_ol100_palocin >> $L 2>&1
bash $R r2btc_base_1213   $Y/urop_1213_initfix_strict_loopfit015.yaml $B/1213th_floor_livo_ol100_palocin >> $L 2>&1
touch $E/CHAIN_BTC_BASE.done
