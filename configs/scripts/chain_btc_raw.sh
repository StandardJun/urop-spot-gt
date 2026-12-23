#!/bin/bash
# [BTC 2026-12-01] arm B: BTC loop candidates (default indoor config, no pose gates) -> PALoc ICP verify -> graph. livo2 container, sequential.
RES=/root/data/results/paloc_ros2; M=/root/data/results/btc_eval/CHAIN_BTC_RAW.done; rm -f $M
Y=/root/config/livo_ros2/params_ros2; B=/root/data/bags_ros2
R=/root/config/livo_ros2/run_paloc_ros2.sh; L=/root/data/results/btc_eval/chain_btc_raw.log
bash $R r2btc_raw_corri  $Y/btc_corri_btcraw.yaml  $B/CorriLoop_palocin >> $L 2>&1
bash $R r2btc_raw_bicorr $Y/btc_bicorr_btcraw.yaml $B/BiCorridor_palocin >> $L 2>&1
bash $R r2btc_raw_12f    $Y/btc_12f_btcraw.yaml    $B/12th_floor_livo_ol100_palocin >> $L 2>&1
bash $R r2btc_raw_1213   $Y/btc_1213_btcraw.yaml   $B/1213th_floor_livo_ol100_palocin >> $L 2>&1
touch $M
