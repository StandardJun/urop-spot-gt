#!/bin/bash
# [BTC 2026-12-02] arm D: tuned BTC + pose gates + loop jump gate 1.5 m (1213: loop ICP threshold back to the default 0.3). Builds first.
E=/root/data/results/btc_eval; rm -f $E/CHAIN_BTC_JG.done
source /opt/ros/humble/setup.bash; cd /root/ros2_ws && colcon build --packages-select paloc_ros2 --cmake-args -DCMAKE_BUILD_TYPE=Release > $E/build_jg.log 2>&1 || { touch $E/CHAIN_BTC_JG.fail; exit 1; }
Y=/root/config/livo_ros2/params_ros2; B=/root/data/bags_ros2; R=/root/config/livo_ros2/run_paloc_ros2.sh; L=$E/chain_btc_jg.log
bash $R r2btc_jg_corri  $Y/btc_corri_btctuned_jg.yaml  $B/CorriLoop_palocin >> $L 2>&1
bash $R r2btc_jg_1213   $Y/btc_1213_btctuned_jg.yaml   $B/1213th_floor_livo_ol100_palocin >> $L 2>&1
bash $R r2btc_jg_bicorr $Y/btc_bicorr_btctuned_jg.yaml $B/BiCorridor_palocin >> $L 2>&1
bash $R r2btc_jg_12f    $Y/btc_12f_btctuned_jg.yaml    $B/12th_floor_livo_ol100_palocin >> $L 2>&1
touch $E/CHAIN_BTC_JG.done
