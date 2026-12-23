#!/bin/bash
# n=5 equalization chain (livo2 container, ROS2): arm C FAST-LIVO2 FE + stabilized BE, CorriLoop rep3,4,5 (corriloop_std.yaml)
C=/root/config/livo_ros2; R="$C/run_paloc_ros2.sh"
for r in 3 4 5; do bash "$R" "r2std_corri_rep$r" "$C/params_ros2/corriloop_std.yaml" /root/data/bags_ros2/CorriLoop_palocin > /root/data/results/paloc_ros2/r2std_corri_rep$r.chain.log 2>&1; done
echo "$(date +%H:%M:%S)" > /root/data/results/paloc_n5/CHAIN_N5_ROS2.done
