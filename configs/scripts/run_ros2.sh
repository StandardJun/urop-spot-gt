#!/bin/bash
# FAST-LIVO2 ROS2 실험 러너 (livo2 컨테이너 안). tag / params yaml / bag dir
#   bash /root/config/livo_ros2/run_ros2.sh R2_12F_LIO UROP_12F_LIO.yaml /root/data/bags_ros2/12th_floor_clean
set +u
source /opt/ros/humble/setup.bash; source /root/ros2_ws/install/setup.bash
export ROS_DOMAIN_ID=7
tag="$1"; cfg="$2"; bag="$3"; RES=/root/data/results/livo_ros2; mkdir -p "$RES"
echo "[$(date +%H:%M:%S)] === $tag start ==="
ros2 launch /root/config/livo_ros2/mapping_urop.launch.py params_file:=/root/config/livo_ros2/$cfg > "$RES/$tag.log" 2>&1 &
LPID=$!
sleep 8
rm -rf "$RES/${tag}_odom"; ros2 bag record -o "$RES/${tag}_odom" /aft_mapped_to_init /cloud_registered_body > /dev/null 2>&1 &
RPID=$!
sleep 3
ros2 bag play "$bag" --rate 0.3 > /dev/null 2>&1
sleep 5
ALIVE=$(pgrep -f "fastlivo_mappin[g]" | head -1); echo "mapping=${ALIVE:-DEAD}" > "$RES/$tag.result"
kill -INT $RPID 2>/dev/null; sleep 3; kill -INT $LPID 2>/dev/null; sleep 4
pkill -f "fastlivo_mappin[g]" 2>/dev/null; pkill -f "parameter_blackboar[d]" 2>/dev/null
echo "[$(date +%H:%M:%S)] === $tag done: mapping=${ALIVE:-DEAD} ==="
