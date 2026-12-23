#!/bin/bash
# paloc_ros2 (ROS2 포팅판) 검증 러너 — livo2 컨테이너 안에서 실행
#   $1=tag  $2=params.yaml  $3=입력 ros2 bag 디렉토리  [$4=재생속도(기본 0.3)]
set +u
source /opt/ros/humble/setup.bash; source /root/ros2_ws/install/setup.bash
export ROS_DOMAIN_ID=7
tag="$1"; PARAMS="$2"; BAG="$3"; RATE="${4:-0.3}"
RES=/root/data/results/paloc_ros2; mkdir -p "$RES"
if pgrep -f "pgo_localizatio[n]" > /dev/null; then echo "[abort] pgo 이미 실행 중"; exit 1; fi
rm -rf /root/data/result; mkdir -p /root/data/result
echo "[$(date +%H:%M:%S)] === $tag start ==="
ros2 run paloc_ros2 pgo_localization --ros-args --params-file "$PARAMS" > "$RES/${tag}_node.log" 2>&1 &
NPID=$!
sleep 12
ros2 bag play "$BAG" --rate "$RATE" > /dev/null 2>&1
sleep 5
if kill -0 $NPID 2>/dev/null; then
  timeout 60 ros2 service call /save_map std_srvs/srv/Empty > /dev/null 2>&1
  prev=-1; same=0
  while [ $same -lt 3 ]; do cur=$(du -s /root/data/result 2>/dev/null | cut -f1); [ "$cur" = "$prev" ] && same=$((same+1)) || same=0; prev=$cur; sleep 5; done
else
  echo "[$(date +%H:%M:%S)] node DEAD before save"
fi
kill -INT $NPID 2>/dev/null; sleep 3
# ros2 run 래퍼의 자식(실제 노드)까지 확실히 종료 (while(1) 스레드라 SIGINT 로 안 끝남)
pkill -INT -f "pgo_localizatio[n]" 2>/dev/null; sleep 2
pkill -9 -f "pgo_localizatio[n]" 2>/dev/null; kill -9 $NPID 2>/dev/null; sleep 1
mkdir -p "$RES/$tag"; cp -r /root/data/result/. "$RES/$tag/" 2>/dev/null
echo "[$(date +%H:%M:%S)] === $tag done: $(find "$RES/$tag" -type f | wc -l) files ==="
