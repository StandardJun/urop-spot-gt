# PALoc 로컬 실행용 파생 이미지
#   베이스: ulterzlw/paloc (Ubuntu 20.04 + ROS Noetic + GTSAM 4.2 + Open3D 0.17 + PALoc 빌드본)
#   추가:   RViz, OpenGL 런타임, ROS 디버깅 도구, 개발 편의 도구
FROM ulterzlw/paloc

SHELL ["/bin/bash", "-c"]
ENV DEBIAN_FRONTEND=noninteractive

# 1) ROS apt 서명키 갱신 — 구 이미지의 OSRF 키가 만료되어 packages.ros.org 접근 불가
RUN rm -f /etc/apt/sources.list.d/ros*.list && \
    apt-get update && \
    apt-get install -y --no-install-recommends curl ca-certificates gnupg && \
    curl -fsSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
        -o /usr/share/keyrings/ros-archive-keyring.gpg && \
    echo "deb [signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros/ubuntu focal main" \
        > /etc/apt/sources.list.d/ros1.list && \
    apt-get update

# 2) RViz + GL 런타임 + ROS 진단도구 + 개발도구
RUN apt-get install -y --no-install-recommends \
        ros-noetic-rviz \
        ros-noetic-tf2-tools \
        ros-noetic-rqt-graph ros-noetic-rqt-tf-tree ros-noetic-rqt-plot \
        libgl1-mesa-glx libgl1-mesa-dri mesa-utils \
        libxext6 libx11-6 libxrender1 libxi6 libxrandr2 libxcursor1 libxinerama1 \
        libqt5gui5 \
        vim less tmux gdb htop python3-pip \
    && rm -rf /var/lib/apt/lists/*

# 3) 셸 진입 시 자동 source
#    [중요] 베이스 이미지의 .bashrc 는 devel/setup.bash 를 먼저 source 한 뒤
#    /opt/ros/noetic/setup.bash 를 source 해서 ROS_PACKAGE_PATH 가 덮어써진다
#    (=> rospack find paloc 실패). 순서를 바로잡아 다시 작성한다.
RUN sed -i '/setup\.bash/d' /root/.bashrc && \
    printf '%s\n' \
        'source /opt/ros/noetic/setup.bash' \
        'source /root/catkin_ws/devel/setup.bash' \
        >> /root/.bashrc && \
    printf '%s\n' \
        '#!/bin/bash' \
        'set -e' \
        'source /opt/ros/noetic/setup.bash' \
        'source /root/catkin_ws/devel/setup.bash' \
        'exec "$@"' \
        > /ros_entrypoint.sh && chmod +x /ros_entrypoint.sh

# 4) Qt 경고 제거용 런타임 디렉토리
RUN mkdir -p /tmp/runtime-root && chmod 700 /tmp/runtime-root
RUN sed -i '1a mkdir -p /tmp/runtime-root \&\& chmod 700 /tmp/runtime-root' /root/.bashrc

ENTRYPOINT ["/ros_entrypoint.sh"]
WORKDIR /root/catkin_ws
