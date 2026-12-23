# FAST-LIVO2 ROS2 (Humble) — VIS4ROB-lab 포트 + rpg_vikit_ros2_fisheye + livox_ros_driver2
FROM ros:humble-ros-base
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential cmake git wget nano python3-pip python3-colcon-common-extensions \
    libpcl-dev libopencv-dev libeigen3-dev libboost-all-dev libgoogle-glog-dev \
    ros-humble-pcl-ros ros-humble-pcl-conversions ros-humble-cv-bridge ros-humble-image-transport \
    ros-humble-tf2-ros ros-humble-tf2-geometry-msgs ros-humble-visualization-msgs ros-humble-nav-msgs \
    ros-humble-rosbag2 ros-humble-rosbag2-storage-mcap ros-humble-rosbag2-storage-default-plugins \
    ros-humble-sensor-msgs-py ros-humble-rviz2 ros-humble-demo-nodes-cpp \
    && rm -rf /var/lib/apt/lists/*
# Sophus 1.22.10 (포트 README 지정 버전)
RUN cd /tmp && git clone --depth 1 -b 1.22.10 https://github.com/strasdat/Sophus.git \
    && cd Sophus && mkdir build && cd build && cmake .. -DBUILD_SOPHUS_TESTS=OFF -DBUILD_SOPHUS_EXAMPLES=OFF \
    && make -j8 && make install && rm -rf /tmp/Sophus
# livox_ros_driver2: 실제 드라이버 대신 메시지 전용 스텁 (CustomMsg/CustomPoint) — Humble CMake 이슈 회피
WORKDIR /root/ros2_ws/src
RUN git clone --depth 1 https://github.com/Rhymer-Lcy/rpg_vikit_ros2_fisheye.git \
    && git clone --depth 1 https://github.com/VIS4ROB-lab/FAST-LIVO2-ROS2.git \
    && git clone --depth 1 https://github.com/Livox-SDK/livox_ros_driver2.git /tmp/livox_full \
    && mkdir -p livox_ros_driver2/msg && cp /tmp/livox_full/msg/CustomMsg.msg /tmp/livox_full/msg/CustomPoint.msg livox_ros_driver2/msg/ && rm -rf /tmp/livox_full
COPY livox_stub/package.xml livox_stub/CMakeLists.txt /root/ros2_ws/src/livox_ros_driver2/
COPY patch_body.py patch_v2.py patch_v3.py /tmp/
RUN python3 /tmp/patch_body.py && python3 /tmp/patch_v2.py && python3 /tmp/patch_v3.py
WORKDIR /root/ros2_ws
RUN /bin/bash -c "source /opt/ros/humble/setup.bash && colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release --parallel-workers 4"
RUN echo 'source /opt/ros/humble/setup.bash' >> /root/.bashrc && echo 'source /root/ros2_ws/install/setup.bash' >> /root/.bashrc
CMD ["sleep", "infinity"]
