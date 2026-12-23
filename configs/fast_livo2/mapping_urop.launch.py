#!/usr/bin/python3
# FAST-LIVO2 ROS2 (VIS4ROB 포트) — UROP 12F/1213F 용 launch
#   ros2 launch /root/config/livo_ros2/mapping_urop.launch.py params_file:=/root/config/livo_ros2/UROP_12F_LIO.yaml
import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

def generate_launch_description():
    cfg_dir = "/root/config/livo_ros2"
    params_arg = DeclareLaunchArgument('params_file', default_value=os.path.join(cfg_dir, "UROP_12F_LIO.yaml"))
    camera_arg = DeclareLaunchArgument('camera_params_file', default_value=os.path.join(cfg_dir, "camera_UROP_12F.yaml"))
    return LaunchDescription([
        params_arg, camera_arg,
        # 이 vikit 포트(rpg_vikit_ros2_fisheye)는 노드 자신의 파라미터에서 camera.* 를 읽음 → 두 yaml 모두 노드에 전달
        Node(package='fast_livo', executable='fastlivo_mapping', name='laserMapping',
             parameters=[LaunchConfiguration('params_file'), LaunchConfiguration('camera_params_file')], output='screen'),
    ])
