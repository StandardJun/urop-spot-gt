#!/usr/bin/env python3
"""FAST-LIVO2-ROS2 패치: (1) odometry 스탬프를 LiDAR 스캔 종료 시각으로, (2) body-frame deskew 스캔을
/cloud_registered_body 로 같은 스탬프에 발행 → PALoc pgo_localization 이 요구하는 입력 쌍 제공."""
import re, sys
root="/root/ros2_ws/src/FAST-LIVO2-ROS2/"
h=open(root+"include/LIVMapper.h").read()
if "pubLaserCloudBody" not in h:
    h=h.replace("  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr pubOdomAftMapped;",
                "  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr pubOdomAftMapped;\n  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pubLaserCloudBody;  // PALoc 연동용 body-frame 스캔",1)
    open(root+"include/LIVMapper.h","w").write(h)
c=open(root+"src/LIVMapper.cpp").read()
if "pubLaserCloudBody" not in c:
    c=c.replace('  pubOdomAftMapped = this->node->create_publisher<nav_msgs::msg::Odometry>("/aft_mapped_to_init", 10);',
                '  pubOdomAftMapped = this->node->create_publisher<nav_msgs::msg::Odometry>("/aft_mapped_to_init", 10);\n  pubLaserCloudBody = this->node->create_publisher<sensor_msgs::msg::PointCloud2>("/cloud_registered_body", 100);',1)
    # (1) odometry stamp = lidar time
    c=c.replace('  odomAftMapped.header.stamp = this->node->get_clock()->now(); //.ros::Time()fromSec(last_timestamp_lidar);',
                '  odomAftMapped.header.stamp = rclcpp::Time(static_cast<int64_t>(LidarMeasures.last_lio_update_time * 1e9)); // PALoc 연동: LiDAR 스캔 종료 시각',1)
    # (2) body cloud publish right after odometry in handleLIO
    c=c.replace('  publish_odometry(pubOdomAftMapped);\n',
                '  publish_odometry(pubOdomAftMapped);\n'
                '  { sensor_msgs::msg::PointCloud2 bodyMsg; pcl::toROSMsg(*feats_undistort, bodyMsg);\n'
                '    bodyMsg.header.stamp = rclcpp::Time(static_cast<int64_t>(LidarMeasures.last_lio_update_time * 1e9));\n'
                '    bodyMsg.header.frame_id = "body"; pubLaserCloudBody->publish(bodyMsg); }\n',1)
    open(root+"src/LIVMapper.cpp","w").write(c)
print("patched:", "pubLaserCloudBody->publish" in c, "last_lio_update_time * 1e9" in c)
