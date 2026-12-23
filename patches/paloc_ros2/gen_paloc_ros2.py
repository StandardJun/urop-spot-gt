#!/usr/bin/env python3
"""PALoc(ROS1) -> paloc_ros2(ROS2 Humble) mechanical port generator.
The ROS1 tree is left untouched; DST is regenerated on every run.
Usage: python3 gen_paloc_ros2.py <PALoc/paloc (ROS1, patched)> <out/paloc_ros2> [static_dir]
(기계 변환 생성기. ROS1 트리는 불변, 실행할 때마다 DST 를 새로 만든다.)"""
import re, shutil, sys
from pathlib import Path

SRC = Path(sys.argv[1])
DST = Path(sys.argv[2])
if DST.exists(): shutil.rmtree(DST)
(DST/"src").mkdir(parents=True); (DST/"include"/"factors").mkdir(parents=True)

RE_ROS1_INC = re.compile(r'#include\s*[<"](rosbag|sensor_msgs|nav_msgs|geometry_msgs|std_msgs|visualization_msgs|std_srvs|tf)/[^">]+[">]\s*\n')

def fix_eigen34_ambiguity(s: str) -> str:
    # Eigen 3.4 의 Eigen::Vector3<T> 템플릿 별칭이 (gravity_kalman_filter.h 의
    # using namespace Eigen 때문에) gtsam::Vector3 과 모호해짐 -> gtsam 한정
    s = re.sub(r'(?<!:)\bVector([346])\b(?!\w)', r'gtsam::Vector\1', s)
    s = re.sub(r'(?<!:)\bVector\b(?!\w)', 'gtsam::Vector', s)
    return s

def common_xform(s: str) -> str:
    s = RE_ROS1_INC.sub("", s)                      # ROS1 스타일 msg/tf/rosbag 헤더 제거 (compat 가 대체)
    for t in ["Imu","Odometry","PoseWithCovarianceStamped","PointCloud2"]:
        s = s.replace(t+"::ConstPtr", t+"ConstPtr")      # ROS 메시지 ConstPtr 만 (PCL ::ConstPtr 은 유지)
    s = re.sub(r'^.*\.header\.seq\s*=.*\n', '', s, flags=re.M)   # ROS2 헤더엔 seq 없음
    s = re.sub(r'([A-Za-z_][A-Za-z0-9_.\->()\[\]]*)\.toSec\(\)', r'paloc_compat::to_sec(\1)', s)
    return s

# ---------------- base_type.hpp ----------------
s = (SRC/"include/base_type.hpp").read_text()
s = s.replace("#include <pcl_conversions/pcl_conversions.h>",
              '#include <pcl_conversions/pcl_conversions.h>\n#include "ros1_compat.hpp"')
s = common_xform(s)
(DST/"include/base_type.hpp").write_text(s)

# ---------------- base_type.cpp ----------------
s = common_xform((SRC/"include/base_type.cpp").read_text())
(DST/"src/base_type.cpp").write_text(s)

# ---------------- data_saver.h / cpp ----------------
s = common_xform((SRC/"src/paloc/data_saver.h").read_text())
s = s.replace('#include <pcl_conversions/pcl_conversions.h>',
              '#include <pcl_conversions/pcl_conversions.h>\n#include "ros1_compat.hpp"')
(DST/"include/data_saver.h").write_text(s)
s = common_xform((SRC/"src/paloc/data_saver.cpp").read_text())
(DST/"src/data_saver.cpp").write_text(s)

# ---------------- cloud_process.h / cpp ----------------
s = (SRC/"src/paloc/cloud_process.h").read_text()
s = re.sub(r'#include\s*"[./]*usr/local/include/open3d/Open3D\.h"', '#include "open3d/Open3D.h"', s)
s = re.sub(r'#include\s*"[./]*usr/include/pcl-1\.10/(pcl/[^"]+)"', r'#include <\1>', s)
s = s.replace('#include "../../include/base_type.hpp"', '#include "base_type.hpp"')
s = common_xform(s)
(DST/"include/cloud_process.h").write_text(s)
s = common_xform((SRC/"src/paloc/cloud_process.cpp").read_text())
s = s.replace('#include "cloud_process.h"', '#include "cloud_process.h"')  # noop 안전
(DST/"src/cloud_process.cpp").write_text(s)

# ---------------- paloc.h ----------------
s = common_xform((SRC/"src/paloc/paloc.h").read_text())
s = fix_eigen34_ambiguity(s)
(DST/"include/paloc.h").write_text(s)

# ---------------- paloc.cpp ----------------
s = (SRC/"src/paloc/paloc.cpp").read_text()

main_old = '''int main(int argc, char **argv) {
    ROS_INFO("\\033[1;32m----> PALoc Started.\\033[0m");
    ros::init(argc, argv, "PALoc", ros::init_options::NoSigintHandler);
    ros::NodeHandle nh;'''
main_new = '''int main(int argc, char **argv) {
    rclcpp::init(argc, argv);
    paloc_compat::node() = std::make_shared<rclcpp::Node>("pgo_localization",
        rclcpp::NodeOptions().automatically_declare_parameters_from_overrides(true));
    ROS_INFO("\\033[1;32m----> PALoc (ROS2 port) Started.\\033[0m");
    ros::NodeHandle nh;'''
assert s.count(main_old)==1, "main head"
s = s.replace(main_old, main_new)

spin_old = '''    ros::MultiThreadedSpinner spinner(4);
    spinner.spin();'''
spin_new = '''    rclcpp::executors::MultiThreadedExecutor executor(rclcpp::ExecutorOptions(), 4);
    executor.add_node(paloc_compat::node());
    executor.spin();
    rclcpp::shutdown();'''
assert s.count(spin_old)==1, "spinner"
s = s.replace(spin_old, spin_new)

tf_old = '''    // send transform
    static tf::TransformBroadcaster br;
    tf::Transform transform;
    tf::Quaternion q;
    transform.setOrigin(tf::Vector3(odomAftPGO.pose.pose.position.x,
                                    odomAftPGO.pose.pose.position.y,
                                    odomAftPGO.pose.pose.position.z));
    q.setW(odomAftPGO.pose.pose.orientation.w);
    q.setX(odomAftPGO.pose.pose.orientation.x);
    q.setY(odomAftPGO.pose.pose.orientation.y);
    q.setZ(odomAftPGO.pose.pose.orientation.z);
    transform.setRotation(q);
    br.sendTransform(tf::StampedTransform(transform, odomAftPGO.header.stamp, odom_link, "/aft_pgo"));'''
tf_new = '''    // send transform (tf2, ROS2)
    static tf2_ros::TransformBroadcaster br(paloc_compat::node());
    geometry_msgs::msg::TransformStamped ts;
    ts.header.stamp = odomAftPGO.header.stamp;
    ts.header.frame_id = odom_link;
    ts.child_frame_id = "aft_pgo";
    ts.transform.translation.x = odomAftPGO.pose.pose.position.x;
    ts.transform.translation.y = odomAftPGO.pose.pose.position.y;
    ts.transform.translation.z = odomAftPGO.pose.pose.position.z;
    ts.transform.rotation = odomAftPGO.pose.pose.orientation;
    br.sendTransform(ts);'''
assert s.count(tf_old)==1, "tf block"
s = s.replace(tf_old, tf_new)

s = s.replace("ros::spinOnce();", "/* spinOnce: executor 가 메인에서 spin */")
s = common_xform(s)
s = fix_eigen34_ambiguity(s)
(DST/"src/paloc.cpp").write_text(s)

# ---------------- 부속 헤더 복사 ----------------
for f in ["tic_toc.h"]:
    shutil.copy(SRC/"include"/f, DST/"include"/f)
for f in (SRC/"include/factors").glob("*.h"):
    shutil.copy(f, DST/"include/factors"/f.name)

STATIC = Path(sys.argv[3]) if len(sys.argv) > 3 else Path(__file__).resolve().parent / "static"
shutil.copy(STATIC/"ros1_compat.hpp", DST/"include/ros1_compat.hpp")
shutil.copy(STATIC/"CMakeLists.txt", DST/"CMakeLists.txt")
shutil.copy(STATIC/"package.xml", DST/"package.xml")
print("sources generated:", len(list(DST.rglob('*'))), "files")
