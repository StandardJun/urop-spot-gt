cmake_minimum_required(VERSION 3.16)
project(paloc_ros2)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_BUILD_TYPE Release)
add_definitions(-DMP_EN -DMP_PROC_NUM=3)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(std_srvs REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(pcl_conversions REQUIRED)
find_package(PCL REQUIRED COMPONENTS common io filters kdtree registration features)
find_package(GTSAM REQUIRED)
find_package(Open3D REQUIRED PATHS /opt/open3d-gcc NO_DEFAULT_PATH)
find_package(OpenMP REQUIRED)
find_package(Boost REQUIRED COMPONENTS filesystem timer)

include_directories(include ${PCL_INCLUDE_DIRS} ${GTSAM_INCLUDE_DIR})

add_executable(pgo_localization
  src/paloc.cpp src/cloud_process.cpp src/data_saver.cpp src/base_type.cpp)
ament_target_dependencies(pgo_localization
  rclcpp std_msgs sensor_msgs nav_msgs geometry_msgs visualization_msgs std_srvs tf2 tf2_ros pcl_conversions)
target_link_libraries(pgo_localization
  gtsam Open3D::Open3D ${PCL_LIBRARIES} OpenMP::OpenMP_CXX ${Boost_LIBRARIES})
install(TARGETS pgo_localization DESTINATION lib/${PROJECT_NAME})
ament_package()
