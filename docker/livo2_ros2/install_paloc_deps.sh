#!/bin/bash
# PALoc ROS2 포팅 의존성 (livo2 컨테이너, jammy). 재빌드 시 Dockerfile 에 편입할 것.
set -e
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq libboost-all-dev wget xz-utils ros-humble-pcl-conversions ros-humble-tf2 ros-humble-tf2-ros ros-humble-std-srvs > /dev/null

# Open3D 0.17.0 C++ prebuilt (cxx11 abi)
if [ ! -d /opt/open3d-0.17 ]; then
  cd /tmp
  wget -q https://github.com/isl-org/Open3D/releases/download/v0.17.0/open3d-devel-linux-x86_64-cxx11-abi-0.17.0.tar.xz
  mkdir -p /opt/open3d-0.17
  tar -xf open3d-devel-linux-x86_64-cxx11-abi-0.17.0.tar.xz -C /opt/open3d-0.17 --strip-components=1
  rm open3d-devel-linux-x86_64-cxx11-abi-0.17.0.tar.xz
fi
echo OPEN3D_DONE

# GTSAM 4.2a9 (paloc 컨테이너와 동일 버전)
if [ ! -f /usr/local/lib/libgtsam.so ]; then
  cd /root
  [ -d gtsam ] || git clone -q --depth 1 --branch 4.2a9 https://github.com/borglab/gtsam.git
  cd gtsam && mkdir -p build && cd build
  cmake .. -DCMAKE_BUILD_TYPE=Release \
    -DGTSAM_USE_SYSTEM_EIGEN=ON -DGTSAM_WITH_TBB=OFF \
    -DGTSAM_BUILD_WITH_MARCH_NATIVE=OFF \
    -DGTSAM_BUILD_TESTS=OFF -DGTSAM_BUILD_EXAMPLES_ALWAYS=OFF \
    -DGTSAM_BUILD_UNSTABLE=OFF -DGTSAM_BUILD_PYTHON=OFF > /tmp/gtsam_cmake.log 2>&1
  make -j8 > /tmp/gtsam_make.log 2>&1
  make install > /tmp/gtsam_install.log 2>&1
  ldconfig
fi
echo GTSAM_DONE
echo ALL_DEPS_DONE
