root="/root/ros2_ws/src/FAST-LIVO2-ROS2/src/LIVMapper.cpp"; c=open(root).read()
old='''  { sensor_msgs::msg::PointCloud2 bodyMsg; pcl::toROSMsg(*feats_undistort, bodyMsg);'''
new='''  { // PALoc 규약: body = IMU 프레임 (FAST-LIO2 publish_frame_body 와 동일하게 extrinsic 적용)
    PointCloudXYZI::Ptr cloudImu(new PointCloudXYZI()); cloudImu->reserve(feats_undistort->size());
    for (const auto &pt : feats_undistort->points) { V3D p_l(pt.x, pt.y, pt.z); V3D p_i = extR * p_l + extT;
      PointType q = pt; q.x = p_i(0); q.y = p_i(1); q.z = p_i(2); cloudImu->push_back(q); }
    sensor_msgs::msg::PointCloud2 bodyMsg; pcl::toROSMsg(*cloudImu, bodyMsg);'''
assert old in c; c=c.replace(old,new,1); open(root,'w').write(c); print("patch v2 applied")
