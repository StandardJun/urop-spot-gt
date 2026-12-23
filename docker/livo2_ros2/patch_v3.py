root="/root/ros2_ws/src/FAST-LIVO2-ROS2/src/LIVMapper.cpp"; c=open(root).read()
old="  set_posestamp(odomAftMapped.pose.pose);\n"
new="""  set_posestamp(odomAftMapped.pose.pose);
  { // PALoc 연동: ESIKF 상태 공분산(rot 0:3, pos 3:6) -> ROS pose.covariance [pos, rot] 순 (PALoc fastlio 와 동일 레이아웃)
    for (int i = 0; i < 6; i++) { int k = (i < 3) ? i + 3 : i - 3;
      odomAftMapped.pose.covariance[i * 6 + 0] = _state.cov(k, 3); odomAftMapped.pose.covariance[i * 6 + 1] = _state.cov(k, 4);
      odomAftMapped.pose.covariance[i * 6 + 2] = _state.cov(k, 5); odomAftMapped.pose.covariance[i * 6 + 3] = _state.cov(k, 0);
      odomAftMapped.pose.covariance[i * 6 + 4] = _state.cov(k, 1); odomAftMapped.pose.covariance[i * 6 + 5] = _state.cov(k, 2); } }
"""
assert c.count(old)==1, c.count(old); c=c.replace(old,new,1); open(root,'w').write(c); print("patch v3 applied")
