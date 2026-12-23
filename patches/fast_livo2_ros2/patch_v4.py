# v4: 공분산 블록 순서 수정 — FAST-LIVO2 상태는 [rot(0:3), pos(3:6)] = PALoc-fastlio 가 발행하는 ROS 레이아웃과 동일
# → 앞 6x6 블록을 그대로 복사 (v3 의 재배열이 rot/pos 를 뒤바꾸고 있었음)
root="/root/ros2_ws/src/FAST-LIVO2-ROS2/src/LIVMapper.cpp"; c=open(root).read()
old="""    for (int i = 0; i < 6; i++) { int k = (i < 3) ? i + 3 : i - 3;
      odomAftMapped.pose.covariance[i * 6 + 0] = _state.cov(k, 3); odomAftMapped.pose.covariance[i * 6 + 1] = _state.cov(k, 4);
      odomAftMapped.pose.covariance[i * 6 + 2] = _state.cov(k, 5); odomAftMapped.pose.covariance[i * 6 + 3] = _state.cov(k, 0);
      odomAftMapped.pose.covariance[i * 6 + 4] = _state.cov(k, 1); odomAftMapped.pose.covariance[i * 6 + 5] = _state.cov(k, 2); } }"""
new="""    for (int i = 0; i < 6; i++) for (int j = 0; j < 6; j++)
      odomAftMapped.pose.covariance[i * 6 + j] = _state.cov(i, j); }"""
assert c.count(old)==1; c=c.replace(old,new,1); open(root,'w').write(c); print("patch v4 applied")
