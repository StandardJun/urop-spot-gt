#!/usr/bin/env python3
"""
Ouster PointCloud2 를 FAST-LIVO2 / R3LIVE 가 기대하는 ouster_ros::Point 레이아웃으로 재발행.

왜 필요한가
  UROP 12th/1213th floor bag 의 /ouster/points 는
      x,y,z,intensity,t,reflectivity,ring(UINT16)   point_step=32
  인데 FAST-LIVO2 의 ouster_ros::Point 는
      x,y,z,intensity,t,reflectivity,ring(uint8),ambient(uint16),range(uint32)  point_step=48
  을 요구한다. ring 의 타입이 다르고 ambient/range 가 없어서 PCL 이 매칭에 실패하고
  모든 값이 0 이 되어 'effective feature num: 0' 으로 정합이 통째로 실패한다.

  -> 필드를 재배치하고 없는 것은 계산/0 으로 채워 발행한다.
     range 는 xyz 로부터 mm 단위로 직접 계산한다 (원본 정의와 동일).
"""
import sys
import rospy, numpy as np
from sensor_msgs.msg import PointCloud2, PointField

# --zero-invalid: NaN(no-return) 점을 (0,0,0)으로 치환 (표준 ouster_ros 드라이버 관례).
#   우리 bag 은 no-return 이 NaN 으로 기록돼 있는데, FAST-LIO 계열 preprocess 의
#   blind 필터는 `if (x^2+y^2+z^2 < blind_sqr) continue;` 라서 NaN 비교가 항상
#   false -> NaN 이 통과한다. 이후 pl_surf 는 push_back 으로 만들어져 is_dense=true
#   가 되고, pcl::VoxelGrid 가 NaN 처리를 건너뛰어 getMinMax3D 가 오염되면서
#   다운샘플 출력이 10668 -> ~288 점으로 붕괴한다 (2026-08-27 실측).
#   (0,0,0) 으로 바꾸면 blind 필터가 정상적으로 제거한다.
ZERO_INVALID = '--zero-invalid' in sys.argv

OUT_STEP = 48
OUT_FIELDS = [
    PointField('x',            0, PointField.FLOAT32, 1),
    PointField('y',            4, PointField.FLOAT32, 1),
    PointField('z',            8, PointField.FLOAT32, 1),
    PointField('intensity',   16, PointField.FLOAT32, 1),
    PointField('t',           20, PointField.UINT32,  1),
    PointField('reflectivity',24, PointField.UINT16,  1),
    PointField('ring',        26, PointField.UINT8,   1),
    PointField('ambient',     28, PointField.UINT16,  1),
    PointField('range',       32, PointField.UINT32,  1),
]

class Fixer:
    def __init__(self):
        self.pub = rospy.Publisher(rospy.get_param('~out', '/ouster/points_fixed'),
                                   PointCloud2, queue_size=10)
        rospy.Subscriber(rospy.get_param('~in', '/ouster/points'),
                         PointCloud2, self.cb, queue_size=10)
        self.n = 0

    def cb(self, m):
        off = {f.name: (f.offset, f.datatype) for f in m.fields}
        raw = np.frombuffer(m.data, dtype=np.uint8).reshape(-1, m.point_step)
        n = raw.shape[0]
        out = np.zeros((n, OUT_STEP), dtype=np.uint8)
        out[:, 0:16] = raw[:, 0:16]                      # x,y,z,(pad)
        if ZERO_INVALID:
            xyz0 = np.frombuffer(raw[:, 0:12].tobytes(), dtype=np.float32).reshape(-1, 3)
            bad = ~np.isfinite(xyz0).all(axis=1)
            out[bad, 0:16] = 0
        out[:, 16:20] = raw[:, off['intensity'][0]:off['intensity'][0]+4]
        out[:, 20:24] = raw[:, off['t'][0]:off['t'][0]+4]
        out[:, 24:26] = raw[:, off['reflectivity'][0]:off['reflectivity'][0]+2]
        # ring: UINT16 -> uint8
        r16 = np.frombuffer(raw[:, off['ring'][0]:off['ring'][0]+2].tobytes(), dtype=np.uint16)
        out[:, 26] = np.clip(r16, 0, 255).astype(np.uint8)
        # ambient 없음 -> 0 (28,29)
        # range: xyz 로부터 mm 단위 계산
        xyz = np.frombuffer(raw[:, 0:12].tobytes(), dtype=np.float32).reshape(-1, 3)
        d = np.linalg.norm(xyz, axis=1)
        d[~np.isfinite(d)] = 0
        out[:, 32:36] = np.ascontiguousarray(
            (d * 1000.0).astype(np.uint32)).view(np.uint8).reshape(-1, 4)

        o = PointCloud2()
        o.header = m.header
        o.height, o.width = m.height, m.width
        o.fields = OUT_FIELDS
        o.is_bigendian = m.is_bigendian
        o.point_step = OUT_STEP
        o.row_step = OUT_STEP * m.width
        o.is_dense = m.is_dense
        o.data = out.tobytes()
        self.pub.publish(o)
        self.n += 1
        if self.n % 100 == 0:
            rospy.loginfo("fixed %d clouds (%d pts each)", self.n, n)

if __name__ == '__main__':
    rospy.init_node('ouster_field_fixer')
    Fixer()
    rospy.loginfo("ouster_field_fixer ready: %s -> %s",
                  rospy.get_param('~in', '/ouster/points'),
                  rospy.get_param('~out', '/ouster/points_fixed'))
    rospy.spin()
