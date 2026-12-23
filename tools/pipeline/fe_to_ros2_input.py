#!/usr/bin/env python3
"""FE 기록 ros2 bag(/aft_mapped_to_init,/cloud_registered_body) + 클린 ros2 bag(IMU)
-> paloc_ros2 입력용 병합 ros2 bag. 기록시각 = 헤더 스탬프(함정 ⑩ 준수).
Usage: fe_to_ros2_input.py <fe_bag_dir> <clean_bag_dir> <imu_topic> <out_dir>"""
import sys
from pathlib import Path
from rosbags.highlevel import AnyReader
from rosbags.rosbag2 import Writer
from rosbags.typesys import Stores, get_typestore

fe, clean, imu_topic, out = sys.argv[1:5]
ts = get_typestore(Stores.ROS2_HUMBLE)
w = Writer(Path(out), version=8)
w.open()
conns = {}
def conn(topic, msgtype):
    if topic not in conns:
        conns[topic] = w.add_connection(topic, msgtype, typestore=ts)
    return conns[topic]

def stamp_ns(m):
    return m.header.stamp.sec * 1_000_000_000 + m.header.stamp.nanosec

n = {"odom": 0, "cloud": 0, "imu": 0}
with AnyReader([Path(fe)], default_typestore=ts) as r:
    for c, t, raw in r.messages():
        m = r.deserialize(raw, c.msgtype)
        if c.topic == "/aft_mapped_to_init":
            w.write(conn("/lidar_odometry", c.msgtype), stamp_ns(m), raw); n["odom"] += 1
        elif c.topic == "/cloud_registered_body":
            w.write(conn("/cloud_registered_body", c.msgtype), stamp_ns(m), raw); n["cloud"] += 1
with AnyReader([Path(clean)], default_typestore=ts) as r:
    cs = [c for c in r.connections if c.topic == imu_topic]
    for c, t, raw in r.messages(connections=cs):
        m = r.deserialize(raw, c.msgtype)
        w.write(conn(imu_topic, c.msgtype), stamp_ns(m), raw); n["imu"] += 1
w.close()
print("merged:", n, "->", out)
