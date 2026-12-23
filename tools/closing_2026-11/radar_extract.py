#!/usr/bin/env python3
"""Extract radar scans (x,y,z,intensity,velocity) and IMU (gyro, accel) from a ROS2 bag into one npz.
usage: radar_extract.py <bag_dir> <out.npz>   (radar topic auto-detected: /ti_mmwave/radar_scan_pcl*)"""
import sys, numpy as np
from rosbags.rosbag2 import Reader
from rosbags.typesys import Stores, get_typestore
ts = get_typestore(Stores.ROS2_HUMBLE); bag, out = sys.argv[1], sys.argv[2]
R = {}; imu = []
with Reader(bag) as r:
    conns = [c for c in r.connections if c.topic.startswith("/ti_mmwave/radar_scan_pcl") or c.topic in ("/imu/data", "/imu")]
    print("topics:", sorted({(c.topic, c.msgtype, c.msgcount) for c in conns}))
    first = {}
    for conn, t, raw in r.messages(connections=conns):
        m = ts.deserialize_cdr(raw, conn.msgtype); st = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        if conn.topic in ("/imu/data", "/imu"):
            imu.append((st, t * 1e-9, m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z, m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z)); continue
        if conn.topic not in first: first[conn.topic] = True; print(conn.topic, "frame", m.header.frame_id, "fields", [(f.name, f.offset, f.datatype) for f in m.fields], "step", m.point_step)
        off = {f.name: f.offset for f in m.fields}; names = ["x", "y", "z", "intensity", "velocity"]
        dt = np.dtype({"names": names, "formats": ["<f4"] * 5, "offsets": [off[n] for n in names], "itemsize": m.point_step})
        a = np.frombuffer(m.data.tobytes(), dtype=dt); P = np.stack([a[n] for n in names], 1)
        R.setdefault(conn.topic, []).append((st, t * 1e-9, P))
sv = {"imu": np.array(imu)}
for k, (tp, L) in enumerate(sorted(R.items())):
    sv[f"r{k}_stamp"] = np.array([x[0] for x in L]); sv[f"r{k}_rec"] = np.array([x[1] for x in L]); sv[f"r{k}_n"] = np.array([len(x[2]) for x in L]); sv[f"r{k}_pts"] = np.concatenate([x[2] for x in L]); sv[f"r{k}_topic"] = tp
    print(tp, "scans", len(L), "rate", (len(L) - 1) / (L[-1][0] - L[0][0]), "pts/scan median", np.median(sv[f"r{k}_n"]), "stamp-rec median", np.median(sv[f"r{k}_stamp"] - sv[f"r{k}_rec"]))
print("imu", len(imu), "rate", (len(imu) - 1) / (imu[-1][0] - imu[0][0]), "stamp-rec median", np.median(sv["imu"][:, 0] - sv["imu"][:, 1])); np.savez_compressed(out, **sv)
