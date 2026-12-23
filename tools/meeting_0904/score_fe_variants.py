#!/usr/bin/env python3
"""Score FAST-LIVO2 FE variants (odom bags under results/livo_ros2/<tag>_odom) against a reference TUM trajectory
(GT, or PALoc TLS-anchored). usage: score_fe_variants.py <ref_tum> <tag1> [tag2 ...]"""
import os as _os  # [repo] data location: set UROP_ROOT to the lab data folder (contains data/, presentation/)
UROP_ROOT = _os.environ.get("UROP_ROOT", ".")
TOOLS_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys, subprocess, numpy as np
from pathlib import Path
from rosbags.rosbag2 import Reader
from rosbags.typesys import Stores, get_typestore
U = f"{UROP_ROOT}"; ts = get_typestore(Stores.ROS2_HUMBLE); ref = sys.argv[1]; tools = Path(__file__).parent
for tag in sys.argv[2:]:
    bag = f"{U}/data/results/livo_ros2/{tag}_odom"; rows = []
    try:
        with Reader(bag) as r:
            for c, t, raw in r.messages(connections=[c for c in r.connections if c.topic == "/aft_mapped_to_init"]):
                m = ts.deserialize_cdr(raw, c.msgtype); p, q = m.pose.pose.position, m.pose.pose.orientation
                rows.append([m.header.stamp.sec + m.header.stamp.nanosec*1e-9, p.x, p.y, p.z, q.x, q.y, q.z, q.w])
    except Exception as e:
        print(f"# {tag}: cannot read ({e})"); continue
    out = f"/tmp/claude-1000/-home-jun-Jun-workstation/c1ce45c5-4ae5-4444-ab13-82bc17bd9ee3/scratchpad/odom_{tag}.txt"; np.savetxt(out, np.array(rows))
    print(f"# {tag} ({len(rows)} poses)"); res = subprocess.run(["python3", str(tools/"odom_health.py"), out, ref], capture_output=True, text=True)
    for line in res.stdout.splitlines():
        if line.startswith(("aligned", "RPE", "path ratio")): print("   " + line[:230])
