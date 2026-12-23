#!/usr/bin/env python3
"""ROS1 paloc yaml -> ROS2 params yaml (pgo_localization 노드용).
'/'->'.' 평탄화 + 숫자 리스트는 전부 float 화(ROS2 타입 엄격 함정 흡수).
Usage: ros1_to_ros2_params.py <ros1.yaml> <sequence> <out.yaml>"""
import sys, yaml

src, seq, out = sys.argv[1:4]
d = yaml.safe_load(open(src))
flat = {}
for sec, kv in d.items():
    if not isinstance(kv, dict):
        flat[sec] = kv; continue
    for k, v in kv.items():
        if isinstance(v, list) and all(isinstance(x, (int, float)) for x in v):
            v = [float(x) for x in v]
        flat[f"{sec}.{k}"] = v
flat["common.sequence"] = seq
flat["config_directory"] = "/root/src/PALoc/paloc/config/"
flat["save_directory"] = "/root/data/result/"
flat["prior_map_directory"] = "/root/data/prior_map/"
flat["use_sim_time"] = False
yaml.safe_dump({"/pgo_localization": {"ros__parameters": flat}},
               open(out, "w"), default_flow_style=None, sort_keys=False, allow_unicode=True)
print("wrote", out)
