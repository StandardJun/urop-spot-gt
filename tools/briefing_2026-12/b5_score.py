#!/usr/bin/env python3
"""Briefing 2026-12: score 12F/1213 loop arms x 5 reps (camera-ON odometry). TLS-only map metrics + deviation from the validated reference trajectory + loop counts.
Arms: A original loop (standard), A0 original loop with default ICP threshold 0.3 (1213 only), B BTC default/no gates, D BTC tuned + gates + jump gate.
usage: b5_score.py  -> ../b5_scores.json"""
import os as _os  # [repo] data location: set UROP_ROOT to the lab data folder (contains data/, presentation/)
UROP_ROOT = _os.environ.get("UROP_ROOT", ".")
TOOLS_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys, os, re, json, glob, numpy as np, open3d as o3d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
U = f"{UROP_ROOT}"; D = f"{U}/data/results"; sys.path.insert(0, _os.path.join(TOOLS_DIR, "closing_2026-11"))
import indep_score as I
OUT = f"{U}/presentation/briefing_2026-12/b5_scores.json"
REFDIR = {"1213": f"{D}/paloc_ros2/r2closing_1213_initfix_strict", "12f": I.SEQ["12f"]["ref"]}
def loops(log):
    s = open(log, errors="ignore").read() if os.path.exists(log) else ""
    c = re.findall(r"BTCLOOP cand kc (\d+) kp (\d+) t ([\d.]+) ([\d.]+) btc ([\d.]+) .*? dist ([\d.eE+-]+) accepted (\d) icp ([\d.eE+-]+) corr ([\d.eE+-]+)", s)
    rl = re.findall(r"ICP Loop detected! (\d+) and (\d+), ([\d.eE+-]+)", s)
    al = re.findall(r"LOOP ICP ALIGNED POINTS: \d+ \d+ ([\d.eE+-]+) ([\d.eE+-]+)", s)
    return dict(btc=[dict(kc=int(a), kp=int(b), tc=float(t1), tp=float(t2), btc=float(sc), dist=float(d), acc=int(f), icp=float(i), corr=float(co)) for a, b, t1, t2, sc, d, f, i, co in c],
                jumpreject=len(re.findall(r"BTCLOOP jumpreject", s)), gated=len(re.findall(r"BTCLOOP gated", s)),
                radius=[dict(kc=int(a), kp=int(b), icp=float(x)) for a, b, x in rl], icp_all=[(float(a), float(b)) for a, b in al])
res = json.load(open(OUT)) if os.path.exists(OUT) else {}
for key in ("12f", "1213"):
    cfg = I.SEQ[key]; runs = sorted(glob.glob(f"{D}/paloc_ros2/r2b5_{key}_*_rep?"))
    todo = [r for r in runs if os.path.basename(r) not in res and os.path.exists(f"{r}/{cfg['sub']}/optimized_poses_tum.txt")]
    if not todo: continue
    M = np.asarray(o3d.io.read_point_cloud(f"{U}/data/prior_map/{cfg['tls']}").points); tree = cKDTree(M[::2]); _, btraj = I.load_traj(cfg["ref"], cfg["sub"]); boxes = I.make_boxes(M, btraj)
    ref = np.loadtxt(f"{REFDIR[key]}/{cfg['sub']}/optimized_poses_tum.txt")
    for run in todo:
        tag = os.path.basename(run); opt = np.loadtxt(f"{run}/{cfg['sub']}/optimized_poses_tum.txt")
        r = I.score_cloud(I.load_pcd_ascii(f"{run}/{cfg['sub']}/global_pcd_lidar.pcd"), tree, boxes); r.pop("per_wall", None)
        ok = (opt[:, 0] >= ref[0, 0]) & (opt[:, 0] <= ref[-1, 0]); p = np.stack([np.interp(opt[:, 0], ref[:, 0], ref[:, c]) for c in (1, 2, 3)], 1); d = np.linalg.norm(opt[ok, 1:4] - p[ok], axis=1)
        j = np.clip(np.searchsorted(ref[:, 0], opt[:, 0]), 0, len(ref) - 1); yaw = np.degrees(np.abs((Rot.from_quat(opt[:, 4:8]) * Rot.from_quat(ref[j, 4:8]).inv()).as_rotvec()[:, 2]))
        r.update(seq=key, arm=tag.split("_")[2], rep=int(tag[-1]), dev_med=float(np.median(d)), dev_p95=float(np.percentile(d, 95)), dev_max=float(d.max()), yaw_p95=float(np.percentile(yaw[ok], 95)), yaw_max=float(yaw[ok].max()),
                 z_range=float(opt[:, 3].max() - opt[:, 3].min()), n_pose=int(len(opt)), **loops(f"{run}_node.log"))
        res[tag] = r; json.dump(res, open(OUT, "w"))
        print(f"{tag:22s} dev med {r['dev_med']*100:7.1f} cm p95 {r['dev_p95']*100:8.1f} max {r['dev_max']:6.2f} m yaw max {r['yaw_max']:5.1f} | TLS <30 {100*r['nn_in30']:5.1f}% walls {100*r['wall_found']:5.1f}% off {r['wall_off_med']*100:4.1f} | loops radius {len(r['radius'])} btc acc {sum(x['acc'] for x in r['btc'])}/{len(r['btc'])} gated {r['gated']} jumprej {r['jumpreject']}", flush=True)
