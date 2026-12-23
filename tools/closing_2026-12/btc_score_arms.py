#!/usr/bin/env python3
"""Trajectory/map accuracy for the three loop arms (2026-12-01):
  A base  = original radius-search loop (standard config), B raw = BTC candidates (default config, no pose gates), C tuned = tuned BTC + pose gates.
Metrics: APE vs GaRLILEO GT (2025 only; that GT is itself a PALoc product), TLS-only map metrics (independent), deviation from the validated reference trajectory, loop counts from the node log.
usage: btc_score_arms.py [seq...]"""
import os as _os  # [repo] data location: set UROP_ROOT to the lab data folder (contains data/, presentation/)
UROP_ROOT = _os.environ.get("UROP_ROOT", ".")
TOOLS_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys, os, re, json, numpy as np, open3d as o3d
from scipy.spatial import cKDTree
U = f"{UROP_ROOT}"; D = f"{U}/data/results"; sys.path.insert(0, _os.path.join(TOOLS_DIR, "closing_2026-11"))
import indep_score as I
ARMS = [("A_base", "r2btc_base_"), ("B_btc_raw", "r2btc_raw_"), ("C_btc_tuned", "r2btc_tuned_"), ("D_btc_tuned_jg", "r2btc_jg_")]
REFDIR = {"1213": f"{D}/paloc_ros2/r2closing_1213_initfix_strict"}
OUT = f"{U}/presentation/closing_2026-12/btc_arms.json"
def loops(log):
    s = open(log, errors="ignore").read() if os.path.exists(log) else ""
    c = re.findall(r"BTCLOOP cand .*? accepted (\d) icp ([\d.eE+-]+) corr ([\d.eE+-]+)", s)
    return dict(btc_cand=len(c), btc_gated=len(re.findall(r"BTCLOOP gated", s)), btc_accepted=sum(int(x[0]) for x in c), btc_acc_corr_max=max([float(x[2]) for x in c if x[0] == "1"], default=None),
                radius_loops=len(re.findall(r"ICP Loop detected!", s)), radius_failed=len(re.findall(r"LOOP ICP FAILED", s)) - (len(c) - sum(int(x[0]) for x in c)))
res = json.load(open(OUT)) if os.path.exists(OUT) else {}
for key in (sys.argv[1:] or ["corri", "bicorr", "12f", "1213"]):
    cfg = I.SEQ[key]; M = np.asarray(o3d.io.read_point_cloud(f"{U}/data/prior_map/{cfg['tls']}").points); tree = cKDTree(M[::2])
    refdir = REFDIR.get(key, cfg["ref"]); ref, rtraj = I.load_traj(refdir, cfg["sub"]); _, btraj = I.load_traj(cfg["ref"], cfg["sub"]); boxes = I.make_boxes(M, btraj)
    gt = np.loadtxt(f"{I.G}/{cfg['gt']}") if cfg["gt"] else None
    for arm, pre in ARMS:
        run = f"{D}/paloc_ros2/{pre}{key}"; f = f"{run}/{cfg['sub']}/optimized_poses_tum.txt"
        if not os.path.exists(f): print(f"{key:6s} {arm:12s} (not finished)"); continue
        tag = f"{key}|{arm}"
        if tag not in res:
            opt = np.loadtxt(f); r = I.score_cloud(I.load_pcd_ascii(f"{run}/{cfg['sub']}/global_pcd_lidar.pcd"), tree, boxes); r.pop("per_wall", None)
            r["ape"] = I.ape(gt, opt) if gt is not None else None
            p = np.stack([np.interp(opt[:, 0], ref[:, 0], ref[:, c]) for c in (1, 2, 3)], 1); ok = (opt[:, 0] >= ref[0, 0]) & (opt[:, 0] <= ref[-1, 0]); d = np.linalg.norm(opt[ok, 1:4] - p[ok], axis=1)
            r.update(dev_med=float(np.median(d)), dev_p95=float(np.percentile(d, 95)), dev_max=float(d.max()), z_range=float(opt[:, 3].max() - opt[:, 3].min()), n_pose=int(len(opt)), **loops(f"{run}_node.log"))
            res[tag] = r; json.dump(res, open(OUT, "w"), indent=1)
        r = res[tag]
        print(f"{key:6s} {arm:12s} APE {('%.3f' % r['ape']) if r['ape'] is not None else '  -  '} | vs ref med {r['dev_med']*100:6.1f} cm p95 {r['dev_p95']*100:7.1f} max {r['dev_max']:6.2f} m | TLS nn {r['nn_med']*100:5.1f} cm <30 {100*r['nn_in30']:5.1f}% wall found {100*r['wall_found']:5.1f}% off {r['wall_off_med']*100:4.1f} | z-range {r['z_range']:5.2f} | loops: radius {r['radius_loops']} | BTC cand {r['btc_cand']} gated {r['btc_gated']} accepted {r['btc_accepted']} (max corr {r['btc_acc_corr_max']})", flush=True)
