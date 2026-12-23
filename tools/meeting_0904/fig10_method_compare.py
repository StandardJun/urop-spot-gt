#!/usr/bin/env python3
"""Apply fig10's exact region/profile/width method to: TLS, PALoc map (C), FE scans@PALoc poses (B), FE-only@INIT (A).
usage: fig10_method_compare.py <key 12f|1213> <fe_odom_bag> <paloc_run_dir> <paloc_yaml>"""
import os as _os  # [repo] data location: set UROP_ROOT to the lab data folder (contains data/, presentation/)
UROP_ROOT = _os.environ.get("UROP_ROOT", ".")
TOOLS_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys, re, numpy as np, open3d as o3d
from pathlib import Path
from scipy.spatial.transform import Rotation as Rot
sys.path.insert(0, str(Path(__file__).parent))
from fe_map_metrics import read_bag
from diag_common import load_pcd_ascii
key, bag, run, yml = sys.argv[1:5]
D = f"{UROP_ROOT}"
src = open(f"{D}/presentation/meeting_0904/tools/fig10_urop_wall_profile.py").read().split("fig, axs")[0]
_argv = sys.argv; sys.argv = _argv[:1]; ns = {}; exec(src, ns); sys.argv = _argv; profile, width, best_region = ns["profile"], ns["width"], ns["best_region"]
INIT = np.array([float(x) for x in re.search(r"initial_pose: \[([^\]]*)\]", open(yml).read()).group(1).split(",")]).reshape(4, 4)
TLS = f"{D}/data/prior_map/{'12th_floor' if key=='12f' else '1213th_floor'}.pcd"
extR = np.array([[-0.999284,-0.035664,0.012672],[0.035733,-0.999348,0.005261],[0.012476,0.00571,0.999906]]); extT = np.array([-0.08715,0.001092,0.089578])
def clean(c):
    c = c[np.isfinite(c).all(1)]; n = np.linalg.norm(c, axis=1); return c[(n > 0.8) & (n < 30)]
poses, clouds = read_bag(bag); keys = sorted(set(poses) & set(clouds)); kt = np.array(keys) * 1e-9
t0, R0 = poses[keys[0]]; T0 = np.eye(4); T0[:3,:3] = R0; T0[:3,3] = t0; Aff = INIT @ np.linalg.inv(T0)
PA = np.concatenate([clean(clouds[k]) @ poses[k][1].T + poses[k][0] for k in keys]); PA = PA @ Aff[:3,:3].T + Aff[:3,3]
opt = np.loadtxt(f"{run}/optimized_poses_tum.txt"); PB = []
for row in opt:
    i = np.argmin(np.abs(kt - row[0]))
    if abs(kt[i] - row[0]) > 0.03: continue
    PB.append(clean(clouds[keys[i]]) @ Rot.from_quat(row[4:8]).as_matrix().T + row[1:4])
PB = np.concatenate(PB)
PC = load_pcd_ascii(f"{run}/global_pcd_lidar.pcd"); M = np.asarray(o3d.io.read_point_cloud(TLS).points)
zb = (-1.5, 1.5); zx, zy = best_region(M, zb); print(f"# {key}: fig10 region x{zx} y{zy}")
for nm, X in (("TLS", M), ("C PALoc map", PC), ("B FE@opt", PB), ("A FE-only", PA)):
    try: w = width(profile(X, zx, zy, zb)); print(f"  {nm:12s} fig10 width L/R = {w[0]:.3f} / {w[1]:.3f}")
    except Exception as e: print(f"  {nm:12s} failed: {e}")
# same but sweep all candidate regions where TLS is sharp (<0.12) to avoid single-region luck
print("  region sweep (TLS sharp regions only): TLS | C | B | A")
for cz in ns["CANDS"]:
    try:
        wt = width(profile(M, *cz, zb))
        if not np.all(np.isfinite(wt)) or max(wt) > 0.12: continue
        ws = [width(profile(X, *cz, zb)) for X in (PC, PB, PA)]
        print(f"   x{cz[0]} y{cz[1]}: " + " | ".join(f"{a[0]:.2f}/{a[1]:.2f}" for a in [wt] + ws))
    except Exception: pass
