#!/usr/bin/env python3
"""Hypothesis: PALoc pairs keyframe cloud k with odometry/pose of k+s. Build FE-scan maps with pose index shifted by s,
measure fig10 widths and nn-distance of PALoc's own map (C) to each variant. The s that reproduces C wins."""
import os as _os  # [repo] data location: set UROP_ROOT to the lab data folder (contains data/, presentation/)
UROP_ROOT = _os.environ.get("UROP_ROOT", ".")
TOOLS_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys, re, numpy as np, open3d as o3d
from pathlib import Path
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
sys.path.insert(0, str(Path(__file__).parent))
from fe_map_metrics import read_bag
from diag_common import load_pcd_ascii
key, bag, run = sys.argv[1:4]
D = f"{UROP_ROOT}"
src = open(f"{D}/presentation/meeting_0904/tools/fig10_urop_wall_profile.py").read().split("fig, axs")[0]
_a = sys.argv; sys.argv = _a[:1]; ns = {}; exec(src, ns); sys.argv = _a; profile, width, best_region = ns["profile"], ns["width"], ns["best_region"]
TLS = f"{D}/data/prior_map/{'12th_floor' if key=='12f' else '1213th_floor'}.pcd"
M = np.asarray(o3d.io.read_point_cloud(TLS).points); zb = (-1.5, 1.5); zx, zy = best_region(M, zb)
def clean(c):
    c = c[np.isfinite(c).all(1)]; n = np.linalg.norm(c, axis=1); return c[(n > 0.8) & (n < 30)]
poses, clouds = read_bag(bag); keys = sorted(set(poses) & set(clouds)); kt = np.array(keys) * 1e-9
opt = np.loadtxt(f"{run}/optimized_poses_tum.txt")
idx = [int(np.argmin(np.abs(kt - r[0]))) for r in opt]; ok = [abs(kt[i] - r[0]) < 0.03 for i, r in zip(idx, opt)]
print(f"# {key}: keyframes {len(opt)}, stamp-matched {sum(ok)}; fig10 region x{zx} y{zy}")
PC = load_pcd_ascii(f"{run}/global_pcd_lidar.pcd"); treeC = cKDTree(PC[::5])
wc = width(profile(PC, zx, zy, zb)); print(f"  C PALoc map          width {wc[0]:.3f}/{wc[1]:.3f}")
sel = (PC[:,0]>zx[0])&(PC[:,0]<zx[1])&(PC[:,1]>zy[0])&(PC[:,1]<zy[1])&(PC[:,2]>zb[0])&(PC[:,2]<zb[1]); Cbox = PC[sel][::3]
for s in (-2, -1, 0, 1, 2):
    P = []
    for j, (i, row) in enumerate(zip(idx, opt)):
        jj = j + s
        if not ok[j] or jj < 0 or jj >= len(opt): continue
        R = Rot.from_quat(opt[jj][4:8]).as_matrix(); t = opt[jj][1:4]
        P.append(clean(clouds[keys[i]]) @ R.T + t)
    P = np.concatenate(P); w = width(profile(P, zx, zy, zb))
    selP = (P[:,0]>zx[0])&(P[:,0]<zx[1])&(P[:,1]>zy[0])&(P[:,1]<zy[1])&(P[:,2]>zb[0])&(P[:,2]<zb[1])
    d = cKDTree(P[selP]).query(Cbox, k=1, workers=-1)[0]
    print(f"  cloud k @ pose k{s:+d}: width {w[0]:.3f}/{w[1]:.3f}   C-box -> variant nn dist: med {np.median(d)*100:.1f} cm  p90 {np.percentile(d,90)*100:.1f} cm")
