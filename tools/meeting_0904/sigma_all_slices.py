#!/usr/bin/env python3
"""Map-wide density-robust wall sharpness: for every straight-corridor slice (from PALoc optimized trajectory),
MAD-sigma of points within +-0.2 m of each wall peak, for TLS / C (PALoc map) / B (FE scans @ opt poses) / A (FE-only @ INIT).
Also flags slices visited twice (revisit) using pose times inside the box."""
import os as _os  # [repo] data location: set UROP_ROOT to the lab data folder (contains data/, presentation/)
UROP_ROOT = _os.environ.get("UROP_ROOT", ".")
TOOLS_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys, re, numpy as np, open3d as o3d
from pathlib import Path
from scipy.spatial.transform import Rotation as Rot
sys.path.insert(0, str(Path(__file__).parent))
from fe_map_metrics import read_bag
from fe_map_metrics2 import slices
from diag_common import load_pcd_ascii
key, bag, run, yml = sys.argv[1:5]
D = f"{UROP_ROOT}"
INIT = np.array([float(x) for x in re.search(r"initial_pose: \[([^\]]*)\]", open(yml).read()).group(1).split(",")]).reshape(4, 4)
TLS = f"{D}/data/prior_map/{'12th_floor' if key=='12f' else '1213th_floor'}.pcd"
def clean(c):
    c = c[np.isfinite(c).all(1)]; n = np.linalg.norm(c, axis=1); return c[(n > 0.8) & (n < 30)]
poses, clouds = read_bag(bag); keys = sorted(set(poses) & set(clouds)); kt = np.array(keys) * 1e-9
t0, R0 = poses[keys[0]]; T0 = np.eye(4); T0[:3,:3] = R0; T0[:3,3] = t0; Aff = INIT @ np.linalg.inv(T0)
PA = np.concatenate([clean(clouds[k]) @ poses[k][1].T + poses[k][0] for k in keys]); PA = PA @ Aff[:3,:3].T + Aff[:3,3]
opt = np.loadtxt(f"{run}/optimized_poses_tum.txt"); PB, traj = [], []
for row in opt:
    i = np.argmin(np.abs(kt - row[0]))
    if abs(kt[i] - row[0]) > 0.03: continue
    R = Rot.from_quat(row[4:8]).as_matrix(); t = row[1:4]; PB.append(clean(clouds[keys[i]]) @ R.T + t); traj.append((row[0]-opt[0,0], t, R))
PB = np.concatenate(PB); PC = load_pcd_ascii(f"{run}/global_pcd_lidar.pcd"); M = np.asarray(o3d.io.read_point_cloud(TLS).points)
tt = np.array([t[0] for t in traj]); pos = np.array([t[1] for t in traj])
def sig(perp):
    out = []
    h, e = np.histogram(perp, bins=np.arange(-8, 8, 0.02)); ctr = e[:-1] + 0.01
    for side in (ctr < -0.7, ctr > 0.7):
        if h[side].max() < 100: out.append(np.nan); continue
        pk = ctr[side][np.argmax(h[side])]; near = perp[np.abs(perp - pk) < 0.2]; out.append(1.4826 * np.median(np.abs(near - np.median(near))))
    return out
acc = {k: [] for k in "ABCT"}; acc_single = {k: [] for k in "ABCT"}; acc_re = {k: [] for k in "ABCT"}
print(f"# {key}: MAD-sigma [cm] per wall (L/R)   A FE-only | B FE@opt | C PALoc map | T TLS")
for k, (c, hd, L) in enumerate(slices(traj)):
    nrm = np.array([-hd[1], hd[0]])
    inside = (np.abs((pos[:, :2]-c[:2]) @ hd) < L/2 + 2) & (np.abs((pos[:, :2]-c[:2]) @ nrm) < 3)
    revisit = np.any(np.diff(tt[inside]) > 5)
    def box(X):
        rel = X[:, :2] - c[:2]; along = rel @ hd; perp = rel @ nrm
        return perp[(np.abs(along) < L/2) & (np.abs(perp) < 6) & (np.abs(X[:, 2] - c[2]) < 0.3)]
    ws = {nm: sig(box(X)) for nm, X in (("A", PA), ("B", PB), ("C", PC), ("T", M))}
    print(f"  slice{k:2d} ({c[0]:6.1f},{c[1]:6.1f}) {'REVISIT' if revisit else 'single '} " + " | ".join(f"{nm} {w[0]*100:4.1f}/{w[1]*100:4.1f}" for nm, w in ws.items()))
    for side in (0, 1):
        if all(np.isfinite(ws[nm][side]) for nm in "ABCT"):
            for nm in "ABCT": acc[nm].append(ws[nm][side]); (acc_re if revisit else acc_single)[nm].append(ws[nm][side])
for lbl, a in (("all", acc), ("single-pass", acc_single), ("revisit", acc_re)):
    if a["T"]: print(f"median sigma [cm] {lbl:12s} (n={len(a['T'])}): " + "  ".join(f"{nm} {np.median(v)*100:.1f}" for nm, v in a.items()))
