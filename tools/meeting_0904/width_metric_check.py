#!/usr/bin/env python3
"""Is fig10's width a density artifact? For TLS / C (PALoc map, per-scan 0.1 voxel) / B (full FE scans @ opt poses) /
B_ds (B with per-scan 0.1 voxel like PALoc) compute: fig10 q10-q90 width, peak-based FWHM, MAD-sigma within +-0.2 m of peak,
and clutter fraction (points 0.3-0.8 m inside of the wall peak / points within 0.1 m of peak)."""
import os as _os  # [repo] data location: set UROP_ROOT to the lab data folder (contains data/, presentation/)
UROP_ROOT = _os.environ.get("UROP_ROOT", ".")
TOOLS_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys, numpy as np, open3d as o3d
from pathlib import Path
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
def vox(P, s):
    pc = o3d.geometry.PointCloud(); pc.points = o3d.utility.Vector3dVector(P.astype(np.float64)); return np.asarray(pc.voxel_down_sample(s).points)
def clean(c, rmin=0.8):
    c = c[np.isfinite(c).all(1)]; n = np.linalg.norm(c, axis=1); return c[(n > rmin) & (n < 30)]
poses, clouds = read_bag(bag); keys = sorted(set(poses) & set(clouds)); kt = np.array(keys) * 1e-9
opt = np.loadtxt(f"{run}/optimized_poses_tum.txt"); PB, PBd = [], []
for row in opt:
    i = np.argmin(np.abs(kt - row[0]))
    if abs(kt[i] - row[0]) > 0.03: continue
    R = Rot.from_quat(row[4:8]).as_matrix(); t = row[1:4]; c = clean(clouds[keys[i]], 0.0)
    PB.append(c @ R.T + t); PBd.append(vox(c, 0.1) @ R.T + t)
PB, PBd = np.concatenate(PB), np.concatenate(PBd)
PC = load_pcd_ascii(f"{run}/global_pcd_lidar.pcd")
def robust(p):
    out = []
    for side in [p[p < 0], p[p >= 0]]:
        if len(side) < 50: out.append((np.nan,)*4); continue
        h, e = np.histogram(side, bins=np.arange(side.min(), side.max() + 0.02, 0.02)); ctr = e[:-1] + 0.01
        pk = ctr[np.argmax(h)]; half = h.max() / 2; above = ctr[h >= half]; fwhm = above.max() - above.min()
        near = side[np.abs(side - pk) < 0.2]; sig = 1.4826 * np.median(np.abs(near - np.median(near)))
        core = np.sum(np.abs(side - pk) < 0.1); inward = np.sum((np.abs(side - pk) > 0.3) & (np.abs(side - pk) < 0.8))
        out.append((fwhm, sig, inward / max(core, 1), pk))
    return out
print(f"# {key} fig10 region x{zx} y{zy}   columns: fig10 q10-90 | FWHM | MAD-sigma | clutter ratio(inward 0.3-0.8 / core<0.1)")
for nm, X in (("TLS", M), ("C PALoc map", PC), ("B FE@opt full", PB), ("B_ds 0.1 voxel", PBd)):
    p = profile(X, zx, zy, zb); w = width(p); r = robust(p)
    print(f"  {nm:15s} n={len(p):7d}  L: {w[0]:.2f} | {r[0][0]:.2f} | {r[0][1]:.3f} | {r[0][2]:.2f}    R: {w[1]:.2f} | {r[1][0]:.2f} | {r[1][1]:.3f} | {r[1][2]:.2f}")
