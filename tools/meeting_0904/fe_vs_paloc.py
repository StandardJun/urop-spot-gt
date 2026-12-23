#!/usr/bin/env python3
"""Same FE scans, three pose sources, identical slice boxes (from PALoc optimized trajectory), TLS as reference:
 (A) FE-only poses placed by INIT   (B) FE scans @ PALoc optimized keyframe poses   (C) PALoc's own global_pcd_lidar.pcd
Tells whether wall thickening is introduced by the FE scans/poses or by the PALoc stage."""
import sys, numpy as np, open3d as o3d
from pathlib import Path
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
sys.path.insert(0, str(Path(__file__).parent))
from fe_map_metrics import read_bag, floor_tilt
from fe_map_metrics2 import slices, width_stats
from fe_vs_tls import INIT, TLS
from diag_common import load_pcd_ascii

bag, run = sys.argv[1], sys.argv[2]
poses, clouds = read_bag(bag)
opt = np.loadtxt(f"{run}/optimized_poses_tum.txt")
M = np.asarray(o3d.io.read_point_cloud(TLS).points); tree = cKDTree(M[::3])
extR = np.array([[-0.999284,-0.035664,0.012672],[0.035733,-0.999348,0.005261],[0.012476,0.00571,0.999906]]); extT = np.array([-0.08715,0.001092,0.089578])

def clean(c):
    c = c[np.isfinite(c).all(1)]; n = np.linalg.norm(c, axis=1); return c[(n > 0.8) & (n < 30)]
keys = sorted(set(poses) & set(clouds)); kt = np.array(keys) * 1e-9
# (A) FE-only
t0, R0 = poses[keys[0]]; T0 = np.eye(4); T0[:3,:3] = R0; T0[:3,3] = t0; A = INIT @ np.linalg.inv(T0)
PA = np.concatenate([clean(clouds[k]) @ poses[k][1].T + poses[k][0] for k in keys]); PA = PA @ A[:3,:3].T + A[:3,3]
# (B) FE scans at optimized keyframe poses (stamp match), two frame hypotheses
PB, PB2, trajB, nmatch = [], [], [], 0
for row in opt:
    i = np.argmin(np.abs(kt - row[0]))
    if abs(kt[i] - row[0]) > 0.03: continue
    nmatch += 1; c = clean(clouds[keys[i]]); R = Rot.from_quat(row[4:8]).as_matrix(); t = row[1:4]
    PB.append(c @ R.T + t)                                   # pose = T_w<-imu, scan in imu frame
    PB2.append(((c - extT) @ extR) @ R.T + t)                # pose = T_w<-lidar, scan imu->lidar first
    trajB.append((row[0] - opt[0,0], t, R))
PB, PB2 = np.concatenate(PB), np.concatenate(PB2)
dB = tree.query(PB[::50], k=1, workers=-1)[0]; dB2 = tree.query(PB2[::50], k=1, workers=-1)[0]
print(f"keyframes matched {nmatch}/{len(opt)} | nn->TLS med: pose-as-imu {np.median(dB):.3f} m, pose-as-lidar {np.median(dB2):.3f} m")
if np.median(dB2) < np.median(dB): PB = PB2; print("  -> using pose-as-lidar hypothesis")
# (C) PALoc own map
PC = load_pcd_ascii(f"{run}/global_pcd_lidar.pcd"); dC = tree.query(PC[::50], k=1, workers=-1)[0]
dA = tree.query(PA[::50], k=1, workers=-1)[0]
print(f"nn->TLS med: A FE-only {np.median(dA):.3f} | B FE@opt {np.median(dB):.3f} | C PALoc map {np.median(dC):.3f}  (pts {len(PA)}/{len(PB)}/{len(PC)})")
for nm, X in (("A", PA), ("B", PB), ("C", PC)): print(f"floor tilt {nm}: {floor_tilt(X, trajB)[0]:.2f} deg")
S = slices(trajB); acc = {k: [] for k in "ABCT"}
for k, (c, hd, L) in enumerate(S):
    nrm = np.array([-hd[1], hd[0]])
    def box(X):
        rel = X[:, :2] - c[:2]; along = rel @ hd; perp = rel @ nrm
        return perp[(np.abs(along) < L/2) & (np.abs(perp) < 6) & (np.abs(X[:, 2] - c[2]) < 0.3)]
    ws = {nm: width_stats(box(X)) for nm, X in (("A", PA), ("B", PB), ("C", PC), ("T", M))}
    print(f"  slice{k} c=({c[0]:6.1f},{c[1]:6.1f}) L={L:4.1f} " + "  ".join(f"{nm} {w[0]:.2f}/{w[1]:.2f}" for nm, w in ws.items()))
    for side in (0, 1):
        if all(np.isfinite(ws[nm][side]) for nm in "ABCT"):
            for nm in "ABCT": acc[nm].append(ws[nm][side])
print("wall p10-90 median over common walls (n=%d): " % len(acc["T"]) + "  ".join(f"{nm} {np.median(v):.3f}" for nm, v in acc.items()))
print("per-wall excess over TLS, median:            " + "  ".join(f"{nm} {np.median(np.array(acc[nm])-np.array(acc['T'])):+.3f}" for nm in "ABC"))
