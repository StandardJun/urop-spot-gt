#!/usr/bin/env python3
"""FE-only accumulated cloud -> map frame via PALoc initial_pose (T_w<-imu of first odom pose), then per straight-corridor
slice: wall p10-90 width of FE cloud vs TLS prior map on the identical box. Also floor tilt in map frame and
FE-cloud-to-TLS nearest distance (global placement sanity)."""
import os as _os  # [repo] data location: set UROP_ROOT to the lab data folder (contains data/, presentation/)
UROP_ROOT = _os.environ.get("UROP_ROOT", ".")
TOOLS_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys, numpy as np, open3d as o3d
from pathlib import Path
from scipy.spatial import cKDTree
sys.path.insert(0, str(Path(__file__).parent))
from fe_map_metrics import read_bag, accumulate, floor_tilt
from fe_map_metrics2 import slices, width_stats, scan_rates

INIT = np.array([-0.153442515814, 0.988157575663, 0.0, -2.43510830196, -0.988157575663, -0.153442515814, 0.0, -19.540890917, 0.0, 0.0, 1.0, -0.361163835583, 0.0, 0.0, 0.0, 1.0]).reshape(4, 4)
TLS = f"{UROP_ROOT}/data/prior_map/12th_floor.pcd"

def main(p):
    poses, clouds = read_bag(p); P, T, traj = accumulate(poses, clouds)
    t0, R0 = traj[0][1], traj[0][2]; T0 = np.eye(4); T0[:3, :3] = R0; T0[:3, 3] = t0
    A = INIT @ np.linalg.inv(T0)                        # map <- odom frame
    Pm = P @ A[:3, :3].T + A[:3, 3]
    trajm = [(t, A[:3, :3] @ pos + A[:3, 3], A[:3, :3] @ R) for t, pos, R in traj]
    M = np.asarray(o3d.io.read_point_cloud(TLS).points)
    tilt, az, dz, n = floor_tilt(Pm, trajm); tiltM, azM, _, _ = floor_tilt(M, trajm)
    tree = cKDTree(M[::3]); d, _ = tree.query(Pm[::50], k=1, workers=-1)
    print(f"# {Path(p).name}: map-frame floor tilt FE {tilt:.2f} deg (az {az:.0f}) | TLS {tiltM:.2f} deg | FE->TLS nn dist med {np.median(d):.3f} m, <0.3m {100*np.mean(d<0.3):.0f}%")
    S = slices(trajm); wf, wt = [], []
    for k, (c, hd, L) in enumerate(S):
        nrm = np.array([-hd[1], hd[0]])
        def box(X):
            rel = X[:, :2] - c[:2]; along = rel @ hd; perp = rel @ nrm
            m = (np.abs(along) < L/2) & (np.abs(perp) < 6) & (np.abs(X[:, 2] - c[2]) < 0.3); return perp[m]
        a, b = width_stats(box(Pm)), width_stats(box(M))
        print(f"  slice{k} c=({c[0]:6.1f},{c[1]:6.1f}) L={L:4.1f}  FE L/R={a[0]:.2f}/{a[1]:.2f}   TLS L/R={b[0]:.2f}/{b[1]:.2f}")
        for x, y in zip(a, b):
            if np.isfinite(x) and np.isfinite(y): wf.append(x); wt.append(y)
    wf, wt = np.array(wf), np.array(wt)
    print(f"wall p10-90: FE median {np.median(wf):.3f} m | TLS median {np.median(wt):.3f} m | FE-TLS per-wall median {np.median(wf-wt):+.3f} m (n={len(wf)})")

if __name__ == "__main__":
    for p in sys.argv[1:]: main(p)
