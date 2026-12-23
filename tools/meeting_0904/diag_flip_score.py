#!/usr/bin/env python3
"""Quantitative: accumulated run cloud vs prior map under candidate placements."""
import os as _os  # [repo] data location: set UROP_ROOT to the lab data folder (contains data/, presentation/)
UROP_ROOT = _os.environ.get("UROP_ROOT", ".")
TOOLS_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import numpy as np, pandas as pd, open3d as o3d
from scipy.spatial import cKDTree

D = f"{UROP_ROOT}/data"

def load_pcd_ascii(path):
    with open(path, "rb") as f:
        n = 0
        while True:
            n += 1
            if f.readline().decode("ascii", "replace").startswith("DATA"):
                break
    df = pd.read_csv(path, skiprows=n, sep=" ", header=None,
                     names=["x","y","z","i"], dtype=np.float32, engine="c", na_filter=False)
    return df[["x","y","z"]].to_numpy()

def vox(P, s):
    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(P.astype(np.float64))
    return np.asarray(pc.voxel_down_sample(s).points)

for key, run, mp in [
    ("12f", f"{D}/results/paloc_ros2/r2paloc_12f_rep1/12th_floor", f"{D}/prior_map/12th_floor.pcd"),
    ("1213", f"{D}/results/paloc_ros2/r2paloc_1213_rep1/1213th_floor", f"{D}/prior_map/1213th_floor.pcd")]:
    C = load_pcd_ascii(f"{run}/global_pcd_lidar.pcd")
    C = vox(C, 0.3)
    M = vox(np.asarray(o3d.io.read_point_cloud(mp).points), 0.2)
    tree = cKDTree(M)
    opt = np.loadtxt(f"{run}/optimized_poses_tum.txt")
    c0 = opt[0,1:3]
    F = C.copy()
    F[:,0] = 2*c0[0] - C[:,0]
    F[:,1] = 2*c0[1] - C[:,1]
    for tag, X in [("as-run", C), ("flip180", F)]:
        d, _ = tree.query(X, k=1, workers=-1)
        print(f"{key:5s} {tag:8s} n={len(X):7d} med={np.median(d):6.2f} m  "
              f"p25={np.percentile(d,25):6.2f}  within0.5m={100*np.mean(d<0.5):5.1f}%  "
              f"within1m={100*np.mean(d<1.0):5.1f}%", flush=True)
    del C, F, M
