#!/usr/bin/env python3
"""After yaw180 runs: score placement + map-ICP acceptance + quick overlay."""
import os as _os  # [repo] data location: set UROP_ROOT to the lab data folder (contains data/, presentation/)
UROP_ROOT = _os.environ.get("UROP_ROOT", ".")
TOOLS_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import numpy as np, pandas as pd, open3d as o3d, re, sys
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = f"{UROP_ROOT}/data"
OUT = f"{UROP_ROOT}/presentation/meeting_0904/figs"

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

fig, axs = plt.subplots(1, 2, figsize=(16, 8.5))
for ax, key, seq, mp in [
    (axs[0], "12f", "12th_floor", f"{D}/prior_map/12th_floor.pcd"),
    (axs[1], "1213", "1213th_floor", f"{D}/prior_map/1213th_floor.pcd")]:
    run = f"{D}/results/paloc_ros2/r2paloc_{key}_yaw180/{seq}"
    log = f"{D}/results/paloc_ros2/r2paloc_{key}_yaw180_node.log"
    txt = open(log, errors="replace").read()
    n_succ = len(re.findall(r"Global ICP SUCCESS", txt))
    n_fail = len(re.findall(r"Global ICP failed", txt))
    n_jump = len(re.findall(r"JUMP REJECT", txt))
    n_small = len(re.findall(r"SMALLMAP", txt))
    C = vox(load_pcd_ascii(f"{run}/global_pcd_lidar.pcd"), 0.3)
    M = vox(np.asarray(o3d.io.read_point_cloud(mp).points), 0.2)
    d, _ = cKDTree(M).query(C, k=1, workers=-1)
    print(f"{key}: ICP SUCCESS {n_succ} / failed {n_fail} / JUMP-REJ {n_jump} / SMALLMAP {n_small}")
    print(f"{key}: cloud-to-map med={np.median(d):.2f} m  p25={np.percentile(d,25):.2f}  "
          f"<0.5m {100*np.mean(d<0.5):.1f}%  <1m {100*np.mean(d<1.0):.1f}%", flush=True)
    opt = np.loadtxt(f"{run}/optimized_poses_tum.txt")
    mm = (M[:,2] > -1.3) & (M[:,2] < 6.0)
    ax.scatter(M[mm,0], M[mm,1], s=0.08, c="gray", alpha=0.35)
    sc = ax.scatter(opt[:,1], opt[:,2], s=2.5, c=opt[:,0]-opt[0,0], cmap="viridis")
    ax.scatter([opt[0,1]],[opt[0,2]], marker="*", s=150, c="k", zorder=5)
    ax.set_aspect("equal"); ax.grid(alpha=0.3)
    ax.set_title(f"{key} yaw-corrected: optimized trajectory on map", fontsize=12)
    plt.colorbar(sc, ax=ax, label="t [s]", shrink=0.7)
fig.tight_layout()
fig.savefig(f"{OUT}/diag_yaw180_result.png", dpi=130)
print("overlay saved", flush=True)
