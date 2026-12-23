#!/usr/bin/env python3
"""Test: rotate trajectory 180 deg about start position -> does it land on mapped corridors?"""
import os as _os  # [repo] data location: set UROP_ROOT to the lab data folder (contains data/, presentation/)
UROP_ROOT = _os.environ.get("UROP_ROOT", ".")
TOOLS_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import numpy as np, open3d as o3d
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = f"{UROP_ROOT}/data"
OUT = f"{UROP_ROOT}/presentation/meeting_0904/figs"

fig, axs = plt.subplots(1, 2, figsize=(16, 8.5))
for ax, key, run, mp in [
    (axs[0], "12f", f"{D}/results/paloc_ros2/r2paloc_12f_rep1/12th_floor/optimized_poses_tum.txt",
     f"{D}/prior_map/12th_floor.pcd"),
    (axs[1], "1213", f"{D}/results/paloc_ros2/r2paloc_1213_rep1/1213th_floor/optimized_poses_tum.txt",
     f"{D}/prior_map/1213th_floor.pcd")]:
    opt = np.loadtxt(run)
    M = np.asarray(o3d.io.read_point_cloud(mp).points)
    P = opt[:,1:4]
    c = P[0].copy()
    Pf = P.copy()
    Pf[:,0] = 2*c[0] - P[:,0]   # 180deg about z through start = point reflection in xy
    Pf[:,1] = 2*c[1] - P[:,1]
    mm = (M[:,2] > -1.3) & (M[:,2] < 6.0)
    ax.scatter(M[mm,0], M[mm,1], s=0.05, c="gray", alpha=0.3)
    ax.plot(P[:,0], P[:,1], color="crimson", lw=1.3, alpha=0.7, label="as-run (current initial yaw)")
    ax.plot(Pf[:,0], Pf[:,1], color="royalblue", lw=1.6, label="flipped 180° about start")
    ax.scatter([c[0]],[c[1]], marker="*", s=150, c="k", zorder=5, label="start")
    ax.set_aspect("equal"); ax.grid(alpha=0.3); ax.legend(fontsize=10)
    ax.set_title(f"{key}: 180-deg-flip hypothesis test", fontsize=12)
fig.tight_layout()
fig.savefig(f"{OUT}/diag_flip180.png", dpi=130)
print("done")
