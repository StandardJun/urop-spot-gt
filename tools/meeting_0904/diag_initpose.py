#!/usr/bin/env python3
"""Overlay saved init_cloud (first scan @ initial pose) on prior map — registration check."""
import os as _os  # [repo] data location: set UROP_ROOT to the lab data folder (contains data/, presentation/)
UROP_ROOT = _os.environ.get("UROP_ROOT", ".")
TOOLS_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import numpy as np, open3d as o3d
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = f"{UROP_ROOT}/data"
OUT = f"{UROP_ROOT}/presentation/meeting_0904/figs"

for key, run, mp in [
    ("12f", f"{D}/results/paloc_ros2/r2paloc_12f_rep1/12th_floor/12th_floor_init_cloud.pcd",
     f"{D}/prior_map/12th_floor.pcd"),
    ("1213", f"{D}/results/paloc_ros2/r2paloc_1213_rep1/1213th_floor/1213th_floor_init_cloud.pcd",
     f"{D}/prior_map/1213th_floor.pcd")]:
    S = np.asarray(o3d.io.read_point_cloud(run).points)
    M = np.asarray(o3d.io.read_point_cloud(mp).points)
    print(key, "init cloud pts", len(S), "z", S[:,2].min(), S[:,2].max(),
          "| centroid", S.mean(0).round(2))
    fig, ax = plt.subplots(figsize=(9, 9))
    mm = (M[:,2] > -1.3) & (M[:,2] < 2.0)   # lower floor band
    ax.scatter(M[mm,0], M[mm,1], s=0.05, c="gray", alpha=0.35, label="prior map (12F band)")
    ax.scatter(S[:,0], S[:,1], s=0.3, c="crimson", alpha=0.6, label="first scan @ initial pose")
    ax.set_xlim(-25, 25); ax.set_ylim(-30, 20)
    ax.set_aspect("equal"); ax.legend(markerscale=20, fontsize=10)
    ax.set_title(f"{key}: init scan vs prior map (top-down)", fontsize=12)
    ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(f"{OUT}/diag_initpose_{key}.png", dpi=130)
    plt.close(fig)
    print("saved", key, flush=True)
