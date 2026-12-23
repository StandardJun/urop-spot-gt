#!/usr/bin/env python3
"""Per-floor trajectory vs map coverage diagnostic."""
import os as _os  # [repo] data location: set UROP_ROOT to the lab data folder (contains data/, presentation/)
UROP_ROOT = _os.environ.get("UROP_ROOT", ".")
TOOLS_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import numpy as np, open3d as o3d
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = f"{UROP_ROOT}/data"
OUT = f"{UROP_ROOT}/presentation/meeting_0904/figs"

# 1213: split by trajectory z (12F: z<1.5, 13F: z>3) vs map bands
opt = np.loadtxt(f"{D}/results/paloc_ros2/r2paloc_1213_rep1/1213th_floor/optimized_poses_tum.txt")
M = np.asarray(o3d.io.read_point_cloud(f"{D}/prior_map/1213th_floor.pcd").points)
fig, axs = plt.subplots(1, 2, figsize=(16, 8))
for ax, (zlo, zhi, mlo, mhi, ttl) in zip(axs, [
    (-2.0, 1.5, -1.3, 1.5, "12F part: traj z<1.5 vs map band z in (-1.3, 1.5)"),
    (3.0, 9.0, 2.8, 6.0, "13F part: traj z>3 vs map band z in (2.8, 6.0)")]):
    mm = (M[:,2] > mlo) & (M[:,2] < mhi)
    ax.scatter(M[mm,0], M[mm,1], s=0.05, c="gray", alpha=0.3)
    t = (opt[:,3] > zlo) & (opt[:,3] < zhi)
    sc = ax.scatter(opt[t,1], opt[t,2], s=2, c=opt[t,0]-opt[0,0], cmap="viridis")
    ax.set_aspect("equal"); ax.set_title(ttl, fontsize=11)
    ax.set_xlim(-30, 30); ax.set_ylim(-40, 40); ax.grid(alpha=0.3)
    plt.colorbar(sc, ax=ax, label="t [s]", shrink=0.7)
fig.suptitle("1213 sequence: trajectory (colored by time) vs matching map floor band", fontsize=13)
fig.tight_layout(rect=[0,0,1,0.95])
fig.savefig(f"{OUT}/diag_1213_floors.png", dpi=130)
print("1213 done", flush=True)

# 12F: covered portions (claimed 0-58% and 83-100%) vs 12F map band
opt = np.loadtxt(f"{D}/results/paloc_ros2/r2paloc_12f_rep1/12th_floor/optimized_poses_tum.txt")
M = np.asarray(o3d.io.read_point_cloud(f"{D}/prior_map/12th_floor.pcd").points)
n = len(opt)
fig, ax = plt.subplots(figsize=(9, 9))
mm = (M[:,2] > -1.3) & (M[:,2] < 1.5)
ax.scatter(M[mm,0], M[mm,1], s=0.05, c="gray", alpha=0.3)
i0, i1 = int(0.58*n), int(0.83*n)
ax.plot(opt[:i0,1], opt[:i0,2], color="royalblue", lw=2, label="0-58% (claimed covered)")
ax.plot(opt[i0:i1,1], opt[i0:i1,2], color="orange", lw=2, label="58-83% (claimed uncovered)")
ax.plot(opt[i1:,1], opt[i1:,2], color="green", lw=2, label="83-100% (claimed covered)")
ax.scatter([opt[0,1]],[opt[0,2]], marker="*", s=150, c="k", zorder=5)
ax.set_aspect("equal"); ax.legend(fontsize=10); ax.grid(alpha=0.3)
ax.set_title("12F: trajectory segments vs 12F map band", fontsize=12)
fig.tight_layout(); fig.savefig(f"{OUT}/diag_12f_segments.png", dpi=130)
print("12f done", flush=True)
