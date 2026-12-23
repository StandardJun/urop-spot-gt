#!/usr/bin/env python3
"""FIG2 v2: wall cross-section via PCA-aligned corridor slice, mid-height band."""
import os as _os  # [repo] data location: set UROP_ROOT to the lab data folder (contains data/, presentation/)
UROP_ROOT = _os.environ.get("UROP_ROOT", ".")
TOOLS_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = f"{UROP_ROOT}/data/results"
OUT = f"{UROP_ROOT}/presentation/meeting_0904/figs"

def load_pcd(path):
    with open(path, "rb") as f:
        n = 0
        while True:
            n += 1
            if f.readline().decode("ascii", "replace").startswith("DATA"):
                break
    df = pd.read_csv(path, skiprows=n, sep=" ", header=None,
                     names=["x","y","z","i"], dtype=np.float32, engine="c", na_filter=False)
    return df[["x","y","z"]].to_numpy()

def wall_profile(P, zx, zy):
    m = (P[:,0]>zx[0]) & (P[:,0]<zx[1]) & (P[:,1]>zy[0]) & (P[:,1]<zy[1])
    S = P[m]
    xy = S[:,:2] - S[:,:2].mean(0)
    C = np.cov(xy.T); w, V = np.linalg.eigh(C)
    axis = V[:, np.argmax(w)]          # corridor direction
    normal = V[:, np.argmin(w)]
    along = xy @ axis; perp = xy @ normal
    # 2m-long slice mid-corridor
    sm = np.abs(along - np.median(along)) < 1.0
    z = S[sm, 2]
    zl, zh = np.quantile(z, [0.35, 0.65])   # mid-height band (exclude floor/ceiling)
    keep = sm.copy()
    keep[sm] = (z > zl) & (z < zh)
    return perp[keep]

zx, zy = [-7.5, 1.5], [-28, -12]
old = load_pcd(f"{BASE}/paloc_corriloop_official/rep2/CorriLoop/global_pcd_lidar.pcd")
p_old = wall_profile(old, zx, zy); del old
new = load_pcd(f"{BASE}/paloc_ros2/r2paloc_corri_rep1/CorriLoop/global_pcd_lidar.pcd")
p_new = wall_profile(new, zx, zy); del new

fig, axs = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True)
bins = np.arange(-2.5, 2.5, 0.02)
for ax, p, col, ttl in [(axs[0], p_old, "crimson", "BEFORE (FAST-LIO2 FE): walls smeared over ~1 m"),
                        (axs[1], p_new, "royalblue", "AFTER (FAST-LIVO2 FE): sharp single-sheet walls")]:
    ax.hist(p, bins=bins, color=col, alpha=0.9)
    ax.set_title(ttl, fontsize=11, loc="left")
    ax.grid(alpha=0.3); ax.set_ylabel("points")
    # FWHM-ish width of each wall peak
    h, e = np.histogram(p, bins=bins)
    ax.set_ylim(0, h.max()*1.22)
    for side in [p[p<0], p[p>=0]]:
        if len(side) < 100: continue
        q1, q9 = np.quantile(side[np.abs(side-np.median(side))<0.8], [0.1, 0.9])
        ax.annotate(f"width {q9-q1:.2f} m", xy=(np.median(side), h.max()*1.06),
                    ha="center", fontsize=10, color=col, fontweight="bold")
axs[1].set_xlabel("distance across corridor [m] (2 m slice, mid-height band)")
fig.suptitle("Wall cross-section: same corridor slice, before/after front-end swap", fontsize=12)
fig.tight_layout(rect=[0,0,1,0.95])
fig.savefig(f"{OUT}/fig2b_wall_profile.png", dpi=150)
print("done")
