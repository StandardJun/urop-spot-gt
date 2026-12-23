#!/usr/bin/env python3
"""FIG1 (3-arm): BiCorridor accumulated map side view — original PALoc / FE swap only (original BE) / FE swap + stabilized BE."""
import os as _os  # [repo] data location: set UROP_ROOT to the lab data folder (contains data/, presentation/)
UROP_ROOT = _os.environ.get("UROP_ROOT", ".")
TOOLS_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
BASE = f"{UROP_ROOT}/data/results"
OUT = f"{UROP_ROOT}/presentation/meeting_0904/figs"
def load_pcd(path):
    with open(path, "rb") as f:
        n = 0
        while True:
            n += 1
            if f.readline().decode("ascii", "replace").startswith("DATA"): break
    df = pd.read_csv(path, skiprows=n, sep=" ", header=None, names=["x","y","z","i"], dtype=np.float32, engine="c", na_filter=False)
    return df[["x","y","z"]].to_numpy()
def dens(ax, a, b, rng, binsize):
    bins = [max(int((rng[0][1]-rng[0][0])/binsize), 10), max(int((rng[1][1]-rng[1][0])/binsize), 10)]
    h, xe, ye = np.histogram2d(a, b, bins=bins, range=rng)
    ax.imshow(np.log1p(h.T), origin="lower", cmap="gray_r", extent=[xe[0], xe[-1], ye[0], ye[-1]], aspect="equal", interpolation="nearest")
ARMS = [
 (f"{BASE}/paloc_bicorridor_official/rep1/BiCorridor/global_pcd_lidar.pcd", "crimson",
  "① original PALoc — FAST-LIO2 FE + original back-end  (APE RMSE 2.43 m)", "two floors collapsed into one (inter-floor re-snap)"),
 (f"{BASE}/paloc_extfe/bicorr_extfe_rep1/BiCorridor/global_pcd_lidar.pcd", "mediumpurple",
  "② front-end swapped only — FAST-LIVO2 FE + original back-end  (APE RMSE 2.00 m; other rep 15.8 m)", "still collapses: false 12F↔13F loop closures pull the graph"),
 (f"{BASE}/paloc_ros2/r2std_bicorr_rep3/BiCorridor/global_pcd_lidar.pcd", "royalblue",
  "③ front-end swap + stabilized back-end — z-crop, loop guard, jump guard  (APE RMSE 0.10 m)", "floor transition +4.2 m preserved"),
]
fig, axs = plt.subplots(3, 1, figsize=(14, 11.5), sharex=True)
rng = [[-12, 21], [-2.5, 7.0]]
for ax, (p, col, ttl, note) in zip(axs, ARMS):
    P = load_pcd(p); m = (P[:,1] > -45) & (P[:,1] < 10)
    dens(ax, P[m,0], P[m,2], rng, 0.03); del P
    ax.set_ylabel("z [m]"); ax.set_title(ttl, fontsize=11.5, loc="left", color=col)
    ax.text(20.5, 6.3, note, fontsize=10.5, color=col, ha="right", va="top", bbox=dict(fc="white", ec="none", alpha=0.8))
axs[2].annotate("13F", xy=(-9, 4.6), fontsize=12, color="royalblue"); axs[2].annotate("12F", xy=(-9, 0.4), fontsize=12, color="royalblue")
axs[2].set_xlabel("x [m]  (side view, accumulated PALoc map)")
fig.suptitle("BiCorridor (12F→13F stairs): accumulated map, side view — original / FE only / FE + BE", fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.97]); fig.savefig(f"{OUT}/fig1_bicorr_floor_3arm.png", dpi=150); print("fig1_3arm done")
