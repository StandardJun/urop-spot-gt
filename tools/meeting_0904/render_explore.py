#!/usr/bin/env python3
"""Exploratory density renders of PALoc global maps (old FE vs new FE)."""
import os as _os  # [repo] data location: set UROP_ROOT to the lab data folder (contains data/, presentation/)
UROP_ROOT = _os.environ.get("UROP_ROOT", ".")
TOOLS_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys, numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = f"{UROP_ROOT}/data/results"
OUT = f"{UROP_ROOT}/presentation/meeting_0904/figs"

RUNS = {
    "bicorr_old": f"{BASE}/paloc_bicorridor_official/rep1/BiCorridor/global_pcd_lidar.pcd",
    "bicorr_new": f"{BASE}/paloc_ros2/r2paloc_bicorr_rep2/BiCorridor/global_pcd_lidar.pcd",
    "corri_old":  f"{BASE}/paloc_corriloop_official/rep2/CorriLoop/global_pcd_lidar.pcd",
    "corri_new":  f"{BASE}/paloc_ros2/r2paloc_corri_rep1/CorriLoop/global_pcd_lidar.pcd",
}

def load_pcd_ascii(path):
    with open(path, "rb") as f:
        hdr = []
        while True:
            line = f.readline().decode("ascii", "replace")
            hdr.append(line)
            if line.startswith("DATA"):
                break
        skip = len(hdr)
    df = pd.read_csv(path, skiprows=skip, sep=" ", header=None,
                     names=["x", "y", "z", "i"], dtype=np.float32,
                     engine="c", na_filter=False)
    return df[["x", "y", "z"]].to_numpy()

def density(ax, a, b, rng, bins, title):
    h, xe, ye = np.histogram2d(a, b, bins=bins, range=rng)
    ax.imshow(np.log1p(h.T), origin="lower", cmap="gray_r",
              extent=[xe[0], xe[-1], ye[0], ye[-1]], aspect="equal",
              interpolation="nearest")
    ax.set_title(title, fontsize=9)
    ax.grid(alpha=0.2, linewidth=0.3)

for tag in sys.argv[1:]:
    P = load_pcd_ascii(RUNS[tag])
    print(tag, P.shape, "x", P[:,0].min(), P[:,0].max(),
          "y", P[:,1].min(), P[:,1].max(), "z", P[:,2].min(), P[:,2].max())
    x, y, z = P[:,0], P[:,1], P[:,2]
    q = lambda v: np.quantile(v, [0.002, 0.998])
    xr, yr, zr = q(x), q(y), q(z)
    fig, axs = plt.subplots(1, 3, figsize=(20, 7))
    density(axs[0], x, y, [xr, yr], [1200, 1200], f"{tag} top-down (x-y)")
    density(axs[1], x, z, [xr, zr], [1200, 500], f"{tag} side (x-z)")
    density(axs[2], y, z, [yr, zr], [1200, 500], f"{tag} side (y-z)")
    fig.tight_layout()
    fig.savefig(f"{OUT}/explore_{tag}.png", dpi=110)
    plt.close(fig)
    print("saved", f"{OUT}/explore_{tag}.png", flush=True)
