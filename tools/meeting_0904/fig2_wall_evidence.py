#!/usr/bin/env python3
"""FIG2 (unified): corridor zoom density (photo-like) + wall cross-section, before/after."""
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

zx, zy = [-7.5, 1.5], [-28, -12]

def zoom_and_profile(P):
    m = (P[:,0]>zx[0]) & (P[:,0]<zx[1]) & (P[:,1]>zy[0]) & (P[:,1]<zy[1])
    S = P[m]
    xy = S[:,:2] - S[:,:2].mean(0)
    C = np.cov(xy.T); w, V = np.linalg.eigh(C)
    axis = V[:, np.argmax(w)]; normal = V[:, np.argmin(w)]
    along = xy @ axis; perp = xy @ normal
    sm = np.abs(along - np.median(along)) < 1.0
    z = S[sm, 2]
    zl, zh = np.quantile(z, [0.35, 0.65])
    keep = sm.copy(); keep[sm] = (z > zl) & (z < zh)
    return S, perp[keep]

rows = []
for path in [f"{BASE}/paloc_corriloop_official/rep2/CorriLoop/global_pcd_lidar.pcd",
             f"{BASE}/paloc_extfe/corri_extfe_v4_rep2/CorriLoop/global_pcd_lidar.pcd"]:
    P = load_pcd(path)
    rows.append(zoom_and_profile(P))
    del P

fig, axs = plt.subplots(2, 2, figsize=(13.5, 8.2), gridspec_kw={"width_ratios": [1, 1.5]})
bins = np.arange(-2.5, 2.5, 0.02)
meta = [("BEFORE — original pipeline: built-in FAST-LIO2 FE (run RMSE 1.58 m)", "crimson"),
        ("AFTER — FAST-LIVO2 FE, original back-end untouched (run RMSE 0.10 m)", "royalblue")]
for r, ((S, perp), (ttl, col)) in enumerate(zip(rows, meta)):
    ax = axs[r,0]
    h, xe, ye = np.histogram2d(S[:,0], S[:,1], bins=[int(9/0.02), int(16/0.02)], range=[zx, zy])
    ax.imshow(np.log1p(h.T), origin="lower", cmap="gray_r",
              extent=[xe[0], xe[-1], ye[0], ye[-1]], aspect="equal", interpolation="nearest")
    ax.set_title(f"{ttl}\naccumulated map, corridor zoom (top-down)", fontsize=10, loc="left", color=col)
    ax.plot([zx[0]+0.5, zx[0]+1.5], [zy[0]+0.9]*2, color=col, lw=3)
    ax.text(zx[0]+0.55, zy[0]+1.25, "1 m", color=col, fontsize=9)
    ax.set_xlabel("x [m]", fontsize=8); ax.tick_params(labelsize=8)

    ax = axs[r,1]
    hh, _ = np.histogram(perp, bins=bins)
    ax.hist(perp, bins=bins, color=col, alpha=0.9)
    ax.set_ylim(0, hh.max()*1.25)
    for side in [perp[perp<0], perp[perp>=0]]:
        if len(side) < 100: continue
        q1, q9 = np.quantile(side[np.abs(side-np.median(side))<0.8], [0.1, 0.9])
        ax.annotate(f"wall width {q9-q1:.2f} m", xy=(np.median(side), hh.max()*1.07),
                    ha="center", fontsize=11, color=col, fontweight="bold")
    ax.set_title("same wall, cross-section point distribution (2 m slice, mid-height)",
                 fontsize=10, loc="left")
    ax.grid(alpha=0.3); ax.set_ylabel("points", fontsize=9); ax.tick_params(labelsize=8)
axs[1,1].set_xlabel("distance across corridor [m]", fontsize=9)
fig.suptitle("CorriLoop, same corridor segment — wall ghosting before vs crisp walls after the front-end swap",
             fontsize=12.5)
fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig(f"{OUT}/fig2_wall_evidence.png", dpi=150)
print("done")
