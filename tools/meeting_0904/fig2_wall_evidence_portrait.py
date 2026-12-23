#!/usr/bin/env python3
"""FIG2 portrait (half-slide, side-by-side with fig5 portrait): BEFORE zoom / AFTER zoom (corridor horizontal) / overlaid wall cross-section.
BEFORE = original PALoc (built-in FAST-LIO2 FE, original BE); AFTER = FAST-LIVO2 FE, original BE untouched (corri_extfe_v4_rep2)."""
import os as _os  # [repo] data location: set UROP_ROOT to the lab data folder (contains data/, presentation/)
UROP_ROOT = _os.environ.get("UROP_ROOT", ".")
TOOLS_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
BASE = f"{UROP_ROOT}/data/results"; OUT = f"{UROP_ROOT}/presentation/meeting_0904/figs"
def load_pcd(path):
    with open(path, "rb") as f:
        n = 0
        while True:
            n += 1
            if f.readline().decode("ascii", "replace").startswith("DATA"): break
    df = pd.read_csv(path, skiprows=n, sep=" ", header=None, names=["x","y","z","i"], dtype=np.float32, engine="c", na_filter=False)
    return df[["x","y","z"]].to_numpy()
zx, zy = [-7.5, 1.5], [-28, -12]
def zoom_and_profile(P):
    m = (P[:,0]>zx[0]) & (P[:,0]<zx[1]) & (P[:,1]>zy[0]) & (P[:,1]<zy[1]); S = P[m]
    xy = S[:,:2] - S[:,:2].mean(0); C = np.cov(xy.T); w, V = np.linalg.eigh(C)
    axis = V[:, np.argmax(w)]; normal = V[:, np.argmin(w)]; along = xy @ axis; perp = xy @ normal
    sm = np.abs(along - np.median(along)) < 1.0; z = S[sm, 2]; zl, zh = np.quantile(z, [0.35, 0.65])
    keep = sm.copy(); keep[sm] = (z > zl) & (z < zh)
    return S, perp[keep]
runs = [(f"{BASE}/paloc_corriloop_official/rep2/CorriLoop/global_pcd_lidar.pcd", "BEFORE — original PALoc: built-in FAST-LIO2 FE (RMSE 1.58 m)", "crimson"),
        (f"{BASE}/paloc_extfe/corri_extfe_v4_rep2/CorriLoop/global_pcd_lidar.pcd", "AFTER — FAST-LIVO2 FE, original back-end untouched (RMSE 0.10 m)", "royalblue")]
rows = []
for p, ttl, col in runs:
    P = load_pcd(p); rows.append(zoom_and_profile(P)); del P
fig, axs = plt.subplots(3, 1, figsize=(6.5, 8.8), gridspec_kw={"height_ratios": [1, 1, 0.85]})
bins = np.arange(-2.5, 2.5, 0.02)
for ax, (S, perp), (p, ttl, col) in zip(axs[:2], rows, runs):
    h, xe, ye = np.histogram2d(S[:,1], S[:,0], bins=[int(16/0.02), int(9/0.02)], range=[zy, zx])
    ax.imshow(np.log1p(h.T), origin="lower", cmap="gray_r", extent=[xe[0], xe[-1], ye[0], ye[-1]], aspect="equal", interpolation="nearest")
    ax.set_title(ttl, fontsize=9, loc="left", color=col)
    ax.plot([zy[0]+0.5, zy[0]+1.5], [zx[0]+0.6]*2, color=col, lw=3); ax.text(zy[0]+0.55, zx[0]+0.9, "1 m", color=col, fontsize=8)
    ax.set_xlabel("along corridor, y [m]", fontsize=8); ax.set_ylabel("x [m]", fontsize=8); ax.tick_params(labelsize=7.5)
ax = axs[2]
for (S, perp), (p, ttl, col), lab in zip(rows, runs, ["before", "after"]):
    hh, _ = np.histogram(perp, bins=bins); hh = hh / hh.max(); ax.stairs(hh, bins, fill=True, color=col, alpha=0.55, label=lab)
    for side in [perp[perp<0], perp[perp>=0]]:
        if len(side) < 100: continue
        q1, q9 = np.quantile(side[np.abs(side-np.median(side))<0.8], [0.1, 0.9])
        ax.annotate(f"{q9-q1:.2f} m", xy=(np.median(side), 1.04 if lab=="after" else 0.55), ha="center", fontsize=9, color=col, fontweight="bold")
ax.set_ylim(0, 1.18); ax.set_xlim(-2.3, 2.3); ax.set_xlabel("distance across corridor [m]", fontsize=8); ax.set_ylabel("points (normalized)", fontsize=8)
ax.set_title("same wall, cross-section: width 0.6 m → 0.05 m", fontsize=9, loc="left"); ax.grid(alpha=0.3); ax.legend(fontsize=8, loc="upper center"); ax.tick_params(labelsize=7.5)
fig.suptitle("CorriLoop, same corridor: wall ghosting → crisp walls\n(front-end swap only, back-end unchanged)", fontsize=10.5)
fig.tight_layout(rect=[0, 0, 1, 0.965]); fig.savefig(f"{OUT}/fig2_wall_evidence_portrait.png", dpi=150); print("done")
