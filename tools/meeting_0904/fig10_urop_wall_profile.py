#!/usr/bin/env python3
"""FIG10: GT-less quality check for 12F / 1213: wall cross-section of the PALoc accumulated map vs the TLS prior map,
same corridor slice (PCA-aligned, mid-height band). Sharp single-sheet walls = consistent trajectory."""
import os as _os  # [repo] data location: set UROP_ROOT to the lab data folder (contains data/, presentation/)
UROP_ROOT = _os.environ.get("UROP_ROOT", ".")
TOOLS_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys, numpy as np, pandas as pd, open3d as o3d
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = f"{UROP_ROOT}/data"
OUT = f"{UROP_ROOT}/presentation/meeting_0904/figs"
RUNS = {"12f": f"{D}/results/paloc_ros2/r2extlevel_12f_rep1/12th_floor",
        "1213": f"{D}/results/paloc_ros2/r2relax_1213_rep1/1213th_floor"}
for a in sys.argv[1:]:                      # optional overrides: 12f=<dir> 1213=<dir>
    k, v = a.split("=", 1); RUNS[k] = v
MAPS = {"12f": f"{D}/prior_map/12th_floor.pcd", "1213": f"{D}/prior_map/1213th_floor.pcd"}
# corridor slice: left vertical corridor (map frame), 12F band
CANDS = [([-6, 6], [y, y+8]) for y in range(-32, -8, 4)] + [([11, 23], [y, y+8]) for y in range(-32, -8, 4)]
def best_region(Mtls, zb):
    best = None
    for zx, zy in CANDS:
        try:
            p = profile(Mtls, zx, zy, zb); w = width(p)
        except Exception:
            continue
        if len(p) < 500 or np.any(np.isnan(w)): continue
        score = max(w)
        if best is None or score < best[0]: best = (score, zx, zy)
    return best[1], best[2]

def load_pcd_ascii(path):
    with open(path, "rb") as f:
        n = 0
        while True:
            n += 1
            if f.readline().decode("ascii", "replace").startswith("DATA"): break
    df = pd.read_csv(path, skiprows=n, sep=" ", header=None, names=["x","y","z","i"], dtype=np.float32, engine="c", na_filter=False)
    return df[["x","y","z"]].to_numpy()

def profile(P, zx, zy, zband=None):
    m = (P[:,0]>zx[0]) & (P[:,0]<zx[1]) & (P[:,1]>zy[0]) & (P[:,1]<zy[1])
    S = P[m]
    if zband is not None:
        S = S[(S[:,2] > zband[0]) & (S[:,2] < zband[1])]
    xy = S[:,:2] - S[:,:2].mean(0)
    w, V = np.linalg.eigh(np.cov(xy.T))
    axis = V[:, np.argmax(w)]; normal = V[:, np.argmin(w)]
    along = xy @ axis; perp = xy @ normal
    sm = np.abs(along - np.median(along)) < 1.0
    z = S[sm, 2]; zl, zh = np.quantile(z, [0.35, 0.65])
    keep = sm.copy(); keep[sm] = (z > zl) & (z < zh)
    return perp[keep]

def width(p):
    out = []
    for side in [p[p<0], p[p>=0]]:
        if len(side) < 50: out.append(np.nan); continue
        q1, q9 = np.quantile(side[np.abs(side-np.median(side))<0.8], [0.1, 0.9]); out.append(q9-q1)
    return out

fig, axs = plt.subplots(2, 2, figsize=(14, 8.5), gridspec_kw={"width_ratios": [1, 1.5]})
bins = np.arange(-2.5, 2.5, 0.02)
for r, key in enumerate(["12f", "1213"]):
    zb = (-1.5, 1.5)   # 12F band in map frame
    Mtls = np.asarray(o3d.io.read_point_cloud(MAPS[key]).points)
    zx, zy = best_region(Mtls, zb)
    print(key, "slice", zx, zy, flush=True)
    Macc = load_pcd_ascii(f"{RUNS[key]}/global_pcd_lidar.pcd")
    pa = profile(Macc, zx, zy, zb); pt = profile(Mtls, zx, zy, zb)
    wa, wt = width(pa), width(pt)
    ax = axs[r, 0]
    m = (Macc[:,0]>zx[0]) & (Macc[:,0]<zx[1]) & (Macc[:,1]>zy[0]) & (Macc[:,1]<zy[1]) & (Macc[:,2]>zb[0]) & (Macc[:,2]<zb[1])
    h, xe, ye = np.histogram2d(Macc[m,0], Macc[m,1], bins=[int((zx[1]-zx[0])/0.03), int((zy[1]-zy[0])/0.03)], range=[zx, zy])
    ax.imshow(np.log1p(h.T), origin="lower", cmap="gray_r", extent=[xe[0],xe[-1],ye[0],ye[-1]], aspect="equal", interpolation="nearest")
    ax.set_title(f"{'12F' if key=='12f' else '12→13F'}: accumulated map, corridor slice x{zx} y{zy} (12F band)", fontsize=10, loc="left")
    ax.set_xlabel("x [m]", fontsize=8); ax.tick_params(labelsize=8)
    ax = axs[r, 1]
    ax.hist(pt, bins=bins, color="gray", alpha=0.55, label=f"TLS prior map (2025) — wall width {wt[0]:.2f} / {wt[1]:.2f} m", density=True)
    ax.hist(pa, bins=bins, color="royalblue", alpha=0.75, label=f"PALoc accumulated map (2026 run) — wall width {wa[0]:.2f} / {wa[1]:.2f} m", density=True)
    ax.set_title("same wall, cross-section point distribution (2 m slice, mid-height)", fontsize=10, loc="left")
    ax.set_xlabel("distance across corridor [m]", fontsize=9); ax.set_ylabel("density", fontsize=9)
    ax.grid(alpha=0.3); ax.legend(fontsize=8.5)
    print(key, "acc widths", np.round(wa,3), "tls widths", np.round(wt,3), flush=True)
    del Macc
fig.suptitle("UROP 2026 sequences (no GT): wall sharpness of the PALoc accumulated map vs the survey-grade TLS map (same corridor slice)", fontsize=12)
fig.tight_layout(rect=[0,0,1,0.95]); fig.savefig(f"{OUT}/fig10_urop_wall_profile.png", dpi=150)
print("fig10 saved")
