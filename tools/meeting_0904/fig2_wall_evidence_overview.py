#!/usr/bin/env python3
"""FIG2 portrait with overview: where the zoomed corridor sits in the whole map (TLS prior map top-down with the zoom box and
connector lines), BEFORE / AFTER corridor zooms (corridor drawn horizontally), overlaid wall cross-section.
BEFORE = original PALoc (built-in FAST-LIO2 FE, original BE); AFTER = FAST-LIVO2 FE, original BE untouched (corri_extfe_v4_rep2)."""
import os as _os  # [repo] data location: set UROP_ROOT to the lab data folder (contains data/, presentation/)
UROP_ROOT = _os.environ.get("UROP_ROOT", ".")
TOOLS_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import numpy as np, pandas as pd, matplotlib, open3d as o3d
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, ConnectionPatch
BASE = f"{UROP_ROOT}/data/results"; U = f"{UROP_ROOT}"; OUT = f"{U}/presentation/meeting_0904/figs"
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
runs = [(f"{BASE}/paloc_corriloop_official/rep2/CorriLoop/global_pcd_lidar.pcd", "BEFORE — original PALoc\nbuilt-in FAST-LIO2 FE (run RMSE 1.58 m)", "crimson"),
        (f"{BASE}/paloc_extfe/corri_extfe_v4_rep2/CorriLoop/global_pcd_lidar.pcd", "AFTER — FAST-LIVO2 FE\noriginal back-end untouched (run RMSE 0.10 m)", "royalblue")]
rows = []
for p, ttl, col in runs:
    P = load_pcd(p); rows.append(zoom_and_profile(P)); del P
M = np.asarray(o3d.io.read_point_cloud(f"{U}/data/prior_map/CorriLoop.pcd").points)
gt = np.loadtxt(f"{U}/data/groundtruth/CorriLoop_gt.txt")
# GT into the map frame via the accurate run (as in fig8/anim scripts)
def associate(g, e, max_dt=0.05):
    ti, tj = g[:,0], e[:,0]; idx = np.clip(np.searchsorted(ti, tj), 1, len(ti)-1); idx -= (np.abs(tj-ti[idx-1]) < np.abs(tj-ti[idx])).astype(int); ok = np.abs(ti[idx]-tj) <= max_dt; return g[idx[ok]], e[ok]
def umeyama(A, B):
    ca, cb = A.mean(0), B.mean(0); Uu, S, Vt = np.linalg.svd((A-ca).T @ (B-cb)); Dm = np.diag([1,1,np.sign(np.linalg.det(Vt.T @ Uu.T))]); R = Vt.T @ Dm @ Uu.T; return R, cb - R @ ca
est = np.loadtxt(f"{BASE}/paloc_extfe/corri_extfe_v4_rep2/CorriLoop/optimized_poses_tum.txt"); g, e = associate(gt, est); R, t = umeyama(e[:,1:4], g[:,1:4]); gtm = (R.T @ (gt[:,1:4]-t).T).T

fig = plt.figure(figsize=(6.5, 7.6))
gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.55], height_ratios=[2.4, 0.95], hspace=0.22, wspace=0.28, left=0.09, right=0.98, top=0.90, bottom=0.07)
axo = fig.add_subplot(gs[0, 0]); gsr = gs[0, 1].subgridspec(2, 1, hspace=0.75); axb = fig.add_subplot(gsr[0]); axa = fig.add_subplot(gsr[1]); axh = fig.add_subplot(gs[1, :])
# overview: TLS prior map (walked area) + GT path + zoom box
ox, oy = [-12, 24], [-46, 9]; mm = (M[:,0]>ox[0]) & (M[:,0]<ox[1]) & (M[:,1]>oy[0]) & (M[:,1]<oy[1]) & (M[:,2] > gtm[:,2].min()-1.5) & (M[:,2] < gtm[:,2].min()+2.5)
h, xe, ye = np.histogram2d(M[mm,0], M[mm,1], bins=[int(36/0.1), int(55/0.1)], range=[ox, oy])
axo.imshow(np.log1p(h.T), origin="lower", cmap="Greys", extent=[xe[0], xe[-1], ye[0], ye[-1]], aspect="equal", interpolation="nearest")
axo.plot(gtm[:,0], gtm[:,1], color="k", lw=0.9, ls="--", label="GT path")
axo.add_patch(Rectangle((zx[0], zy[0]), zx[1]-zx[0], zy[1]-zy[0], fill=False, edgecolor="#e11d48", lw=1.8))
axo.text(zx[1]+0.8, (zy[0]+zy[1])/2, "zoom", color="#e11d48", fontsize=9, va="center", fontweight="bold")
axo.set_title("CorriLoop: TLS prior map (top-down)\nand the corridor segment shown right", fontsize=8.5, loc="left")
axo.set_xlabel("x [m]", fontsize=8); axo.set_ylabel("y [m]", fontsize=8); axo.tick_params(labelsize=7); axo.legend(fontsize=7, loc="lower right")
for ax, (S, perp), (p, ttl, col) in zip([axb, axa], rows, runs):
    hh2, xe2, ye2 = np.histogram2d(S[:,1], S[:,0], bins=[int(16/0.02), int(9/0.02)], range=[zy, zx])
    ax.imshow(np.log1p(hh2.T), origin="lower", cmap="gray_r", extent=[xe2[0], xe2[-1], ye2[0], ye2[-1]], aspect="equal", interpolation="nearest")
    ax.set_title(ttl, fontsize=7.6, loc="left", color=col)
    ax.plot([zy[0]+0.5, zy[0]+1.5], [zx[0]+0.6]*2, color=col, lw=2.5); ax.text(zy[0]+0.55, zx[0]+0.95, "1 m", color=col, fontsize=7)
    ax.set_xlabel("along corridor, y [m]", fontsize=7.5); ax.set_ylabel("x [m]", fontsize=7.5); ax.tick_params(labelsize=6.5)
    for s in ax.spines.values(): s.set_edgecolor("#e11d48"); s.set_linewidth(1.2)
# connector lines from the zoom box (overview) to the BEFORE panel
for (xa, ya), (xb, yb) in [((zx[1], zy[1]), (zy[0], zx[1])), ((zx[1], zy[0]), (zy[0], zx[0]))]:
    fig.add_artist(ConnectionPatch(xyA=(xa, ya), coordsA=axo.transData, xyB=(xb, yb), coordsB=axb.transData, color="#e11d48", lw=0.8, ls=":"))
bins = np.arange(-2.5, 2.5, 0.02)
for (S, perp), (p, ttl, col), lab in zip(rows, runs, ["before", "after"]):
    hh, _ = np.histogram(perp, bins=bins); hh = hh / hh.max(); axh.stairs(hh, bins, fill=True, color=col, alpha=0.55, label=lab)
    for side in [perp[perp<0], perp[perp>=0]]:
        if len(side) < 100: continue
        q1, q9 = np.quantile(side[np.abs(side-np.median(side))<0.8], [0.1, 0.9])
        axh.annotate(f"{q9-q1:.2f} m", xy=(np.median(side), 1.04 if lab=="after" else 0.55), ha="center", fontsize=8.5, color=col, fontweight="bold")
axh.set_ylim(0, 1.18); axh.set_xlim(-2.3, 2.3); axh.set_xlabel("distance across corridor [m]", fontsize=8); axh.set_ylabel("points (norm.)", fontsize=8)
axh.set_title("same wall, cross-section: width 0.6 m → 0.05 m", fontsize=8.5, loc="left"); axh.grid(alpha=0.3); axh.legend(fontsize=7.5, loc="upper center"); axh.tick_params(labelsize=7)
fig.suptitle("CorriLoop, same corridor: wall ghosting → crisp walls\n(front-end swap only, back-end unchanged)", fontsize=10.5)
fig.savefig(f"{OUT}/fig2_wall_evidence_portrait.png", dpi=170); print("done")
