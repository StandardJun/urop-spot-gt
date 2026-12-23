#!/usr/bin/env python3
"""FIG12b (fig2 style for the GT-less sequences): one corridor slice, TLS map overlaid with our accumulated map.
Left: top-down density zoom (TLS gray, run colored). Right: cross-section — official run coincides with TLS (one sheet),
failed run splits from TLS (two sheets). Rows: 12F, 12→13F."""
import os as _os  # [repo] data location: set UROP_ROOT to the lab data folder (contains data/, presentation/)
UROP_ROOT = _os.environ.get("UROP_ROOT", ".")
TOOLS_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys, numpy as np, open3d as o3d
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
from scipy.spatial.transform import Rotation as Rot
sys.path.insert(0, str(Path(__file__).parent))
from fe_map_metrics2 import slices
from diag_common import load_pcd_ascii
D = f"{UROP_ROOT}"; R = f"{D}/data/results/paloc_ros2"; OUT = f"{D}/presentation/meeting_0904/figs"
C_OK, C_BAD = "#d97706", "#7c3aed"
SEQ = {"12f": dict(label="12F", tls=f"{D}/data/prior_map/12th_floor.pcd", ok=f"{R}/r2livo_ol100_12f_extlevel/12th_floor", bad=f"{R}/r2std_12f_rep1/12th_floor", slice=5,
                   oklab="official run (extlevel, strict gate)", badlab="failed run (std: gate locked → odometry only)"),
       "1213": dict(label="12→13F", tls=f"{D}/data/prior_map/1213th_floor.pcd", ok=f"{R}/r2livo_ol100_1213_relax_loopfit015/1213th_floor", bad=f"{R}/r2std_1213_rep1/1213th_floor", slice=17,
                    oklab="official run (relax gate)", badlab="failed run (std: gate locked → z-hump)")}
def sig(perp):
    out = []; h, e = np.histogram(perp, bins=np.arange(-8, 8, 0.02)); ctr = e[:-1] + 0.01
    for side in (ctr < -0.7, ctr > 0.7):
        if h[side].max() < 100: out.append((np.nan, np.nan)); continue
        pk = ctr[side][np.argmax(h[side])]; near = perp[np.abs(perp - pk) < 0.2]; out.append((pk, 1.4826 * np.median(np.abs(near - np.median(near)))))
    return out
fig, axs = plt.subplots(2, 3, figsize=(16, 9), gridspec_kw={"width_ratios": [0.9, 1.3, 1.3]})
for r, key in enumerate(["12f", "1213"]):
    cfg = SEQ[key]; M = np.asarray(o3d.io.read_point_cloud(cfg["tls"]).points)
    OK = load_pcd_ascii(f"{cfg['ok']}/global_pcd_lidar.pcd"); BAD = load_pcd_ascii(f"{cfg['bad']}/global_pcd_lidar.pcd")
    opt = np.loadtxt(f"{cfg['ok']}/optimized_poses_tum.txt"); traj = [(row[0]-opt[0,0], row[1:4], Rot.from_quat(row[4:8]).as_matrix()) for row in opt]
    S = slices(traj); best = None
    for k, (c, hd, L) in enumerate(S):
        nrm = np.array([-hd[1], hd[0]])
        def lp(X):
            rel = X[:, :2] - c[:2]; along = rel @ hd; perp = rel @ nrm
            return perp[(np.abs(along) < 8) & (np.abs(perp) < 3) & (np.abs(X[:, 2] - c[2]) < 0.3)]
        sT, sO, sB = sig(lp(M)), sig(lp(OK)), sig(lp(BAD))
        if not all(np.isfinite(v[1]) and v[1] < 0.06 for v in sT) or not all(np.isfinite(v[1]) for v in sO): continue
        dev = max((abs(sB[i][0] - sT[i][0]) + sB[i][1]) if np.isfinite(sB[i][0]) else 0.5 for i in range(2))
        if best is None or dev > best[0]: best = (dev, k)
    cfg["slice"] = best[1]; c, hd, L = S[cfg["slice"]]; nrm = np.array([-hd[1], hd[0]]); print(key, "slice", cfg["slice"], "dev", round(best[0], 3))
    def loc(X, half=8.0, lat=3.0, zb=0.3):
        rel = X[:, :2] - c[:2]; along = rel @ hd; perp = rel @ nrm
        m = (np.abs(along) < half) & (np.abs(perp) < lat) & (np.abs(X[:, 2] - c[2]) < zb); return along[m], perp[m]
    # left: top-down overlay, TLS gray + official orange
    ax = axs[r, 0]; ext = [-3, 3, -8, 8]; bx = np.arange(-3, 3.001, 0.03); by = np.arange(-8, 8.001, 0.03)
    aT, pT = loc(M, zb=1.5); hT, _, _ = np.histogram2d(pT, aT, bins=[bx, by]); ax.imshow(np.log1p(hT.T), origin="lower", cmap="Greys", extent=ext, aspect="equal", interpolation="nearest", vmax=np.log1p(hT.max())*1.2)
    aB, pB = loc(BAD, zb=1.5); hB, _, _ = np.histogram2d(pB, aB, bins=[bx, by]); img = np.ma.masked_where(hB.T < 3, np.log1p(hB.T))
    ax.imshow(img, origin="lower", cmap=matplotlib.colors.ListedColormap([C_BAD]), extent=ext, aspect="equal", interpolation="nearest", alpha=0.5)
    ax.set_xlabel("across corridor [m]", fontsize=9); ax.set_ylabel("along corridor [m]", fontsize=9); ax.set_xticks([-2, 0, 2])
    ax.set_title(f"{cfg['label']} top-down, slice s{cfg['slice']}\nTLS (gray) + failed run (purple)", fontsize=9.5, loc="left")
    # right two: cross-sections vs TLS
    _, pTm = loc(M); bins = np.arange(-2.5, 2.5, 0.02)
    for j, (X, col, lab) in enumerate(((OK, C_OK, cfg["oklab"]), (BAD, C_BAD, cfg["badlab"]))):
        ax = axs[r, 1 + j]; _, pX = loc(X)
        ax.hist(pTm, bins=bins, color="#9a9a9a", alpha=0.6, density=True, label="TLS prior map (2025 survey)")
        ax.hist(pX, bins=bins, histtype="stepfilled", color=col, alpha=0.55, density=True, label=lab)
        ax.set_yscale("log"); ax.set_ylim(1e-2, 60); sT, sX = sig(pTm), sig(pX)
        for side in (0, 1):
            pk_t, s_t = sT[side]; pk_x, s_x = sX[side]
            if np.isfinite(pk_t) and np.isfinite(pk_x):
                off = (pk_x - pk_t) * 100; ax.text(2.45 if side else -2.45, 20, f"offset {off:+.0f} cm\nσ {s_x*100:.1f} vs TLS {s_t*100:.1f} cm", ha="right" if side else "left", va="top", fontsize=8.5, color=col, fontweight="bold")
            elif np.isfinite(pk_t):
                ax.text(2.45 if side else -2.45, 20, "no wall within\n±70 cm of TLS wall", ha="right" if side else "left", va="top", fontsize=8.5, color=col, fontweight="bold")
        ax.set_xlabel("distance across corridor [m]", fontsize=9); ax.set_ylabel("density (log)", fontsize=9)
        ax.set_title(("one sheet: our wall sits on the TLS wall" if j == 0 else "two sheets: our wall is displaced from the TLS wall") + f"  —  {cfg['label']}", fontsize=9.5, loc="left")
        ax.legend(fontsize=8, loc="lower center", framealpha=0.9); ax.grid(alpha=0.3); ax.spines[["top","right"]].set_visible(False)
fig.suptitle("12F / 12→13F (no GT): same corridor wall, our accumulated map laid over the survey-grade TLS map.\nA correct run leaves one sheet (σ ≈ TLS); a wrong run leaves two. This is the GT-less consistency check.", fontsize=11)
fig.tight_layout(rect=[0, 0, 1, 0.93], h_pad=2.5); fig.savefig(f"{OUT}/fig12b_wall_overlay.png", dpi=150); print("saved fig12b")
