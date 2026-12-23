#!/usr/bin/env python3
"""FIG R1: 1213 first corridor — radar Doppler speed vs odometry vs PALoc, and the TLS slide test."""
import os as _os  # [repo] data location: set UROP_ROOT to the lab data folder (contains data/, presentation/)
UROP_ROOT = _os.environ.get("UROP_ROOT", ".")
TOOLS_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys, json, numpy as np, open3d as o3d, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
U = f"{UROP_ROOT}"; D = f"{U}/data/results/radar_xval"; sys.path.insert(0, _os.path.join(TOOLS_DIR, "closing_2026-11"))
from radar_xval import run
C = {"radar": "#111111", "odom": "#7c3aed", "paloc": "#d97706", "slid": "#059669"}
e, res = run("1213", toff=-0.13, verbose=False); ro = res["odom LIVO (camera ON)"]; rp = res["PALoc (TLS-anchored)"]; t0 = ro["tg"][0]
fig, axs = plt.subplots(2, 2, figsize=(16, 10.5))
ax = axs[0, 0]; tt = ro["tg"] - t0; m = tt < 70
ax.plot(tt[m], np.linalg.norm(ro["vr"][m, :2], axis=1), color=C["radar"], lw=1.6, label="radar Doppler ego-speed (independent of LiDAR/camera)")
ax.plot(tt[m], np.linalg.norm(ro["vb"][m, :2], axis=1), color=C["odom"], lw=1.3, label="FE odometry (FAST-LIVO2, camera ON)")
tp = rp["tg"] - t0; mp = tp < 70; ax.plot(tp[mp], np.linalg.norm(rp["vb"][mp, :2], axis=1), color=C["paloc"], lw=1.3, label="PALoc output (TLS-anchored)")
ax.set_xlabel("time [s]"); ax.set_ylabel("horizontal speed [m/s] (0.5 s smoothing)"); ax.set_ylim(0, 1.5); ax.grid(alpha=0.3); ax.legend(fontsize=9, loc="lower center")
ax.set_title("(a) Speed: radar agrees with odometry; PALoc is ~17 % slower during 20–40 s", loc="left", fontsize=11)
ax = axs[0, 1]; m = tt < 45; mp = tp < 45
def cum(v, t): return np.concatenate([[0], np.cumsum(0.5 * (v[1:] + v[:-1]) * np.diff(t))])
cr = cum(np.linalg.norm(ro["vr"][m, :2], axis=1), tt[m]); co = cum(np.linalg.norm(ro["vb"][m, :2], axis=1), tt[m]); cp = cum(np.linalg.norm(rp["vb"][mp, :2], axis=1), tp[mp])
ax.plot(tt[m], cr - co, color=C["radar"], lw=1.8, label=f"radar − odometry (end: {cr[-1]-co[-1]:+.2f} m of {co[-1]:.1f} m)")
ax.plot(tp[mp], cp - np.interp(tp[mp], tt[m], co), color=C["paloc"], lw=1.8, label=f"PALoc − odometry (end: {cp[-1]-co[-1]:+.2f} m)")
ax.axhline(0, color=C["odom"], lw=1.2); ax.set_xlabel("time [s]"); ax.set_ylabel("cumulative path length minus odometry's [m]"); ax.grid(alpha=0.3); ax.legend(fontsize=9, loc="lower left")
ax.set_title("(b) Distance travelled in the first corridor, relative to odometry", loc="left", fontsize=11)
ax = axs[1, 0]; J = json.load(open(f"{D}/slip_or_slide_livo.json")) if False else None
import glob
rows = []
for f in (f"{D}/slip_or_slide_livo_coarse.json", f"{D}/slip_or_slide_livo_fine.json"):
    j = json.load(open(f)); rows += j["rows"]; pal = j["paloc"][0]
rows = sorted({r["delta"]: r for r in rows}.values(), key=lambda r: r["delta"])
ax.plot([r["delta"] for r in rows], [100 * r["icp"][0] for r in rows], "-o", ms=3, color=C["slid"], label="odometry trajectory as is (no scale change), slid rigidly along the corridor")
ax.axhline(100 * pal, color=C["paloc"], lw=1.6, label=f"PALoc's own poses: {100*pal:.1f} %")
b = max(rows, key=lambda r: r["icp"][0]); ax.annotate(f"best: slide {b['delta']:+.1f} m → {100*b['icp'][0]:.1f} %", (b["delta"], 100 * b["icp"][0]), (b["delta"] + 0.7, 100 * b["icp"][0] - 1.5), fontsize=10, arrowprops=dict(arrowstyle="->"))
ax.set_xlabel("rigid slide of the start position along the corridor [m]"); ax.set_ylabel("scan points within 10 cm of TLS [%]  (0–45 s, wall band)"); ax.grid(alpha=0.3); ax.legend(fontsize=9, loc="lower left")
ax.set_title("(c) TLS test: is a scale slip needed? No — one rigid slide of the start explains the scans better than PALoc", loc="left", fontsize=11)
ax = axs[1, 1]; z = np.load(f"{D}/slip_or_slide_livo.npz"); hd = z["hd"]; nrm = np.array([-hd[1], hd[0]]); c0 = z["pP"][0]
M = np.asarray(o3d.io.read_point_cloud(f"{U}/data/prior_map/1213th_floor.pcd").points); M = M[np.abs(M[:, 2] - c0[2]) < 1.0]
def loc(X): rel = X[:, :2] - c0[:2]; return rel @ hd[:2], rel @ nrm
a, p = loc(M); k = (a > -6) & (a < 42) & (np.abs(p) < 9); H, xe, ye = np.histogram2d(a[k], p[k], bins=[np.arange(-6, 42, 0.05), np.arange(-9, 9, 0.05)])
ax.imshow(np.log1p(H.T), origin="lower", cmap="Greys", extent=[-6, 42, -9, 9], aspect="equal", interpolation="nearest")
for nm, key, col, lw in (("PALoc output", "pP", C["paloc"], 2.2), ("odometry, PALoc's start pose", "pA", C["odom"], 1.6), ("odometry, start slid −2.5 m (rigid)", "pB", C["slid"], 2.2)):
    a, p = loc(z[key]); ax.plot(a, p, color=col, lw=lw, label=nm)
    ax.plot(a[0], p[0], "o", color=col, ms=6)
ax.set_xlabel("along first corridor [m] (0 = PALoc start)"); ax.set_ylabel("across [m]"); ax.legend(fontsize=9, loc="upper left")
ax.set_title("(d) Top view, TLS map (gray): trajectories 0–45 s (dots = start)", loc="left", fontsize=11)
fig.suptitle("12→13F first corridor (0–45 s), camera ON. Radar Doppler speed and the TLS map both say: odometry distance is right; PALoc's start position was ~2.5 m off along the corridor.", fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.96]); fig.savefig(f"{U}/presentation/closing_2026-11/figs/figR1_radar_first_corridor.png", dpi=130); print("saved", cr[-1], co[-1], cp[-1])
