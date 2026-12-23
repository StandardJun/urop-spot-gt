#!/usr/bin/env python3
"""FIG10b (replaces fig10 claim): density-robust wall sharpness (MAD-sigma of the wall core) per straight-corridor slice,
PALoc accumulated map vs TLS prior map, 12F and 1213; plus the fig10-region cross-section showing why the q10-q90 width
inflated (per-scan 0.1 m voxel downsampling + in-corridor clutter absent from the 2025 TLS)."""
import os as _os  # [repo] data location: set UROP_ROOT to the lab data folder (contains data/, presentation/)
UROP_ROOT = _os.environ.get("UROP_ROOT", ".")
TOOLS_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys, re, json, numpy as np, open3d as o3d
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
from scipy.spatial.transform import Rotation as Rot
sys.path.insert(0, str(Path(__file__).parent))
from fe_map_metrics import read_bag
from fe_map_metrics2 import slices
from diag_common import load_pcd_ascii
D = f"{UROP_ROOT}"; OUT = f"{D}/presentation/meeting_0904/figs"
CFG = {"12f": (f"{D}/data/results/livo_ros2/R2_12F_LIVO_s_ol100_odom", f"{D}/data/results/paloc_ros2/r2livo_ol100_12f_extlevel/12th_floor", f"{D}/data/prior_map/12th_floor.pcd", "12F (camera ON, extlevel)"),
       "1213": (f"{D}/data/results/livo_ros2/R2_1213_LIVO_s_ol100_odom", f"{D}/data/results/paloc_ros2/r2livo_ol100_1213_relax_loopfit015/1213th_floor", f"{D}/data/prior_map/1213th_floor.pcd", "12→13F (camera ON, relax, loop off)")}
src = open(f"{D}/presentation/meeting_0904/tools/fig10_urop_wall_profile.py").read().split("fig, axs")[0]
_a = sys.argv; sys.argv = _a[:1]; ns = {}; exec(src, ns); sys.argv = _a; profile, width, best_region = ns["profile"], ns["width"], ns["best_region"]
C_TLS, C_PAL, C_FE = "#2a78d6", "#d97706", "#7c3aed"
def vox(P, s):
    pc = o3d.geometry.PointCloud(); pc.points = o3d.utility.Vector3dVector(P.astype(np.float64)); return np.asarray(pc.voxel_down_sample(s).points)
def clean(c, rmin=0.8):
    c = c[np.isfinite(c).all(1)]; n = np.linalg.norm(c, axis=1); return c[(n > rmin) & (n < 30)]
def sig(perp):
    out = []; h, e = np.histogram(perp, bins=np.arange(-8, 8, 0.02)); ctr = e[:-1] + 0.01
    for side in (ctr < -0.7, ctr > 0.7):
        if h[side].max() < 100: out.append(np.nan); continue
        pk = ctr[side][np.argmax(h[side])]; near = perp[np.abs(perp - pk) < 0.2]; out.append(1.4826 * np.median(np.abs(near - np.median(near))))
    return out
res = {}
for key, (bag, run, tls, label) in CFG.items():
    poses, clouds = read_bag(bag); keys = sorted(set(poses) & set(clouds)); kt = np.array(keys) * 1e-9
    opt = np.loadtxt(f"{run}/optimized_poses_tum.txt"); PB, traj = [], []
    for row in opt:
        i = np.argmin(np.abs(kt - row[0]))
        if abs(kt[i] - row[0]) > 0.03: continue
        R = Rot.from_quat(row[4:8]).as_matrix(); t = row[1:4]; PB.append(clean(clouds[keys[i]], 0.0) @ R.T + t); traj.append((row[0]-opt[0,0], t, R))
    PB = np.concatenate(PB); PC = load_pcd_ascii(f"{run}/global_pcd_lidar.pcd"); M = np.asarray(o3d.io.read_point_cloud(tls).points)
    rows = []
    for k, (c, hd, L) in enumerate(slices(traj)):
        nrm = np.array([-hd[1], hd[0]])
        def box(X):
            rel = X[:, :2] - c[:2]; along = rel @ hd; perp = rel @ nrm
            return perp[(np.abs(along) < L/2) & (np.abs(perp) < 6) & (np.abs(X[:, 2] - c[2]) < 0.3)]
        st, sc = sig(box(M)), sig(box(PC))
        for side, sname in ((0, "L"), (1, "R")):
            if np.isfinite(st[side]) and np.isfinite(sc[side]): rows.append((f"s{k}{sname}", st[side]*100, sc[side]*100))
    zb = (-1.5, 1.5); zx, zy = best_region(M, zb)
    prof = {nm: profile(X, zx, zy, zb) for nm, X in (("TLS", M), ("PALoc", PC), ("FEfull", PB))}
    wq = {nm: width(p) for nm, p in prof.items()}
    res[key] = dict(label=label, rows=rows, region=(zx, zy), wq=wq, prof={k: v.tolist() for k, v in prof.items()})
    print(key, "sigma median TLS %.1f PALoc %.1f cm (n=%d)" % (np.median([r[1] for r in rows]), np.median([r[2] for r in rows]), len(rows)), "fig10 widths", {k: np.round(v, 2).tolist() for k, v in wq.items()}, flush=True)
np.savez(f"{OUT}/fig10b_prof.npz", **{f"{k}_{nm}": np.array(v["prof"][nm]) for k, v in res.items() for nm in v["prof"]})
json.dump({k: {kk: vv for kk, vv in v.items() if kk != "prof"} for k, v in res.items()}, open(f"{OUT}/fig10b_data.json", "w"), indent=1)

fig, axs = plt.subplots(2, 2, figsize=(14, 8.2), gridspec_kw={"width_ratios": [1.6, 1]})
for r, key in enumerate(["12f", "1213"]):
    d = res[key]; ax = axs[r, 0]; n = len(d["rows"]); x = np.arange(n); w = 0.38
    t = [q[1] for q in d["rows"]]; p = [q[2] for q in d["rows"]]
    ax.bar(x - w/2, t, w*0.94, color=C_TLS, label=f"TLS prior map (2025) — median {np.median(t):.1f} cm")
    ax.bar(x + w/2, p, w*0.94, color=C_PAL, label=f"PALoc accumulated map (2026 run) — median {np.median(p):.1f} cm")
    ax.set_xticks(x); ax.set_xticklabels([q[0] for q in d["rows"]], fontsize=7 if n < 20 else 6, rotation=0 if n < 20 else 90)
    ax.set_ylabel("wall core σ [cm]\n(1.4826·MAD, ±20 cm of peak)", fontsize=8.5)
    ax.set_title(f"{d['label']}: wall sharpness per straight-corridor slice (L/R wall), same box for both clouds", fontsize=10, loc="left")
    ax.grid(axis="y", alpha=0.3); ax.set_axisbelow(True); ax.legend(fontsize=8.5, loc="upper right"); ax.set_ylim(0, max(max(t), max(p)) * 1.35); ax.spines[["top", "right"]].set_visible(False)
    ax = axs[r, 1]; bins = np.arange(-2.5, 2.5, 0.02)
    for nm, col, lab in (("TLS", C_TLS, "TLS"), ("PALoc", C_PAL, "PALoc map (per-scan 0.1 m voxel)"), ("FEfull", C_FE, "same scans, full density")):
        pr = np.array(d["prof"][nm]); wq = d["wq"][nm]
        ax.hist(pr, bins=bins, histtype="step", linewidth=1.6, color=col, density=True, label=f"{lab}: q10–q90 width {wq[0]:.2f}/{wq[1]:.2f} m")
    ax.set_yscale("log"); ax.set_xlabel("distance across corridor [m]", fontsize=9); ax.set_ylabel("density (log)", fontsize=9)
    ax.set_title(f"fig10 region x{d['region'][0]} y{d['region'][1]}: same cross-section, three densities", fontsize=10, loc="left")
    ax.legend(fontsize=7.5, loc="upper center"); ax.grid(alpha=0.3); ax.spines[["top", "right"]].set_visible(False)
fig.suptitle("12F / 12→13F: the walls of the PALoc map are as sharp as the TLS map (σ 2–9 cm both). fig10's 0.2–0.5 m was a q10–q90 artefact of\n"
             "per-scan voxel downsampling + in-corridor clutter (bodies/doors/objects absent from the 2025 TLS), not scan–pose misalignment.", fontsize=10.5)
fig.tight_layout(rect=[0, 0, 1, 0.93]); fig.savefig(f"{OUT}/fig10b_wall_sigma.png", dpi=150); print("saved fig10b")
