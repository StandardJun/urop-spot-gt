#!/usr/bin/env python3
"""FIG12: GT-less consistency scoring for 12F / 1213. Two layers, same boxes for every cloud:
 (1) global placement: nearest-neighbour distance of the accumulated map to the TLS prior map (CDF)
 (2) local consistency: wall-core σ per straight-corridor slice (TLS vs official run vs failed run)
 plus one cross-section so the audience sees what σ measures."""
import os as _os  # [repo] data location: set UROP_ROOT to the lab data folder (contains data/, presentation/)
UROP_ROOT = _os.environ.get("UROP_ROOT", ".")
TOOLS_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys, numpy as np, open3d as o3d
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
sys.path.insert(0, str(Path(__file__).parent))
from fe_map_metrics2 import slices
from diag_common import load_pcd_ascii
D = f"{UROP_ROOT}"; R = f"{D}/data/results/paloc_ros2"; OUT = f"{D}/presentation/meeting_0904/figs"
C_TLS, C_OK, C_BAD = "#2a78d6", "#d97706", "#7c3aed"
SEQ = {"12f": dict(label="12F", tls=f"{D}/data/prior_map/12th_floor.pcd", ok=(f"{R}/r2livo_ol100_12f_extlevel/12th_floor", "official (camera ON, extlevel, strict gate)"),
                   bad=(f"{R}/r2std_12f_rep1/12th_floor", "failed run (std: gate locked → odometry only)")),
       "1213": dict(label="12→13F", tls=f"{D}/data/prior_map/1213th_floor.pcd", ok=(f"{R}/r2livo_ol100_1213_relax_loopfit015/1213th_floor", "official (camera ON, relax gate, loop fitness 0.15)"),
                    bad=(f"{R}/r2std_1213_rep1/1213th_floor", "failed run (std: gate locked → z-hump)"))}
def sig(perp):
    out = []; h, e = np.histogram(perp, bins=np.arange(-8, 8, 0.02)); ctr = e[:-1] + 0.01
    for side in (ctr < -0.7, ctr > 0.7):
        if h[side].max() < 100: out.append(np.nan); continue
        pk = ctr[side][np.argmax(h[side])]; near = perp[np.abs(perp - pk) < 0.2]; out.append(1.4826 * np.median(np.abs(near - np.median(near))))
    return out
fig, axs = plt.subplots(2, 3, figsize=(16, 8.6), gridspec_kw={"width_ratios": [1, 1.6, 1]})
summary = {}
for r, key in enumerate(["12f", "1213"]):
    cfg = SEQ[key]; M = np.asarray(o3d.io.read_point_cloud(cfg["tls"]).points); tree = cKDTree(M[::2])
    clouds = {"ok": load_pcd_ascii(f"{cfg['ok'][0]}/global_pcd_lidar.pcd"), "bad": load_pcd_ascii(f"{cfg['bad'][0]}/global_pcd_lidar.pcd")}
    opt = np.loadtxt(f"{cfg['ok'][0]}/optimized_poses_tum.txt"); traj = [(row[0]-opt[0,0], row[1:4], Rot.from_quat(row[4:8]).as_matrix()) for row in opt]
    # (1) global placement CDF
    ax = axs[r, 0]; nn = {}
    for nm, col, lab in (("ok", C_OK, cfg["ok"][1]), ("bad", C_BAD, cfg["bad"][1])):
        d = tree.query(clouds[nm][::20], k=1, workers=-1)[0]; nn[nm] = d; xs = np.sort(d); ax.plot(xs, np.linspace(0, 1, len(xs)), color=col, lw=1.8, label=f"{lab}\nmedian {np.median(d)*100:.0f} cm, <30 cm: {100*np.mean(d<0.3):.0f}%")
    ax.set_xscale("log"); ax.set_xlim(0.01, 10); ax.set_ylim(0, 1); ax.grid(alpha=0.3, which="both"); ax.axvline(0.3, color="#52514e", lw=0.8, ls=":")
    ax.set_xlabel("map point → nearest TLS point [m] (log)", fontsize=9); ax.set_ylabel("fraction of map points", fontsize=9)
    ax.set_title(f"{cfg['label']} ① global placement vs TLS", fontsize=10.5, loc="left"); ax.legend(fontsize=7.5, loc="lower right"); ax.spines[["top","right"]].set_visible(False)
    # (2) wall σ per slice
    S = slices(traj); rows = []; boxes = []
    for k, (c, hd, L) in enumerate(S):
        nrm = np.array([-hd[1], hd[0]])
        def box(X, c=c, hd=hd, nrm=nrm, L=L):
            rel = X[:, :2] - c[:2]; along = rel @ hd; perp = rel @ nrm
            return perp[(np.abs(along) < L/2) & (np.abs(perp) < 6) & (np.abs(X[:, 2] - c[2]) < 0.3)]
        st, so, sb = sig(box(M)), sig(box(clouds["ok"])), sig(box(clouds["bad"])); boxes.append((k, c, hd, L, box))
        for side, sn in ((0, "L"), (1, "R")):
            if np.isfinite(st[side]) and np.isfinite(so[side]): rows.append((f"s{k}{sn}", st[side]*100, so[side]*100, sb[side]*100 if np.isfinite(sb[side]) else np.nan))
    ax = axs[r, 1]; n = len(rows); x = np.arange(n); w = 0.27
    t = np.array([q[1] for q in rows]); o = np.array([q[2] for q in rows]); b = np.array([q[3] for q in rows])
    ax.bar(x - w, t, w*0.92, color=C_TLS, label=f"TLS prior map — median {np.median(t):.1f} cm")
    ax.bar(x, o, w*0.92, color=C_OK, label=f"{cfg['ok'][1]} — median {np.median(o):.1f} cm")
    ax.bar(x + w, np.nan_to_num(b, nan=0), w*0.92, color=C_BAD, label=f"{cfg['bad'][1]} — median {np.nanmedian(b):.1f} cm")
    for i, val in enumerate(b):
        if not np.isfinite(val): ax.text(i + w, 0.3, "no wall\nfound", ha="center", va="bottom", fontsize=6, color=C_BAD, rotation=90)
    ax.set_xticks(x); ax.set_xticklabels([q[0] for q in rows], fontsize=7 if n < 20 else 6, rotation=0 if n < 20 else 90)
    ax.set_ylabel("wall core σ [cm] (1.4826·MAD, ±20 cm of peak)", fontsize=8.5); ax.grid(axis="y", alpha=0.3); ax.set_axisbelow(True)
    ax.set_ylim(0, max(np.nanmax(t), np.nanmax(o), np.nanmax(b)) * 1.4); ax.legend(fontsize=7.5, loc="upper right"); ax.spines[["top","right"]].set_visible(False)
    ax.set_title(f"{cfg['label']} ② local consistency: wall σ per straight-corridor slice, identical boxes", fontsize=10.5, loc="left")
    # (3) one cross-section: the slice where TLS is sharpest
    def score(bx):
        st, so = sig(bx(M)), sig(bx(clouds["ok"]))
        return max(st) if np.all(np.isfinite(st)) and np.all(np.isfinite(so)) else 9
    kbest = int(np.argmin([score(bx) for _, _, _, _, bx in boxes])); k, c, hd, L, bx = boxes[kbest]
    ax = axs[r, 2]; bins = np.arange(-3, 3, 0.02)
    for X, col, lab in ((M, C_TLS, "TLS"), (clouds["ok"], C_OK, "official run"), (clouds["bad"], C_BAD, "failed run")):
        p = bx(X); ax.hist(p, bins=bins, histtype="step", lw=1.6, color=col, density=True, label=f"{lab}: σ L/R = {sig(p)[0]*100:.1f}/{sig(p)[1]*100:.1f} cm" if np.all(np.isfinite(sig(p))) else f"{lab}: wall not found")
    ax.set_yscale("log"); ax.set_xlabel("distance across corridor [m]", fontsize=9); ax.set_ylabel("density (log)", fontsize=9); ax.grid(alpha=0.3)
    ax.set_title(f"{cfg['label']} ③ cross-section, slice s{k} (x{c[0]:.0f}, y{c[1]:.0f})", fontsize=10.5, loc="left"); ax.legend(fontsize=7.5, loc="upper center"); ax.spines[["top","right"]].set_visible(False)
    summary[key] = dict(nn_ok=np.median(nn["ok"]), nn_bad=np.median(nn["bad"]), in_ok=np.mean(nn["ok"]<0.3), in_bad=np.mean(nn["bad"]<0.3), s_tls=np.median(t), s_ok=np.median(o), s_bad=np.nanmedian(b))
    print(key, {k2: round(float(v), 3) for k2, v in summary[key].items()}, flush=True)
fig.suptitle("12F / 12→13F have no GT → indirect scoring against the survey-grade TLS map: ① placement (point-to-map distance) and ② consistency (wall sharpness).\n"
             "A run passes only if both hold; the failed runs show the metrics discriminate.", fontsize=11)
fig.tight_layout(rect=[0, 0, 1, 0.93]); fig.savefig(f"{OUT}/fig12_urop_consistency.png", dpi=150); print("saved fig12")
