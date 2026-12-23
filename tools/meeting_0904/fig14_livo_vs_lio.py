#!/usr/bin/env python3
"""FIG14: camera ON (LIVO) vs camera OFF (LIO) front-end on the 2026 sequences, plus the 1213 corner test showing that the
'corridor slip' belongs to PALoc's map-ICP, not to the odometry."""
import os as _os  # [repo] data location: set UROP_ROOT to the lab data folder (contains data/, presentation/)
UROP_ROOT = _os.environ.get("UROP_ROOT", ".")
TOOLS_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys, re, numpy as np, open3d as o3d
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as Rot
from pathlib import Path
S = "/tmp/claude-1000/-home-jun-Jun-workstation/c1ce45c5-4ae5-4444-ab13-82bc17bd9ee3/scratchpad"; sys.path.insert(0, S)
from fe_map_metrics import read_bag
U = f"{UROP_ROOT}"; OUT = f"{U}/presentation/meeting_0904/figs"; C_LIO, C_LIVO, C_PAL, C_TLS = "#7c3aed", "#d97706", "#2a78d6", "#9a9a9a"
def associate(gt, est, max_dt=0.05):
    ti, tj = gt[:,0], est[:,0]; idx = np.searchsorted(ti, tj).clip(1, len(ti)-1)
    idx = np.where(np.abs(ti[idx-1]-tj) < np.abs(ti[idx]-tj), idx-1, idx); ok = np.abs(ti[idx]-tj) <= max_dt; return gt[idx[ok]], est[ok]
def umeyama(src, dst):
    mu_s, mu_d = src.mean(0), dst.mean(0); H = (src-mu_s).T @ (dst-mu_d); Uu, Sg, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ Uu.T)); Rm = Vt.T @ np.diag([1,1,d]) @ Uu.T; return Rm, mu_d - Rm @ mu_s
def metrics(odom, ref, tmin=0):
    g, e = associate(ref, odom); t = e[:,0]-e[0,0]; m = t >= tmin; g, e = g[m], e[m]; Rm, tt = umeyama(e[:,1:4], g[:,1:4]); al = e[:,1:4] @ Rm.T + tt; err = al - g[:,1:4]
    L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(g[:,1:4], axis=0), axis=1))]); rpe = []
    for i in range(0, len(L), 10):
        j = np.searchsorted(L, L[i]+10)
        if j >= len(L): break
        rpe.append(np.linalg.norm((al[j]-al[i]) - (g[j,1:4]-g[i,1:4])))
    return np.sqrt((err**2).sum(1).mean())*100, np.std(err[:,2])*100, np.median(rpe)*100
R12 = np.loadtxt(f"{U}/data/results/paloc_ros2/r2extlevel_12f_rep1/12th_floor/optimized_poses_tum.txt"); R1213 = np.loadtxt(f"{U}/data/results/paloc_ros2/r2relax_1213_rep1/1213th_floor/optimized_poses_tum.txt")
R12b = np.loadtxt(f"{U}/data/results/paloc_ros2/r2livo_ol100_12f_extlevel/12th_floor/optimized_poses_tum.txt")   # PALoc built from the LIVO FE
m12a = {k: metrics(np.loadtxt(f"{S}/odom_{f}.txt"), R12) for k, f in (("LIO", "12f_lio"), ("LIVO", "R2_12F_LIVO_s_ol100"))}
m12b = {k: metrics(np.loadtxt(f"{S}/odom_{f}.txt"), R12b) for k, f in (("LIO", "12f_lio"), ("LIVO", "R2_12F_LIVO_s_ol100"))}
m12 = {k: tuple((np.array(m12a[k]) + np.array(m12b[k])) / 2) for k in m12a}; m12err = {k: tuple(np.abs(np.array(m12a[k]) - np.array(m12b[k])) / 2) for k in m12a}
m13 = {k: metrics(np.loadtxt(f"{S}/odom_{f}.txt"), R1213, tmin=45) for k, f in (("LIO", "R2_1213_LIO_v4"), ("LIVO", "R2_1213_LIVO_s_ol100"))}
fig = plt.figure(figsize=(16, 9)); gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.1])
# (a) metric bars
ax = fig.add_subplot(gs[0, :2]); labels = ["12F: 3D RMSE", "12F: z RMS", "12F: RPE/10 m", "12→13F (t≥45 s): 3D RMSE", "12→13F: z RMS", "12→13F: RPE/10 m"]
vl = list(m12["LIO"]) + list(m13["LIO"]); vv = list(m12["LIVO"]) + list(m13["LIVO"]); x = np.arange(6); w = 0.36
el = list(m12err["LIO"]) + [0, 0, 0]; ev = list(m12err["LIVO"]) + [0, 0, 0]
ax.bar(x - w/2, vl, w*0.94, color=C_LIO, yerr=el, capsize=3, ecolor="#0b0b0b", label="camera OFF (LIO mode)"); ax.bar(x + w/2, vv, w*0.94, color=C_LIVO, yerr=ev, capsize=3, ecolor="#0b0b0b", label="camera ON (LIVO: exposure-est off, img_point_cov 100, outlier_threshold 100)")
for i, (a, b) in enumerate(zip(vl, vv)): ax.text(i - w/2, a + 0.6, f"{a:.1f}", ha="center", fontsize=8.5); ax.text(i + w/2, b + 0.6, f"{b:.1f}", ha="center", fontsize=8.5)
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8.5); ax.set_ylabel("[cm]  (odometry vs PALoc TLS-anchored trajectory)", fontsize=9); ax.grid(axis="y", alpha=0.3); ax.set_axisbelow(True); ax.legend(fontsize=8.5, loc="upper left"); ax.spines[["top","right"]].set_visible(False)
ax.set_title("(a) front-end odometry error (12F bars: mean over the two PALoc references, whiskers = spread). 12F equal; 12→13F after the first corridor: camera ON halves the error", fontsize=9.5, loc="left"); ax.set_ylim(0, max(vl+vv)*1.25)
# (c) path ratio: outlier 1000 vs 100
ax = fig.add_subplot(gs[0, 2])
for tag, col, lab in (("R2_12F_LIVO_ne_cov100", "#b45309", "outlier_threshold 1000 (collapses at 40 s)"), ("R2_12F_LIVO_s_ol100", C_LIVO, "outlier_threshold 100 (stable)")):
    O = np.loadtxt(f"{S}/odom_{tag}.txt"); g, e = associate(R12, O); t = e[:,0]-e[0,0]; Rm, tt = umeyama(e[:,1:4], g[:,1:4]); al = e[:,1:4] @ Rm.T + tt; xs, ys = [], []
    for a in range(0, int(t[-1]), 10):
        mm = (t >= a) & (t < a+10)
        if mm.sum() > 5: xs.append(a+5); ys.append(np.linalg.norm(np.diff(al[mm][:,:2], axis=0), axis=1).sum() / max(np.linalg.norm(np.diff(g[mm][:,1:3], axis=0), axis=1).sum(), 1e-3))
    ax.plot(xs, ys, color=col, lw=1.8, marker="o", ms=3, label=lab)
ax.axhline(1, color="#52514e", lw=0.8, ls=":"); ax.set_ylim(0, 1.4); ax.set_xlabel("time [s]", fontsize=9); ax.set_ylabel("travelled distance ratio odometry / reference (per 10 s)", fontsize=8.5); ax.grid(alpha=0.3); ax.legend(fontsize=8, loc="lower left"); ax.spines[["top","right"]].set_visible(False)
ax.set_title("(c) 12F camera ON: outlier_threshold decides", fontsize=10, loc="left")
# (b) corner test map
ax = fig.add_subplot(gs[1, :]); M = np.asarray(o3d.io.read_point_cloud(f"{U}/data/prior_map/1213th_floor.pcd").points)
INIT = np.array([float(v) for v in re.search(r"initial_pose: \[([^\]]*)\]", open(f"{U}/config/livo_ros2/params_ros2/urop_1213_std_relax.yaml").read()).group(1).split(",")]).reshape(4,4)
opt = R1213; t = opt[:,0]-opt[0,0]; P = opt[:,1:4]; seg = (t > 5) & (t < 30); d = P[seg][-1,:2]-P[seg][0,:2]; hd = d/np.linalg.norm(d); nrm = np.array([-hd[1], hd[0]]); c0 = P[seg][0]
def loc(X): rel = X[:,:2]-c0[:2]; return rel @ hd, rel @ nrm
alM, peM = loc(M); mm = (alM > 15) & (alM < 50) & (np.abs(peM) < 12) & (np.abs(M[:,2]-c0[2]) < 1.2); ax.scatter(alM[mm][::3], peM[mm][::3], s=0.4, c=C_TLS, alpha=0.5, label="TLS prior map (2025)")
alP, peP = loc(P); mp = (t < 70); ax.plot(alP[mp], peP[mp], color=C_PAL, lw=2.2, label="PALoc trajectory (relax gate) — goes up the crossing corridor at 31.2 m (inside its walls 30.0–32.2 m)")
for tag, bag, col, lab in (("LIO", f"{U}/data/results/livo_ros2/R2_1213_LIO_v4_odom", C_LIO, "odometry, camera OFF — turns at 34.2 m"), ("LIVO", f"{U}/data/results/livo_ros2/R2_1213_LIVO_s_ol100_odom", C_LIVO, "odometry, camera ON — turns at 34.2 m")):
    poses, clouds = read_bag(bag); keys = sorted(set(poses)); kt = np.array(keys)*1e-9; tI, RI = poses[keys[0]]; T0 = np.eye(4); T0[:3,:3] = RI; T0[:3,3] = tI; A = INIT @ np.linalg.inv(T0)
    pos = np.array([A[:3,:3] @ poses[k][0] + A[:3,3] for k in keys]); tt = kt - kt[0]; alo, peo = loc(pos); mo = tt < 70; ax.plot(alo[mo], peo[mo], color=col, lw=1.6, ls="--" if tag == "LIO" else "-", label=lab)
ax.axvspan(30.0, 32.25, color="#2a78d6", alpha=0.08); ax.text(30.1, 11.3, "crossing corridor (TLS walls)", fontsize=8.5, va="top", color="#2a78d6")
ax.set_xlim(15, 50); ax.set_ylim(-12, 12); ax.set_aspect("equal"); ax.set_xlabel("along the start corridor [m]", fontsize=9); ax.set_ylabel("across [m]", fontsize=9); ax.legend(fontsize=8.5, loc="lower left", markerscale=8); ax.grid(alpha=0.3); ax.spines[["top","right"]].set_visible(False)
ax.set_title("(b) 12→13F corner test: PALoc goes up inside the crossing corridor; both odometries go up 3.5 m too far, through the wall → the first-corridor slip is a front-end (LIO and LIVO) error that PALoc corrected", fontsize=10, loc="left")
fig.suptitle("Camera ON front-end (FAST-LIVO2 LIVO mode) vs camera OFF (LIO mode) on the 2026 sequences — 12F / 12→13F, no GT (reference = PALoc TLS-anchored trajectory, valid outside the sliding segment)", fontsize=11)
fig.tight_layout(rect=[0, 0, 1, 0.95]); fig.savefig(f"{OUT}/fig14_livo_vs_lio.png", dpi=150); print("saved fig14", {k: np.round(v,1) for k, v in m12.items()}, {k: np.round(v,1) for k, v in m13.items()})
