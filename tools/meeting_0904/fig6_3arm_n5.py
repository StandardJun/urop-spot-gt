#!/usr/bin/env python3
"""FIG6 (3-arm, equal n): APE RMSE per run for ① original PALoc (FAST-LIO2 FE + original BE), ② FE swap only (FAST-LIVO2 FE + original BE),
③ FE swap + stabilized BE. Scores are computed from optimized_poses_tum.txt vs GaRLILEO GT (SE(3) alignment, evo -a equivalent).
Original BE = loop ON, loopZOffset 10 m, no jump guards, no z-crop (the 09-13 reruns use *_orig.yaml with localMapZCrop 1e9)."""
import os as _os  # [repo] data location: set UROP_ROOT to the lab data folder (contains data/, presentation/)
UROP_ROOT = _os.environ.get("UROP_ROOT", ".")
TOOLS_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import numpy as np, glob, os, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
D = f"{UROP_ROOT}/data/results"; G = f"{UROP_ROOT}/data/groundtruth"
OUT = f"{UROP_ROOT}/presentation/meeting_0904/figs"
def load(p): return np.loadtxt(p)
def associate(gt, est, max_dt=0.05):
    ti, tj = gt[:,0], est[:,0]; idx = np.clip(np.searchsorted(ti, tj), 1, len(ti)-1)
    idx -= (np.abs(tj-ti[idx-1]) < np.abs(tj-ti[idx])).astype(int); ok = np.abs(ti[idx]-tj) <= max_dt
    return gt[idx[ok]], est[ok]
def umeyama(A, B):
    ca, cb = A.mean(0), B.mean(0); U, S, Vt = np.linalg.svd((A-ca).T @ (B-cb))
    Dm = np.diag([1,1,np.sign(np.linalg.det(Vt.T @ U.T))]); R = Vt.T @ Dm @ U.T; return R, cb - R @ ca
def rmse(gt, f):
    e = load(f); g, ee = associate(gt, e); R, t = umeyama(ee[:,1:4], g[:,1:4])
    return float(np.sqrt(np.mean(np.linalg.norm((R@ee[:,1:4].T).T+t - g[:,1:4], axis=1)**2)))
ARMS = {
 "CorriLoop": [
   ("① original PALoc\nFAST-LIO2 FE + original BE", "crimson",
      [f"{D}/paloc_corriloop_official/rep{i}/CorriLoop" for i in (1,2,3)] + [f"{D}/paloc_n5/oldfe_orig_corri_rep{i}/CorriLoop" for i in (4,5)]),
   ("② FE swap only\nFAST-LIVO2 FE + original BE", "mediumpurple",
      [f"{D}/paloc_extfe/corri_extfe_v4_rep1/CorriLoop", f"{D}/paloc_extfe/corri_extfe_v4_rep2/CorriLoop",
       f"{D}/paloc_ros2/r2paloc_corri_rep1/CorriLoop", f"{D}/paloc_ros2/r2paloc_corri_rep2/CorriLoop", f"{D}/paloc_n5/newfe_orig_corri_rep5/CorriLoop"]),
   ("③ FE swap + stabilized BE", "royalblue",
      [f"{D}/paloc_ros2/r2std_corri_rep{i}/CorriLoop" for i in (1,2,3,4,5)])],
 "BiCorridor (stairs)": [
   ("① original PALoc\nFAST-LIO2 FE + original BE", "crimson",
      [f"{D}/paloc_bicorridor_official/rep{i}/BiCorridor" for i in (1,2,3)] + [f"{D}/paloc_n5/oldfe_orig_bicorr_rep{i}/BiCorridor" for i in (4,5)]),
   ("② FE swap only\nFAST-LIVO2 FE + original BE", "mediumpurple",
      [f"{D}/paloc_extfe/bicorr_extfe_rep{i}/BiCorridor" for i in (1,2)] + [f"{D}/paloc_n5/newfe_orig_bicorr_rep{i}/BiCorridor" for i in (3,4,5)]),
   ("③ FE swap + stabilized BE", "royalblue",
      [f"{D}/paloc_extfe/bicorr_LZonly_rep{i}/BiCorridor" for i in (1,2,3)] + [f"{D}/paloc_ros2/r2std_bicorr_rep{i}/BiCorridor" for i in (3,4)])],
}
fig, axs = plt.subplots(1, 2, figsize=(15, 5.4))
summary = {}
for ax, (name, arms) in zip(axs, ARMS.items()):
    gt = load(f"{G}/{name.split()[0]}_gt.txt"); x = 0.0; ymax = 0
    for lbl, col, dirs in arms:
        vals = []
        for d in dirs:
            f = f"{d}/optimized_poses_tum.txt"
            if os.path.exists(f): vals.append(rmse(gt, f))
            else: print("  missing:", f)
        summary[(name, lbl.split("\n")[0])] = vals
        xs = x + np.arange(len(vals)); ax.bar(xs, vals, color=col, alpha=0.88, label=lbl.replace("\n", " — "))
        for xi, v in zip(xs, vals): ax.text(xi, v*1.06, f"{v:.2f}" if v >= 0.2 else f"{v:.3f}", ha="center", fontsize=8)
        med = float(np.median(vals)); ax.plot([xs[0]-0.4, xs[-1]+0.4], [med, med], color="k", lw=1.0, ls=":")
        ax.text(xs.mean(), 0.062, f"n={len(vals)}, median {med:.2f} m", ha="center", va="bottom", fontsize=8.5, color="0.2", bbox=dict(fc="white", ec="none", alpha=0.75, pad=1.5))
        x += len(vals) + 1.0; ymax = max(ymax, max(vals))
    ax.set_yscale("log"); ax.set_ylim(0.05, 60 if name.startswith("Bi") else 40); ax.set_xticks([]); ax.set_ylabel("APE RMSE vs GT [m] (log)"); ax.grid(alpha=0.3, axis="y", which="both")
    if not name.startswith("Bi"): ax.legend(fontsize=8.5, loc="upper right")
    ax.set_title(f"{name}: every run (one bar = one run, dotted = median)", fontsize=11)
fig.suptitle("Original PALoc → FE swap only → FE swap + stabilized BE — GaRLILEO GT sequences, LIO mode (no camera in 2025 bags), equal run counts", fontsize=11.5)
fig.tight_layout(rect=[0, 0, 1, 0.94]); fig.savefig(f"{OUT}/fig6_3arm_n5.png", dpi=150)
for k, v in summary.items(): print(k, " ".join(f"{x:.3f}" for x in v))
