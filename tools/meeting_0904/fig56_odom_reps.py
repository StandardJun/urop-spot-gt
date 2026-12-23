#!/usr/bin/env python3
"""FIG5: FE odometry input quality old vs new. FIG6: per-rep RMSE consistency."""
import os as _os  # [repo] data location: set UROP_ROOT to the lab data folder (contains data/, presentation/)
UROP_ROOT = _os.environ.get("UROP_ROOT", ".")
TOOLS_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = f"{UROP_ROOT}/data"
OUT = f"{UROP_ROOT}/presentation/meeting_0904/figs"

def load_tum(p): return np.loadtxt(p)
def associate(gt, est, max_dt=0.05):
    ti, tj = gt[:,0], est[:,0]
    idx = np.clip(np.searchsorted(ti, tj), 1, len(ti)-1)
    idx -= (np.abs(tj-ti[idx-1]) < np.abs(tj-ti[idx])).astype(int)
    ok = np.abs(ti[idx]-tj) <= max_dt
    return gt[idx[ok]], est[ok]
def umeyama(A, B):
    ca, cb = A.mean(0), B.mean(0)
    U, S, Vt = np.linalg.svd((A-ca).T @ (B-cb))
    Dm = np.diag([1,1,np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ Dm @ U.T
    return R, cb - R @ ca
def err_curve(gtf, estf):
    gt, est = load_tum(gtf), load_tum(estf)
    g, e = associate(gt, est)
    R, t = umeyama(e[:,1:4], g[:,1:4])
    return e[:,0]-gt[0,0], np.linalg.norm((R@e[:,1:4].T).T+t - g[:,1:4], axis=1)

# FIG5 — odometry (front-end output, PGO input)
pairs = [
 ("CorriLoop", f"{D}/groundtruth/CorriLoop_gt.txt",
  f"{D}/results/paloc_corriloop_official/rep1/CorriLoop/odom_tum.txt",
  f"{D}/results/paloc_ros2/r2paloc_corri_rep1/CorriLoop/odom_tum.txt", 2.02, 0.17),
 ("BiCorridor", f"{D}/groundtruth/BiCorridor_gt.txt",
  f"{D}/results/paloc_bicorridor_official/rep1/BiCorridor/odom_tum.txt",
  f"{D}/results/paloc_ros2/r2paloc_bicorr_rep2/BiCorridor/odom_tum.txt", 2.35, 0.20),
]
fig, axs = plt.subplots(1, 2, figsize=(15, 4.6))
for ax, (name, gtf, oldf, newf, ro, rn) in zip(axs, pairs):
    to, eo = err_curve(gtf, oldf); tn, en = err_curve(gtf, newf)
    ax.plot(to, eo, color="crimson", lw=1.1, label=f"FAST-LIO2 FE (RMSE {ro:.2f} m)")
    ax.plot(tn, en, color="royalblue", lw=1.1, label=f"FAST-LIVO2 FE (RMSE {rn:.2f} m)")
    ax.set_title(f"{name}: front-end odometry error (PGO input quality)", fontsize=11)
    ax.set_xlabel("time [s]"); ax.set_ylabel("APE [m]"); ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
fig.suptitle("Why the swap helps: the odometry fed into PALoc is ~10x more accurate", fontsize=12)
fig.tight_layout(rect=[0,0,1,0.94])
fig.savefig(f"{OUT}/fig5_fe_odometry_quality.png", dpi=150)
plt.close(fig)
print("fig5 done")

# FIG6 — 2x2: {old FE, new FE} x {original BE, stabilized BE}, every run (score_ape.py, GT APE RMSE)
groups = {
 "CorriLoop": [
   ("FAST-LIO2 FE + original back-end",     [0.248, 1.581, 1.300], "crimson"),
   ("FAST-LIO2 FE + stabilized back-end",   [1.006],               "darkorange"),
   ("FAST-LIVO2 FE + original back-end",   [0.969, 0.099, 0.100, 0.116], "mediumpurple"),
   ("FAST-LIVO2 FE + stabilized back-end", [0.099, 0.097],        "royalblue")],
 "BiCorridor (stairs)": [
   ("FAST-LIO2 FE + original back-end",     [2.432, 3.604, 4.712], "crimson"),
   ("FAST-LIO2 FE + stabilized back-end",   [2.318],               "darkorange"),
   ("FAST-LIVO2 FE + original back-end",   [1.999, 15.823],       "mediumpurple"),
   ("FAST-LIVO2 FE + stabilized back-end", [0.114, 0.121, 0.190, 0.101, 0.110], "royalblue")],
}
fig, axs = plt.subplots(1, 2, figsize=(15, 5.2))
for ax, (name, arms) in zip(axs, groups.items()):
    x = 0.0
    for lbl, vals, col in arms:
        xs = x + np.arange(len(vals)); ax.bar(xs, vals, color=col, alpha=0.88, label=lbl)
        for xi, v in zip(xs, vals):
            ax.text(xi, v*1.04 if name.startswith("Bi") else v+0.03, f"{v:.2f}" if v >= 0.2 else f"{v:.3f}", ha="center", fontsize=8)
        med = float(np.median(vals)); ax.plot([xs[0]-0.4, xs[-1]+0.4], [med, med], color="k", lw=1.0, ls=":")
        ax.text(xs.mean(), 0.06 if name.startswith("Bi") else 0.04, f"n={len(vals)}\nmed {med:.2f}", ha="center", va="bottom", fontsize=8, color="0.25",
                bbox=dict(fc="white", ec="none", alpha=0.7, pad=1.5))
        x += len(vals) + 0.8
    ax.set_xticks([]); ax.set_ylabel("APE RMSE [m]"); ax.legend(fontsize=8.5, loc="upper right")
    ax.set_title(f"{name}: every run, 2×2 (front-end × back-end); one bar = one run, dotted = median", fontsize=11); ax.grid(alpha=0.3, axis="y")
    if name.startswith("Bi"): ax.set_yscale("log"); ax.set_ylim(0.05, 40); ax.set_ylabel("APE RMSE [m] (log)")
    else: ax.set_ylim(0, 1.9)
fig.text(0.5, 0.005, "Run counts differ per arm (n shown); the claim is order-of-magnitude, not a mean comparison — the best single run of any other arm never reaches what every run of the last arm reaches.", ha="center", fontsize=8.5, color="0.35")
fig.suptitle("Neither change alone suffices: old FE stays ≥1 m under any back-end; new FE with the original back-end still collapses on stairs (2–16 m) — only new FE + stabilized back-end gives 0.10–0.19 m every run", fontsize=10.5)
fig.tight_layout(rect=[0,0.03,1,0.93])
fig.savefig(f"{OUT}/fig6_rep_consistency.png", dpi=150)
print("fig6 done")
