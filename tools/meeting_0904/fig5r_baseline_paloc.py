#!/usr/bin/env python3
"""FIG5R: baseline PALoc (built-in FAST-LIO2 FE + original BE) on the 2025 GaRLILEO GT sequences — red-only.
 (A) fig5r_baseline_fe_odom.png     : FE odometry error (PGO input), red curves of fig5 only.
 (B) fig5r_baseline_paloc_output.png: PALoc optimized-trajectory APE(t), all 3 reps per sequence.
APE = SE(3)-aligned (Umeyama, evo -a equivalent) position error vs GaRLILEO GT. Sensor mode: LIO (no camera in 2025 bags)."""
import os as _os  # [repo] data location: set UROP_ROOT to the lab data folder (contains data/, presentation/)
UROP_ROOT = _os.environ.get("UROP_ROOT", ".")
TOOLS_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt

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
    err = np.linalg.norm((R@e[:,1:4].T).T+t - g[:,1:4], axis=1)
    return e[:,0]-gt[0,0], err, float(np.sqrt(np.mean(err**2)))

SEQ = [("CorriLoop",  f"{D}/groundtruth/CorriLoop_gt.txt",  f"{D}/results/paloc_corriloop_official",  "CorriLoop"),
       ("BiCorridor (stairs 12F→13F)", f"{D}/groundtruth/BiCorridor_gt.txt", f"{D}/results/paloc_bicorridor_official", "BiCorridor")]
REDS = ["crimson", "#e5576b", "#a6162c"]

# (A) FE odometry only (rep1, as in fig5)
fig, axs = plt.subplots(1, 2, figsize=(15, 4.6))
for ax, (name, gtf, root, sub) in zip(axs, SEQ):
    t, e, r = err_curve(gtf, f"{root}/rep1/{sub}/odom_tum.txt")
    ax.plot(t, e, color="crimson", lw=1.2, label=f"built-in FAST-LIO2 front-end odometry (RMSE {r:.2f} m)")
    ax.set_title(f"{name}: front-end odometry error fed into PALoc", fontsize=11)
    ax.set_xlabel("time [s]"); ax.set_ylabel("APE [m]"); ax.grid(alpha=0.3); ax.set_ylim(bottom=0); ax.legend(fontsize=9)
    print(f"[A] {name} FE odom RMSE {r:.3f}")
fig.suptitle("Baseline PALoc on the GaRLILEO GT sequences (LIO, no camera): the built-in front-end drifts 1–3 m in the corridors", fontsize=12)
fig.tight_layout(rect=[0,0,1,0.94]); fig.savefig(f"{OUT}/fig5r_baseline_fe_odom.png", dpi=150); plt.close(fig)

# (B) PALoc output, all reps
fig, axs = plt.subplots(1, 2, figsize=(15, 4.6))
for ax, (name, gtf, root, sub) in zip(axs, SEQ):
    rms = []
    for k, col in zip((1,2,3), REDS):
        t, e, r = err_curve(gtf, f"{root}/rep{k}/{sub}/optimized_poses_tum.txt"); rms.append(r)
        ax.plot(t, e, color=col, lw=1.1, label=f"rep{k} (RMSE {r:.2f} m)")
        print(f"[B] {name} rep{k} PALoc output RMSE {r:.3f}")
    ax.set_title(f"{name}: baseline PALoc output vs GT — 3 runs, {min(rms):.2f}–{max(rms):.2f} m", fontsize=11)
    ax.set_xlabel("time [s]"); ax.set_ylabel("APE [m]"); ax.grid(alpha=0.3); ax.set_ylim(bottom=0); ax.legend(fontsize=9)
fig.suptitle("Baseline PALoc (built-in FAST-LIO2 FE + original back-end) on the GaRLILEO GT sequences (LIO, no camera): unstable, 0.25–4.7 m", fontsize=12)
fig.tight_layout(rect=[0,0,1,0.94]); fig.savefig(f"{OUT}/fig5r_baseline_paloc_output.png", dpi=150); plt.close(fig)
print("done")
