#!/usr/bin/env python3
"""Score the ablation arms vs GT and draw the 3-arm overlay for the BE section: original / FE swap only (original BE) / FE swap + stabilized BE."""
import os as _os  # [repo] data location: set UROP_ROOT to the lab data folder (contains data/, presentation/)
UROP_ROOT = _os.environ.get("UROP_ROOT", ".")
TOOLS_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys, os, numpy as np, open3d as o3d
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = f"{UROP_ROOT}/data"
OUT = f"{UROP_ROOT}/presentation/meeting_0904/figs"
def load(p): return np.loadtxt(p)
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
def ape(gtf, estf):
    gt, est = load(gtf), load(estf)
    g, e = associate(gt, est)
    R, t = umeyama(e[:,1:4], g[:,1:4])
    err = np.linalg.norm((R@e[:,1:4].T).T+t - g[:,1:4], axis=1)
    return np.sqrt(np.mean(err**2)), np.median(err), err.max()

ARMS = {
 "BiCorridor": dict(gt=f"{D}/groundtruth/BiCorridor_gt.txt", seq="BiCorridor", pmap=f"{D}/prior_map/BiCorridor.pcd",
   arms=[("① original PALoc: FAST-LIO2 FE + original back-end", f"{D}/results/paloc_bicorridor_official/rep1/BiCorridor", "crimson"),
         ("② FE swap only: FAST-LIVO2 FE + original back-end", f"{D}/results/paloc_extfe/bicorr_extfe_rep1/BiCorridor", "mediumpurple"),
         ("③ FE swap + stabilized back-end", f"{D}/results/paloc_ros2/r2std_bicorr_rep3/BiCorridor", "royalblue")]),
 "CorriLoop": dict(gt=f"{D}/groundtruth/CorriLoop_gt.txt", seq="CorriLoop", pmap=f"{D}/prior_map/CorriLoop.pcd",
   arms=[("① original PALoc: FAST-LIO2 FE + original back-end",  f"{D}/results/paloc_corriloop_official/rep2/CorriLoop", "crimson"),
         ("② FE swap only: FAST-LIVO2 FE + original back-end", f"{D}/results/paloc_extfe/corri_extfe_v4_rep2/CorriLoop", "mediumpurple"),
         ("③ FE swap + stabilized back-end", f"{D}/results/paloc_ros2/r2std_corri_rep1/CorriLoop", "royalblue")]),
}
for name, S in ARMS.items():
    print(f"=== {name} ===")
    gt = load(S["gt"])
    fig, axs = plt.subplots(1, 2, figsize=(15, 6.5), gridspec_kw={"width_ratios": [1, 1.3]})
    M = np.asarray(o3d.io.read_point_cloud(S["pmap"]).points)
    ref = None
    rows = []
    for lbl, d, col in S["arms"]:
        f = f"{d}/optimized_poses_tum.txt"; fo = f"{d}/odom_tum.txt"
        if not os.path.exists(f): print(f"  [{lbl}] (missing)"); continue
        r, m, mx = ape(S["gt"], f); ro, mo, _ = ape(S["gt"], fo)
        rows.append((lbl, r, m, mx, ro))
        print(f"  [{lbl}] optimized RMSE {r:.3f} med {m:.3f} max {mx:.2f} | odometry RMSE {ro:.3f}")
        est = load(f)
        if ref is None:  # shared map frame: GT via the new-FE (last, most accurate) alignment computed below
            pass
        axs[0].plot(est[:,1], est[:,2], color=col, lw=1.2, label=f"{lbl}\nRMSE {r:.2f} m")
        axs[1].plot(est[:,0]-gt[0,0], est[:,3], color=col, lw=1.2)
    # GT into map frame using the new-FE run
    newf = f"{S['arms'][-1][1]}/optimized_poses_tum.txt"
    g, e = associate(gt, load(newf)); R, t = umeyama(e[:,1:4], g[:,1:4])
    gtm = (R.T @ (gt[:,1:4]-t).T).T
    axs[0].plot(gtm[:,0], gtm[:,1], "k--", lw=1.4, label="Ground truth")
    axs[1].plot(gt[:,0]-gt[0,0], gtm[:,2], "k--", lw=1.4, label="Ground truth")
    h, xe, ye = np.histogram2d(M[:,0], M[:,1], bins=800)
    axs[0].imshow(np.log1p(h.T), origin="lower", cmap="Greys", alpha=0.45, extent=[xe[0],xe[-1],ye[0],ye[-1]], aspect="equal")
    allp = np.vstack([gtm])
    axs[0].set_xlim(allp[:,0].min()-8, allp[:,0].max()+8); axs[0].set_ylim(allp[:,1].min()-8, allp[:,1].max()+8)
    axs[0].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2, frameon=False); axs[0].set_title(f"{name}: trajectories on the prior map", fontsize=11)
    axs[1].set_title("z(t)", fontsize=11); axs[1].set_xlabel("time [s]"); axs[1].set_ylabel("z [m]"); axs[1].grid(alpha=0.3)
    fig.suptitle(f"{name}: original → FE swap only → FE swap + stabilized BE (same GT, same prior map)", fontsize=12.5)
    fig.tight_layout(rect=[0,0.02,1,0.95]); fig.savefig(f"{OUT}/fig8_3arm_{name.lower()}.png", dpi=150); plt.close(fig)
    print("  fig saved")
