#!/usr/bin/env python3
"""GaRLILEO-style comparison: trajectories on map + z(t) + APE(t), old vs new FE."""
import os as _os  # [repo] data location: set UROP_ROOT to the lab data folder (contains data/, presentation/)
UROP_ROOT = _os.environ.get("UROP_ROOT", ".")
TOOLS_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import numpy as np, open3d as o3d
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = f"{UROP_ROOT}/data"
OUT = f"{UROP_ROOT}/presentation/meeting_0904/figs"

def load_tum(p):
    d = np.loadtxt(p)
    return d

def associate(gt, est, max_dt=0.05):
    ti, tj = gt[:,0], est[:,0]
    idx = np.clip(np.searchsorted(ti, tj), 1, len(ti)-1)
    idx -= (np.abs(tj-ti[idx-1]) < np.abs(tj-ti[idx])).astype(int)
    ok = np.abs(ti[idx]-tj) <= max_dt
    return gt[idx[ok]], est[ok]

def umeyama(A, B):
    ca, cb = A.mean(0), B.mean(0)
    H = (A-ca).T @ (B-cb)
    U, S, Vt = np.linalg.svd(H)
    Dm = np.diag([1,1,np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ Dm @ U.T
    return R, cb - R @ ca

SEQ = {
 "BiCorridor": dict(
    gt=f"{D}/groundtruth/BiCorridor_gt.txt",
    old=f"{D}/results/paloc_bicorridor_official/rep1/BiCorridor/optimized_poses_tum.txt",
    new=f"{D}/results/paloc_ros2/r2std_bicorr_rep3/BiCorridor/optimized_poses_tum.txt",
    pmap=f"{D}/prior_map/BiCorridor.pcd",
    old_lbl="original PALoc: FAST-LIO2 FE + original BE (RMSE 2.43 m)",
    new_lbl="FAST-LIVO2 FE + stabilized BE (RMSE 0.10 m)"),
 "CorriLoop": dict(
    gt=f"{D}/groundtruth/CorriLoop_gt.txt",
    old=f"{D}/results/paloc_corriloop_official/rep2/CorriLoop/optimized_poses_tum.txt",
    new=f"{D}/results/paloc_ros2/r2std_corri_rep1/CorriLoop/optimized_poses_tum.txt",
    pmap=f"{D}/prior_map/CorriLoop.pcd",
    old_lbl="original PALoc: FAST-LIO2 FE (RMSE 1.58 m)",
    new_lbl="FAST-LIVO2 FE + stabilized BE (RMSE 0.10 m)"),
}

for name, S in SEQ.items():
    gt = load_tum(S["gt"]); old = load_tum(S["old"]); new = load_tum(S["new"])
    t0 = gt[0,0]
    # align each est -> GT frame
    # shared prior-map frame: both runs drawn raw (identical initial pose);
    # GT is moved into the map frame with the accurate (new) run's SE3 alignment
    g, e = associate(gt, new)
    Rm, tm = umeyama(e[:,1:4], g[:,1:4])            # new est -> GT
    gt_map = gt.copy(); gt_map[:,1:4] = (Rm.T @ (gt[:,1:4] - tm).T).T
    curves = {}
    for tag, est in [("old", old), ("new", new)]:
        g, e = associate(gt_map, est)
        err = np.linalg.norm(e[:,1:4] - g[:,1:4], axis=1)
        curves[tag] = dict(t=e[:,0]-t0, p=e[:,1:4], err=err)
        print(name, tag, f"same-frame RMSE {np.sqrt(np.mean(err**2)):.3f} m", flush=True)
    M = np.asarray(o3d.io.read_point_cloud(S["pmap"]).points, dtype=np.float32)
    Mg = M
    gt = gt_map

    fig = plt.figure(figsize=(17, 8))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.05, 1.5], hspace=0.32, wspace=0.18)
    axm = fig.add_subplot(gs[:,0]); axz = fig.add_subplot(gs[0,1]); axe = fig.add_subplot(gs[1,1])

    h, xe, ye = np.histogram2d(Mg[:,0], Mg[:,1], bins=900)
    axm.imshow(np.log1p(h.T), origin="lower", cmap="Greys", alpha=0.55,
               extent=[xe[0], xe[-1], ye[0], ye[-1]], aspect="equal", interpolation="nearest")
    axm.plot(gt[:,1], gt[:,2], "k--", lw=1.6, label="Ground truth")
    axm.plot(curves["old"]["p"][:,0], curves["old"]["p"][:,1], color="crimson", lw=1.3, label=S["old_lbl"])
    axm.plot(curves["new"]["p"][:,0], curves["new"]["p"][:,1], color="royalblue", lw=1.3, label=S["new_lbl"])
    axm.scatter([gt[0,1]],[gt[0,2]], marker="*", s=120, color="k", zorder5=None) if False else None
    allp = np.vstack([gt[:,1:4], curves["old"]["p"], curves["new"]["p"]])
    axm.set_xlim(allp[:,0].min()-6, allp[:,0].max()+6)
    axm.set_ylim(allp[:,1].min()-6, allp[:,1].max()+6)
    axm.legend(fontsize=8.5, loc="upper right")
    axm.set_title(f"{name}: trajectories in the shared prior-map frame (same initial pose)", fontsize=11)
    axm.set_xlabel("x [m]"); axm.set_ylabel("y [m]")

    axz.plot(curves["old"]["t"], curves["old"]["p"][:,2], color="crimson", lw=1.2, label="before (original: FAST-LIO2 FE)")
    axz.plot(curves["new"]["t"], curves["new"]["p"][:,2], color="royalblue", lw=1.6, label="after (FAST-LIVO2 FE + stabilized BE)")
    axz.plot(gt[:,0]-t0, gt[:,3], "k--", lw=1.1, label="Ground truth")
    axz.set_ylabel("z [m]"); axz.legend(fontsize=9); axz.grid(alpha=0.3)
    axz.set_title("height profile z(t) — floor transition fidelity", fontsize=11)

    axe.semilogy(curves["old"]["t"], curves["old"]["err"], color="crimson", lw=1.0)
    axe.semilogy(curves["new"]["t"], curves["new"]["err"], color="royalblue", lw=1.0)
    axe.axhline(0.1, color="gray", ls=":", lw=1)
    axe.text(2, 0.105, "0.1 m", fontsize=8, color="gray")
    axe.set_ylabel("APE [m] (log)"); axe.set_xlabel("time [s]"); axe.grid(alpha=0.3, which="both")
    axe.set_title("position error over time vs GT (shared map frame)", fontsize=11)

    fig.suptitle(f"{name}: original pipeline vs front-end swap (+ back-end stabilization) — vs ground truth", fontsize=13)
    fig.text(0.01, 0.005, "RMSE in legend = standard SE3-aligned APE (evo -a); curves are drawn in the shared prior-map frame without per-run alignment",
             fontsize=8.5, color="dimgray")
    fig.savefig(f"{OUT}/fig3_{name.lower()}_gstyle.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(name, "done", flush=True)
