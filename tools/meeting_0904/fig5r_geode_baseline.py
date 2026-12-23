#!/usr/bin/env python3
"""FIG5R-GEODE: baseline PALoc (as released: built-in FAST-LIO2 FE + original BE) on GEODE stairs_alpha
(Velodyne VLP-16 + Xsens, handheld, 345 s, 301 m; prior map = GEODE Leica RTC360 survey .las, 5 cm voxel + crop).
Comparison against the GEODE-released GT in the SAME map frame (no alignment) — the released GT was itself made with
PALoc, so this is a reproducibility check of the pipeline, not an independent accuracy number.
Outputs: fig5r_geode_baseline.png  and  fig5r_geode_vs_garlileo.png (one-slide comparison, GEODE blue vs GaRLILEO red)."""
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
def stats(err): return float(np.sqrt(np.mean(err**2))), float(np.median(err)), float(err.max())

gt = load_tum(f"{D}/groundtruth/stairs_alpha_gt.txt")
est = load_tum(f"{D}/results/stairs_alpha/optimized_poses_tum.txt")
g, e = associate(gt, est)
t = e[:,0] - gt[0,0]
err_raw = np.linalg.norm(e[:,1:4] - g[:,1:4], axis=1)                 # same map frame, no alignment
R, tt = umeyama(e[:,1:4], g[:,1:4]); err_al = np.linalg.norm((R@e[:,1:4].T).T+tt - g[:,1:4], axis=1)
rr, mr, xr = stats(err_raw); ra, ma, xa = stats(err_al)
print(f"GEODE raw: RMSE {rr:.3f} med {mr:.3f} max {xr:.3f} | aligned: RMSE {ra:.3f} med {ma:.3f}")

BLUE = "royalblue"
fig = plt.figure(figsize=(15, 4.6)); gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.35, 1.35])
ax = fig.add_subplot(gs[0]); ax.plot(g[:,1], g[:,2], "k--", lw=1.0, label="GEODE released GT")
ax.plot(e[:,1], e[:,2], color=BLUE, lw=1.2, label="baseline PALoc"); ax.plot(e[0,1], e[0,2], "k*", ms=9)
ax.set_aspect("equal"); ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.grid(alpha=0.3); ax.legend(fontsize=8.5, loc="upper left")
ax.set_title("stairs_alpha: top-down, same map frame", fontsize=11)
ax = fig.add_subplot(gs[1]); ax.plot(t, g[:,3], "k--", lw=1.0, label="GT z"); ax.plot(t, e[:,3], color=BLUE, lw=1.2, label="PALoc z")
ax.set_xlabel("time [s]"); ax.set_ylabel("z [m]"); ax.grid(alpha=0.3); ax.legend(fontsize=9); ax.set_title("height z(t): multi-floor stairs followed", fontsize=11)
ax = fig.add_subplot(gs[2]); ax.plot(t, err_raw, color=BLUE, lw=1.1, label=f"APE, no alignment (median {mr*100:.1f} cm, RMSE {rr*100:.0f} cm)")
ax.set_xlabel("time [s]"); ax.set_ylabel("APE [m]"); ax.set_ylim(0, 0.7); ax.grid(alpha=0.3); ax.legend(fontsize=9); ax.set_title("position error vs released GT", fontsize=11)
fig.suptitle("Baseline PALoc on the author's dataset, GEODE stairs_alpha (Velodyne VLP-16, handheld): reproduces the released GT — median 2 cm", fontsize=12)
fig.text(0.5, 0.005, "Prior map: GEODE Leica RTC360 survey (.las) → 5 cm voxel + trajectory crop.  The released GEODE GT was itself produced with PALoc, so this is a pipeline-reproducibility check, not an independent accuracy measurement.", ha="center", fontsize=8.5, color="0.35")
fig.tight_layout(rect=[0, 0.04, 1, 0.94]); fig.savefig(f"{OUT}/fig5r_geode_baseline.png", dpi=150); plt.close(fig)

# one-slide comparison: GEODE (works) vs GaRLILEO (does not) — baseline PALoc output APE(t)
SEQ = [("CorriLoop", f"{D}/groundtruth/CorriLoop_gt.txt", f"{D}/results/paloc_corriloop_official", "CorriLoop"),
       ("BiCorridor (stairs)", f"{D}/groundtruth/BiCorridor_gt.txt", f"{D}/results/paloc_bicorridor_official", "BiCorridor")]
REDS = ["crimson", "#e5576b", "#a6162c"]
fig, axs = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
GEODE_RUNS = [f"{D}/results/stairs_alpha/optimized_poses_tum.txt", f"{D}/results/stairs_alpha_reps/geode_orig_rep2/stairs_alpha/optimized_poses_tum.txt",
              f"{D}/results/stairs_alpha_reps/geode_orig_rep3/stairs_alpha/optimized_poses_tum.txt"]
BLUES = ["royalblue", "#5b8def", "#1f47b8"]; grms = []
import os
for k, (f, col) in enumerate(zip(GEODE_RUNS, BLUES), 1):
    if not os.path.exists(f): print("missing", f); continue
    ek = load_tum(f); gk, eek = associate(gt, ek); Rk, tk = umeyama(eek[:,1:4], gk[:,1:4]); er = np.linalg.norm((Rk@eek[:,1:4].T).T+tk - gk[:,1:4], axis=1)
    r = float(np.sqrt(np.mean(er**2))); grms.append(r); axs[0].plot(eek[:,0]-gt[0,0], er, color=col, lw=1.0, label=f"rep{k} (RMSE {r:.2f} m)")
axs[0].set_title(f"GEODE stairs_alpha (Velodyne VLP-16)\nauthor's dataset — works, {min(grms):.2f}–{max(grms):.2f} m", fontsize=11, color=BLUE)
for ax, (name, gtf, root, sub) in zip(axs[1:], SEQ):
    rms = []
    for k, col in zip((1,2,3), REDS):
        gk = load_tum(gtf); ek = load_tum(f"{root}/rep{k}/{sub}/optimized_poses_tum.txt"); gg, ee = associate(gk, ek)
        Rk, tk = umeyama(ee[:,1:4], gg[:,1:4]); er = np.linalg.norm((Rk@ee[:,1:4].T).T+tk - gg[:,1:4], axis=1); r = float(np.sqrt(np.mean(er**2))); rms.append(r)
        ax.plot(ee[:,0]-gk[0,0], er, color=col, lw=1.0, label=f"rep{k} (RMSE {r:.2f} m)")
    ax.set_title(f"GaRLILEO {name} (Ouster OS1-32)\nour lab's Spot data — unstable, {min(rms):.2f}–{max(rms):.2f} m", fontsize=11, color="crimson")
for ax in axs: ax.set_xlabel("time [s]"); ax.grid(alpha=0.3); ax.legend(fontsize=8.5, loc="upper left")
axs[0].set_ylabel("APE vs GT [m]  (SE(3)-aligned; y clipped at 8 m)"); axs[0].set_ylim(0, 8)
fig.suptitle("Same baseline PALoc (built-in FAST-LIO2 front-end + original back-end, LIO): fine on the author's data; on ours unstable across runs and up to 40× worse", fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.93]); fig.savefig(f"{OUT}/fig5r_geode_vs_garlileo.png", dpi=150); plt.close(fig)
print("done")
