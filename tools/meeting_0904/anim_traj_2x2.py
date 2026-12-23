#!/usr/bin/env python3
"""2x2 trajectory-growth GIF: {FAST-LIO2, FAST-LIVO2} x {original BE, stabilized BE} + GT, shared prior-map frame, live APE readout."""
import os as _os  # [repo] data location: set UROP_ROOT to the lab data folder (contains data/, presentation/)
UROP_ROOT = _os.environ.get("UROP_ROOT", ".")
TOOLS_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys, numpy as np, open3d as o3d
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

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

SEQ = {
 "bicorridor": dict(gt=f"{D}/groundtruth/BiCorridor_gt.txt", pmap=f"{D}/prior_map/BiCorridor.pcd",
    ttl="BiCorridor (stairs 12F→13F) — PALoc output, 2×2: front-end × back-end",
    arms=[("FAST-LIO2 FE + original BE (2.43 m)",      f"{D}/results/paloc_bicorridor_official/rep1/BiCorridor/optimized_poses_tum.txt", "crimson"),
          ("FAST-LIO2 FE + stabilized BE (2.32 m)",    f"{D}/results/paloc_bicorridor_oldfe_loopstd/rep1/BiCorridor/optimized_poses_tum.txt", "darkorange"),
          ("FAST-LIVO2 FE + original BE (2.00 m; other rep 15.8 m)", f"{D}/results/paloc_extfe/bicorr_extfe_rep1/BiCorridor/optimized_poses_tum.txt", "mediumpurple"),
          ("FAST-LIVO2 FE + stabilized BE (0.10 m)",  f"{D}/results/paloc_ros2/r2std_bicorr_rep3/BiCorridor/optimized_poses_tum.txt", "royalblue")]),
 "corriloop": dict(gt=f"{D}/groundtruth/CorriLoop_gt.txt", pmap=f"{D}/prior_map/CorriLoop.pcd",
    ttl="CorriLoop — PALoc output, 2×2: front-end × back-end",
    arms=[("FAST-LIO2 FE + original BE (1.58 m)",      f"{D}/results/paloc_corriloop_official/rep2/CorriLoop/optimized_poses_tum.txt", "crimson"),
          ("FAST-LIO2 FE + stabilized BE (1.01 m)",    f"{D}/results/paloc_corriloop_oldfe_loopstd/rep1/CorriLoop/optimized_poses_tum.txt", "darkorange"),
          ("FAST-LIVO2 FE + original BE (0.97 m)",    f"{D}/results/paloc_extfe/corri_extfe_v4_rep1/CorriLoop/optimized_poses_tum.txt", "mediumpurple"),
          ("FAST-LIVO2 FE + stabilized BE (0.10 m)",  f"{D}/results/paloc_ros2/r2std_corri_rep1/CorriLoop/optimized_poses_tum.txt", "royalblue")]),
}

def make(name, n_frames=240, fps=20):
    S = SEQ[name]; gt = load_tum(S["gt"]); t0 = gt[0,0]
    ref = load_tum(S["arms"][-1][1])                       # accurate run defines GT-in-map-frame
    g, e = associate(gt, ref); Rm, tm = umeyama(e[:,1:4], g[:,1:4])
    gtm = gt.copy(); gtm[:,1:4] = (Rm.T @ (gt[:,1:4]-tm).T).T
    arms = []
    for lbl, f, col in S["arms"]:
        est = load_tum(f); g2, e2 = associate(gtm, est)
        arms.append(dict(lbl=lbl, col=col, t=e2[:,0]-t0, p=e2[:,1:4], err=np.linalg.norm(e2[:,1:4]-g2[:,1:4], axis=1)))
    M = np.asarray(o3d.io.read_point_cloud(S["pmap"]).points, dtype=np.float32)
    T = max(gtm[-1,0]-t0, max(a["t"][-1] for a in arms)); times = np.linspace(0, T, n_frames)
    fig = plt.figure(figsize=(13.0, 5.8), dpi=90)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.2], height_ratios=[3, 1.1], hspace=0.38, wspace=0.2, left=0.05, right=0.985, top=0.86, bottom=0.17)
    axm = fig.add_subplot(gs[:,0]); axz = fig.add_subplot(gs[0,1]); axe = fig.add_subplot(gs[1,1])
    h, xe, ye = np.histogram2d(M[:,0], M[:,1], bins=700)
    axm.imshow(np.log1p(h.T), origin="lower", cmap="Greys", alpha=0.45, extent=[xe[0],xe[-1],ye[0],ye[-1]], aspect="equal", interpolation="nearest")
    allp = np.vstack([gtm[:,1:4]] + [a["p"] for a in arms])
    axm.set_xlim(allp[:,0].min()-4, allp[:,0].max()+4); axm.set_ylim(allp[:,1].min()-4, allp[:,1].max()+4)
    axm.set_xlabel("x [m]", fontsize=9); axm.set_ylabel("y [m]", fontsize=9); axm.tick_params(labelsize=8)
    lg, = axm.plot([], [], "k--", lw=1.4, label="Ground truth")
    lines, heads, zl, el = [], [], [], []
    for a in arms:
        l, = axm.plot([], [], color=a["col"], lw=1.3, label=a["lbl"]); lines.append(l)
        hd, = axm.plot([], [], "o", color=a["col"], ms=4); heads.append(hd)
        z, = axz.plot([], [], color=a["col"], lw=1.2); zl.append(z)
        ee, = axe.semilogy([], [], color=a["col"], lw=1.0); el.append(ee)
    zg, = axz.plot([], [], "k--", lw=1.1)
    fig.legend(handles=[lg]+lines, fontsize=8, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.005), handlelength=2.2, columnspacing=1.4)
    zz = np.concatenate([gtm[:,3], arms[-1]["p"][:,2]]); axz.set_xlim(0, T); axz.set_ylim(zz.min()-1.2, zz.max()+1.2)
    axz.set_ylabel("z [m]", fontsize=9); axz.grid(alpha=0.3); axz.set_title("height z(t)", fontsize=10); axz.tick_params(labelsize=8)
    axe.set_xlim(0, T); axe.set_ylim(0.005, 20); axe.axhline(0.1, color="gray", ls=":", lw=0.8)
    axe.set_ylabel("APE [m]", fontsize=9); axe.set_xlabel("time [s]", fontsize=9); axe.grid(alpha=0.3, which="both"); axe.tick_params(labelsize=8)
    ttx = fig.text(0.05, 0.925, "", fontsize=10.5, fontweight="bold"); fig.text(0.05, 0.96, S["ttl"], fontsize=11)
    def cut(a, t): return np.searchsorted(a["t"], t)
    def update(f):
        t = times[f]; ig = np.searchsorted(gtm[:,0]-t0, t)
        lg.set_data(gtm[:ig,1], gtm[:ig,2]); zg.set_data(gtm[:ig,0]-t0, gtm[:ig,3])
        parts = []
        for a, l, hd, z, ee in zip(arms, lines, heads, zl, el):
            i = cut(a, t); l.set_data(a["p"][:i,0], a["p"][:i,1])
            if i: hd.set_data([a["p"][i-1,0]], [a["p"][i-1,1]])
            z.set_data(a["t"][:i], a["p"][:i,2]); ee.set_data(a["t"][:i], a["err"][:i])
            parts.append(f"{a['err'][i-1]:.2f}" if i else "–")
        ttx.set_text(f"t = {t:5.1f} s   APE now [m]  old+orig {parts[0]} | old+stab {parts[1]} | new+orig {parts[2]} | new+stab {parts[3]}")
        return [lg, zg, ttx] + lines + heads + zl + el
    anim = FuncAnimation(fig, update, frames=n_frames, blit=False)
    out = f"{OUT}/anim_{name}_2x2.gif"; anim.save(out, writer=PillowWriter(fps=fps)); plt.close(fig); print("saved", out, flush=True)

for n in sys.argv[1:]: make(n)
