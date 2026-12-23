#!/usr/bin/env python3
"""Animated before/after trajectory growth (GaRLILEO-video style) -> GIF.

Left: top-down prior map + growing trajectories (GT dashed, old red, new blue).
Right: z(t) growing. Timestamp + live APE readout.
"""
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
 "bicorridor": dict(
    gt=f"{D}/groundtruth/BiCorridor_gt.txt",
    old=f"{D}/results/paloc_bicorridor_official/rep1/BiCorridor/optimized_poses_tum.txt",
    new=f"{D}/results/paloc_ros2/r2std_bicorr_rep3/BiCorridor/optimized_poses_tum.txt",
    pmap=f"{D}/prior_map/BiCorridor.pcd", zlim=(-1.2, 5.6),
    ttl="BiCorridor (stairs 12F→13F) — PALoc output: original vs FE swap (+BE stabilization)"),
 "corriloop": dict(
    gt=f"{D}/groundtruth/CorriLoop_gt.txt",
    old=f"{D}/results/paloc_corriloop_official/rep2/CorriLoop/optimized_poses_tum.txt",
    new=f"{D}/results/paloc_ros2/r2std_corri_rep1/CorriLoop/optimized_poses_tum.txt",
    pmap=f"{D}/prior_map/CorriLoop.pcd", zlim=(-2.2, 2.2),
    ttl="CorriLoop — PALoc output: original vs FE swap"),
}

def prep(S):
    gt = load_tum(S["gt"])
    t0 = gt[0,0]
    old, new = load_tum(S["old"]), load_tum(S["new"])
    # shared prior-map frame: runs drawn raw; GT moved into map frame via the accurate (new) run
    g, e = associate(gt, new)
    Rm, tm = umeyama(e[:,1:4], g[:,1:4])
    gt_map = gt.copy(); gt_map[:,1:4] = (Rm.T @ (gt[:,1:4] - tm).T).T
    out = {"gt": dict(t=gt_map[:,0]-t0, p=gt_map[:,1:4])}
    for tag, est in (("old", old), ("new", new)):
        g, e = associate(gt_map, est)
        out[tag] = dict(t=e[:,0]-t0, p=e[:,1:4],
                        err=np.linalg.norm(e[:,1:4] - g[:,1:4], axis=1))
    out["map"] = np.asarray(o3d.io.read_point_cloud(S["pmap"]).points, dtype=np.float32)
    return out

def make(seqname, n_frames=240, fps=20):
    S = SEQ[seqname]
    C = prep(S)
    T = max(C["gt"]["t"][-1], C["old"]["t"][-1], C["new"]["t"][-1])
    times = np.linspace(0, T, n_frames)

    fig = plt.figure(figsize=(12.0, 5.4), dpi=90)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.15], height_ratios=[3, 1],
                          hspace=0.35, wspace=0.22,
                          left=0.06, right=0.985, top=0.88, bottom=0.11)
    axm = fig.add_subplot(gs[:,0]); axz = fig.add_subplot(gs[0,1]); axe = fig.add_subplot(gs[1,1])

    Mg = C["map"]
    h, xe, ye = np.histogram2d(Mg[:,0], Mg[:,1], bins=700)
    axm.imshow(np.log1p(h.T), origin="lower", cmap="Greys", alpha=0.5,
               extent=[xe[0], xe[-1], ye[0], ye[-1]], aspect="equal", interpolation="nearest")
    allp = np.vstack([C["gt"]["p"], C["old"]["p"], C["new"]["p"]])
    axm.set_xlim(allp[:,0].min()-5, allp[:,0].max()+5)
    axm.set_ylim(allp[:,1].min()-5, allp[:,1].max()+5)
    axm.set_xlabel("x [m]", fontsize=9); axm.set_ylabel("y [m]", fontsize=9)
    axm.tick_params(labelsize=8)

    lg, = axm.plot([], [], "k--", lw=1.5, label="Ground truth")
    lo, = axm.plot([], [], color="crimson", lw=1.4, label="before: original (FAST-LIO2 FE)")
    ln, = axm.plot([], [], color="royalblue", lw=1.4, label="after: FAST-LIVO2 FE + stabilized BE")
    ho, = axm.plot([], [], "o", color="crimson", ms=5)
    hn, = axm.plot([], [], "o", color="royalblue", ms=5)
    axm.legend(fontsize=8, loc="upper right", framealpha=0.9)

    zo, = axz.plot([], [], color="crimson", lw=1.2)
    zn, = axz.plot([], [], color="royalblue", lw=1.6)
    zg, = axz.plot([], [], "k--", lw=1.1)
    zz = np.concatenate([C["gt"]["p"][:,2], C["new"]["p"][:,2]])
    axz.set_xlim(0, T); axz.set_ylim(zz.min()-1.0, zz.max()+1.0)
    axz.set_ylabel("z [m]", fontsize=9); axz.grid(alpha=0.3)
    axz.set_title("height z(t)", fontsize=10); axz.tick_params(labelsize=8)

    eo, = axe.semilogy([], [], color="crimson", lw=1.0)
    en, = axe.semilogy([], [], color="royalblue", lw=1.0)
    axe.set_xlim(0, T); axe.set_ylim(0.005, 8)
    axe.axhline(0.1, color="gray", ls=":", lw=0.8)
    axe.set_ylabel("APE [m]", fontsize=9); axe.set_xlabel("time [s]", fontsize=9)
    axe.grid(alpha=0.3, which="both"); axe.tick_params(labelsize=8)

    ttx = fig.text(0.06, 0.935, "", fontsize=11, fontweight="bold")
    fig.text(0.06, 0.965, S["ttl"], fontsize=11)

    def cut(d, t): 
        i = np.searchsorted(d["t"], t)
        return i
    def update(f):
        t = times[f]
        ig = cut(C["gt"], t); io = cut(C["old"], t); inw = cut(C["new"], t)
        lg.set_data(C["gt"]["p"][:ig,0], C["gt"]["p"][:ig,1])
        lo.set_data(C["old"]["p"][:io,0], C["old"]["p"][:io,1])
        ln.set_data(C["new"]["p"][:inw,0], C["new"]["p"][:inw,1])
        if io: ho.set_data([C["old"]["p"][io-1,0]], [C["old"]["p"][io-1,1]])
        if inw: hn.set_data([C["new"]["p"][inw-1,0]], [C["new"]["p"][inw-1,1]])
        zg.set_data(C["gt"]["t"][:ig], C["gt"]["p"][:ig,2])
        zo.set_data(C["old"]["t"][:io], C["old"]["p"][:io,2])
        zn.set_data(C["new"]["t"][:inw], C["new"]["p"][:inw,2])
        eo.set_data(C["old"]["t"][:io], C["old"]["err"][:io])
        en.set_data(C["new"]["t"][:inw], C["new"]["err"][:inw])
        e_o = C["old"]["err"][io-1] if io else 0
        e_n = C["new"]["err"][inw-1] if inw else 0
        ttx.set_text(f"t = {t:5.1f} s    APE now  before: {e_o:5.2f} m   after: {e_n:5.2f} m")
        return lg, lo, ln, ho, hn, zg, zo, zn, eo, en, ttx
    anim = FuncAnimation(fig, update, frames=n_frames, blit=False)
    out = f"{OUT}/anim_{seqname}_beforeafter.gif"
    anim.save(out, writer=PillowWriter(fps=fps))
    plt.close(fig)
    print("saved", out, flush=True)

for name in sys.argv[1:]:
    make(name)
