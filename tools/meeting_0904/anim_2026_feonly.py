#!/usr/bin/env python3
"""Trajectory-growth GIF, 2026 sequences (12F / 12->13F, camera available, NO GT): PALoc output with the ORIGINAL back-end
(loop ON, loopZOffset 10, no guards, no z-crop, refineInitialPose on), original FE (bundled FAST-LIO2) vs new FE (FAST-LIVO2, camera ON).
Same role as anim_*_feonly.gif (GaRLILEO). No GT: trajectories are drawn raw in the TLS map frame; the z(t) panel shows the two floor
plates measured from the TLS map; the official stabilized-BE run is drawn as a thin grey dashed line for orientation only (not GT).
usage: anim_2026_feonly.py 12f 1213"""
import os as _os  # [repo] data location: set UROP_ROOT to the lab data folder (contains data/, presentation/)
UROP_ROOT = _os.environ.get("UROP_ROOT", ".")
TOOLS_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys, numpy as np, open3d as o3d, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
U = f"{UROP_ROOT}"; D = f"{U}/data/results"; OUT = f"{U}/presentation/meeting_0904/figs"
SEQ = {
 "12f": dict(seq="12th_floor", pmap=f"{U}/data/prior_map/12th_floor.pcd", ttl="12F (2026 UROP, no GT) — PALoc output, front-end swap only (original back-end)",
             ref=f"{D}/paloc_ros2/r2livo_ol100_12f_extlevel/12th_floor/optimized_poses_tum.txt",
             arms=[("FAST-LIO2 FE + original BE", f"{D}/paloc_2026_orig/oldfe_orig_12f/12th_floor/optimized_poses_tum.txt", "crimson"),
                   ("FAST-LIVO2 FE (camera ON) + original BE", f"{D}/paloc_2026_orig/newfe_livo_orig_12f/12th_floor/optimized_poses_tum.txt", "royalblue")]),
 "1213": dict(seq="1213th_floor", pmap=f"{U}/data/prior_map/1213th_floor.pcd", ttl="12→13F stairs (2026 UROP, no GT) — PALoc output, front-end swap only (original back-end)",
             ref=f"{D}/paloc_ros2/r2livo_ol100_1213_relax_loopfit015/1213th_floor/optimized_poses_tum.txt",
             arms=[("FAST-LIO2 FE + original BE", f"{D}/paloc_2026_orig/oldfe_orig_1213/1213th_floor/optimized_poses_tum.txt", "crimson"),
                   ("FAST-LIVO2 FE (camera ON) + original BE", f"{D}/paloc_2026_orig/newfe_livo_orig_1213/1213th_floor/optimized_poses_tum.txt", "royalblue")]),
}
def floor_plates(M, xy):
    m = (M[:,0] > xy[0]-3) & (M[:,0] < xy[1]+3) & (M[:,1] > xy[2]-3) & (M[:,1] < xy[3]+3)
    h, e = np.histogram(M[m,2], bins=np.arange(-6, 12, 0.05)); c = 0.5*(e[1:]+e[:-1])
    idx = np.argsort(h)[::-1]; peaks = []
    for i in idx:
        if all(abs(c[i]-p) > 1.5 for p in peaks): peaks.append(float(c[i]))
        if len(peaks) == 2: break
    return sorted(peaks)
def make(name, n_frames=200, fps=20):
    S = SEQ[name]; ref = np.loadtxt(S["ref"])[:, :4]; t0 = ref[0,0]
    arms = []
    for lbl, f, col in S["arms"]:
        a = np.loadtxt(f)[:, :4]; arms.append(dict(lbl=lbl, col=col, t=a[:,0]-t0, p=a[:,1:4])); print(name, lbl, len(a), "z range", a[:,3].min().round(2), a[:,3].max().round(2))
    M = np.asarray(o3d.io.read_point_cloud(S["pmap"]).points, dtype=np.float32)
    allp = np.vstack([ref[:,1:4]] + [a["p"] for a in arms]); pad = 6
    xlo, xhi = max(allp[:,0].min()-pad, ref[:,1].min()-25), min(allp[:,0].max()+pad, ref[:,1].max()+25)
    ylo, yhi = max(allp[:,1].min()-pad, ref[:,2].min()-25), min(allp[:,1].max()+pad, ref[:,2].max()+25)
    plates = [-1.15, 2.95]   # GT_Map4 floor plates from the TLS z histogram (HANDOFF 08-31): 12F -1.15 m, 13F +2.95 m; the auto-picker returns ceiling slabs
    print("floor plates (TLS map, HANDOFF):", plates)
    T = max(ref[-1,0]-t0, max(a["t"][-1] for a in arms)); times = np.linspace(0, T, n_frames)
    fig = plt.figure(figsize=(13.0, 5.8), dpi=90)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.2], wspace=0.2, left=0.05, right=0.985, top=0.86, bottom=0.17)
    axm = fig.add_subplot(gs[0]); axz = fig.add_subplot(gs[1])
    mm = (M[:,0] > xlo) & (M[:,0] < xhi) & (M[:,1] > ylo) & (M[:,1] < yhi)
    h, xe, ye = np.histogram2d(M[mm,0], M[mm,1], bins=700)
    axm.imshow(np.log1p(h.T), origin="lower", cmap="Greys", alpha=0.45, extent=[xe[0],xe[-1],ye[0],ye[-1]], aspect="equal", interpolation="nearest")
    axm.set_xlim(xlo, xhi); axm.set_ylim(ylo, yhi); axm.set_xlabel("x [m]", fontsize=9); axm.set_ylabel("y [m]", fontsize=9); axm.tick_params(labelsize=8)
    axm.set_title("TLS prior map (top-down), PALoc trajectories in map frame", fontsize=10)
    lg, = axm.plot([], [], color="0.45", ls="--", lw=1.0, label="FAST-LIVO2 FE (camera ON) + stabilized BE — for orientation, not GT")
    lines, heads, zl = [], [], []
    for a in arms:
        l, = axm.plot([], [], color=a["col"], lw=1.4, label=a["lbl"]); lines.append(l)
        hd, = axm.plot([], [], "o", color=a["col"], ms=4); heads.append(hd)
        z, = axz.plot([], [], color=a["col"], lw=1.3); zl.append(z)
    zg, = axz.plot([], [], color="0.45", ls="--", lw=1.0)
    fig.legend(handles=[lg]+lines, fontsize=8.5, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.005))
    zz = np.concatenate([ref[:,3]] + [a["p"][:,2] for a in arms]); pad = max(0.3, 0.15*(zz.max()-zz.min())); axz.set_xlim(0, T); axz.set_ylim(zz.min()-pad, zz.max()+pad)
    axz.set_ylabel("z [m]", fontsize=9); axz.set_xlabel("time [s]", fontsize=9); axz.grid(alpha=0.3); axz.set_title("height z(t)", fontsize=10); axz.tick_params(labelsize=8)
    ttx = fig.text(0.05, 0.925, "", fontsize=10.5, fontweight="bold"); fig.text(0.05, 0.96, S["ttl"], fontsize=10.5)
    def update(f):
        t = times[f]; ig = np.searchsorted(ref[:,0]-t0, t); lg.set_data(ref[:ig,1], ref[:ig,2]); zg.set_data(ref[:ig,0]-t0, ref[:ig,3]); parts = []
        for a, l, hd, z in zip(arms, lines, heads, zl):
            i = np.searchsorted(a["t"], t); l.set_data(a["p"][:i,0], a["p"][:i,1])
            if i: hd.set_data([a["p"][i-1,0]], [a["p"][i-1,1]])
            z.set_data(a["t"][:i], a["p"][:i,2]); parts.append(f"{a['p'][i-1,2]:+.2f} m" if i else "–")
        ttx.set_text(f"t = {t:5.1f} s   height z:  FAST-LIO2 FE + original BE {parts[0]}  |  FAST-LIVO2 FE (camera ON) + original BE {parts[1]}")
        return [lg, zg, ttx] + lines + heads + zl
    anim = FuncAnimation(fig, update, frames=n_frames, blit=False)
    out = f"{OUT}/anim_{name}_feonly_orig_be.gif"; anim.save(out, writer=PillowWriter(fps=fps)); plt.close(fig); print("saved", out, flush=True)
for n in sys.argv[1:]: make(n)
