#!/usr/bin/env python3
"""12F / 1213F (2026 UROP, no GT): FAST-LIVO2-FE PALoc on the 2025 TLS prior map.
Static overview + trajectory-growth GIFs (odometry vs optimized)."""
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
BLUE = "royalblue"; ODO = "gray"

def load_tum(p): return np.loadtxt(p)

def quat_R(q):
    x, y, z, w = q
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w),   2*(x*z+y*w)],
        [2*(x*y+z*w),   1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w),   2*(y*z+x*w),   1-2*(x*x+y*y)]])

def odom_to_map(odom, opt):
    """Rigidly move odometry into the map frame using the first matched pose pair."""
    i = np.argmin(np.abs(odom[:,0] - opt[0,0]))
    Ro, Rm = quat_R(odom[i,4:8]), quat_R(opt[0,4:8])
    R = Rm @ Ro.T
    t = opt[0,1:4] - R @ odom[i,1:4]
    return (R @ odom[:,1:4].T).T + t

SEQ = {
 "12f": dict(
   run=f"{D}/results/paloc_ros2/r2livo_ol100_12f_extlevel/12th_floor",
   pmap=f"{D}/prior_map/12th_floor.pcd",
   ttl="12th floor (2026 UROP, no GT)", cond="conditions: corrected initial pose (IMU frame, levelled), strict jump guard, loop ON + loopZOffset 2 m",
   note="single floor: end z-drift {dz:+.2f} m over {T:.0f} s"),
 "1213": dict(
   run=f"{D}/results/paloc_ros2/r2livo_ol100_1213_relax_loopfit015/1213th_floor",
   pmap=f"{D}/prior_map/1213th_floor.pcd",
   ttl="12→13th floor (2026 UROP, no GT)", cond="conditions: relaxed jump guard (3.4° / 1.0 m) + loop fitness 0.15 — workarounds, see remaining issues",
   note="stair sequence — floor transition captured: Δz = {dz:+.2f} m"),
}

def prep(S):
    opt = load_tum(f"{S['run']}/optimized_poses_tum.txt")
    odo = load_tum(f"{S['run']}/odom_tum.txt")
    t0 = opt[0,0]
    M = np.asarray(o3d.io.read_point_cloud(S["pmap"]).points, dtype=np.float32)
    return dict(t_opt=opt[:,0]-t0, p_opt=opt[:,1:4], t_odo=odo[:,0]-t0,
                p_odo=odom_to_map(odo, opt), M=M)

def map_bg(ax, M, allp, bins=800):
    h, xe, ye = np.histogram2d(M[:,0], M[:,1], bins=bins)
    ax.imshow(np.log1p(h.T), origin="lower", cmap="Greys", alpha=0.5,
              extent=[xe[0], xe[-1], ye[0], ye[-1]], aspect="equal", interpolation="nearest")
    ax.set_xlim(min(allp[:,0].min(), xe[0])-3, max(allp[:,0].max(), xe[-1])+3)
    ax.set_ylim(min(allp[:,1].min(), ye[0])-3, max(allp[:,1].max(), ye[-1])+3)

def static_fig():
    fig, axs = plt.subplots(2, 2, figsize=(15, 9.6), gridspec_kw={"width_ratios": [1.15, 1]})
    for r, key in enumerate(["12f", "1213"]):
        S = SEQ[key]; C = prep(S)
        T = C["t_opt"][-1]; n = len(C["p_opt"])
        dz = (C["p_opt"][-n//10:,2].mean() - C["p_opt"][:n//10,2].mean()) if key == "1213" \
             else (C["p_opt"][-1,2] - C["p_opt"][0,2])
        ax = axs[r,0]
        allp = np.vstack([C["p_opt"], C["p_odo"]])
        map_bg(ax, C["M"], allp)
        ax.plot(C["p_odo"][:,0], C["p_odo"][:,1], color=ODO, lw=1.1, ls="--", label="FAST-LIVO2 odometry")
        ax.plot(C["p_opt"][:,0], C["p_opt"][:,1], color=BLUE, lw=1.8, label="PALoc optimized")
        ax.scatter([C["p_opt"][0,0]],[C["p_opt"][0,1]], marker="*", s=140, color="k", zorder=5, label="start (12F)")
        ax.legend(fontsize=8.5, loc="upper right")
        ax.set_title(S["ttl"], fontsize=11, loc="left")
        ax.set_xlabel("x [m]", fontsize=9); ax.set_ylabel("y [m]", fontsize=9)
        ax = axs[r,1]
        ax.plot(C["t_odo"], C["p_odo"][:,2], color=ODO, lw=1.1, ls="--", label="odometry z")
        ax.plot(C["t_opt"], C["p_opt"][:,2], color=BLUE, lw=1.5, label="optimized z")
        ax.set_ylim(C["p_opt"][:,2].min()-0.8, C["p_opt"][:,2].max()+0.8)
        ax.set_xlabel("time [s]", fontsize=9); ax.set_ylabel("z [m]", fontsize=9)
        ax.grid(alpha=0.3); ax.legend(fontsize=9)
        ax.set_title(S["note"].format(dz=dz, T=T), fontsize=11, loc="left")
        if key == "1213":
            ax.annotate("stairs", xy=(C["t_opt"][np.argmax(np.gradient(C["p_opt"][:,2]))], 2.0),
                        fontsize=10, color=BLUE)
        print(key, f"T={T:.1f}s z-range={C['p_opt'][:,2].max()-C['p_opt'][:,2].min():.3f} dz={dz:+.3f}")
    fig.suptitle("UROP 2026 sequences (no GT), FAST-LIVO2-FE PALoc on the 2025 TLS prior map — "
                 "12F single-floor walk / 12→13F stair sequence", fontsize=12.5)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(f"{OUT}/fig7_urop_12f_1213.png", dpi=150)
    plt.close(fig)
    print("static done", flush=True)

def gif(key, n_frames=200, fps=20):
    S = SEQ[key]; C = prep(S)
    T = C["t_opt"][-1]
    times = np.linspace(0, T, n_frames)
    fig = plt.figure(figsize=(11.5, 5.2), dpi=90)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1], left=0.06, right=0.98,
                          top=0.84, bottom=0.12, wspace=0.2)
    axm = fig.add_subplot(gs[0]); axz = fig.add_subplot(gs[1])
    allp = np.vstack([C["p_opt"], C["p_odo"]])
    map_bg(axm, C["M"], allp, bins=700)
    axm.set_xlabel("x [m]", fontsize=9); axm.set_ylabel("y [m]", fontsize=9)
    axm.tick_params(labelsize=8)
    lo, = axm.plot([], [], color=ODO, lw=1.1, ls="--", label="FAST-LIVO2 odometry, camera ON (LIVO)")
    lp, = axm.plot([], [], color=BLUE, lw=1.8, label="PALoc optimized (stabilized BE)")
    hp, = axm.plot([], [], "o", color=BLUE, ms=5)
    axm.legend(fontsize=8, loc="upper right", framealpha=0.9)
    zo, = axz.plot([], [], color=ODO, lw=1.1, ls="--")
    zp, = axz.plot([], [], color=BLUE, lw=1.6)
    axz.set_xlim(0, T)
    zmin, zmax = allp[:,2].min(), allp[:,2].max()
    pad = max(0.5, 0.1*(zmax-zmin))
    axz.set_ylim(zmin-pad, zmax+pad)
    axz.grid(alpha=0.3); axz.set_xlabel("time [s]", fontsize=9)
    axz.set_ylabel("z [m]", fontsize=9); axz.set_title("height z(t)", fontsize=10)
    axz.tick_params(labelsize=8)
    ttx = fig.text(0.06, 0.905, "", fontsize=11, fontweight="bold")
    fig.text(0.06, 0.965, S["ttl"] + " — FAST-LIVO2 FE, camera ON (LIVO mode) + stabilized back-end, on the 2025 TLS prior map", fontsize=10.5)
    fig.text(0.06, 0.935, S.get("cond", ""), fontsize=8.5, color="0.35")
    def update(f):
        t = times[f]
        io = np.searchsorted(C["t_odo"], t); ip = np.searchsorted(C["t_opt"], t)
        lo.set_data(C["p_odo"][:io,0], C["p_odo"][:io,1])
        lp.set_data(C["p_opt"][:ip,0], C["p_opt"][:ip,1])
        if ip: hp.set_data([C["p_opt"][ip-1,0]], [C["p_opt"][ip-1,1]])
        zo.set_data(C["t_odo"][:io], C["p_odo"][:io,2])
        zp.set_data(C["t_opt"][:ip], C["p_opt"][:ip,2])
        z = C["p_opt"][ip-1,2] if ip else 0
        ttx.set_text(f"t = {t:5.1f} s    z = {z:+.2f} m")
        return lo, lp, hp, zo, zp, ttx
    anim = FuncAnimation(fig, update, frames=n_frames, blit=False)
    out = f"{OUT}/anim_{key}_paloc_livo.gif"
    anim.save(out, writer=PillowWriter(fps=fps))
    plt.close(fig)
    print("saved", out, flush=True)

if "static" in sys.argv: static_fig()
for k in ("12f", "1213"):
    if k in sys.argv: gif(k)
