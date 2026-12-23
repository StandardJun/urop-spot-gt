#!/usr/bin/env python3
"""Trajectory-growth GIF, 2026 sequences (12F / 12->13F, camera available, no GT): front-end odometry of the ORIGINAL PALoc front-end
(bundled FAST-LIO2, LIO) vs the NEW front-end (FAST-LIVO2, camera ON = LIVO mode). Same role as anim_*_feonly.gif (GaRLILEO, LIO only).
Reference = PALoc TLS-anchored trajectory (built from the LIO front-end, as in fig14) — NOT ground truth. Each odometry is SE(3)-aligned to
the reference over the whole run and drawn on the TLS prior map; live error vs reference shown.  usage: anim_oldfe_vs_newfe_2026.py 12f 1213"""
import os as _os  # [repo] data location: set UROP_ROOT to the lab data folder (contains data/, presentation/)
UROP_ROOT = _os.environ.get("UROP_ROOT", ".")
TOOLS_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys, numpy as np, open3d as o3d, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from pathlib import Path
from rosbags.rosbag2 import Reader
from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores, get_typestore
U = f"{UROP_ROOT}"; OUT = f"{U}/presentation/meeting_0904/figs"; TS = get_typestore(Stores.ROS2_HUMBLE)
def read_ros2(tag):
    rows = []
    with Reader(f"{U}/data/results/livo_ros2/{tag}_odom") as r:
        for c, t, raw in r.messages(connections=[c for c in r.connections if c.topic == "/aft_mapped_to_init"]):
            m = TS.deserialize_cdr(raw, c.msgtype); p = m.pose.pose.position
            rows.append([m.header.stamp.sec + m.header.stamp.nanosec*1e-9, p.x, p.y, p.z])
    a = np.array(rows); _, i = np.unique(a[:,0], return_index=True); return a[i]
def read_ros1(bagfile, topic="/lidar_odometry"):
    rows = []
    with AnyReader([Path(bagfile)]) as r:
        for c, t, raw in r.messages(connections=[c for c in r.connections if c.topic == topic]):
            m = r.deserialize(raw, c.msgtype); p = m.pose.pose.position
            rows.append([m.header.stamp.sec + m.header.stamp.nanosec*1e-9, p.x, p.y, p.z])
    a = np.array(rows); _, i = np.unique(a[:,0], return_index=True); return a[i]
def associate(ref, est, max_dt=0.05):
    ti, tj = ref[:,0], est[:,0]; idx = np.clip(np.searchsorted(ti, tj), 1, len(ti)-1)
    idx -= (np.abs(tj-ti[idx-1]) < np.abs(tj-ti[idx])).astype(int); ok = np.abs(ti[idx]-tj) <= max_dt
    return ref[idx[ok]], est[ok]
def umeyama(A, B):
    ca, cb = A.mean(0), B.mean(0); Uu, S, Vt = np.linalg.svd((A-ca).T @ (B-cb))
    Dm = np.diag([1,1,np.sign(np.linalg.det(Vt.T @ Uu.T))]); R = Vt.T @ Dm @ Uu.T; return R, cb - R @ ca
SEQ = {
 "12f": dict(ref=f"{U}/data/results/paloc_ros2/r2extlevel_12f_rep1/12th_floor/optimized_poses_tum.txt", pmap=f"{U}/data/prior_map/12th_floor.pcd",
             ttl="12F (2026 UROP, camera available, no GT) — front-end odometry: original PALoc FE vs new FE (camera ON)",
             old=f"{U}/data/results/oldfe_odom/oldfe_12f_odom.bag", new="R2_12F_LIVO_s_ol100"),
 "1213": dict(ref=f"{U}/data/results/paloc_ros2/r2relax_1213_rep1/1213th_floor/optimized_poses_tum.txt", pmap=f"{U}/data/prior_map/1213th_floor.pcd",
             ttl="12→13F stairs (2026 UROP, camera available, no GT) — front-end odometry: original PALoc FE vs new FE (camera ON)",
             old=f"{U}/data/results/oldfe_odom/oldfe_1213_odom.bag", new="R2_1213_LIVO_s_ol100"),
}
def make(name, n_frames=200, fps=20):
    S = SEQ[name]; ref = np.loadtxt(S["ref"])[:, :4]; t0 = ref[0,0]; arms = []
    for lbl, od, col in [("original PALoc FE — FAST-LIO2 (bundled, LIO)", read_ros1(S["old"]), "crimson"), ("new FE — FAST-LIVO2, camera ON (LIVO mode)", read_ros2(S["new"]), "royalblue")]:
        g, e = associate(ref, od)
        msel = (e[:,0]-t0) >= 45 if name == "1213" else np.ones(len(e), bool)   # 1213: align on the segment after the first-corridor slip (as fig14)
        R, t = umeyama(e[msel,1:4], g[msel,1:4]); P = e[:,1:4] @ R.T + t
        err = np.linalg.norm(P - g[:,1:4], axis=1); rm = float(np.sqrt(np.mean(err[msel]**2)))
        lab = f"{lbl} (RMSE vs ref {rm:.2f} m)" if name == "12f" else f"{lbl} (RMSE vs ref after the first corridor, t ≥ 45 s: {rm:.2f} m)"
        arms.append(dict(lbl=lab, col=col, t=e[:,0]-t0, p=P, err=err)); print(name, lab, len(e), "of", len(od))
    M = np.asarray(o3d.io.read_point_cloud(S["pmap"]).points, dtype=np.float32)
    T = ref[-1,0]-t0; times = np.linspace(0, T, n_frames)
    fig = plt.figure(figsize=(13.0, 5.8), dpi=90)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.2], height_ratios=[3, 1.1], hspace=0.38, wspace=0.2, left=0.05, right=0.985, top=0.86, bottom=0.17 if name == "12f" else 0.22)
    axm = fig.add_subplot(gs[:,0]); axz = fig.add_subplot(gs[0,1]); axe = fig.add_subplot(gs[1,1])
    allp = np.vstack([ref[:,1:4]] + [a["p"] for a in arms]); pad = 6
    xlo, xhi = max(allp[:,0].min()-pad, ref[:,1].min()-25), min(allp[:,0].max()+pad, ref[:,1].max()+25)
    ylo, yhi = max(allp[:,1].min()-pad, ref[:,2].min()-25), min(allp[:,1].max()+pad, ref[:,2].max()+25)
    mm = (M[:,0] > xlo) & (M[:,0] < xhi) & (M[:,1] > ylo) & (M[:,1] < yhi)
    h, xe, ye = np.histogram2d(M[mm,0], M[mm,1], bins=700)
    axm.imshow(np.log1p(h.T), origin="lower", cmap="Greys", alpha=0.45, extent=[xe[0],xe[-1],ye[0],ye[-1]], aspect="equal", interpolation="nearest")
    axm.set_xlim(xlo, xhi); axm.set_ylim(ylo, yhi); axm.set_xlabel("x [m]", fontsize=9); axm.set_ylabel("y [m]", fontsize=9); axm.tick_params(labelsize=8)
    lg, = axm.plot([], [], "k--", lw=1.2, label="PALoc reference (TLS-anchored, not GT)")
    lines, heads, zl, el = [], [], [], []
    for a in arms:
        l, = axm.plot([], [], color=a["col"], lw=1.4, label=a["lbl"]); lines.append(l)
        hd, = axm.plot([], [], "o", color=a["col"], ms=4); heads.append(hd)
        z, = axz.plot([], [], color=a["col"], lw=1.2); zl.append(z)
        ee, = axe.semilogy([], [], color=a["col"], lw=1.0); el.append(ee)
    zg, = axz.plot([], [], "k--", lw=1.1)
    fig.legend(handles=[lg]+lines, fontsize=8, loc="lower center", ncol=3 if name == "12f" else 1, frameon=False, bbox_to_anchor=(0.5, 0.005))
    zz = np.concatenate([ref[:,3]] + [a["p"][:,2] for a in arms]); axz.set_xlim(0, T); axz.set_ylim(zz.min()-0.8, zz.max()+0.8)
    axz.set_ylabel("z [m]", fontsize=9); axz.grid(alpha=0.3); axz.set_title("height z(t)", fontsize=10); axz.tick_params(labelsize=8)
    axe.set_xlim(0, T); axe.set_ylim(0.01, 20); axe.axhline(0.1, color="gray", ls=":", lw=0.8)
    axe.set_ylabel("error vs ref [m]", fontsize=9); axe.set_xlabel("time [s]", fontsize=9); axe.grid(alpha=0.3, which="both"); axe.tick_params(labelsize=8)
    if name == "1213": axe.axvspan(0, 40, color="0.85", alpha=0.6); axe.text(20, 0.013, "first corridor: every FE slips ~8 %\n(common cause, not the estimator)", fontsize=7, ha="center", va="bottom", color="0.3")
    ttx = fig.text(0.05, 0.925, "", fontsize=10.5, fontweight="bold"); fig.text(0.05, 0.96, S["ttl"], fontsize=10.5)
    def update(f):
        t = times[f]; ig = np.searchsorted(ref[:,0]-t0, t)
        lg.set_data(ref[:ig,1], ref[:ig,2]); zg.set_data(ref[:ig,0]-t0, ref[:ig,3]); parts = []
        for a, l, hd, z, ee in zip(arms, lines, heads, zl, el):
            i = np.searchsorted(a["t"], t); l.set_data(a["p"][:i,0], a["p"][:i,1])
            if i: hd.set_data([a["p"][i-1,0]], [a["p"][i-1,1]])
            z.set_data(a["t"][:i], a["p"][:i,2]); ee.set_data(a["t"][:i], a["err"][:i]); parts.append(f"{a['err'][i-1]:.2f} m" if i else "–")
        ttx.set_text((f"t = {t:5.1f} s   error vs reference (aligned on t ≥ 45 s):  original FE {parts[0]}  |  new FE (camera ON) {parts[1]}") if name == "1213" else (f"t = {t:5.1f} s   error vs reference:  original FE {parts[0]}  |  new FE (camera ON) {parts[1]}"))
        return [lg, zg, ttx] + lines + heads + zl + el
    anim = FuncAnimation(fig, update, frames=n_frames, blit=False)
    out = f"{OUT}/anim_{name}_oldfe_vs_newfe_livo.gif"; anim.save(out, writer=PillowWriter(fps=fps)); plt.close(fig); print("saved", out, flush=True)
for n in sys.argv[1:]: make(n)
