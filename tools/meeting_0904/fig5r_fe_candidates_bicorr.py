#!/usr/bin/env python3
"""FE candidates on a GT sequence: R3LIVE vs FAST-LIVO2 vs GaRLILEO GT on BiCorridor (stairs 12F->13F). Both LIO mode (no camera in 2025 bags).
R3LIVE odometry was recorded at 0.3x playback with wall-clock stamps; the recorded /imu messages (bag-time header stamps) give the
wall->bag time map (linear fit), applied to the odometry before association with GT. Each odometry is SE(3)-aligned to GT (evo -a equivalent)."""
import os as _os  # [repo] data location: set UROP_ROOT to the lab data folder (contains data/, presentation/)
UROP_ROOT = _os.environ.get("UROP_ROOT", ".")
TOOLS_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
from rosbags.highlevel import AnyReader
D = f"{UROP_ROOT}/data"; OUT = f"{UROP_ROOT}/presentation/meeting_0904/figs"
TAG = sys.argv[1] if len(sys.argv) > 1 else "R3G_bicorr_rep1"
def load(p): return np.loadtxt(p)
def associate(gt, est, max_dt=0.05):
    ti, tj = gt[:,0], est[:,0]; idx = np.clip(np.searchsorted(ti, tj), 1, len(ti)-1)
    idx -= (np.abs(tj-ti[idx-1]) < np.abs(tj-ti[idx])).astype(int); ok = np.abs(ti[idx]-tj) <= max_dt
    return gt[idx[ok]], est[ok]
def umeyama(A, B):
    ca, cb = A.mean(0), B.mean(0); U, S, Vt = np.linalg.svd((A-ca).T @ (B-cb))
    Dm = np.diag([1,1,np.sign(np.linalg.det(Vt.T @ U.T))]); R = Vt.T @ Dm @ U.T; return R, cb - R @ ca
# --- R3LIVE odom bag -> bag-time TUM
bag = Path(f"{D}/results/livo/ab/{TAG}_odom.bag")
imu_recv, imu_hdr, odo = [], [], []
with AnyReader([bag]) as r:
    for con, ts, raw in r.messages():
        m = r.deserialize(raw, con.msgtype)
        if con.topic == "/imu": imu_recv.append(ts*1e-9); imu_hdr.append(m.header.stamp.sec + m.header.stamp.nanosec*1e-9)
        elif con.topic == "/aft_mapped_to_init":
            p, q = m.pose.pose.position, m.pose.pose.orientation
            odo.append([m.header.stamp.sec + m.header.stamp.nanosec*1e-9, ts*1e-9, p.x, p.y, p.z, q.x, q.y, q.z, q.w])
imu_recv, imu_hdr, odo = np.array(imu_recv), np.array(imu_hdr), np.array(odo)
b, a = np.polyfit(imu_recv, imu_hdr, 1); resid = imu_hdr - (a + b*imu_recv)
print(f"wall->bag fit: slope {b:.4f} (expect 0.3), residual std {resid.std()*1000:.1f} ms, n_imu {len(imu_recv)}, n_odom {len(odo)}")
# odom header stamp is wall-clock (ros::Time::now()); use it (fallback: receive time) -> bag time
t_bag = a + b*odo[:,0]
r3 = np.column_stack([t_bag, odo[:,2:9]]); np.savetxt(f"{D}/results/livo/ab/{TAG}_bagtime.tum", r3, fmt="%.6f")
# --- curves
gt = load(f"{D}/groundtruth/BiCorridor_gt.txt"); t0 = gt[0,0]
fl2 = load(f"{D}/results/paloc_ros2/r2paloc_bicorr_rep2/BiCorridor/odom_tum.txt")   # FAST-LIVO2 (LIO) odometry as fed to PALoc
curves = {}
for name, est, col in [("FAST-LIVO2 (LIO)", fl2, "royalblue"), ("R3LIVE (LIO)", r3, "crimson")]:
    g, e = associate(gt, est); R, t = umeyama(e[:,1:4], g[:,1:4]); P = (R@e[:,1:4].T).T + t
    err = np.linalg.norm(P - g[:,1:4], axis=1); rm = float(np.sqrt(np.mean(err**2)))
    curves[name] = dict(t=e[:,0]-t0, P=P, err=err, rmse=rm, col=col, n=len(e)); print(f"{name}: assoc {len(e)}/{len(est)} RMSE {rm:.3f} m, end z err {P[-1,2]-g[-1,3]:+.2f} m")
fig = plt.figure(figsize=(15, 4.4)); gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.3, 1.3])
ax = fig.add_subplot(gs[0]); ax.plot(gt[:,1], gt[:,2], "k--", lw=1.2, label="GaRLILEO GT")
for name, c in curves.items(): ax.plot(c["P"][:,0], c["P"][:,1], color=c["col"], lw=1.1, label=f'{name}: RMSE {c["rmse"]:.2f} m')
ax.set_aspect("equal"); ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.grid(alpha=0.3); ax.legend(fontsize=8.5, loc="center"); ax.set_title("BiCorridor: top-down (aligned to GT)", fontsize=11)
ax = fig.add_subplot(gs[1]); ax.plot(gt[:,0]-t0, gt[:,3], "k--", lw=1.2, label="GT")
for name, c in curves.items(): ax.plot(c["t"], c["P"][:,2], color=c["col"], lw=1.2, label=name)
ax.axvline(131, color="0.4", ls=":", lw=1); ax.set_xlabel("time [s]"); ax.set_ylabel("z [m]"); ax.grid(alpha=0.3); ax.legend(fontsize=8.5); ax.set_title("height z(t): stairs 12F→13F (+4.2 m)", fontsize=11)
zz = np.concatenate([gt[:,3]] + [c["P"][:,2] for c in curves.values()]); ax.set_ylim(min(zz.min(), -1.5), max(zz.max()+0.5, 5))
ax = fig.add_subplot(gs[2])
for name, c in curves.items(): ax.semilogy(c["t"], np.maximum(c["err"], 1e-3), color=c["col"], lw=1.0, label=f'{name} (RMSE {c["rmse"]:.2f} m)')
ax.set_xlabel("time [s]"); ax.set_ylabel("APE vs GT [m] (log)"); ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=8.5); ax.set_title("position error vs GT", fontsize=11)
fig.suptitle("Front-end candidates on a GT sequence — GaRLILEO BiCorridor (Ouster OS1-32, Spot, stairs), both LIO mode (no camera in the 2025 bag)", fontsize=11.5)
fig.tight_layout(rect=[0, 0, 1, 0.92]); fig.savefig(f"{OUT}/fig5r_fe_candidates_bicorr.png", dpi=150); print("saved")
