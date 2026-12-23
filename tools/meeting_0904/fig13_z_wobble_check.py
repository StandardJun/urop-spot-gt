#!/usr/bin/env python3
"""Attitude-free body height: fit the floor plane in the raw body frame (no odometry), height = perpendicular distance
from the sensor origin to the plane. Compare with estimated z (FE / PALoc / GT) in the slow band, and plot."""
import os as _os  # [repo] data location: set UROP_ROOT to the lab data folder (contains data/, presentation/)
UROP_ROOT = _os.environ.get("UROP_ROOT", ".")
TOOLS_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt
sys.path.insert(0, "/tmp/claude-1000/-home-jun-Jun-workstation/c1ce45c5-4ae5-4444-ab13-82bc17bd9ee3/scratchpad")
from fe_map_metrics import read_bag
U = f"{UROP_ROOT}"; OUT = f"{U}/presentation/meeting_0904/figs"
def band(t, z, lo, hi, fs=10.0):
    tt = np.arange(t[0], t[-1], 1/fs); zz = np.interp(tt, t, z); return tt, sosfiltfilt(butter(3, [lo, hi], btype="band", fs=fs, output="sos"), zz)
def plane_height(c):
    r = np.hypot(c[:,0], c[:,1]); m = (r > 0.8) & (r < 4.0) & (c[:,2] < -0.3) & (c[:,2] > -1.5); P = c[m]
    if len(P) < 300: return np.nan, np.nan
    # coarse floor level by histogram, then iterative plane fit with inlier band
    h, e = np.histogram(P[:,2], bins=np.arange(-1.5, -0.3, 0.02)); pk = e[np.argmax(h)] + 0.01; Q = P[np.abs(P[:,2]-pk) < 0.10]
    for it in range(4):
        cen = Q.mean(0); w, V = np.linalg.eigh(np.cov((Q-cen).T)); n = V[:,0]; n = n*np.sign(-n[2]) if n[2] > 0 else n  # normal pointing down (floor below)
        d = (P - cen) @ n; Q = P[np.abs(d) < 0.04]
        if len(Q) < 100: return np.nan, np.nan
    cen = Q.mean(0); w, V = np.linalg.eigh(np.cov((Q-cen).T)); n = V[:,0]
    return abs(cen @ n), np.degrees(np.arccos(abs(n[2])))     # height, and tilt of floor normal vs body z (= body attitude)
res = {}
for name, bag, run, seq, gt in [("12F", f"{U}/data/results/livo_ros2/R2_12F_LIO_v4_odom", "r2extlevel_12f_rep1", "12th_floor", None),
                                ("CorriLoop", f"{U}/data/results/livo_ros2/R2_CORRI_LIO_v4_odom", "r2std_corri_rep1", "CorriLoop", "CorriLoop_gt.txt")]:
    poses, clouds = read_bag(bag); keys = sorted(set(poses) & set(clouds)); T, H, A = [], [], []
    for k in keys:
        c = clouds[k]; c = c[np.isfinite(c).all(1)]; hgt, tilt = plane_height(c)
        if np.isfinite(hgt): T.append(k*1e-9); H.append(hgt); A.append(tilt)
    T, H, A = np.array(T), np.array(H), np.array(A); t0 = T[0]; T -= t0
    O = np.loadtxt(f"{U}/data/results/paloc_ros2/{run}/{seq}/odom_tum.txt"); Q = np.loadtxt(f"{U}/data/results/paloc_ros2/{run}/{seq}/optimized_poses_tum.txt")
    series = [("scan-measured height (plane, attitude-free)", T, H), ("FE odometry z", O[:,0]-t0, O[:,3]), ("PALoc optimized z", Q[:,0]-t0, Q[:,3])]
    if gt: G = np.loadtxt(f"{U}/data/groundtruth/{gt}"); series.append(("GT z (GaRLILEO)", G[:,0]-t0, G[:,3]))
    print(f"# {name}: {len(T)} scans | height median {np.median(H)*100:.1f} cm, std {np.std(H)*100:.2f} cm, p5–p95 {np.percentile(H,5)*100:.1f}–{np.percentile(H,95)*100:.1f} | body tilt vs floor: median {np.median(A):.2f}°, p95 {np.percentile(A,95):.2f}°")
    tt = np.arange(T[0]+2, T[-1]-2, 0.1); ref = band(tt, np.interp(tt, T, H), 0.03, 0.3)[1]; res[name] = (series, tt)
    for lab, ts, zs in series:
        _, sl = band(tt, np.interp(tt, ts, zs), 0.03, 0.3); _, ga = band(tt, np.interp(tt, ts, zs), 2, 3.5); _, md = band(tt, np.interp(tt, ts, zs), 0.3, 1.5)
        print(f"   {lab:44s} RMS: 3–30 s {np.std(sl)*100:.2f} cm (p95 |.| {np.percentile(np.abs(sl),95)*100:.1f}) | 0.3–1.5 Hz {np.std(md)*100:.2f} | gait {np.std(ga)*100:.2f} | corr(3–30 s) with scan height {np.corrcoef(ref, sl)[0,1]:+.2f}")
fig, axs = plt.subplots(2, 1, figsize=(15, 7.5), sharex=False)
for ax, name in zip(axs, ["12F", "CorriLoop"]):
    series, tt = res[name]; cols = ["#0b0b0b", "#7c3aed", "#d97706", "#2a78d6"]
    for (lab, ts, zs), col in zip(series, cols):
        _, sl = band(tt, np.interp(tt, ts, zs), 0.03, 0.3); ax.plot(tt, sl*100, color=col, lw=1.3 if "scan" in lab else 1.0, label=f"{lab} — RMS {np.std(sl)*100:.2f} cm")
    ax.axhspan(-1, 1, color="#52514e", alpha=0.08); ax.set_ylabel("slow z component (3–30 s band) [cm]", fontsize=9); ax.set_xlabel("time [s]", fontsize=9); ax.grid(alpha=0.3)
    ax.set_title(f"{name}: does the estimated z wobble track the body's real height above the floor?", fontsize=10.5, loc="left"); ax.legend(fontsize=8, loc="upper right", ncol=2); ax.spines[["top","right"]].set_visible(False)
fig.suptitle("Slow z wobble check — black = body height measured from each scan's floor plane (no odometry involved)", fontsize=11)
fig.tight_layout(rect=[0, 0, 1, 0.94]); fig.savefig(f"{OUT}/fig13_z_wobble_check.png", dpi=150); print("saved fig13")
