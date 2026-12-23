#!/usr/bin/env python3
"""Build BTC input submaps from the FAST-LIVO2 odometry bag (2026-12-01).
Submap = K consecutive deskewed scans (/cloud_registered_body, IMU frame) placed with the ODOMETRY poses (what a loop detector sees online).
Also stores odometry pose and reference pose (our validated PALoc output) per submap, for scoring only.
usage: btc_prep.py <corri|bicorr|12f|1213> [K=10]"""
import os as _os  # [repo] data location: set UROP_ROOT to the lab data folder (contains data/, presentation/)
UROP_ROOT = _os.environ.get("UROP_ROOT", ".")
TOOLS_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys, os, numpy as np
from scipy.spatial.transform import Rotation as Rot, Slerp
U = f"{UROP_ROOT}"; D = f"{U}/data/results"
sys.path.insert(0, _os.path.join(TOOLS_DIR, "meeting_0904")); sys.path.insert(0, _os.path.join(TOOLS_DIR, "closing_2026-11"))
from fe_map_metrics import read_bag
CFG = {"corri": (f"{D}/livo_ros2/R2_CORRI_LIO_v4_odom", f"{D}/paloc_ros2/r2std_corri_rep1/CorriLoop"),
       "bicorr": (f"{D}/livo_ros2/R2_BICORR_LIO_odom", f"{D}/paloc_ros2/r2std_bicorr_rep3/BiCorridor"),
       "12f": (f"{D}/livo_ros2/R2_12F_LIVO_s_ol100_odom", f"{D}/paloc_ros2/r2livo_ol100_12f_extlevel/12th_floor"),
       "1213": (f"{D}/livo_ros2/R2_1213_LIVO_s_ol100_odom", f"{D}/paloc_ros2/r2closing_1213_initfix_strict/1213th_floor")}
def vox(c, s):
    k = np.floor(c / s).astype(np.int64); _, idx = np.unique(k, axis=0, return_index=True); return c[idx]
key = sys.argv[1]; K = int(sys.argv[2]) if len(sys.argv) > 2 else 10
bag, refdir = CFG[key]; out = f"{D}/btc_eval/{key}_K{K}"; os.makedirs(f"{out}/submaps", exist_ok=True)
ref = np.loadtxt(f"{refdir}/optimized_poses_tum.txt")
poses, clouds = read_bag(bag); pk = np.array(sorted(poses)); keys = [k for k in sorted(clouds)]
meta = []; j = 0
for s in range(0, len(keys) - K + 1, K):
    P = []; mid = keys[s + K // 2]
    for k in keys[s:s + K]:
        i = np.argmin(np.abs(pk - k))
        if abs(pk[i] - k) > 2e7: continue
        p, R = poses[pk[i]]; c = clouds[k]; c = c[np.isfinite(c).all(1)].astype(np.float64); r = np.linalg.norm(c, axis=1)
        P.append(vox(c[(r > 0.8) & (r < 60)], 0.1) @ R.T + p)
    if not P: continue
    P = vox(np.concatenate(P), 0.05).astype(np.float32)
    np.hstack([P, np.ones((len(P), 1), np.float32)]).tofile(f"{out}/submaps/{j:06d}.bin")
    i = np.argmin(np.abs(pk - mid)); po, Ro = poses[pk[i]]; t = mid * 1e-9
    inref = ref[0, 0] <= t <= ref[-1, 0]
    pr = np.array([np.interp(t, ref[:, 0], ref[:, c]) for c in (1, 2, 3)]); Rr = Slerp(ref[:, 0], Rot.from_quat(ref[:, 4:8]))(np.clip(t, ref[0, 0], ref[-1, 0])).as_matrix()
    meta.append(np.concatenate([[t, float(inref)], po, Ro.ravel(), pr, Rr.ravel()])); j += 1
np.save(f"{out}/meta.npy", np.array(meta)); print(key, "submaps", j, "pts/submap median", int(np.median([os.path.getsize(f"{out}/submaps/{i:06d}.bin") / 16 for i in range(j)])), "duration", meta[-1][0] - meta[0][0], "in_ref", int(sum(m[1] for m in meta)))
