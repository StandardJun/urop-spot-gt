#!/usr/bin/env python3
"""1213 first corridor (0-45 s): is the ~3.5 m disagreement between odometry and PALoc an odometry SCALE SLIP, or a rigid along-corridor
SLIDE of the start position?  Radar says odometry speed is right. TLS-only test: take the odometry trajectory AS IS (no scale change),
slide it rigidly along the corridor by delta, refine rigidly (ICP, 6-DoF, one transform for the whole 45 s) and score the accumulated
scans against TLS. If some delta gives a TLS score as good as PALoc's own poses, no scale slip is needed to explain the data."""
import os as _os  # [repo] data location: set UROP_ROOT to the lab data folder (contains data/, presentation/)
UROP_ROOT = _os.environ.get("UROP_ROOT", ".")
TOOLS_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys, json, numpy as np, open3d as o3d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot, Slerp
U = f"{UROP_ROOT}"; D = f"{U}/data/results"
sys.path.insert(0, _os.path.join(TOOLS_DIR, "meeting_0904")); from fe_map_metrics import read_bag
key = sys.argv[1] if len(sys.argv) > 1 else "livo"; TMAX = float(sys.argv[2]) if len(sys.argv) > 2 else 45.0
BAG = {"livo": f"{D}/livo_ros2/R2_1213_LIVO_s_ol100_odom", "lio": f"{D}/livo_ros2/R2_1213_LIO_v4_odom"}[key]
RUN = {"livo": f"{D}/paloc_ros2/r2livo_ol100_1213_relax_loopfit015/1213th_floor", "lio": f"{D}/paloc_ros2/r2relax_1213_rep1/1213th_floor"}[key]
M = np.asarray(o3d.io.read_point_cloud(f"{U}/data/prior_map/1213th_floor.pcd").points); tree = cKDTree(M)
opt = np.loadtxt(f"{RUN}/optimized_poses_tum.txt"); poses, clouds = read_bag(BAG); keys = sorted(set(poses) & set(clouds)); t0 = keys[0] * 1e-9
def vox(c, s=0.1):
    k = np.floor(c / s).astype(np.int64); _, idx = np.unique(k, axis=0, return_index=True); return c[idx]
S, TT, PO, RO = [], [], [], []
for k in keys:
    t = k * 1e-9 - t0
    if t > TMAX: break
    c = clouds[k]; c = c[np.isfinite(c).all(1)]; r = np.linalg.norm(c, axis=1); S.append(vox(c[(r > 0.8) & (r < 30)].astype(np.float64))); TT.append(k * 1e-9); PO.append(poses[k][0]); RO.append(poses[k][1])
TT = np.array(TT); PO = np.array(PO); RO = np.array(RO)
pP = np.stack([np.interp(TT, opt[:, 0], opt[:, i]) for i in (1, 2, 3)], 1); RP = Slerp(opt[:, 0], Rot.from_quat(opt[:, 4:8]))(np.clip(TT, opt[0, 0], opt[-1, 0])).as_matrix()
def accum(P, R): return np.concatenate([s @ R[i].T + P[i] for i, s in enumerate(S)]), np.concatenate([np.full(len(s), TT[i] - t0) for i, s in enumerate(S)])
def score(X, tt=None):
    Z = X[np.abs(X[:, 2] - np.median(pP[:, 2])) < 1.0]                      # wall band only (exclude floor/ceiling, which cannot see along-axis shifts)
    d = tree.query(Z[::5], k=1, workers=-1)[0]; return float(np.mean(d < 0.10)), float(np.median(d)), float(np.mean(np.minimum(d, 0.5)))
def umeyama(A, B):
    ca, cb = A.mean(0), B.mean(0); Uu, _, Vt = np.linalg.svd((A - ca).T @ (B - cb)); R = Vt.T @ np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ Uu.T))]) @ Uu.T; return R, cb - R @ ca
def icp(X, iters=12, maxd=0.3):
    T = np.eye(4); Y = X[::10].copy()
    for _ in range(iters):
        d, j = tree.query(Y, k=1, workers=-1); m = d < maxd; R, t = umeyama(Y[m], M[j[m]]); Y = Y @ R.T + t; Ti = np.eye(4); Ti[:3, :3] = R; Ti[:3, 3] = t; T = Ti @ T
    return T
# reference: PALoc's own poses
XP, tP = accum(pP, RP); sP = score(XP); print(f"# FE={key}, scans 0-{TMAX:.0f} s: {len(S)}")
print(f"PALoc poses              : <10cm {100*sP[0]:5.1f}%  median {sP[1]*100:5.1f} cm  trunc-mean {sP[2]*100:5.1f} cm")
# odometry placed by PALoc's pose at t=0, then slid along the corridor
T0 = np.eye(4); T0[:3, :3] = RP[0] @ RO[0].T; T0[:3, 3] = pP[0] - T0[:3, :3] @ PO[0]
pA = PO @ T0[:3, :3].T + T0[:3, 3]; RA = np.einsum("ij,njk->nik", T0[:3, :3], RO)
m = (TT - t0 > 5) & (TT - t0 < 30); hd = pP[m][-1] - pP[m][0]; hd[2] = 0; hd /= np.linalg.norm(hd)
XA, tA = accum(pA, RA); rows = []
for delta in (np.arange(-7, 3.01, 0.5) if "--fine" not in sys.argv else np.arange(-3.6, -1.39, 0.1)):
    X = XA + delta * hd; s0 = score(X); T = icp(X); X2 = X @ T[:3, :3].T + T[:3, 3]; s1 = score(X2)
    start = T[:3, :3] @ (pA[0] + delta * hd) + T[:3, 3]; fin = float((start - pP[0]) @ hd); yaw = np.degrees(Rot.from_matrix(T[:3, :3]).as_euler("zyx")[0])
    rows.append(dict(delta=float(delta), raw=s0, icp=s1, final_along=fin, yaw=float(yaw)))
    print(f"odometry slid {delta:+5.1f} m : raw <10cm {100*s0[0]:5.1f}% | after rigid ICP <10cm {100*s1[0]:5.1f}%  median {s1[1]*100:5.1f} cm  trunc-mean {s1[2]*100:5.1f} | final start offset along corridor {fin:+5.2f} m, yaw corr {yaw:+.2f} deg", flush=True)
best = max(rows, key=lambda r: r["icp"][0]); print("best:", best["delta"], best["icp"], "final along", best["final_along"])
# per-10 s chunk scores at the best basin vs PALoc
T = icp(XA + best["delta"] * hd); XB = (XA + best["delta"] * hd) @ T[:3, :3].T + T[:3, 3]
for a in range(0, int(TMAX), 10):
    ma, mp = (tA >= a) & (tA < a + 10), (tP >= a) & (tP < a + 10); print(f"  t {a:2d}-{a+10:2d} s: odometry(slid, rigid) <10cm {100*score(XB[ma])[0]:5.1f}%  vs PALoc {100*score(XP[mp])[0]:5.1f}%")
Tall = T.copy(); Tall[:3, 3] += T[:3, :3] @ (best["delta"] * hd); P0 = np.eye(4); P0[:3, :3] = RP[0] @ RO[0].T @ RO[0]; P0[:3, 3] = pA[0]; NEW = Tall @ P0
print("new initial pose (T_map<-imu at t0), row-major:"); print(", ".join(f"{v:.12f}" for v in NEW.flatten())); np.savetxt(f"{D}/radar_xval/new_init_1213_{key}.txt", NEW)
np.savez_compressed(f"{D}/radar_xval/slip_or_slide_{key}.npz", XB=XB[::3].astype(np.float32), XP=XP[::3].astype(np.float32), XA=XA[::3].astype(np.float32), pB=(pA + best["delta"] * hd) @ T[:3, :3].T + T[:3, 3], pP=pP, pA=pA, hd=hd, t=TT - t0)
json.dump(dict(paloc=sP, rows=rows, best=best), open(f"{D}/radar_xval/slip_or_slide_{key}.json", "w"))
