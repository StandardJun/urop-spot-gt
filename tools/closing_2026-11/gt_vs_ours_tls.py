#!/usr/bin/env python3
"""Score the GaRLILEO GT trajectory itself with the TLS-only metrics, next to our trajectory, on the SAME scans.
Scans = /cloud_registered_body (IMU frame, deskewed) from the FAST-LIVO2 odom bag. Each scan is voxel-filtered at 0.1 m (as PALoc does)
and placed with (a) our optimized poses, (b) GT poses. GT lives in its own start frame, so it is first aligned to ours by a rigid
SE(3) (Umeyama + constant body-rotation offset), then BOTH clouds get the same rigid 6-DoF ICP refinement against TLS, so neither
inherits placement from the other. Only a single rigid transform is fitted per trajectory: trajectory shape is untouched."""
import os as _os  # [repo] data location: set UROP_ROOT to the lab data folder (contains data/, presentation/)
UROP_ROOT = _os.environ.get("UROP_ROOT", ".")
TOOLS_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys, json, numpy as np, open3d as o3d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot, Slerp
U = f"{UROP_ROOT}"; D = f"{U}/data/results"
sys.path.insert(0, _os.path.join(TOOLS_DIR, "meeting_0904")); sys.path.insert(0, _os.path.join(TOOLS_DIR, "closing_2026-11"))
from fe_map_metrics import read_bag
from indep_score import SEQ, make_boxes, score_cloud, load_traj
CFG = {"corri": f"{D}/livo_ros2/R2_CORRI_LIO_v4_odom", "bicorr": f"{D}/livo_ros2/R2_BICORR_LIO_odom"}
def interp(tum, t):
    ok = (t >= tum[0, 0]) & (t <= tum[-1, 0]); p = np.stack([np.interp(t, tum[:, 0], tum[:, i]) for i in (1, 2, 3)], 1)
    R = Slerp(tum[:, 0], Rot.from_quat(tum[:, 4:8]))(np.clip(t, tum[0, 0], tum[-1, 0])).as_matrix(); return ok, p, R
def umeyama(A, B):
    ca, cb = A.mean(0), B.mean(0); Uu, S, Vt = np.linalg.svd((A - ca).T @ (B - cb)); R = Vt.T @ np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ Uu.T))]) @ Uu.T; return R, cb - R @ ca
def vox(c, s=0.1):
    k = np.floor(c / s).astype(np.int64); _, idx = np.unique(k, axis=0, return_index=True); return c[idx]
def rigid_icp(P, M, tree, iters=15, maxd=0.5):
    T = np.eye(4); S = P[::25].copy()
    for _ in range(iters):
        d, j = tree.query(S, k=1, workers=-1); m = d < maxd; R, t = umeyama(S[m], M[j[m]]); S = S @ R.T + t; Ti = np.eye(4); Ti[:3, :3] = R; Ti[:3, 3] = t; T = Ti @ T
    return T
out = {}
for key in sys.argv[1:]:
    cfg = SEQ[key]; M = np.asarray(o3d.io.read_point_cloud(f"{U}/data/prior_map/{cfg['tls']}").points); Ms = M[::2]; tree = cKDTree(Ms)
    opt, rtraj = load_traj(cfg["ref"], cfg["sub"]); boxes = make_boxes(M, rtraj); gt = np.loadtxt(f"{U}/data/groundtruth/{cfg['gt']}")
    poses, clouds = read_bag(CFG[key]); keys = sorted(clouds); ts = np.array(keys) * 1e-9
    okO, pO, RO = interp(opt, ts); okG, pG, RG = interp(gt, ts); ok = okO & okG
    # GT -> map frame: rigid alignment of positions, and constant body-frame rotation offset
    Ra, ta = umeyama(pG[ok], pO[ok]); pGa = pG @ Ra.T + ta; RGa = np.einsum("ij,njk->nik", Ra, RG)
    rel = Rot.from_matrix(np.einsum("nji,njk->nik", RGa[ok], RO[ok])); Rb = rel.mean().as_matrix(); spread = np.degrees(np.linalg.norm((rel * Rot.from_matrix(Rb).inv()).as_rotvec(), axis=1))
    print(f"# {cfg['name']}: scans {ok.sum()}/{len(ts)}, GT→ours position RMSE after rigid align {np.sqrt(np.mean(np.sum((pGa[ok]-pO[ok])**2,1))):.3f} m, body-rot offset {np.degrees(np.linalg.norm(Rot.from_matrix(Rb).as_rotvec())):.2f}°, residual spread median {np.median(spread):.2f}° p95 {np.percentile(spread,95):.2f}°", flush=True)
    RGb = np.einsum("nij,jk->nik", RGa, Rb); PO, PG = [], []
    for i, k in enumerate(keys):
        if not ok[i]: continue
        c = clouds[k]; c = c[np.isfinite(c).all(1)]; r = np.linalg.norm(c, axis=1); c = vox(c[(r > 0.8) & (r < 60)].astype(np.float64))
        PO.append(c @ RO[i].T + pO[i]); PG.append(c @ RGb[i].T + pGa[i])
    for nm, P in (("ours_reaccum", np.concatenate(PO)), ("garlileo_gt", np.concatenate(PG))):
        r0 = score_cloud(P, tree, boxes); T = rigid_icp(P, Ms, tree); P2 = P @ T[:3, :3].T + T[:3, 3]; r1 = score_cloud(P2, tree, boxes)
        for stage, r in (("as-aligned", r0), ("after rigid ICP to TLS", r1)):
            r.pop("per_wall"); out[f"{key}|{nm}|{stage}"] = r
            print(f"  {nm:13s} {stage:24s} nn {r['nn_med']*100:5.1f} cm <30 {100*r['nn_in30']:5.1f}% <10 {100*r['nn_in10']:5.1f}% | wall found {100*r['wall_found']:5.1f}% off {r['wall_off_med']*100:4.1f} (p90 {r['wall_off_p90']*100:4.1f}) sig {r['wall_sig_med']*100:4.1f} (TLS {r['wall_sig_tls']*100:4.1f}) | floor off {r['floor_off_med']*100:4.1f} (p90 {r['floor_off_p90']*100:4.1f})", flush=True)
        print(f"     rigid ICP correction: trans {np.linalg.norm(T[:3,3])*100:.1f} cm, rot {np.degrees(np.linalg.norm(Rot.from_matrix(T[:3,:3]).as_rotvec())):.2f}°", flush=True)
json.dump(out, open(f"{U}/presentation/closing_2026-11/gt_vs_ours_tls.json", "w"), indent=0)
