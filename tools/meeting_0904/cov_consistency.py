#!/usr/bin/env python3
"""3σ / NEES consistency of PALoc's reported per-pose covariance vs GT (evo -a style SE(3) alignment, no scale).
pose_graph_3d_result.txt: t x y z qw qx qy qz + 36 cov (gtsam tangent order [rot, trans], body frame).
usage: cov_consistency.py <run_dir/seq> <gt_tum>"""
import sys, numpy as np
from scipy.spatial.transform import Rotation as Rot
def associate(gt, est, max_dt=0.05):
    ti, tj = gt[:,0], est[:,0]; idx = np.searchsorted(ti, tj).clip(1, len(ti)-1)
    idx = np.where(np.abs(ti[idx-1]-tj) < np.abs(ti[idx]-tj), idx-1, idx); ok = np.abs(ti[idx]-tj) <= max_dt
    return gt[idx[ok]], est[ok]
def umeyama(src, dst):
    mu_s, mu_d = src.mean(0), dst.mean(0); H = (src-mu_s).T @ (dst-mu_d); Uu, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ Uu.T)); R = Vt.T @ np.diag([1,1,d]) @ Uu.T; return R, mu_d - R @ mu_s
P = np.loadtxt(f"{sys.argv[1]}/pose_graph_3d_result.txt"); G = np.loadtxt(sys.argv[2])
est = np.column_stack([P[:,0], P[:,1:4]]); g, e = associate(G, est); ids = np.searchsorted(P[:,0], e[:,0])
R, t = umeyama(e[:,1:4], g[:,1:4]); err_w = g[:,1:4] - (e[:,1:4] @ R.T + t)
q = P[ids][:,4:8]; Rb = Rot.from_quat(np.column_stack([q[:,1],q[:,2],q[:,3],q[:,0]])).as_matrix()
St = P[ids][:,8:44].reshape(-1,6,6)[:,3:6,3:6]; err_b = np.einsum("nji,nj->ni", R @ Rb, err_w)
sig = np.sqrt(np.einsum("nii->ni", St)); nees = np.einsum("ni,nij,nj->n", err_b, np.linalg.inv(St), err_b)
print(f"n={len(e)} RMSE={np.sqrt((err_w**2).sum(1).mean()):.3f} m | σ med(xyz body) {np.median(sig,0).round(3)} | 3σ any-axis violation {100*np.mean(np.any(np.abs(err_b)>3*sig,1)):.0f}% | NEES>11.34 {100*np.mean(nees>11.34):.0f}% (expect ~1%) | NEES median {np.median(nees):.0f} (expect 2.4)")
