#!/usr/bin/env python3
"""Odometry health vs a reference trajectory (GT, or PALoc TLS-anchored when no GT). Both SE(3)-aligned (evo -a style).
Reports: z jitter by band (gait 2-3.5 Hz / slow 0.3-1.5 Hz / drift 3-30 s), aligned z error, xy error by quarter,
RPE per 10 m by time window, path-length ratio per 10 s (corridor scale slip).  usage: odom_health.py <odom_tum> <ref_tum>"""
import sys, numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation as Rot
def associate(gt, est, max_dt=0.05):
    ti, tj = gt[:,0], est[:,0]; idx = np.searchsorted(ti, tj).clip(1, len(ti)-1)
    idx = np.where(np.abs(ti[idx-1]-tj) < np.abs(ti[idx]-tj), idx-1, idx); ok = np.abs(ti[idx]-tj) <= max_dt
    return gt[idx[ok]], est[ok]
def umeyama(src, dst):
    mu_s, mu_d = src.mean(0), dst.mean(0); H = (src-mu_s).T @ (dst-mu_d); Uu, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ Uu.T)); Rm = Vt.T @ np.diag([1,1,d]) @ Uu.T; return Rm, mu_d - Rm @ mu_s
def band(t, z, lo, hi, fs=10.0):
    tt = np.arange(t[0], t[-1], 1/fs); zz = np.interp(tt, t, z); return sosfiltfilt(butter(3, [lo, hi], btype="band", fs=fs, output="sos"), zz)
O = np.loadtxt(sys.argv[1]); G = np.loadtxt(sys.argv[2]); g, e = associate(G, O); Rm, tt = umeyama(e[:,1:4], g[:,1:4])
al = e[:,1:4] @ Rm.T + tt; err = al - g[:,1:4]; t = e[:,0]-e[0,0]
for nm, X in (("odometry", O), ("reference", G)):
    tz = X[:,0]-X[0,0]; print(f"{nm:9s} z jitter RMS: gait {np.std(band(tz, X[:,3], 2, 3.5))*100:.2f} cm | slow {np.std(band(tz, X[:,3], 0.3, 1.5))*100:.2f} cm | drift {np.std(band(tz, X[:,3], 0.03, 0.3))*100:.2f} cm")
print(f"aligned: 3D RMSE {np.sqrt((err**2).sum(1).mean())*100:.1f} cm | z err RMS {np.std(err[:,2])*100:.1f} cm, max {np.abs(err[:,2]).max()*100:.1f} cm | xy err by quarter " + " ".join(f"{np.sqrt(np.mean((err[q,:2]**2).sum(1)))*100:.1f}" for q in np.array_split(np.arange(len(err)), 4)) + " cm")
L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(g[:,1:4], axis=0), axis=1))]); rows = []
for i in range(0, len(L), 10):
    j = np.searchsorted(L, L[i] + 10)
    if j >= len(L): break
    rows.append((t[i], np.linalg.norm((al[j]-al[i]) - (g[j,1:4]-g[i,1:4]))))
rows = np.array(rows); print("RPE per 10 m by 20 s window: " + " ".join(f"{a}s:{np.median(rows[(rows[:,0]>=a)&(rows[:,0]<a+20),1])*100:.0f}" for a in range(0, int(t[-1]), 20) if np.any((rows[:,0]>=a)&(rows[:,0]<a+20))) + " cm")
print("path ratio odom/ref per 10 s: " + " ".join(f"{a}s:{np.linalg.norm(np.diff(al[(t>=a)&(t<a+10)][:,:2],axis=0),axis=1).sum()/max(np.linalg.norm(np.diff(g[(t>=a)&(t<a+10)][:,1:3],axis=0),axis=1).sum(),1e-3):.2f}" for a in range(0, int(t[-1]), 10)))
