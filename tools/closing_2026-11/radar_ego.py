#!/usr/bin/env python3
"""Radar Doppler ego-velocity per scan (RANSAC + least squares, static-world assumption).
Model: a static point seen in unit direction d (radar frame) has Doppler  v_r = -d . v_radar  (sign verified on data, see WORKLOG).
Library: ego_velocity(npz_path, k) -> dict(t, v[N,3] radar frame, n_in, n_pts, ok)"""
import numpy as np
def solve_scan(P, rng, thr=0.15, iters=200, min_in=6, min_range=0.3):
    r = np.linalg.norm(P[:, :3], axis=1); m = (r > min_range) & np.isfinite(P).all(1); P = P[m]; r = r[m]
    if len(P) < min_in: return None
    d = P[:, :3] / r[:, None]; y = -P[:, 4]; best = None
    for _ in range(iters):
        i = rng.choice(len(P), 3, replace=False)
        try: v = np.linalg.solve(d[i], y[i])
        except np.linalg.LinAlgError: continue
        if not np.isfinite(v).all() or np.linalg.norm(v) > 4: continue
        inl = np.abs(d @ v - y) < thr
        if best is None or inl.sum() > best.sum(): best = inl
    if best is None or best.sum() < min_in: return None
    for _ in range(2):
        v, *_ = np.linalg.lstsq(d[best], y[best], rcond=None); best = np.abs(d @ v - y) < thr
        if best.sum() < min_in: return None
    A = d[best]; res = A @ v - y[best]; cov = np.linalg.inv(A.T @ A) * max(res.var(), 0.02 ** 2)
    return v, int(best.sum()), len(P), np.sqrt(np.diag(cov)), np.linalg.cond(A)
def ego_velocity(npz, k=0, seed=0, **kw):
    z = np.load(npz, allow_pickle=True); st = z[f"r{k}_stamp"]; n = z[f"r{k}_n"]; pts = z[f"r{k}_pts"]; off = np.concatenate([[0], np.cumsum(n)]); rng = np.random.default_rng(seed)
    T, V, NI, NP, SG, CD = [], [], [], [], [], []
    for i in range(len(st)):
        s = solve_scan(pts[off[i]:off[i + 1]], rng, **kw)
        if s is None: continue
        T.append(st[i]); V.append(s[0]); NI.append(s[1]); NP.append(s[2]); SG.append(s[3]); CD.append(s[4])
    return dict(t=np.array(T), v=np.array(V), n_in=np.array(NI), n_pts=np.array(NP), sig=np.array(SG), cond=np.array(CD), n_scans=len(st), imu=z["imu"])
if __name__ == "__main__":
    import sys
    for p in sys.argv[1:]:
        z = np.load(p, allow_pickle=True); P = z["r0_pts"]; r = np.linalg.norm(P[:, :3], axis=1)
        print(f"# {p.split('/')[-1]}: pts {len(P)}, range med {np.median(r):.2f} max {r.max():.1f}, doppler min {P[:,4].min():.2f} max {P[:,4].max():.2f}, |v| med {np.median(np.abs(P[:,4])):.2f}, zero-doppler frac {np.mean(P[:,4]==0):.2f}; unique doppler steps {np.unique(np.round(np.diff(np.unique(P[:,4])),4))[:5]}")
        print("  dir mean (x,y,z):", (P[:, :3] / np.maximum(r, 1e-6)[:, None]).mean(0).round(2), " azimuth p5/p95 deg:", np.percentile(np.degrees(np.arctan2(P[:,1], P[:,0])), [5, 95]).round(0), " elev p5/p95:", np.percentile(np.degrees(np.arcsin(P[:,2] / np.maximum(r, 1e-6))), [5, 95]).round(0))
        e = ego_velocity(p); v = e["v"]
        print(f"  solved {len(e['t'])}/{e['n_scans']} scans, inliers med {np.median(e['n_in'])} of {np.median(e['n_pts'])} ({100*np.median(e['n_in']/e['n_pts']):.0f}%), cond med {np.median(e['cond']):.1f}")
        print(f"  v radar-frame median {np.median(v,0).round(3)}, |v| med {np.median(np.linalg.norm(v,axis=1)):.3f}, p95 {np.percentile(np.linalg.norm(v,axis=1),95):.3f}; per-axis formal sigma med {np.median(e['sig'],0).round(3)}")
