#!/usr/bin/env python3
"""FE-only map metrics v2. Spatial corridor slices fixed on straight trajectory sections; points split by the
angular rate |wz| of the scan they came from. Wall p10-90 width per slice/side. Plus floor tilt."""
import sys, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from fe_map_metrics import read_bag, accumulate, floor_tilt
from scipy.spatial.transform import Rotation as Rot

def scan_rates(traj):
    tt = np.array([t[0] for t in traj]); R = [t[2] for t in traj]
    w = np.zeros(len(traj))
    for i in range(1, len(traj)):
        dR = R[i-1].T @ R[i]; ang = np.degrees(np.linalg.norm(Rot.from_matrix(dR).as_rotvec())); w[i] = ang / max(tt[i]-tt[i-1], 1e-3)
    w[0] = w[1]; return tt, w

def slices(traj, seg=8.0, min_straight=3.0):
    """straight sections: consecutive poses covering >= seg m with total yaw change < min_straight deg"""
    pos = np.array([t[1] for t in traj]); yaw = np.unwrap([Rot.from_matrix(t[2]).as_euler("zyx")[0] for t in traj])
    out, i = [], 0
    while i < len(traj):
        j = i
        while j + 1 < len(traj) and np.degrees(abs(yaw[j+1] - yaw[i])) < min_straight and np.linalg.norm(pos[j+1,:2]-pos[i,:2]) < seg: j += 1
        if np.linalg.norm(pos[j,:2]-pos[i,:2]) >= seg * 0.8:
            d = pos[j,:2]-pos[i,:2]; hd = d/np.linalg.norm(d); out.append((pos[i:j+1].mean(0), hd, np.linalg.norm(d))); i = j + 1
        else: i += 1
    return out

def width_stats(perp):
    h, e = np.histogram(perp, bins=np.arange(-8, 8, 0.02)); ctr = e[:-1] + 0.01; res = []
    for side in (ctr < -0.7, ctr > 0.7):
        if h[side].max() < 150: res.append(np.nan); continue
        pk = ctr[side][np.argmax(h[side])]; w = perp[np.abs(perp - pk) < 0.35]; res.append(np.percentile(w, 90) - np.percentile(w, 10))
    return res

def main(p, wslow=8.0, wfast=25.0):
    poses, clouds = read_bag(p); P, T, traj = accumulate(poses, clouds)
    tt, w = scan_rates(traj); wp = np.interp(T, tt, w)
    pos = np.array([t[1] for t in traj])
    tilt, az, dz, n = floor_tilt(P, traj)
    print(f"# {Path(p).name}: scans={len(traj)} pts={len(P)}  floor tilt {tilt:.2f} deg (az {az:.0f})  scan|w|: med {np.median(w):.1f} p90 {np.percentile(w,90):.1f} deg/s")
    S = slices(traj); acc = {"all": [], "own": [], "oth": [], "fast": []}
    for k, (c, hd, L) in enumerate(S):
        nrm = np.array([-hd[1], hd[0]]); rel = P[:, :2] - c[:2]; along = rel @ hd; perp = rel @ nrm
        m = (np.abs(along) < L/2) & (np.abs(perp) < 6) & (np.abs(P[:, 2] - c[2]) < 0.3)
        inside = (np.abs((pos[:, :2]-c[:2]) @ hd) < L/2 + 2) & (np.abs((pos[:, :2]-c[:2]) @ nrm) < 3)   # poses inside slice box
        tin = tt[inside]; gaps = np.where(np.diff(tin) > 5)[0]; t_end1 = tin[gaps[0]] if len(gaps) else tin[-1]
        own = m & (T <= t_end1 + 1); other = m & (T > t_end1 + 1)
        line = f"  slice{k} c=({c[0]:6.1f},{c[1]:6.1f}) L={L:4.1f} pass1<{t_end1:4.0f}s"
        for tag, mm in (("all", m), ("own", own), ("oth", other), ("fast", m & (wp > wfast))):
            ws = width_stats(perp[mm]); acc[tag] += [x for x in ws if np.isfinite(x)]
            line += f" | {tag} n={mm.sum():7d} L/R={ws[0]:.2f}/{ws[1]:.2f}"
        print(line)
    for tag, v in acc.items(): print(f"wall p10-90 width [{tag:4s}]: median {np.median(v):.3f} m  mean {np.mean(v):.3f}  n={len(v)}")

if __name__ == "__main__":
    for p in sys.argv[1:]: main(p)
