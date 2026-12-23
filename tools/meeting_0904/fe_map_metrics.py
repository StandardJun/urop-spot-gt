#!/usr/bin/env python3
"""FE-only accumulated-map metrics from a FAST-LIVO2 odom bag (/aft_mapped_to_init + /cloud_registered_body, IMU-frame).
(e) floor tilt vs gravity-z (whole + by time thirds)   (a)/(b) wall thickness per 10 s window, straight vs turning."""
import sys, numpy as np
from pathlib import Path
from rosbags.rosbag2 import Reader
from rosbags.typesys import Stores, get_typestore
from scipy.spatial.transform import Rotation as Rot

def read_bag(p):
    ts = get_typestore(Stores.ROS2_HUMBLE)
    poses, clouds = {}, {}
    with Reader(p) as r:
        for conn, t, raw in r.messages():
            m = ts.deserialize_cdr(raw, conn.msgtype)
            st = m.header.stamp.sec * 10**9 + m.header.stamp.nanosec
            if conn.topic == "/aft_mapped_to_init":
                q = m.pose.pose.orientation; o = m.pose.pose.position
                poses[st] = (np.array([o.x, o.y, o.z]), Rot.from_quat([q.x, q.y, q.z, q.w]).as_matrix())
            else:
                off = {f.name: f.offset for f in m.fields}
                dt = np.dtype({"names": ["x", "y", "z"], "formats": ["<f4"] * 3, "offsets": [off["x"], off["y"], off["z"]], "itemsize": m.point_step})
                clouds[st] = np.frombuffer(m.data.tobytes(), dtype=dt).view(("<f4", 3)).copy() if False else np.stack([np.frombuffer(m.data.tobytes(), dtype=dt)[k] for k in "xyz"], 1)
    return poses, clouds

def accumulate(poses, clouds):
    keys = sorted(set(poses) & set(clouds)); t0 = keys[0]
    P, T, traj = [], [], []
    for k in keys:
        t, R = poses[k]; c = clouds[k]; c = c[np.isfinite(c).all(1)]
        c = c[(np.linalg.norm(c, axis=1) > 0.8) & (np.linalg.norm(c, axis=1) < 30)]
        P.append(c @ R.T + t); T.append(np.full(len(c), (k - t0) * 1e-9, np.float32)); traj.append(((k - t0) * 1e-9, t, R))
    return np.concatenate(P), np.concatenate(T), traj

def floor_tilt(P, traj, lo=None):
    zt = np.median([t[1][2] for t in traj])
    zz = P[:, 2][(P[:, 2] < zt - 0.3) & (P[:, 2] > zt - 1.5)]
    h, e = np.histogram(zz, bins=np.arange(zt - 1.5, zt - 0.3, 0.02)); zf = e[np.argmax(h)] + 0.01
    F = P[np.abs(P[:, 2] - zf) < 0.06]
    if len(F) < 2000: return np.nan, np.nan, np.nan, len(F)
    c = F.mean(0); w, V = np.linalg.eigh(np.cov((F - c).T)); n = V[:, 0]; n = n * np.sign(n[2])
    tilt = np.degrees(np.arccos(np.clip(n[2], -1, 1)))
    return tilt, np.degrees(np.arctan2(n[1], n[0])), zf - zt, len(F)

def wall_windows(P, T, traj, win=10.0):
    tt = np.array([t[0] for t in traj]); pos = np.array([t[1] for t in traj]); yaw = np.array([Rot.from_matrix(t[2]).as_euler("zyx")[0] for t in traj])
    rows = []
    for s in np.arange(0, tt[-1] - win + 1e-6, win):
        m = (tt >= s) & (tt < s + win)
        if m.sum() < 5: continue
        d = pos[m][-1, :2] - pos[m][0, :2]; L = np.linalg.norm(d)
        dyaw = np.degrees(np.abs(np.unwrap(yaw[m])[-1] - np.unwrap(yaw[m])[0]))
        if L < 2.0: kind = "stop"
        elif dyaw < 12: kind = "straight"
        else: kind = "turn"
        hd = d / max(L, 1e-9); nrm = np.array([-hd[1], hd[0]]); c = pos[m].mean(0)
        sel = (T >= s) & (T < s + win); S = P[sel]; S = S[np.abs(S[:, 2] - c[2]) < 0.3]
        perp = (S[:, :2] - c[:2]) @ nrm
        h, e = np.histogram(perp, bins=np.arange(-8, 8, 0.02)); ctr = e[:-1] + 0.01
        widths = []
        for side in (ctr < -0.7, ctr > 0.7):
            if h[side].max() < 200: continue
            pk = ctr[side][np.argmax(h[side])]; w = perp[np.abs(perp - pk) < 0.35]
            widths.append((np.percentile(w, 90) - np.percentile(w, 10), 1.4826 * np.median(np.abs(w - np.median(w)))))
        rows.append((s, kind, L, dyaw, widths))
    return rows

def main(p):
    poses, clouds = read_bag(p); P, T, traj = accumulate(poses, clouds)
    print(f"# {Path(p).name}: scans={len(traj)} pts={len(P)} dur={traj[-1][0]:.0f}s")
    tilt, az, dz, n = floor_tilt(P, traj)
    print(f"floor tilt (whole)     : {tilt:5.2f} deg  azimuth {az:7.1f}  floor z-offset {dz:+.2f} m  n={n}")
    thirds = np.array_split(np.arange(len(traj)), 3)
    for i, idx in enumerate(thirds):
        sel = (T >= traj[idx[0]][0]) & (T <= traj[idx[-1]][0]); tr = [traj[j] for j in idx]
        tl, az, dz, n = floor_tilt(P[sel], tr)
        print(f"floor tilt (third {i+1})   : {tl:5.2f} deg  azimuth {az:7.1f}  n={n}")
    rows = wall_windows(P, T, traj)
    agg = {"straight": [], "turn": [], "stop": []}
    for s, kind, L, dyaw, widths in rows:
        ws = " ".join(f"p10-90={a:.2f}/mad={b:.2f}" for a, b in widths)
        print(f"  t={s:5.0f}s {kind:8s} L={L:5.1f}m dyaw={dyaw:5.1f}  {ws}")
        agg[kind] += [a for a, b in widths]
    for k, v in agg.items():
        if v: print(f"wall p10-90 width {k:8s}: median {np.median(v):.3f} m  (n={len(v)})")
    np.save(str(Path(p).name) + "_cloud.npy", P[::4].astype(np.float32))

if __name__ == "__main__":
    for p in sys.argv[1:]: main(p)
