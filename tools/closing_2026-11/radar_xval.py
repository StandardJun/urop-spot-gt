#!/usr/bin/env python3
"""Radar Doppler ego-velocity vs odometry / PALoc velocity. Prints per-sequence agreement and saves series to npz.
usage: radar_xval.py <1213|12f|corri|bicorr>"""
import os as _os  # [repo] data location: set UROP_ROOT to the lab data folder (contains data/, presentation/)
UROP_ROOT = _os.environ.get("UROP_ROOT", ".")
TOOLS_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys, numpy as np
from scipy.spatial.transform import Rotation as Rot, Slerp
from scipy.ndimage import uniform_filter1d
U = f"{UROP_ROOT}"; D = f"{U}/data/results"; sys.path.insert(0, _os.path.join(TOOLS_DIR, "closing_2026-11"))
from radar_ego import ego_velocity
# radar->imu extrinsic: 2026 = calibration.txt "[DesignCore RS-1843AOPU]_0  radar to imu"; 2025 rig: not in hand -> identity (only speed magnitude is used there)
T26 = np.array([[0.998121, -0.010911, -0.060297, 0.029067], [0.011652, 0.999861, 0.011951, 0.011123], [0.060158, -0.012631, 0.998109, -0.046388], [0, 0, 0, 1]])
P = f"{D}/paloc_ros2"
CFG = {"1213": dict(npz="1213th_floor", T=T26, trajs={"odom LIVO (camera ON)": f"{P}/r2livo_ol100_1213_relax_loopfit015/1213th_floor/odom_tum.txt", "odom LIO": f"{P}/r2relax_1213_rep1/1213th_floor/odom_tum.txt",
                                                    "PALoc (TLS-anchored)": f"{P}/r2livo_ol100_1213_relax_loopfit015/1213th_floor/optimized_poses_tum.txt"}),
       "12f": dict(npz="12th_floor", T=T26, trajs={"odom LIVO (camera ON)": f"{P}/r2livo_ol100_12f_extlevel/12th_floor/odom_tum.txt", "PALoc (TLS-anchored)": f"{P}/r2livo_ol100_12f_extlevel/12th_floor/optimized_poses_tum.txt"}),
       "corri": dict(npz="CorriLoop", T=np.eye(4), trajs={"odom LIO": f"{P}/r2std_corri_rep1/CorriLoop/odom_tum.txt", "PALoc (TLS-anchored)": f"{P}/r2std_corri_rep1/CorriLoop/optimized_poses_tum.txt", "GaRLILEO GT": f"{U}/data/groundtruth/CorriLoop_gt.txt"}),
       "bicorr": dict(npz="BiCorridor", T=np.eye(4), trajs={"odom LIO": f"{P}/r2std_bicorr_rep3/BiCorridor/odom_tum.txt", "PALoc (TLS-anchored)": f"{P}/r2std_bicorr_rep3/BiCorridor/optimized_poses_tum.txt", "GaRLILEO GT": f"{U}/data/groundtruth/BiCorridor_gt.txt"})}
FS = 20.0
def smooth(x, win_s): return uniform_filter1d(x, max(1, int(round(win_s * FS))), axis=0, mode="nearest")
def traj_body_vel(tum, tg):
    """world position -> velocity on grid tg (central difference of the interpolated, 0.5 s-smoothed position), rotated to body frame"""
    t = tum[:, 0]; _, iu = np.unique(t, return_index=True); tum = tum[iu]; t = tum[:, 0]
    p = np.stack([np.interp(tg, t, tum[:, i]) for i in (1, 2, 3)], 1); ps = smooth(p, 0.5); vw = np.gradient(ps, tg, axis=0)
    R = Slerp(t, Rot.from_quat(tum[:, 4:8]))(np.clip(tg, t[0], t[-1])); return p, vw, R.inv().apply(vw), R
def run(key, toff=None, verbose=True):
    cfg = CFG[key]; e = ego_velocity(f"{D}/radar_xval/{cfg['npz']}.npz"); imu = e["imu"]; Rri = cfg["T"][:3, :3]; pri = cfg["T"][:3, 3]
    out = dict(key=key); res = {}
    for name, f in cfg["trajs"].items():
        tum = np.loadtxt(f); t0, t1 = max(tum[0, 0], e["t"][0]) + 1, min(tum[-1, 0], e["t"][-1]) - 1; tg = np.arange(t0, t1, 1 / FS)
        p, vw, vb, R = traj_body_vel(tum, tg)
        def radar_on_grid(dt):
            tr = e["t"] + dt; w = np.stack([np.interp(tr, imu[:, 0], imu[:, i]) for i in (2, 3, 4)], 1)
            vi = e["v"] @ Rri.T - np.cross(w, pri)                       # radar-frame velocity of the radar origin -> IMU-origin velocity in IMU frame
            return smooth(np.stack([np.interp(tg, tr, vi[:, i]) for i in range(3)], 1), 0.5)
        if toff is None:
            lags = np.arange(-0.4, 0.4001, 0.01); sp = np.linalg.norm(vb, axis=1)
            cc = [np.corrcoef(np.linalg.norm(radar_on_grid(l), axis=1), sp)[0, 1] for l in lags]; dt = float(lags[int(np.argmax(cc))])
        else: dt = toff
        vr = radar_on_grid(dt); sr, so = np.linalg.norm(vr, axis=1), np.linalg.norm(vb, axis=1); mv = so > 0.3
        res[name] = dict(tg=tg, p=p, vb=vb, vr=vr, R=R, dt=dt)
        if verbose:
            d = vr - vb
            print(f"  vs {name:24s} best lag {dt*1e3:+5.0f} ms | speed ratio radar/traj (moving): median {np.median(sr[mv]/so[mv]):.3f} | body-frame diff RMS x {np.sqrt(np.mean(d[mv,0]**2)):.3f} y {np.sqrt(np.mean(d[mv,1]**2)):.3f} z {np.sqrt(np.mean(d[mv,2]**2)):.3f} m/s | corr(speed) {np.corrcoef(sr, so)[0,1]:.3f} | path: traj {np.trapezoid(so, tg):.1f} m, radar {np.trapezoid(sr, tg):.1f} m")
    return e, res
if __name__ == "__main__":
    for key in sys.argv[1:]:
        print(f"# {key}"); e, res = run(key)
