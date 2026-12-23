#!/usr/bin/env python3
"""GT-less scoring of PALoc runs for 12F / 1213: map→TLS distance, wall σ (per straight slice), z stats, gate counts.
usage: score_paloc_runs.py <12f|1213> <run_tag> [run_tag ...]   (runs under data/results/paloc_ros2/)"""
import os as _os  # [repo] data location: set UROP_ROOT to the lab data folder (contains data/, presentation/)
UROP_ROOT = _os.environ.get("UROP_ROOT", ".")
TOOLS_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys, re, numpy as np, open3d as o3d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); from fe_map_metrics2 import slices; from diag_common import load_pcd_ascii
U = f"{UROP_ROOT}"; key = sys.argv[1]; seq = "12th_floor" if key == "12f" else "1213th_floor"
M = np.asarray(o3d.io.read_point_cloud(f"{U}/data/prior_map/{seq}.pcd").points); tree = cKDTree(M[::2])
def sig(perp):
    out = []; h, e = np.histogram(perp, bins=np.arange(-8, 8, 0.02)); ctr = e[:-1] + 0.01
    for side in (ctr < -0.7, ctr > 0.7):
        if h[side].max() < 100: out.append(np.nan); continue
        pk = ctr[side][np.argmax(h[side])]; near = perp[np.abs(perp - pk) < 0.2]; out.append(1.4826 * np.median(np.abs(near - np.median(near))))
    return out
for run in sys.argv[2:]:
    dr = f"{U}/data/results/paloc_ros2/{run}/{seq}"
    try: opt = np.loadtxt(f"{dr}/optimized_poses_tum.txt"); PC = load_pcd_ascii(f"{dr}/global_pcd_lidar.pcd")
    except Exception as e: print(f"  {run}: missing ({e})"); continue
    t = opt[:,0]-opt[0,0]; z = opt[:,3]; d = tree.query(PC[::20], k=1, workers=-1)[0]
    traj = [(r[0]-opt[0,0], r[1:4], Rot.from_quat(r[4:8]).as_matrix()) for r in opt]; ss = []
    for c, hd, L in slices(traj):
        nrm = np.array([-hd[1], hd[0]]); rel = PC[:,:2]-c[:2]; al = rel @ hd; pe = rel @ nrm; m = (np.abs(al) < L/2) & (np.abs(pe) < 6) & (np.abs(PC[:,2]-c[2]) < 0.3); ss += [v for v in sig(pe[m]) if np.isfinite(v)]
    log = open(f"{U}/data/results/paloc_ros2/{run}_node.log", errors="replace").read()
    rej = log.count("JUMP REJECT") + log.count("DEGEN GATE REJECT"); acc_d = log.count("DEGEN GATE ACCEPT"); loops = len(re.findall(r"Loop detected!", log))
    zinfo = f"12F-seg z std {np.std(z[t<120])*100:.1f} cm, Δz {np.median(z[t>170])-np.median(z[t<120]):+.2f} m" if key == "1213" else f"z range {np.ptp(z)*100:.1f} cm, z std {np.std(z)*100:.1f} cm"
    print(f"  {run:34s} map→TLS {np.median(d)*100:4.1f} cm, <30 cm {100*np.mean(d<0.3):4.1f}% | wall σ {np.median(ss)*100:.1f} cm | {zinfo} | rejects {rej}" + (f", degen-accepts {acc_d}" if acc_d else "") + f", loops {loops}")
