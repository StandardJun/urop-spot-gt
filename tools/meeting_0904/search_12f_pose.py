#!/usr/bin/env python3
"""Grid-search residual rigid offset (along-corridor slide, lateral, yaw) for 12F placement."""
import os as _os  # [repo] data location: set UROP_ROOT to the lab data folder (contains data/, presentation/)
UROP_ROOT = _os.environ.get("UROP_ROOT", ".")
TOOLS_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import numpy as np, pandas as pd, open3d as o3d
from scipy.spatial import cKDTree

D = f"{UROP_ROOT}/data"

def load_pcd_ascii(path):
    with open(path, "rb") as f:
        n = 0
        while True:
            n += 1
            if f.readline().decode("ascii", "replace").startswith("DATA"):
                break
    df = pd.read_csv(path, skiprows=n, sep=" ", header=None,
                     names=["x","y","z","i"], dtype=np.float32, engine="c", na_filter=False)
    return df[["x","y","z"]].to_numpy()

def vox(P, s):
    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(P.astype(np.float64))
    return np.asarray(pc.voxel_down_sample(s).points)

C = vox(load_pcd_ascii(f"{D}/results/paloc_ros2/r2paloc_12f_yaw180/12th_floor/global_pcd_lidar.pcd"), 0.35)
M = vox(np.asarray(o3d.io.read_point_cloud(f"{D}/prior_map/12th_floor.pcd").points), 0.2)
tree = cKDTree(M)
opt = np.loadtxt(f"{D}/results/paloc_ros2/r2paloc_12f_yaw180/12th_floor/optimized_poses_tum.txt")
p0 = opt[0,1:4]

# corridor axis from the first walking leg (t 8..25 s)
t = opt[:,0]-opt[0,0]
seg = opt[(t>8)&(t<25), 1:3]
u = seg[-1]-seg[0]; u = u/np.linalg.norm(u)          # along corridor
v = np.array([-u[1], u[0]])                          # lateral
print("corridor axis u =", u.round(3))

sub = C[np.random.default_rng(0).choice(len(C), 20000, replace=False)]
best = []
for dyaw in np.radians([-3, -1.5, 0, 1.5, 3]):
    ca, sa = np.cos(dyaw), np.sin(dyaw)
    R = np.array([[ca,-sa],[sa,ca]])
    X = sub.copy()
    X[:,:2] = (R @ (sub[:,:2]-p0[:2]).T).T + p0[:2]
    for s in np.arange(-20, 20.5, 1.0):
        for d in np.arange(-3, 3.5, 1.0):
            off = s*u + d*v
            Y = X.copy(); Y[:,:2] += off
            dist, _ = tree.query(Y, k=1, workers=-1)
            best.append((np.mean(dist<0.5), np.median(dist), np.degrees(dyaw), s, d))
best.sort(reverse=True)
print("top-5 (frac<0.5m, med, dyaw, along, lateral):")
for row in best[:5]:
    print(f"  {row[0]*100:5.1f}%  med {row[1]:5.2f} m  dyaw {row[2]:+.1f}deg  s {row[3]:+5.1f} m  d {row[4]:+4.1f} m")
print(f"baseline (0,0,0): {100*np.mean(cKDTree(M).query(sub, k=1, workers=-1)[0]<0.5):.1f}%")
