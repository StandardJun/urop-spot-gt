#!/usr/bin/env python3
"""Briefing 2026-12 shared helpers: arms, paths, loop edges of a run compared against the validated reference trajectory."""
import os as _os  # [repo] data location: set UROP_ROOT to the lab data folder (contains data/, presentation/)
UROP_ROOT = _os.environ.get("UROP_ROOT", ".")
TOOLS_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import os, re, sys, glob, json, numpy as np
from scipy.spatial.transform import Rotation as Rot
U = f"{UROP_ROOT}"; D = f"{U}/data/results"; P = f"{D}/paloc_ros2"; OUT = f"{U}/presentation/briefing_2026-12"
sys.path.insert(0, _os.path.join(TOOLS_DIR, "closing_2026-11"))
SUB = {"12f": "12th_floor", "1213": "1213th_floor"}
REF = {"12f": f"{P}/r2livo_ol100_12f_extlevel", "1213": f"{P}/r2closing_1213_initfix_strict"}
TLS = {"12f": None, "1213": None}
NAME = {"12f": "12F (1 floor, camera ON)", "1213": "1213 (2 floors, camera ON)"}
ARMS = {"A": ("Before: original loop (radius search)", "#2166ac"), "A0": ("Before, loop ICP limit at default 0.3", "#e08214"),
        "B": ("BTC untuned, no gates", "#d7191c"), "C0": ("BTC tuned, no gates", "#b2182b"), "D": ("BTC tuned + gates", "#1a9641")}
SHORT = {"A": "Before", "A0": "Before\n(limit 0.3)", "B": "BTC untuned\nno gates", "C0": "BTC tuned\nno gates", "D": "BTC tuned\n+ gates"}
# three-way ablation (all with loop ICP limit 0.3): gates only / BTC only / both
ABL = {"12f": [("A", "Gates only\n(original loop)"), ("C0", "BTC only\n(tuned, no gates)"), ("D", "BTC + gates")],
       "1213": [("A0", "Gates only\n(original loop)"), ("C0", "BTC only\n(tuned, no gates)"), ("D", "BTC + gates")]}
def runs(seq, arm): return sorted(glob.glob(f"{P}/r2b5_{seq}_{arm}_rep?"))
def traj(run, seq): return np.loadtxt(f"{run}/{SUB[seq]}/optimized_poses_tum.txt")
def ref(seq): return np.loadtxt(f"{REF[seq]}/{SUB[seq]}/optimized_poses_tum.txt")
def tls(seq, step=40):
    import open3d as o3d, indep_score as I
    return np.asarray(o3d.io.read_point_cloud(f"{U}/data/prior_map/{I.SEQ[seq]['tls']}").points)[::step]
def T4(r):
    T = np.eye(4); T[:3, :3] = Rot.from_quat(r[4:8]).as_matrix(); T[:3, 3] = r[1:4]; return T
def ref_at(R, t):
    """reference pose (4x4) at time t: nearest sample."""
    j = int(np.clip(np.searchsorted(R[:, 0], t), 0, len(R) - 1)); return T4(R[j])
def loop_edges(run, seq, R=None):
    """accepted loop edges from the saved pose graph, with the error of each measurement against the reference relative pose."""
    R = ref(seq) if R is None else R; tr = traj(run, seq); out = []
    log = open(f"{run}_node.log", errors="ignore").read()
    icp = {(int(a), int(b)): float(x) for a, b, x in re.findall(r"ICP Loop detected! (\d+) and (\d+), ([\d.eE+-]+)", log)}
    for a, b, sc, x in re.findall(r"BTCLOOP cand kc (\d+) kp (\d+) .*? btc ([\d.]+) .*? accepted 1 icp ([\d.eE+-]+)", log): icp[(int(a), int(b))] = float(x)
    btc = {(int(a), int(b)): float(sc) for a, b, sc in re.findall(r"BTCLOOP cand kc (\d+) kp (\d+) .*? btc ([\d.]+)", log)}
    for ln in open(f"{run}/{SUB[seq]}/pose_graph.g2o"):
        s = ln.split()
        if s[0] != "EDGE_SE3:QUAT": continue
        a, b = int(s[1]), int(s[2])
        if abs(a - b) <= 1 or max(a, b) >= len(tr): continue
        Z = T4(np.array([0] + [float(v) for v in s[3:10]])); ta, tb = tr[a, 0], tr[b, 0]
        if not (R[0, 0] <= ta <= R[-1, 0] and R[0, 0] <= tb <= R[-1, 0]): continue
        Ra, Rb = ref_at(R, ta), ref_at(R, tb); E = np.linalg.inv(Ra) @ Rb; dE = np.linalg.inv(E) @ Z
        d = Ra[:3, 3] - Rb[:3, 3]
        out.append(dict(a=a, b=b, ta=float(ta - tr[0, 0]), tb=float(tb - tr[0, 0]), et=float(np.linalg.norm(Z[:3, 3] - E[:3, 3])), er=float(np.degrees(np.linalg.norm(Rot.from_matrix(dE[:3, :3]).as_rotvec()))),
                        dh=float(np.linalg.norm(d[:2])), dz=float(abs(d[2])), cls="interfloor" if abs(d[2]) >= 1.5 else ("same_place" if np.linalg.norm(d[:2]) < 10 else "far"),
                        icp=icp.get((a, b)), btc=btc.get((a, b)), pa=Ra[:3, 3].tolist(), pb=Rb[:3, 3].tolist()))
    return out
if __name__ == "__main__":
    res = {}
    for seq in ("12f", "1213"):
        R = ref(seq)
        for arm in ARMS:
            for run in runs(seq, arm):
                if not os.path.exists(f"{run}/{SUB[seq]}/pose_graph.g2o"): continue
                L = loop_edges(run, seq, R); res[os.path.basename(run)] = L
                c = lambda k: sum(1 for x in L if x["cls"] == k); bad = sum(1 for x in L if x["et"] > 0.3 or x["er"] > 2)
                et = np.array([x["et"] for x in L]) if L else np.array([0.0])
                print(f"{os.path.basename(run):20s} loops {len(L):3d} same {c('same_place'):3d} far {c('far'):3d} interfloor {c('interfloor'):3d} | meas err >0.3m/2deg: {bad:3d} | err med {np.median(et):6.2f} max {et.max():6.2f} m")
    json.dump(res, open(f"{OUT}/b5_loops.json", "w"))
