#!/usr/bin/env python3
"""BTC detections (loops_<tag>.csv + meta.npy) -> candidate file read by paloc_ros2 (pgo.btcLoopFile).
Row: t_cur t_pre score Z(16) Orel(16); Z = To_pre^-1 * T_btc * To_cur (pose of the current body in the matched body frame), Orel = To_pre^-1 * To_cur.
usage: btc_make_loopfile.py <tag> seq_dir..."""
import os as _os  # [repo] data location: set UROP_ROOT to the lab data folder (contains data/, presentation/)
UROP_ROOT = _os.environ.get("UROP_ROOT", ".")
TOOLS_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys, numpy as np
D = f"{UROP_ROOT}/data/results/btc_eval"
def T4(p, R):
    T = np.eye(4); T[:3, :3] = np.asarray(R).reshape(3, 3); T[:3, 3] = p; return T
tag = sys.argv[1]
for seq in sys.argv[2:]:
    m = np.load(f"{D}/{seq}/meta.npy"); L = np.atleast_1d(np.genfromtxt(f"{D}/{seq}/loops_{tag}.csv", delimiter=",", names=True)); n = 0
    with open(f"{D}/{seq}/loopfile_{tag}.txt", "w") as f:
        for r in L:
            i, j = int(r["id"]), int(r["match"])
            if j < 0: continue
            T = T4([r["tx"], r["ty"], r["tz"]], [r[f"r{a}{b}"] for a in range(3) for b in range(3)]); Ti = T4(m[i, 2:5], m[i, 5:14]); Tj = T4(m[j, 2:5], m[j, 5:14])
            Z = np.linalg.inv(Tj) @ T @ Ti; O = np.linalg.inv(Tj) @ Ti
            f.write(f"{m[i,0]:.6f} {m[j,0]:.6f} {r['score']:.4f} " + " ".join(f"{v:.9f}" for v in np.concatenate([Z.ravel(), O.ravel()])) + "\n"); n += 1
    print(seq, tag, n, "candidates")
