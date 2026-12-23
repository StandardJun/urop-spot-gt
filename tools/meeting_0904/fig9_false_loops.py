#!/usr/bin/env python3
"""FIG9: with FAST-LIVO2 FE, loop closure WITHOUT the inter-floor guard accepts false loops (BiCorridor).
Left: unguarded loop ON (PALoc default loopZOffset 10) — accepted loop edges drawn; Right: guarded (loopZOffset 2.0 + jump guards)."""
import os as _os  # [repo] data location: set UROP_ROOT to the lab data folder (contains data/, presentation/)
UROP_ROOT = _os.environ.get("UROP_ROOT", ".")
TOOLS_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import re, sys, numpy as np, open3d as o3d
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = f"{UROP_ROOT}/data"
OUT = f"{UROP_ROOT}/presentation/meeting_0904/figs"
ARMS = [("loop ON without inter-floor guard\n(PALoc default loopZOffset = 10 m)", f"{D}/results/paloc_extfe/bicorr_zcrop_rep1", "BiCorridor"),
        ("loop ON with guards\n(loopZOffset = 2 m + jump guards)",              f"{D}/results/paloc_extfe/bicorr_LZonly_rep1", "BiCorridor")]
if len(sys.argv) > 2:  # optional override: fig9_false_loops.py <unguarded_dir> <guarded_dir>
    ARMS[0] = (ARMS[0][0], sys.argv[1], "BiCorridor"); ARMS[1] = (ARMS[1][0], sys.argv[2], "BiCorridor")

def loops_from_log(logf):
    txt = open(logf, errors="replace").read()
    txt = re.sub(r"\x1b\[[0-9;]*m", "", txt)
    return [(int(a), int(b), float(s)) for a, b, s in re.findall(r"ICP Loop detected!\s*(\d+) and (\d+), ([0-9.]+)", txt)]

M = np.asarray(o3d.io.read_point_cloud(f"{D}/prior_map/BiCorridor.pcd").points)
gt = np.loadtxt(f"{D}/groundtruth/BiCorridor_gt.txt")
def _assoc(gt, est, max_dt=0.05):
    ti, tj = gt[:,0], est[:,0]
    idx = np.clip(np.searchsorted(ti, tj), 1, len(ti)-1)
    idx -= (np.abs(tj-ti[idx-1]) < np.abs(tj-ti[idx])).astype(int)
    ok = np.abs(ti[idx]-tj) <= max_dt
    return gt[idx[ok]], est[ok]
def _umeyama(A, B):
    ca, cb = A.mean(0), B.mean(0)
    U, S, Vt = np.linalg.svd((A-ca).T @ (B-cb))
    Dm = np.diag([1,1,np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ Dm @ U.T
    return R, cb - R @ ca
_ref = np.loadtxt(f"{ARMS[1][1]}/BiCorridor/optimized_poses_tum.txt")   # guarded run = accurate -> defines GT-in-map-frame
_g, _e = _assoc(gt, _ref); _R, _t = _umeyama(_e[:,1:4], _g[:,1:4])
gt[:,1:4] = (_R.T @ (gt[:,1:4] - _t).T).T
fig, axs = plt.subplots(2, 2, figsize=(15, 11.5), gridspec_kw={"width_ratios": [1, 1.25], "hspace": 0.32, "wspace": 0.18})
for r, (ttl, d, seq) in enumerate(ARMS):
    P = np.loadtxt(f"{d}/{seq}/optimized_poses_tum.txt")
    logf = d + "_launch.log" if not d.endswith("_node.log") else d
    if not __import__("os").path.exists(logf): logf = d + "_node.log"
    loops = loops_from_log(logf)
    n = len(P)
    loops = [(a, b, s) for a, b, s in loops if a < n and b < n]
    # classify a loop as cross-floor using GROUND-TRUTH height at the two node times
    # (the run's own z is useless here: an accepted false loop collapses the floors)
    gz = np.interp(P[:,0], gt[:,0], gt[:,3])
    cross = [(a, b, s) for a, b, s in loops if abs(gz[a] - gz[b]) > 2.0]
    same = [(a, b, s) for a, b, s in loops if abs(gz[a] - gz[b]) <= 2.0]
    t = P[:,0] - P[0,0]
    ax = axs[r, 0]
    h, xe, ye = np.histogram2d(M[:,0], M[:,1], bins=700)
    ax.imshow(np.log1p(h.T), origin="lower", cmap="Greys", alpha=0.45, extent=[xe[0],xe[-1],ye[0],ye[-1]], aspect="equal")
    ax.plot(P[:,1], P[:,2], color="royalblue", lw=1.2, label="PALoc optimized (FAST-LIVO2 FE)")
    for a, b, s in same:
        ax.plot([P[a,1], P[b,1]], [P[a,2], P[b,2]], color="green", lw=0.8, alpha=0.6)
    for a, b, s in cross:
        ax.plot([P[a,1], P[b,1]], [P[a,2], P[b,2]], color="crimson", lw=1.0, alpha=0.8)
    ax.plot([], [], color="crimson", lw=1.5, label=f"accepted loop linking 13F↔12F (GT Δz>2 m): {len(cross)}")
    ax.plot([], [], color="green", lw=1.5, label=f"accepted loop, same floor: {len(same)}")
    ax.set_xlim(-14, 26); ax.set_ylim(-46, 14); ax.legend(fontsize=8.5, loc="upper right")
    ax.set_title(ttl, fontsize=11, loc="left"); ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
    ax = axs[r, 1]
    ax.plot(gt[:,0]-gt[0,0], gt[:,3], "k--", lw=1.1, label="Ground truth (map frame)")
    ax.plot(t, P[:,3], color="royalblue", lw=1.3, label="optimized z")
    for a, b, s in cross:
        ax.plot([t[a], t[b]], [P[a,3], P[b,3]], color="crimson", lw=0.7, alpha=0.7)
        ax.scatter([t[a]], [P[a,3]], s=12, color="crimson", zorder=5)
    for a, b, s in same[:200]:
        ax.scatter([t[a]], [P[a,3]], s=6, color="green", zorder=4, alpha=0.6)
    ax.set_xlabel("time [s]"); ax.set_ylabel("z [m]"); ax.grid(alpha=0.3); ax.legend(fontsize=8.5, loc="upper left")
    ax.set_title("z(t) — red: accepted loops tying a 13F node to a 12F node", fontsize=10.5, loc="left")
    print(f"{ttl}: loops accepted {len(loops)} (cross-floor {len(cross)}, same-floor {len(same)})")
fig.suptitle("BiCorridor, FAST-LIVO2 front-end: loop closure needs the inter-floor guard — without it, false 12F↔13F loops are accepted and the graph collapses", fontsize=12)
fig.tight_layout(rect=[0,0,1,0.96]); fig.savefig(f"{OUT}/fig9_false_loops.png", dpi=150)
print("fig9 saved")
