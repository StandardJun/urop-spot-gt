#!/usr/bin/env python3
"""figB2: plan-view trajectories of the three loop arms over the TLS map; figB3: height over time. (2026-12-01)"""
import os as _os  # [repo] data location: set UROP_ROOT to the lab data folder (contains data/, presentation/)
UROP_ROOT = _os.environ.get("UROP_ROOT", ".")
TOOLS_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys, os, json, numpy as np, open3d as o3d, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
U = f"{UROP_ROOT}"; D = f"{U}/data/results"; OUT = f"{U}/presentation/closing_2026-12"; sys.path.insert(0, _os.path.join(TOOLS_DIR, "closing_2026-11"))
import indep_score as I
R = json.load(open(f"{OUT}/btc_arms.json"))
SEQS = [("corri", "CorriLoop (1 floor, LIO)"), ("bicorr", "BiCorridor (2 floors, LIO)"), ("12f", "12F (1 floor, camera ON)"), ("1213", "1213 (2 floors, camera ON)")]
ARMS = [("A_base", "r2btc_base_", "A. original loop (radius search)", "#2166ac"), ("B_btc_raw", "r2btc_raw_", "B. BTC, default config, no gates", "#d7191c"), ("C_btc_tuned", "r2btc_tuned_", "C. BTC tuned + pose gates", "#1a9641"), ("D_btc_tuned_jg", "r2btc_jg_", "D. C + loop jump gate 1.5 m", "#7b3294")]
REFDIR = {"1213": f"{D}/paloc_ros2/r2closing_1213_initfix_strict"}
fig, ax = plt.subplots(4, 4, figsize=(24, 22)); fz, az = plt.subplots(4, 1, figsize=(14, 14))
for i, (k, name) in enumerate(SEQS):
    cfg = I.SEQ[k]; M = np.asarray(o3d.io.read_point_cloud(f"{U}/data/prior_map/{cfg['tls']}").points)[::40]
    ref = np.loadtxt(f"{REFDIR.get(k, cfg['ref'])}/{cfg['sub']}/optimized_poses_tum.txt"); lo, hi = ref[:, 1:3].min(0) - 8, ref[:, 1:3].max(0) + 8
    for j, (arm, pre, lab, col) in enumerate(ARMS):
        A = ax[i, j]; A.scatter(M[:, 0], M[:, 1], s=0.05, c="0.75", rasterized=True); f = f"{D}/paloc_ros2/{pre}{k}/{cfg['sub']}/optimized_poses_tum.txt"
        if os.path.exists(f):
            t = np.loadtxt(f); A.plot(t[:, 1], t[:, 2], color=col, lw=1.3); r = R.get(f"{k}|{arm}", {})
            az[i].plot(t[:, 0] - t[0, 0], t[:, 3], color=col, lw=1.2, label=lab)
            ape = f"APE {r['ape']:.2f} m, " if r.get("ape") is not None else ""
            lp = f"loops {r['radius_loops']}" if arm == "A_base" else f"BTC loops accepted {r['btc_accepted']}/{r['btc_cand'] + r['btc_gated']}"
            A.set_title(f"{name}\n{lab}\n{ape}TLS <30 cm {100*r['nn_in30']:.0f}%, walls {100*r['wall_found']:.0f}%, {lp}", fontsize=10)
        A.set_xlim(lo[0], hi[0]); A.set_ylim(lo[1], hi[1]); A.set_aspect("equal"); A.grid(alpha=0.3)
    az[i].set_title(name, fontsize=11); az[i].set_ylabel("z [m]"); az[i].grid(alpha=0.3); zr = ref[:, 3]; az[i].set_ylim(zr.min() - 3, zr.max() + 3)
az[0].legend(loc="upper right"); az[-1].set_xlabel("time [s]")
fig.suptitle("Loop detection arms (1 run each): trajectory over the TLS map (grey). Axes clipped to the building; arm B leaves the frame when it diverges", fontsize=13)
fig.tight_layout(rect=(0, 0, 1, 0.98)); fig.savefig(f"{OUT}/figs/figB2_arms_planview.png", dpi=100)
fz.suptitle("Height over time, three loop arms (axis clipped to +-3 m around the reference range)", fontsize=13); fz.tight_layout(rect=(0, 0, 1, 0.97)); fz.savefig(f"{OUT}/figs/figB3_arms_height.png", dpi=100)
