#!/usr/bin/env python3
"""fig8: three-way ablation, gates only / BTC only / both, 12F and 1213, 5 runs each. Top: metrics (dot = run). Bottom: all runs overlaid on the TLS map with loop edges."""
import json, os, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import b5_common as C
S = json.load(open(f"{C.OUT}/b5_scores.json")); L = json.load(open(f"{C.OUT}/b5_loops.json")); COL = ["#2166ac", "#d7191c", "#1a9641"]
bad = lambda e: e["et"] > 0.3 or e["er"] > 2
fig = plt.figure(figsize=(22, 17)); gs = fig.add_gridspec(3, 6, height_ratios=[1, 1.55, 1.55])
MET = [("nn_in30", "map points within 30 cm of TLS [%]"), ("dev_p95", "deviation from validated trajectory, p95 [m]"), ("nloop", "accepted loops: total (dots), wrong (x)")]
for i, seq in enumerate(("12f", "1213")):
    for j, (m, lab) in enumerate(MET):
        A = fig.add_subplot(gs[0, i * 3 + j])
        for x, (arm, sl) in enumerate(C.ABL[seq]):
            ks = sorted(k for k, v in S.items() if v["seq"] == seq and v["arm"] == arm); jit = np.linspace(-.13, .13, max(len(ks), 1))[:len(ks)]
            if m == "nloop":
                v = np.array([len(L.get(k, [])) for k in ks]); w = np.array([sum(bad(e) for e in L.get(k, [])) for k in ks]); A.scatter(x + 0.22 + jit * 0.6, w, marker="x", color="k", s=40, zorder=5)
            else: v = np.array([S[k][m] * (100 if m == "nn_in30" else 1) for k in ks])
            if m == "dev_p95": v = np.maximum(v, 2e-3)
            A.scatter(x + jit, v, color=COL[x], s=60, edgecolor="k", lw=0.5, zorder=4)
            if len(v):
                md = np.median(v); txt = f"{md:.0f}" if m != "dev_p95" else (f"{md*100:.0f} cm" if md < 1 else f"{md:.0f} m")
                A.annotate(txt, (x, md), xytext=(0, 12), textcoords="offset points", ha="center", fontsize=11, fontweight="bold", color=COL[x])
        A.set_xticks(range(3)); A.set_xticklabels([sl.split(chr(10))[0] for _, sl in C.ABL[seq]], fontsize=9); A.set_xlim(-.6, 2.6); A.grid(alpha=0.3, axis="y"); A.set_title(f"{C.NAME[seq]}\n{lab}", fontsize=10)
        if m == "dev_p95": A.set_yscale("log"); A.set_ylim(1e-3, 300)
        elif m == "nn_in30": A.set_ylim(0, 110)
        else: A.set_ylim(-2, A.get_ylim()[1] * 1.2 + 3)
    M = C.tls(seq); R = C.ref(seq); lo, hi = R[:, 1:3].min(0) - 8, R[:, 1:3].max(0) + 8
    for x, (arm, sl) in enumerate(C.ABL[seq]):
        A = fig.add_subplot(gs[1 + i, x * 2:x * 2 + 2]); A.scatter(M[:, 0], M[:, 1], s=0.05, c="0.78", rasterized=True); nl = []; nb = []
        for run in C.runs(seq, arm):
            if not os.path.exists(f"{run}/{C.SUB[seq]}/optimized_poses_tum.txt"): continue
            t = C.traj(run, seq); A.plot(t[:, 1], t[:, 2], color=COL[x], lw=1.0, alpha=0.7); E = L.get(os.path.basename(run), []); nl.append(len(E)); nb.append(sum(bad(e) for e in E))
            for e in E:
                if max(e["a"], e["b"]) < len(t): A.plot(t[[e["a"], e["b"]], 1], t[[e["a"], e["b"]], 2], color="k" if bad(e) else "#ffb000", lw=0.6, alpha=0.6)
        A.set_xlim(lo[0], hi[0]); A.set_ylim(lo[1], hi[1]); A.set_aspect("equal"); A.grid(alpha=0.3)
        rng = lambda v: f"{min(v)}-{max(v)}" if v and min(v) != max(v) else (str(v[0]) if v else "-")
        A.set_title(f"{C.NAME[seq]}: {sl.replace(chr(10), ' ')}\n{len(nl)} runs overlaid, loops per run {rng(nl)}, wrong {rng(nb)}", fontsize=11, color=COL[x])
fig.suptitle("Ablation of the loop module (camera-ON odometry, loop ICP limit 0.3 in every arm, 5 runs each): gates only / BTC only / BTC + gates\n"
             "gates = candidate within 10 m and 2 m height of the current estimate; 'BTC + gates' additionally rejects loops that move the pose > 1.5 m (rejected 0 times here). Loop edges: yellow = right, black = wrong (>0.3 m / 2 deg)", fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.955)); fig.savefig(f"{C.OUT}/figs/fig8_ablation_gates_vs_btc.png", dpi=85)
