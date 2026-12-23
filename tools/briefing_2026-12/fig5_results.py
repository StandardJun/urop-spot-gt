#!/usr/bin/env python3
"""fig5: 5-rep results per arm (dots = runs). fig6: plan view, all reps overlaid per arm, accepted loop edges drawn."""
import json, os, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import b5_common as C
S = json.load(open(f"{C.OUT}/b5_scores.json")); L = json.load(open(f"{C.OUT}/b5_loops.json"))
MET = [("nn_in30", "map points within 30 cm of TLS [%]", 100, False), ("wall_found", "TLS walls found [%]", 100, False), ("dev_p95", "deviation from validated trajectory, p95 [m]", 1, True), ("nloop", "accepted loops (grey x = wrong: >0.3 m / 2 deg)", 1, False)]
fig, ax = plt.subplots(2, 4, figsize=(21, 9))
for i, seq in enumerate(("12f", "1213")):
    arms = ["A", "A0", "B", "D"] if seq == "1213" else ["A", "B", "D"]
    for j, (m, lab, sc, logy) in enumerate(MET):
        A = ax[i, j]
        for x, arm in enumerate(arms):
            rs = [(k, v) for k, v in S.items() if v["seq"] == seq and v["arm"] == arm]
            if m == "nloop":
                v = np.array([len(L.get(k, [])) for k, _ in rs]); w = np.array([sum(1 for e in L.get(k, []) if e["et"] > 0.3 or e["er"] > 2) for k, _ in rs])
                A.scatter(x + 0.18 + np.linspace(-.08, .08, len(w)), w, marker="x", color="0.35", s=45, zorder=3)
            else: v = np.array([r[m] * sc for _, r in rs])
            if logy: v = np.maximum(v, 1e-3)
            A.scatter(x + np.linspace(-.12, .12, len(v)), v, color=C.ARMS[arm][1], s=70, edgecolor="k", lw=0.6, zorder=4)
            if len(v):
                txt = f"{np.median(v):.0f}" if m != "dev_p95" else (f"{np.median(v)*100:.0f} cm" if np.median(v) < 1 else f"{np.median(v):.0f} m")
                A.annotate(txt, (x, np.median(v)), xytext=(0, 14), textcoords="offset points", ha="center", fontsize=12, fontweight="bold", color=C.ARMS[arm][1])
        A.set_xticks(range(len(arms))); A.set_xticklabels([C.SHORT[a] for a in arms], fontsize=11); A.set_xlim(-.6, len(arms) - .4); A.grid(alpha=0.3, axis="y"); A.set_title(f"{C.NAME[seq]}\n{lab}", fontsize=11)
        if logy: A.set_yscale("log"); A.set_ylim(5e-3, 200)
        elif m != "nloop": A.set_ylim(0, 108)
        else: A.set_ylim(-3, max(A.get_ylim()[1] * 1.15, 10))
n = {s: max([v["rep"] for v in S.values() if v["seq"] == s] or [0]) for s in ("12f", "1213")}
fig.suptitle(f"Loop module arms on 12F / 1213, camera-ON odometry, {min(n.values())} runs per arm (dot = one run, number = median). No trajectory GT: TLS-based map metrics + deviation from the validated run", fontsize=13)
fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(f"{C.OUT}/figs/fig5_results_5rep.png", dpi=100)

fig, ax = plt.subplots(2, 4, figsize=(24, 12.5))
for i, seq in enumerate(("12f", "1213")):
    M = C.tls(seq); R = C.ref(seq); lo, hi = R[:, 1:3].min(0) - 8, R[:, 1:3].max(0) + 8
    for j, arm in enumerate(["A", "A0", "B", "D"]):
        A = ax[i, j]
        if seq == "12f" and arm == "A0": A.axis("off"); A.text(0.5, 0.5, "12F has no separate\n'limit 0.3' arm:\nits standard config already\nuses the default 0.3", ha="center", va="center", fontsize=13, transform=A.transAxes); continue
        A.scatter(M[:, 0], M[:, 1], s=0.05, c="0.78", rasterized=True); rs = C.runs(seq, arm); nl = []
        for run in rs:
            if not os.path.exists(f"{run}/{C.SUB[seq]}/optimized_poses_tum.txt"): continue
            t = C.traj(run, seq); A.plot(t[:, 1], t[:, 2], color=C.ARMS[arm][1], lw=1.0, alpha=0.7); E = L.get(os.path.basename(run), []); nl.append(len(E))
            for e in E:
                if max(e["a"], e["b"]) < len(t): A.plot(t[[e["a"], e["b"]], 1], t[[e["a"], e["b"]], 2], color="k" if (e["et"] > 0.3 or e["er"] > 2) else "#ffb000", lw=0.5, alpha=0.6)
        A.set_xlim(lo[0], hi[0]); A.set_ylim(lo[1], hi[1]); A.set_aspect("equal"); A.grid(alpha=0.3)
        A.set_title(f"{C.NAME[seq]}\n{C.ARMS[arm][0]}\n{len(nl)} runs overlaid, loops per run {min(nl) if nl else 0}-{max(nl) if nl else 0}", fontsize=11)
fig.suptitle("Trajectories over the TLS map (grey), all runs overlaid. Loop edges: yellow = consistent with the validated trajectory, black = wrong (>0.3 m / 2 deg). Axes clipped to the building", fontsize=13)
fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(f"{C.OUT}/figs/fig6_planview_5rep.png", dpi=90)
