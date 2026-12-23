#!/usr/bin/env python3
"""fig3: the loop-closure problem on 1213 (camera ON). (a) Sept: false loops at the start bend the trajectory, (b) loop ICP residuals of all candidates vs the two limits, (c) heading change caused by the loops."""
import re, os, json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as Rot
import b5_common as C
seq = "1213"; S = C.SUB[seq]; old = f"{C.P}/r2livo_ol100_1213_relax"; old15 = f"{C.P}/r2livo_ol100_1213_relax_loopfit015"
L = json.load(open(f"{C.OUT}/b5_loops.json"))
def cand(run):
    s = open(f"{run}_node.log", errors="ignore").read(); return np.array([float(a) for a, b in re.findall(r"LOOP ICP ALIGNED POINTS: \d+ \d+ ([\d.eE+-]+) ([\d.eE+-]+)", s)])
def yawdiff(a, b):
    j = np.clip(np.searchsorted(b[:, 0], a[:, 0]), 0, len(b) - 1); r = (Rot.from_quat(a[:, 4:8]) * Rot.from_quat(b[j, 4:8]).inv()).as_euler("zyx", degrees=True)[:, 0]; return a[:, 0] - a[0, 0], r
fig, ax = plt.subplots(1, 3, figsize=(22, 7.5)); M = C.tls(seq)
A = ax[0]; A.scatter(M[:, 0], M[:, 1], s=0.05, c="0.78", rasterized=True)
to = np.loadtxt(f"{old}/{S}/optimized_poses_tum.txt"); t15 = np.loadtxt(f"{old15}/{S}/optimized_poses_tum.txt")
A.plot(t15[:, 1], t15[:, 2], color="#2166ac", lw=1.2, label="loop ICP limit 0.15 (workaround): all loops rejected"); A.plot(to[:, 1], to[:, 2], color="#d7191c", lw=1.2, label="loop ICP limit 0.3 (default): 7 false loops accepted")
A.set_aspect("equal"); A.set_xlim(t15[:, 1].min() - 8, t15[:, 1].max() + 8); A.set_ylim(t15[:, 2].min() - 8, t15[:, 2].max() + 8); A.grid(alpha=0.3); A.legend(fontsize=10, loc="lower center")
A.set_title("(a) September, original loop module, start position not yet corrected:\nfalse loops near the start rotate the 13F part of the trajectory off the map", fontsize=11)
A = ax[1]; bins = np.arange(0, 1.0, 0.02); co = cand(old); cn = np.concatenate([cand(r) for r in C.runs(seq, "A0")] or [np.array([])]); n0 = max(len(C.runs(seq, "A0")), 1)
A.hist(co, bins=bins, color="#d7191c", alpha=0.55, label=f"Sept run (start not corrected): {len(co)} candidates, {np.sum(co<=0.3)} below 0.3")
A.hist(cn, bins=bins, weights=np.ones(len(cn)) / n0, color="#e08214", alpha=0.55, label=f"now (start corrected), mean of {n0} runs: {len(cn)/n0:.0f} candidates, {np.sum(cn<=0.3)/n0:.0f} below 0.3")
A.axvline(0.3, color="k", ls="--"); A.axvline(0.15, color="k", ls=":"); A.text(0.305, A.get_ylim()[1] * 0.9, "default 0.3", fontsize=10); A.text(0.02, A.get_ylim()[1] * 0.9, "workaround 0.15", fontsize=10)
A.set_xlabel("loop ICP residual of each candidate (accepted when below the limit)"); A.set_ylabel("candidates"); A.grid(alpha=0.3); A.legend(fontsize=9.5, loc="upper right", bbox_to_anchor=(1, 0.86))
A.set_title("(b) the only check on a loop is one ICP residual limit:\nno candidate falls below 0.15, so the workaround switches the loop module off", fontsize=11)
A = ax[2]; t, y = yawdiff(to, t15); A.plot(t, y, color="#d7191c", lw=1.4, label="Sept: limit 0.3 vs limit 0.15, same start")
R = C.ref(seq)
for k, run in enumerate(C.runs(seq, "A0")):
    t, y = yawdiff(C.traj(run, seq), R); A.plot(t, y, color="#e08214", lw=1.0, alpha=0.8, label=f"now: limit 0.3 vs validated run, {n0} runs" if k == 0 else None)
for k, run in enumerate(C.runs(seq, "A")):
    t, y = yawdiff(C.traj(run, seq), R); A.plot(t, y, color="#2166ac", lw=1.0, alpha=0.8, label=f"now: limit 0.15 vs validated run" if k == 0 else None)
A.set_xlabel("time [s]"); A.set_ylabel("heading difference [deg]"); A.grid(alpha=0.3); A.legend(fontsize=10)
E = [e for r in C.runs(seq, "A0") for e in L.get(os.path.basename(r), [])]; bad = sum(1 for e in E if e["et"] > 0.3 or e["er"] > 2)
A.set_title(f"(c) effect on heading. After the start-position fix the same limit 0.3 accepts\n{len(E)/n0:.0f} loops per run, {bad/n0:.1f} of them wrong (>0.3 m / 2 deg): the damage is now small", fontsize=11)
fig.suptitle("Remaining problem = loop closure (1213, camera ON): candidates come from a 10 m radius search, the only safeguard is an ICP residual limit", fontsize=13)
fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(f"{C.OUT}/figs/fig3_loop_problem_1213.png", dpi=95)
