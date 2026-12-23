#!/usr/bin/env python3
"""fig7: why BTC alone does not work here. (a) what BTC matched (offline, per class) default vs tuned, (b) accepted loops: ICP residual vs true error of the loop measurement, (c) where the wrong matches connect."""
import json, os, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import b5_common as C
L = json.load(open(f"{C.OUT}/b5_loops.json")); BE = f"{C.D}/btc_eval"
CC = {"same_place": "#1a9641", "far": "#d7191c", "interfloor": "#7b3294"}; CL = {"same_place": "same place (true revisit)", "far": "same floor, different place (>10 m)", "interfloor": "other floor"}
fig, ax = plt.subplots(2, 3, figsize=(21, 12))
for i, seq in enumerate(("12f", "1213")):
    A = ax[i, 0]; x = 0; ticks = []
    for tag, lab in (("indoor", "default"), ("sw_c_ABC", "tuned")):
        E = json.load(open(f"{BE}/{seq}_K10/eval_{tag}.json"))["rows"]
        for thr, l2 in ((0, "all matches"), (0.7, "score >= 0.7")):
            rows = [r for r in E if r["score"] >= thr]; b = 0
            for c in ("same_place", "far", "interfloor"):
                n = sum(1 for r in rows if r["cls"] == c); A.bar(x, n, bottom=b, color=CC[c], label=CL[c] if x == 0 else None, edgecolor="k", lw=0.5)
                if n: A.text(x, b + n / 2, str(n), ha="center", va="center", color="w", fontweight="bold", fontsize=11)
                b += n
            ok = sum(1 for r in rows if r["cls"] == "same_place" and r["et"] < 0.3 and r["er"] < 2); A.text(x, b + 2, f"usable\n{ok}", ha="center", fontsize=10); ticks.append(f"{lab}\n{l2}"); x += 1
    A.set_xticks(range(4)); A.set_xticklabels(ticks, fontsize=10); A.set_ylim(0, A.get_ylim()[1] * 1.2); A.set_ylabel("BTC matches"); A.grid(alpha=0.3, axis="y"); A.set_ylim(0, A.get_ylim()[1] * 1.25); A.legend(fontsize=9, loc="upper center", ncol=3)
    A.set_title(f"{C.NAME[seq]}\n(a) what BTC matched (offline replay)\n'usable' = true revisit and transform within 0.3 m / 2 deg", fontsize=10.5)
    A = ax[i, 1]
    for arm, mk in (("B", "o"), ("D", "s"), ("A0", "^"), ("A", "D")):
        for run in C.runs(seq, arm):
            for e in L.get(os.path.basename(run), []):
                if e["icp"] is None: continue
                A.scatter(e["icp"], max(e["et"], 0.01), marker=mk, s=28 if arm == "B" else 60, color=CC[e["cls"]], alpha=0.45 if arm == "B" else 0.9, edgecolor="k" if arm != "B" else "none", lw=0.6)
    for arm, mk, lab in (("B", "o", "BTC untuned"), ("D", "s", "BTC tuned + gates"), ("A0", "^", "original loop, limit 0.3"), ("A", "D", "original loop, standard")): A.scatter([], [], marker=mk, color="0.5", edgecolor="k", label=lab)
    A.axhline(0.3, color="k", ls="--", lw=1); A.axvline(0.3, color="0.4", ls=":", lw=1); A.axvline(0.15, color="0.4", ls=":", lw=1); A.set_yscale("log"); A.set_ylim(0.008, 100); A.set_xlim(0, 0.32)
    A.set_xlabel("loop ICP residual (accepted when below the limit; dotted = 0.15 / 0.3)"); A.set_ylabel("true error of the loop measurement [m]"); A.grid(alpha=0.3, which="both"); A.legend(fontsize=9, loc="center left")
    A.set_title("(b) accepted loops, all runs: ICP residual does not separate right from wrong\n(colour = class as in (a); above the dashed line = wrong by > 0.3 m)", fontsize=10.5)
    A = ax[i, 2]; M = C.tls(seq); R = C.ref(seq); A.scatter(M[:, 0], M[:, 1], s=0.05, c="0.8", rasterized=True); A.plot(R[:, 1], R[:, 2], color="0.35", lw=0.8)
    rs = C.runs(seq, "B")
    if rs:
        for e in L.get(os.path.basename(rs[0]), []):
            if e["et"] > 0.3 or e["er"] > 2:
                pa, pb = np.array(e["pa"]), np.array(e["pb"]); A.plot([pa[0], pb[0]], [pa[1], pb[1]], color=CC[e["cls"]], lw=0.9, alpha=0.7)
    A.set_aspect("equal"); A.set_xlim(R[:, 1].min() - 8, R[:, 1].max() + 8); A.set_ylim(R[:, 2].min() - 8, R[:, 2].max() + 8); A.grid(alpha=0.3)
    A.set_title("(c) wrong loops accepted, BTC untuned (rep 1):\nlines join two places declared 'the same'\n(red = same floor, purple = across floors)", fontsize=10.5)
fig.suptitle("Why BTC alone fails in this building: repeated corridors and identical floors look the same to a geometric descriptor, and the ICP check passes there too", fontsize=13)
fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(f"{C.OUT}/figs/fig7_why_btc_fails.png", dpi=90)
