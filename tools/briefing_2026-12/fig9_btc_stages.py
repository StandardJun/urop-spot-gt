#!/usr/bin/env python3
"""fig9: which BTC stage lets wrong places through (tuned config, 12F / 1213). fig10: what a wrong high-score match looks like.
Needs ../btc_stage.json (btc_stage.py)."""
import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import b5_common as C
S = json.load(open(f"{C.OUT}/btc_stage.json")); BE = f"{C.D}/btc_eval"; TAG = "sw_c_ABC"
CC = {"same": "#1a9641", "far": "#d7191c", "interfloor": "#7b3294"}; CL = {"same": "true revisit (same place)", "far": "same floor, different place (>10 m)", "interfloor": "other floor"}
fig, ax = plt.subplots(2, 3, figsize=(21, 11.5))
for r, seq in enumerate(("12f", "1213")):
    Q = S[f"{seq}/{TAG}"]["queries"]; s = S[f"{seq}/{TAG}"]["summary"]; Cs = [c for q in Q for c in q["c"]]
    A = ax[r, 0]
    stages = [("1. triangle voting\n(top-50 frames)", lambda c: True), ("2. triangle\nconsistency", lambda c: c["score"] >= 0), ("3. plane overlap\n> 0.5", lambda c: c["score"] > 0.5), ("3. plane overlap\n>= 0.7", lambda c: c["score"] >= 0.7)]
    for x, (lab, f) in enumerate(stages):
        X = [c for c in Cs if f(c)]; b = 0
        for k in ("same", "far", "interfloor"):
            n = sum(1 for c in X if c["cls"] == k); h = 100 * n / max(len(X), 1); A.bar(x, h, bottom=b, color=CC[k], edgecolor="k", lw=0.5, label=CL[k] if x == 0 else None)
            if h > 6: A.text(x, b + h / 2, str(n), ha="center", va="center", color="w", fontweight="bold", fontsize=11)
            b += h
        nt = sum(1 for c in X if c["cls"] == "same"); A.text(x, 103, f"true {nt}/{len(X)}\n= {100 * nt / max(len(X), 1):.1f} %", ha="center", fontsize=10.5)
    A.set_xticks(range(4)); A.set_xticklabels([l for l, _ in stages], fontsize=10); A.set_ylim(0, 125); A.set_yticks(range(0, 101, 25)); A.set_ylabel("share of surviving candidates [%]"); A.grid(alpha=0.3, axis="y")
    A.set_title(f"{C.NAME[seq]}\n(a) candidates surviving each BTC stage: the share of true places never rises", fontsize=10.5)
    A = ax[r, 1]; bins = np.linspace(0, 0.85, 35)
    for k in ("same", "far", "interfloor"):
        v = [c["score"] for c in Cs if c["cls"] == k and c["score"] >= 0]
        if v: A.hist(v, bins=bins, density=True, histtype="step", lw=2.2, color=CC[k], label=f"{CL[k]} (n={len(v)})")
    A.axvline(0.7, color="k", ls="--", lw=1); A.text(0.705, A.get_ylim()[1] * 0.92, "0.7", fontsize=10); A.set_xlabel("plane-overlap score (stage 3)"); A.set_ylabel("density"); A.grid(alpha=0.3); A.legend(fontsize=9)
    A.set_title("(b) stage-3 score of every verified candidate:\ntrue and wrong places overlap, no threshold separates them", fontsize=10.5)
    A = ax[r, 2]; rv = s["revisit"]
    for q in rv:
        bt = max(q["best_true"] if q["best_true"] is not None else 0, 0); ba = max(q["best_alias"] or 0, 0)
        A.scatter(bt, ba, s=90, color="#1a9641" if bt > ba else "#d7191c", edgecolor="k", lw=0.6, zorder=3)
    A.plot([0, 0.85], [0, 0.85], color="k", lw=1); A.set_xlim(0, 0.85); A.set_ylim(0, 0.85); A.set_aspect("equal"); A.grid(alpha=0.3)
    A.text(0.6, 0.12, "true place wins", color="#1a9641", fontsize=11, ha="center"); A.text(0.22, 0.78, "wrong place wins", color="#d7191c", fontsize=11, ha="center")
    A.set_xlabel("best score among true-place candidates"); A.set_ylabel("best score among wrong-place candidates")
    A.set_title(f"(c) the {s['n_revisit']} queries that really revisit a place (out of {s['n_query']}):\ntrue place is among the candidates in {s['rv_in_top']}, wins on score in {s['rv_true_wins']}", fontsize=10.5)
fig.suptitle("Which BTC component fails here: the true place is retrieved, but the plane-overlap verification gives wrong places the same score (tuned config, 1 s submaps, camera-ON odometry)", fontsize=12.5)
fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(f"{C.OUT}/figs/fig9_btc_stages.png", dpi=90); plt.close(fig)

# fig10: one wrong match with score >= 0.7 per sequence, clouds overlaid with BTC's own transform
def sub(seq, i): return np.fromfile(f"{BE}/{seq}_K10/submaps/{i:06d}.bin", dtype=np.float32).reshape(-1, 4)[:, :3]
fig, ax = plt.subplots(2, 3, figsize=(21, 10), gridspec_kw=dict(width_ratios=[0.9, 1.3, 1.3]))
for r, seq in enumerate(("12f", "1213")):
    E = json.load(open(f"{BE}/{seq}_K10/eval_{TAG}.json"))["rows"]; L = np.genfromtxt(f"{BE}/{seq}_K10/loops_{TAG}.csv", delimiter=",", names=True); m = np.load(f"{BE}/{seq}_K10/meta.npy"); pr = m[:, 14:17]
    want = "far" if seq == "12f" else "interfloor"; e = max([x for x in E if x["cls"] == want], key=lambda x: x["score"]); i, j = e["i"], e["j"]; row = L[i]
    R = np.array([row[f"r{a}{b}"] for a in range(3) for b in range(3)]).reshape(3, 3); t = np.array([row["tx"], row["ty"], row["tz"]])
    P = sub(seq, i); Pt = P @ R.T + t; Qc = sub(seq, j)
    A = ax[r, 0]; M = C.tls(seq); ref = C.ref(seq)
    if seq == "12f":
        A.scatter(M[:, 0], M[:, 1], s=0.05, c="0.8", rasterized=True); A.plot(ref[:, 1], ref[:, 2], color="0.4", lw=0.8); u = (0, 1); A.set_xlabel("x [m]"); A.set_ylabel("y [m]")
    else:
        A.plot(ref[:, 1], ref[:, 3], color="0.4", lw=0.8); u = (0, 2); A.set_xlabel("x [m]"); A.set_ylabel("height z [m]")
    A.scatter(pr[i][u[0]], pr[i][u[1]], s=160, c="#d7191c", edgecolor="k", zorder=5, label=f"query submap (t = {e['t']:.0f} s)"); A.scatter(pr[j][u[0]], pr[j][u[1]], s=160, c="#2b83ba", edgecolor="k", zorder=5, label=f"matched submap (t = {e['tj']:.0f} s)")
    A.plot([pr[i][u[0]], pr[j][u[0]]], [pr[i][u[1]], pr[j][u[1]]], color="k", ls="--", lw=1.2)
    if seq == "12f": A.set_aspect("equal")
    A.grid(alpha=0.3); A.legend(fontsize=10, loc="best")
    A.set_title(f"{C.NAME[seq]}\n(a) where the two submaps really are: {e['dref']:.1f} m apart" + (f" (height difference {abs(e['dzref']):.1f} m)" if seq != "12f" else ""), fontsize=10.5)
    la = int(np.argmax(np.ptp(np.percentile(Qc[:, :2], [2, 98], axis=0), axis=0))); sa = 1 - la
    for k, (a, b, lab) in enumerate(((la, sa, "top view"), (la, 2, "side view (along the corridor)"))):
        A = ax[r, 1 + k]; A.scatter(Qc[:, a], Qc[:, b], s=0.6, c="#2b83ba", alpha=0.5, rasterized=True, label="matched submap"); A.scatter(Pt[:, a], Pt[:, b], s=0.6, c="#d7191c", alpha=0.5, rasterized=True, label="query submap, moved by BTC's transform")
        A.set_aspect("equal"); A.grid(alpha=0.3); A.set_xlabel("xyz"[a] + " [m]"); A.set_ylabel("xyz"[b] + " [m]"); A.legend(fontsize=9, markerscale=12, loc="upper right")
        lo, hi = np.percentile(np.vstack([Qc, Pt])[:, [a, b]], [1, 99], axis=0); A.set_xlim(lo[0] - 2, hi[0] + 2); A.set_ylim(lo[1] - 2.5, hi[1] + 4)
        A.set_title(f"({'bc'[k]}) {lab}: the two clouds overlap after BTC's transform\nBTC score {e['score']:.2f}, real error of this match {e['et']:.1f} m", fontsize=10.5)
fig.suptitle("What a wrong BTC match looks like: two different places whose walls, floor and ceiling line up (highest-scoring wrong match in each sequence, tuned config)", fontsize=12.5)
fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(f"{C.OUT}/figs/fig10_wrong_match_example.png", dpi=90)
