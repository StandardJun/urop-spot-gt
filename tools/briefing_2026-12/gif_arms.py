#!/usr/bin/env python3
"""GIF per sequence: final optimized trajectory of the three arms (rep given) replayed in time over the TLS map, loop edges appear when they are added.
usage: gif_arms.py [rep=1]"""
import sys, os, io, json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from PIL import Image
import b5_common as C
rep = int(sys.argv[1]) if len(sys.argv) > 1 else 1; L = json.load(open(f"{C.OUT}/b5_loops.json")); NF = 70
for seq in ("12f", "1213"):
    M = C.tls(seq, 60); R = C.ref(seq); lo, hi = R[:, 1:3].min(0) - 10, R[:, 1:3].max(0) + 10; arms = [a for a, _ in C.ABL[seq]]
    T = {a: C.traj(f"{C.P}/r2b5_{seq}_{a}_rep{rep}", seq) for a in arms}; E = {a: L.get(f"r2b5_{seq}_{a}_rep{rep}", []) for a in arms}; dur = max(t[-1, 0] - t[0, 0] for t in T.values())
    fig, ax = plt.subplots(1, 3, figsize=(15, 7.2), dpi=72); frames = []; art = {}
    for A, a in zip(ax, arms):
        A.scatter(M[:, 0], M[:, 1], s=0.08, c="0.78", rasterized=True); A.plot(R[:, 1], R[:, 2], color="0.55", lw=0.6, ls="--"); A.set_xlim(lo[0], hi[0]); A.set_ylim(lo[1], hi[1]); A.set_aspect("equal"); A.set_xticks([]); A.set_yticks([])
        art[a] = (A.plot([], [], color=C.ARMS[a][1], lw=1.6)[0], A.plot([], [], "o", color="k", ms=6)[0])
    fig.suptitle(f"{C.NAME[seq]}: final trajectory replayed in time over the TLS map (dashed = validated run). Loop edges: yellow = right, black = wrong", fontsize=12); fig.tight_layout(rect=(0, 0, 1, 0.95))
    drawn = {a: 0 for a in arms}
    for f in range(NF + 8):
        tt = dur * min(f + 1, NF) / NF
        for A, a in zip(ax, arms):
            t = T[a]; k = int(np.searchsorted(t[:, 0] - t[0, 0], tt)); ln, pt = art[a]; ln.set_data(t[:k, 1], t[:k, 2]); pt.set_data([t[max(k - 1, 0), 1]], [t[max(k - 1, 0), 2]])
            es = sorted(E[a], key=lambda e: e["ta"]); n = sum(1 for e in es if e["ta"] <= tt)
            for e in es[drawn[a]:n]:
                if max(e["a"], e["b"]) < len(t): A.plot(t[[e["a"], e["b"]], 1], t[[e["a"], e["b"]], 2], color="k" if (e["et"] > 0.3 or e["er"] > 2) else "#ffb000", lw=0.8, alpha=0.7)
            drawn[a] = n; bad = sum(1 for e in es[:n] if e["et"] > 0.3 or e["er"] > 2)
            A.set_title(f"{dict(C.ABL[seq])[a].replace(chr(10), ' ')}\nt = {tt:4.0f} s   loops accepted {n}  (wrong {bad})", fontsize=11, color=C.ARMS[a][1])
        b = io.BytesIO(); fig.savefig(b, format="png"); frames.append(Image.open(b).convert("P", palette=Image.ADAPTIVE, colors=64))
    plt.close(fig); out = f"{C.OUT}/figs/gif_{seq}_ablation.gif"; frames[0].save(out, save_all=True, append_images=frames[1:], duration=[140] * (len(frames) - 1) + [2500], loop=0, optimize=True); print(out, os.path.getsize(out) // 1024, "kB")
