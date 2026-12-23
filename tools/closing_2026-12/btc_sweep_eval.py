#!/usr/bin/env python3
"""Score a BTC parameter sweep. For each config: detections alone and with PALoc pose gates (odometry dist < 10 m, |dz| < 2 m),
best score threshold = most correct detections subject to precision >= 0.9 (pooled over the given sequences).
usage: btc_sweep_eval.py <list file> seq_dir..."""
import sys, numpy as np, btc_eval
D = btc_eval.D
ok = lambda x: x["cls"] == "same_place" and x["et"] < 0.3 and x["er"] < 2
def load(tag, seqs):
    out = {}
    for s in seqs:
        m = np.load(f"{D}/{s}/meta.npy"); po = m[:, 2:5]; r = btc_eval.run(tag, s, verbose=False)
        for x in r["rows"]:
            d = po[x["i"]] - po[x["j"]]; x["gate"] = bool(np.linalg.norm(d) < 10 and abs(d[2]) < 2)
        out[s] = r["rows"]
    return out
def best(rows_by_seq, gate):
    R = [x for s in rows_by_seq for x in rows_by_seq[s] if (x["gate"] or not gate)]; b = (0, 0, 1.0, 0)
    for thr in np.arange(0.2, 0.96, 0.02):
        S = [x for x in R if x["score"] >= thr]; c = sum(ok(x) for x in S)
        if S and c / len(S) >= 0.9 and c > b[0]: b = (c, len(S), thr, c / len(S))
    return b, R
if __name__ == "__main__":
    names = open(sys.argv[1]).read().split(); seqs = sys.argv[2:]
    print(f"{'config':12s} | alone: fired correct | best thr(prec>=0.9): correct/fired @thr || gated: fired correct | best: correct/fired @thr | per-seq correct at gated best thr")
    for n in names:
        rb = load(f"sw_{n}", seqs); (a, Ra), (g, Rg) = best(rb, False), best(rb, True)
        per = " ".join(f"{s.split('_')[0]}:{sum(ok(x) for x in rb[s] if x['gate'] and x['score'] >= g[2])}/{sum(1 for x in rb[s] if x['gate'] and x['score'] >= g[2])}" for s in seqs)
        print(f"{n:12s} | {len(Ra):4d} {sum(ok(x) for x in Ra):4d} | {a[0]:3d}/{a[1]:3d} @{a[2]:.2f} || {len(Rg):4d} {sum(ok(x) for x in Rg):4d} | {g[0]:3d}/{g[1]:3d} @{g[2]:.2f} | {per}")
