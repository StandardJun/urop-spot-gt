#!/usr/bin/env python3
"""Per-stage breakdown of BTC on 12F / 1213 (2026-12-07): triangle voting -> triangle consistency -> plane-overlap score.
Parses dbg_<tag>.txt (btc_offline with BTC_DEBUG=1) and labels every candidate with the reference trajectory.
Writes ../btc_stage.json."""
import os as _os  # [repo] data location: set UROP_ROOT to the lab data folder (contains data/, presentation/)
UROP_ROOT = _os.environ.get("UROP_ROOT", ".")
TOOLS_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import re, json, numpy as np
D = f"{UROP_ROOT}/data/results/btc_eval"
def cls(pr, i, j):
    d = pr[i] - pr[j]; dz = abs(d[2]); dh = np.linalg.norm(d[:2])
    return "interfloor" if dz >= 1.5 else ("same" if dh < 10 else "far")
def parse(seq, tag):
    m = np.load(f"{D}/{seq}/meta.npy"); t = m[:, 0]; pr = m[:, 14:17]
    Q = []; cur = None
    for ln in open(f"{D}/{seq}/dbg_{tag}.txt", errors="ignore"):
        a = re.match(r"\[Query\] id:(\d+)", ln)
        if a: cur = dict(i=int(a.group(1)), c=[]); Q.append(cur); continue
        a = re.match(r"\[Retreival\] try frame:(\d+), rough size:(\d+), score:([-\d.e]+)", ln)
        if a and cur is not None:
            j = int(a.group(1)); cur["c"].append(dict(j=j, votes=int(a.group(2)), score=float(a.group(3)), cls=cls(pr, cur["i"], j), d=float(np.linalg.norm(pr[cur["i"]] - pr[j])), dz=float(pr[cur["i"]][2] - pr[j][2])))
    for q in Q:
        i = q["i"]; old = np.where(t < t[i] - 40)[0]
        q["t"] = float(t[i] - t[0]); q["n_old"] = int(len(old))
        q["revisit"] = bool(any(cls(pr, i, k) == "same" and np.linalg.norm(pr[i] - pr[k]) < 5 for k in old))
        q["n_same_db"] = int(sum(cls(pr, i, k) == "same" for k in old))
    return Q
def summ(Q):
    C = [c for q in Q for c in q["c"]]
    R = [q for q in Q if q["revisit"]]
    out = dict(n_query=len(Q), n_query_with_cand=sum(1 for q in Q if q["c"]), n_revisit=len(R), n_cand=len(C))
    for k in ("same", "far", "interfloor"):
        X = [c for c in C if c["cls"] == k]
        out[k] = dict(n=len(X), votes_med=float(np.median([c["votes"] for c in X])) if X else None,
                      tri_ok=sum(c["score"] >= 0 for c in X), score_med=float(np.median([c["score"] for c in X if c["score"] >= 0])) if X else None,
                      ge02=sum(c["score"] > 0.2 for c in X), ge05=sum(c["score"] >= 0.5 for c in X), ge07=sum(c["score"] >= 0.7 for c in X))
    # revisit queries: where does the true place stand?
    rv = []
    for q in R:
        s = [c for c in q["c"]]; tr = [c for c in s if c["cls"] == "same"]; al = [c for c in s if c["cls"] != "same"]
        rank = min([k for k, c in enumerate(s) if c["cls"] == "same"], default=None)
        rv.append(dict(i=q["i"], t=q["t"], in_top=bool(tr), rank=rank, best_true=max([c["score"] for c in tr], default=None), best_alias=max([c["score"] for c in al], default=None),
                       votes_true=max([c["votes"] for c in tr], default=None), votes_alias=max([c["votes"] for c in al], default=None)))
    out["revisit"] = rv
    out["rv_in_top"] = sum(r["in_top"] for r in rv)
    out["rv_top1_vote"] = sum(r["rank"] == 0 for r in rv)
    out["rv_true_wins"] = sum(r["in_top"] and (r["best_alias"] is None or r["best_true"] > r["best_alias"]) for r in rv)
    # per query winner
    W = [max(q["c"], key=lambda c: c["score"]) for q in Q if q["c"]]
    out["winner"] = {k: sum(1 for w in W if w["cls"] == k and w["score"] > 0.2) for k in ("same", "far", "interfloor")}
    out["winner07"] = {k: sum(1 for w in W if w["cls"] == k and w["score"] >= 0.7) for k in ("same", "far", "interfloor")}
    return out
if __name__ == "__main__":
    res = {}
    for seq in ("12f", "1213"):
        for tag in ("indoor", "sw_c_ABC"):
            Q = parse(f"{seq}_K10", tag); s = summ(Q); res[f"{seq}/{tag}"] = dict(summary=s, queries=Q)
            print(f"\n== {seq} {tag}: queries {s['n_query']} (with candidates {s['n_query_with_cand']}), revisit queries {s['n_revisit']}, candidates {s['n_cand']}")
            for k in ("same", "far", "interfloor"):
                x = s[k]; print(f"  {k:10s} cand {x['n']:5d} votes med {x['votes_med']} | triangle-consistent {x['tri_ok']:5d} | score med {x['score_med'] and round(x['score_med'],2)} | >0.2 {x['ge02']:5d}  >=0.5 {x['ge05']:5d}  >=0.7 {x['ge07']:4d}")
            print(f"  revisit queries: true place among candidates {s['rv_in_top']}/{s['n_revisit']}, top-voted is true {s['rv_top1_vote']}, true beats best alias on score {s['rv_true_wins']}")
            print(f"  winners (>0.2): {s['winner']}   winners (>=0.7): {s['winner07']}")
            for r in s["revisit"]: print("    ", {k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()})
    json.dump(res, open("../btc_stage.json", "w"))
