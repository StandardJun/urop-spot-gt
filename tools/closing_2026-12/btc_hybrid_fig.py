#!/usr/bin/env python3
"""BTC detections with PALoc's own gates applied (odometry distance < 10 m, |dz| < 2 m), and the overview figure (2026-12-01)."""
import os as _os  # [repo] data location: set UROP_ROOT to the lab data folder (contains data/, presentation/)
UROP_ROOT = _os.environ.get("UROP_ROOT", ".")
TOOLS_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
D = f"{UROP_ROOT}/data/results/btc_eval"; OUT = f"{UROP_ROOT}/presentation/closing_2026-12"
SEQS = [("corri", "CorriLoop (1 floor)"), ("bicorr", "BiCorridor (2 floors)"), ("12f", "12F (1 floor)"), ("1213", "1213 (2 floors)")]
ok = lambda x: x["cls"] == "same_place" and x["et"] < 0.3 and x["er"] < 2
COL = {"ok": "#1a9641", "same_place": "#fdae61", "far": "#d7191c", "interfloor": "#7b3294"}
fig, ax = plt.subplots(2, 4, figsize=(22, 10)); summ = {}
for c, (s, name) in enumerate(SEQS):
    m = np.load(f"{D}/{s}_K10/meta.npy"); r = json.load(open(f"{D}/{s}_K10/eval_indoor.json")); po = m[:, 2:5]; pr = m[:, 14:17]
    for x in r["rows"]:
        d = po[x["i"]] - po[x["j"]]; x["gate"] = bool(np.linalg.norm(d) < 10 and abs(d[2]) < 2)
    row = {}
    for lab, S in (("BTC alone, default thr 0.2", r["rows"]), ("BTC alone, thr 0.7", [x for x in r["rows"] if x["score"] >= 0.7]),
                   ("BTC + PALoc gates, thr 0.2", [x for x in r["rows"] if x["gate"]]), ("BTC + PALoc gates, thr 0.7", [x for x in r["rows"] if x["gate"] and x["score"] >= 0.7])):
        n = len(S); g = sum(ok(x) for x in S); row[lab] = dict(fired=n, correct=g, interfloor=sum(x["cls"] == "interfloor" for x in S), far=sum(x["cls"] == "far" for x in S),
            same_bad_tf=sum(x["cls"] == "same_place" and not ok(x) for x in S), bad_et_med=float(np.median([x["et"] for x in S if not ok(x)])) if n - g else None)
        print(f"{s:6s} {lab:28s} fired {n:3d} correct {g:3d} wrong {n-g:3d} (inter-floor {row[lab]['interfloor']}, far {row[lab]['far']}, same-place bad tf {row[lab]['same_bad_tf']})")
    summ[s] = dict(revisit=r["revisit_submaps"], n=r["n_submaps"], rad_cand=r["rad_cand"], rad_interfloor=r["rad_interfloor"], rad_interfloor_pass_z2=r["rad_interfloor_pass_z2"], **row)
    for k, (a, b, yl) in enumerate(((0, 1, "y [m]"), (0, 2, "z [m]"))):
        A = ax[k, c]; A.plot(pr[:, a], pr[:, b], color="0.6", lw=1.2, zorder=1)
        for x in sorted(r["rows"], key=lambda x: ok(x)):
            col = COL["ok"] if ok(x) else COL[x["cls"]]
            A.plot([pr[x["i"], a], pr[x["j"], a]], [pr[x["i"], b], pr[x["j"], b]], color=col, lw=0.8, alpha=0.6, zorder=2)
        A.set_xlabel("x [m]"); A.set_ylabel(yl); A.grid(alpha=0.3)
        if k == 0: A.set_aspect("equal"); A.set_title(f"{name}\nBTC fired {len(r['rows'])}, correct {sum(ok(x) for x in r['rows'])}", fontsize=12)
import matplotlib.lines as ml
fig.legend(handles=[ml.Line2D([], [], color=COL["ok"], label="correct (same place, transform < 0.3 m / 2 deg)"), ml.Line2D([], [], color=COL["same_place"], label="same place, wrong transform"),
                    ml.Line2D([], [], color=COL["far"], label="different place, same floor (> 10 m)"), ml.Line2D([], [], color=COL["interfloor"], label="different floor")], loc="lower center", ncol=4, fontsize=12)
fig.suptitle("BTC loop detections (default indoor config, 1 s submaps) drawn on the reference trajectory. Top: plan view, bottom: side view", fontsize=14)
fig.tight_layout(rect=(0, 0.04, 1, 0.96)); import os; os.makedirs(f"{OUT}/figs", exist_ok=True); fig.savefig(f"{OUT}/figs/figB1_btc_matches.png", dpi=110)
json.dump(summ, open(f"{OUT}/btc_summary.json", "w"), indent=1)
