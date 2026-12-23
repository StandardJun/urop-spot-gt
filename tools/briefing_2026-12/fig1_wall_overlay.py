#!/usr/bin/env python3
"""Briefing fig1: wall alignment against TLS, 12F and 1213 only x three arms (fig12b style cross-sections, identical boxes)."""
import os as _os  # [repo] data location: set UROP_ROOT to the lab data folder (contains data/, presentation/)
UROP_ROOT = _os.environ.get("UROP_ROOT", ".")
TOOLS_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys, json, numpy as np, open3d as o3d, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
U = f"{UROP_ROOT}"; D = f"{U}/data/results"; sys.path.insert(0, _os.path.join(TOOLS_DIR, "closing_2026-11")); sys.path.insert(0, _os.path.join(TOOLS_DIR, "meeting_0904"))
from indep_score import SEQ, A1, A2, A3, A7, make_boxes, load_traj, peak_sigma
from diag_common import load_pcd_ascii
J = json.load(open(f"{U}/presentation/closing_2026-11/indep_scores.json"))
COL = {A1: "#dc2626", A2: "#7c3aed", A3: "#2563eb"}; LAB = {A1: "① original PALoc (bundled FAST-LIO2 FE + original BE)", A2: "② FE swap only (FAST-LIVO2 FE + original BE)", A3: "③ FE swap + stabilized BE"}
def rep_run(key, arm):
    runs = [(k, v) for k, v in J.items() if k.startswith(f"{key}|{arm}|")]; runs.sort(key=lambda kv: kv[1]["nn_in30"]); return runs[len(runs) // 2]   # median run by placement score
fig, axs = plt.subplots(2, 3, figsize=(20, 8.2))
for r, key in enumerate(["12f", "1213"]):
    cfg = SEQ[key]; M = np.asarray(o3d.io.read_point_cloud(f"{U}/data/prior_map/{cfg['tls']}").points); _, rtraj = load_traj(cfg["ref"], cfg["sub"]); boxes = make_boxes(M, rtraj)
    reps = {a: rep_run(key, a) for a in (A1, A2, A3)}
    if key == '1213': reps[A3] = rep_run(key, A7)   # corrected start position, standard gate (2026-11-24)
    # slice choice: TLS walls sharp on both sides, arm 3 found both, largest deviation in arm 1/2
    def dev(per, k):
        v = 0
        for w in per:
            if w["slice"] == k: v += 0.7 if not np.isfinite(w["pk"] if w["pk"] is not None else np.nan) else abs(w["pk"] - w["tls_pk"])
        return v
    cand = []
    for b in boxes:
        if not all(np.isfinite(w[0]) and w[1] < 0.06 for w in b["walls"]): continue
        p3 = [w for w in reps[A3][1]["per_wall"] if w["slice"] == b["k"]]
        if len(p3) < 2 or any(w["pk"] is None or not np.isfinite(w["pk"]) for w in p3): continue
        cand.append((max(dev(reps[A1][1]["per_wall"], b["k"]), dev(reps[A2][1]["per_wall"], b["k"])), b["k"]))
    k = max(cand)[1]; b = boxes[k]; c = np.array(b["c"]); hd = np.array(b["hd"]); nrm = np.array([-hd[1], hd[0]])
    def perp(X):
        rel = X[:, :2] - c[:2]; al = rel @ hd; pe = rel @ nrm; return pe[(np.abs(al) < b["L"] / 2) & (np.abs(pe) < 4) & (np.abs(X[:, 2] - c[2]) < 0.3)]
    pT = perp(M); bins = np.arange(-4, 4, 0.02)
    for j, arm in enumerate((A1, A2, A3)):
        tag, sc = reps[arm]; run = tag.split("|")[2]; X = load_pcd_ascii(f"{D}/{run}/{cfg['sub']}/global_pcd_lidar.pcd"); pX = perp(X); ax = axs[r, j]
        ax.hist(pT, bins=bins, color="#9a9a9a", alpha=0.65, density=True, label="TLS prior map"); 
        if len(pX): ax.hist(pX, bins=bins, histtype="stepfilled", color=COL[arm], alpha=0.5, density=True, label=f"our accumulated map ({run.split('/')[-1]})")
        ax.set_yscale("log"); ax.set_ylim(1e-2, 80)
        for side, (pt, st) in enumerate(b["walls"]):
            pk, s = peak_sigma(pX, pt - 0.7, pt + 0.7) if len(pX) else (np.nan, np.nan)
            txt = f"offset {100*(pk-pt):+.0f} cm\nσ {100*s:.1f} (TLS {100*st:.1f})" if np.isfinite(pk) else "no wall within\n±70 cm of TLS wall"
            ax.text(3.9 if side else -3.9, 45, txt, ha="right" if side else "left", va="top", fontsize=9, color=COL[arm], fontweight="bold")
        ape = f", APE vs GT {sc['ape']:.2f} m" if sc.get("ape") else ""
        ax.set_title(f"{cfg['name']} [{cfg['mode']}] — slice s{k}\nwhole run: map→TLS {100*sc['nn_med']:.1f} cm, <30 cm {100*sc['nn_in30']:.0f} %, walls found {100*sc['wall_found']:.0f} %{ape}", fontsize=9.5, loc="left")
        ax.legend(fontsize=7.5, loc="lower center"); ax.grid(alpha=0.3); ax.spines[["top", "right"]].set_visible(False)
        if r == 1: ax.set_xlabel("distance across corridor [m]")
        if r == 0: ax.text(0.5, 1.22, LAB[arm], transform=ax.transAxes, ha="center", fontsize=11.5, color=COL[arm], fontweight="bold")
    print(key, "slice", k, {a: reps[a][0].split("|")[2] for a in reps}, flush=True)
fig.suptitle("Independent check (no trajectory GT): our accumulated map laid over the Leica TLS map, same corridor box for every arm.\nOne sheet on the TLS wall = aligned. Shown run per arm = the median run by map→TLS score; slice = where arms differ most.", fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.92], h_pad=2.0); fig.savefig(f"{U}/presentation/briefing_2026-12/figs/fig1_wall_overlay_12f_1213.png", dpi=120); print("saved")
