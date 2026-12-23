#!/usr/bin/env python3
"""Score offline BTC loop detections against the reference trajectory, next to PALoc's radius-search candidates (2026-12-01).
usage: btc_eval.py <tag> seq_dir... ; prints a table and writes eval_<tag>.json into each dir."""
import os as _os  # [repo] data location: set UROP_ROOT to the lab data folder (contains data/, presentation/)
UROP_ROOT = _os.environ.get("UROP_ROOT", ".")
TOOLS_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys, json, numpy as np
from scipy.spatial.transform import Rotation as Rot
D = f"{UROP_ROOT}/data/results/btc_eval"
def T4(p, R):
    T = np.eye(4); T[:3, :3] = R.reshape(3, 3); T[:3, 3] = p; return T
def classify(pr, i, j):
    d = pr[i] - pr[j]; dz = abs(d[2]); dh = np.linalg.norm(d[:2])
    return "interfloor" if dz >= 1.5 else ("same_place" if dh < 10 else "far")
def run(tag, seq, icp_thr=None, verbose=True):
    m = np.load(f"{D}/{seq}/meta.npy"); L = np.genfromtxt(f"{D}/{seq}/loops_{tag}.csv", delimiter=",", names=True)
    t = m[:, 0]; po = m[:, 2:5]; To = [T4(r[2:5], r[5:14]) for r in m]; pr = m[:, 14:17]; Tr = [T4(r[14:17], r[17:26]) for r in m]
    rows = []
    for r in L:
        i, j = int(r["id"]), int(r["match"])
        if j < 0 or (icp_thr is not None and r["score"] < icp_thr): continue
        T = T4([r["tx"], r["ty"], r["tz"]], np.array([r[f"r{a}{b}"] for a in range(3) for b in range(3)]))
        E = To[j] @ np.linalg.inv(Tr[j]) @ Tr[i] @ np.linalg.inv(To[i])
        x = np.append(po[i], 1); et = np.linalg.norm((T @ x - E @ x)[:3]); er = np.degrees(np.linalg.norm(Rot.from_matrix(T[:3, :3] @ E[:3, :3].T).as_rotvec()))
        # what the loop asks the graph to do: correction magnitude vs the correction that is actually needed
        need = np.linalg.norm((E @ x - x)[:3]); ask = np.linalg.norm((T @ x - x)[:3])
        rows.append(dict(i=i, j=j, t=float(t[i] - t[0]), tj=float(t[j] - t[0]), score=float(r["score"]), cls=classify(pr, i, j), et=float(et), er=float(er), need=float(need), ask=float(ask),
                         dref=float(np.linalg.norm(pr[i] - pr[j])), dzref=float(pr[i][2] - pr[j][2])))
    # PALoc-style radius candidates on odometry positions: nearest earlier submap within 10 m, time gap > 40 s (original loopZOffset 10 m, ours 2 m)
    rad = []
    for i in range(len(t)):
        old = np.where(t < t[i] - 40)[0]
        if not len(old): continue
        d = np.linalg.norm(po[old] - po[i], axis=1); k = old[np.argmin(d)]
        if d.min() < 10: rad.append(dict(i=i, j=int(k), cls=classify(pr, i, k), dzodo=float(abs(po[i][2] - po[k][2])), drift=float(np.linalg.norm((np.linalg.inv(To[k]) @ np.append(po[i], 1))[:3] - (np.linalg.inv(Tr[k]) @ np.append(pr[i], 1))[:3]))))
    # how many submaps truly revisit a place (reference): upper bound on recall
    rev = sum(1 for i in range(len(t)) if any(classify(pr, i, k) == "same_place" and np.linalg.norm(pr[i] - pr[k]) < 5 for k in np.where(t < t[i] - 40)[0]))
    cnt = lambda rs, c: sum(1 for r in rs if r["cls"] == c)
    good = [r for r in rows if r["cls"] == "same_place" and r["et"] < 0.3 and r["er"] < 2.0]
    res = dict(seq=seq, tag=tag, n_submaps=len(t), revisit_submaps=rev, btc_triggered=len(rows), btc_same=cnt(rows, "same_place"), btc_interfloor=cnt(rows, "interfloor"), btc_far=cnt(rows, "far"),
               btc_good_tf=len(good), btc_et_med=float(np.median([r["et"] for r in rows])) if rows else None, btc_er_med=float(np.median([r["er"] for r in rows])) if rows else None,
               rad_cand=len(rad), rad_same=cnt(rad, "same_place"), rad_interfloor=cnt(rad, "interfloor"), rad_interfloor_pass_z2=sum(1 for r in rad if r["cls"] == "interfloor" and r["dzodo"] < 2.0), rows=rows, rad=rad)
    json.dump(res, open(f"{D}/{seq}/eval_{tag}{'' if icp_thr is None else f'_thr{icp_thr}'}.json", "w"))
    if verbose:
        print(f"{seq:11s} submaps {len(t):3d} revisit {rev:3d} | BTC fired {len(rows):3d}: same-place {res['btc_same']:3d} (tf ok {len(good):3d}) inter-floor {res['btc_interfloor']:3d} far {res['btc_far']:3d} | radius cand {len(rad):3d}: same {res['rad_same']:3d} inter-floor {res['rad_interfloor']:3d} (pass z<2m {res['rad_interfloor_pass_z2']})")
    return res
if __name__ == "__main__":
    tag = sys.argv[1]
    for s in sys.argv[2:]:
        r = run(tag, s)
        for x in r["rows"]: print(f"    i={x['i']:3d} t={x['t']:5.0f}s -> j={x['j']:3d} t={x['tj']:5.0f}s score {x['score']:.2f} {x['cls']:10s} dref {x['dref']:5.1f} m dz {x['dzref']:+5.2f} | tf err {x['et']:5.2f} m {x['er']:5.2f}° | needed corr {x['need']:.2f} m, asked {x['ask']:.2f} m")
