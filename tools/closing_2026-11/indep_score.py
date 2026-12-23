#!/usr/bin/env python3
"""GT-independent scoring of PALoc runs for all four sequences (2025 CorriLoop/BiCorridor, 2026 12F/1213).
Generalises meeting_0904/tools/score_paloc_runs.py (which only knew 12F/1213 under paloc_ros2/).

Judge = the Leica TLS prior map only. No trajectory GT is used for any column except the last (APE, shown for reference).
Per run:
  nn_med / nn_in30 : accumulated map point -> nearest TLS point (median, fraction < 30 cm)        [global placement]
  wall_off / wall_sig : per straight-corridor slice & side, our wall peak vs the TLS wall peak in the SAME box
                        (offset of the peak, core sigma = 1.4826*MAD within +-20 cm of the peak)     [wall alignment]
  wall_found : fraction of TLS walls for which our map has a wall within +-70 cm
  floor_off / floor_sig : same idea vertically, floor peak below the trajectory vs TLS floor peak    [height]
Slice boxes are fixed per sequence (taken from the reference run's trajectory) so every arm is measured in identical boxes.

usage: indep_score.py <corri|bicorr|12f|1213|all> [--force]
writes closing_2026-11/indep_scores.json (cached per run)."""
import os as _os  # [repo] data location: set UROP_ROOT to the lab data folder (contains data/, presentation/)
UROP_ROOT = _os.environ.get("UROP_ROOT", ".")
TOOLS_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys, json, os, numpy as np, open3d as o3d
from pathlib import Path
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
U = f"{UROP_ROOT}"; D = f"{U}/data/results"; G = f"{U}/data/groundtruth"
sys.path.insert(0, _os.path.join(TOOLS_DIR, "meeting_0904"))
from fe_map_metrics2 import slices
from diag_common import load_pcd_ascii
OUTJ = f"{U}/presentation/closing_2026-11/indep_scores.json"

A1, A2, A3, A4, A5 = "1_original", "2_fe_only", "3_fe_be", "4_bundledFE_stdBE", "5_bundledFE_stdBE_extrinsicEst"
A6, A7 = "6_fe_be_initfix_relax", "6_fe_be_initfix_strict"
SEQ = {
 "corri": dict(name="CorriLoop", sub="CorriLoop", tls="CorriLoop.pcd", gt="CorriLoop_gt.txt", mode="LIO (no camera in bag)",
   ref=f"{D}/paloc_ros2/r2std_corri_rep1",
   arms={A1: [f"{D}/paloc_corriloop_official/rep{i}" for i in (1, 2, 3)] + [f"{D}/paloc_n5/oldfe_orig_corri_rep{i}" for i in (4, 5)],
         A2: [f"{D}/paloc_extfe/corri_extfe_v4_rep1", f"{D}/paloc_extfe/corri_extfe_v4_rep2", f"{D}/paloc_ros2/r2paloc_corri_rep1", f"{D}/paloc_ros2/r2paloc_corri_rep2", f"{D}/paloc_n5/newfe_orig_corri_rep5"],
         A3: [f"{D}/paloc_ros2/r2std_corri_rep{i}" for i in (1, 2, 3, 4, 5)],
         A4: [f"{D}/paloc_corriloop_oldfe_loopstd/rep1", f"{D}/paloc_corriloop_oldfe_patched/rep1"], A5: [f"{D}/closing_oldfe_extest/corri_rep1"]}),
 "bicorr": dict(name="BiCorridor", sub="BiCorridor", tls="BiCorridor.pcd", gt="BiCorridor_gt.txt", mode="LIO (no camera in bag)",
   ref=f"{D}/paloc_ros2/r2std_bicorr_rep3",
   arms={A1: [f"{D}/paloc_bicorridor_official/rep{i}" for i in (1, 2, 3)] + [f"{D}/paloc_n5/oldfe_orig_bicorr_rep{i}" for i in (4, 5)],
         A2: [f"{D}/paloc_extfe/bicorr_extfe_rep{i}" for i in (1, 2)] + [f"{D}/paloc_n5/newfe_orig_bicorr_rep{i}" for i in (3, 4, 5)],
         A3: [f"{D}/paloc_extfe/bicorr_LZonly_rep{i}" for i in (1, 2, 3)] + [f"{D}/paloc_ros2/r2std_bicorr_rep{i}" for i in (3, 4)],
         A4: [f"{D}/paloc_bicorridor_oldfe_loopstd/rep1", f"{D}/paloc_bicorridor_oldfe_patched/rep1"], A5: [f"{D}/closing_oldfe_extest/bicorr_rep1"]}),
 "12f": dict(name="12F", sub="12th_floor", tls="12th_floor.pcd", gt=None, mode="LIVO (camera ON)",
   ref=f"{D}/paloc_ros2/r2livo_ol100_12f_extlevel",
   arms={A1: [f"{D}/paloc_2026_orig/oldfe_orig_12f"], A2: [f"{D}/paloc_2026_orig/newfe_livo_orig_12f"], A3: [f"{D}/paloc_ros2/r2livo_ol100_12f_extlevel"]}),
 "1213": dict(name="1213", sub="1213th_floor", tls="1213th_floor.pcd", gt=None, mode="LIVO (camera ON)",
   ref=f"{D}/paloc_ros2/r2livo_ol100_1213_relax_loopfit015",
   arms={A1: [f"{D}/paloc_2026_orig/oldfe_orig_1213"], A2: [f"{D}/paloc_2026_orig/newfe_livo_orig_1213"], A3: [f"{D}/paloc_ros2/r2livo_ol100_1213_relax_loopfit015"], A6: [f"{D}/paloc_ros2/r2closing_1213_initfix_relax"], A7: [f"{D}/paloc_ros2/r2closing_1213_initfix_strict"]}),
}

def peak_sigma(v, lo, hi, minc=100, core=0.2, bw=0.02):
    """histogram peak of v inside [lo,hi] and robust core sigma around it"""
    h, e = np.histogram(v, bins=np.arange(lo, hi + bw, bw))
    if len(h) == 0 or h.max() < minc: return np.nan, np.nan
    pk = e[np.argmax(h)] + bw / 2
    for _ in range(3): pk = float(np.mean(v[np.abs(v - pk) < 0.06]))      # sub-bin peak (mean of the +-6 cm core; TLS map is a 5 cm grid)
    near = v[np.abs(v - pk) < core]
    return float(pk), float(1.4826 * np.median(np.abs(near - np.median(near))))

def load_traj(run_dir, sub):
    opt = np.loadtxt(f"{run_dir}/{sub}/optimized_poses_tum.txt")
    return opt, [(r[0] - opt[0, 0], r[1:4], Rot.from_quat(r[4:8]).as_matrix()) for r in opt]

def make_boxes(M, traj):
    """slice boxes + TLS wall/floor peaks inside them"""
    boxes = []
    for k, (c, hd, L) in enumerate(slices(traj)):
        nrm = np.array([-hd[1], hd[0]]); rel = M[:, :2] - c[:2]; al = rel @ hd; pe = rel @ nrm
        inb = (np.abs(al) < L / 2) & (np.abs(pe) < 6)
        w = pe[inb & (np.abs(M[:, 2] - c[2]) < 0.3)]
        walls = [peak_sigma(w, -6, -0.7), peak_sigma(w, 0.7, 6)]
        fz = M[:, 2][inb & (np.abs(pe) < 1.2)]
        floor = peak_sigma(fz, c[2] - 1.6, c[2] - 0.2, core=0.1)
        boxes.append(dict(k=k, c=c.tolist(), hd=hd.tolist(), L=float(L), walls=walls, floor=floor))
    return boxes

def score_cloud(PC, tree, boxes):
    d = tree.query(PC[::20], k=1, workers=-1)[0]
    out = dict(nn_med=float(np.median(d)), nn_in30=float(np.mean(d < 0.3)), nn_in10=float(np.mean(d < 0.1)), n_pts=int(len(PC)))
    woff, wsig, wtls, nwall, foff, fsig, per = [], [], [], 0, [], [], []
    for b in boxes:
        c = np.array(b["c"]); hd = np.array(b["hd"]); nrm = np.array([-hd[1], hd[0]]); rel = PC[:, :2] - c[:2]; al = rel @ hd; pe = rel @ nrm
        inb = (np.abs(al) < b["L"] / 2) & (np.abs(pe) < 6)
        w = pe[inb & (np.abs(PC[:, 2] - c[2]) < 0.3)]
        for side, (pt, st) in enumerate(b["walls"]):
            if not np.isfinite(pt): continue
            nwall += 1; pk, s = peak_sigma(w, pt - 0.7, pt + 0.7)
            per.append(dict(slice=b["k"], side="LR"[side], tls_pk=pt, tls_sig=st, pk=pk, sig=s))
            if np.isfinite(pk): woff.append(pk - pt); wsig.append(s); wtls.append(st)
        pt, st = b["floor"]
        if np.isfinite(pt):
            fz = PC[:, 2][inb & (np.abs(pe) < 1.2)]; pk, s = peak_sigma(fz, pt - 0.5, pt + 0.5, core=0.1)
            if np.isfinite(pk): foff.append(pk - pt); fsig.append(s)
    a = np.abs(woff) if woff else np.array([np.nan])
    out.update(wall_n_tls=nwall, wall_found=float(len(woff) / max(nwall, 1)), wall_off_med=float(np.median(a)), wall_off_p90=float(np.percentile(a, 90)),
               wall_in10=float(np.sum(a < 0.10) / max(nwall, 1)), wall_sig_med=float(np.median(wsig)) if wsig else np.nan, wall_sig_tls=float(np.median(wtls)) if wtls else np.nan,
               floor_n=len(foff), floor_off_med=float(np.median(np.abs(foff))) if foff else np.nan, floor_off_p90=float(np.percentile(np.abs(foff), 90)) if foff else np.nan,
               floor_sig_med=float(np.median(fsig)) if fsig else np.nan, per_wall=per)
    return out

def ape(gt, est, max_dt=0.05):
    ti, tj = gt[:, 0], est[:, 0]; idx = np.clip(np.searchsorted(ti, tj), 1, len(ti) - 1)
    idx -= (np.abs(tj - ti[idx - 1]) < np.abs(tj - ti[idx])).astype(int); ok = np.abs(ti[idx] - tj) <= max_dt
    A, B = est[ok][:, 1:4], gt[idx[ok]][:, 1:4]; ca, cb = A.mean(0), B.mean(0); Uu, S, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    R = Vt.T @ np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ Uu.T))]) @ Uu.T
    return float(np.sqrt(np.mean(np.linalg.norm((R @ A.T).T + (cb - R @ ca) - B, axis=1) ** 2)))

def main():
    keys = list(SEQ) if sys.argv[1] == "all" else [sys.argv[1]]; force = "--force" in sys.argv
    for key in keys:
        cfg = SEQ[key]; res = json.load(open(OUTJ)) if os.path.exists(OUTJ) else {}
        M = np.asarray(o3d.io.read_point_cloud(f"{U}/data/prior_map/{cfg['tls']}").points); tree = cKDTree(M[::2])
        _, rtraj = load_traj(cfg["ref"], cfg["sub"]); boxes = make_boxes(M, rtraj)
        print(f"# {cfg['name']}: TLS {len(M)/1e6:.1f} M pts, {len(boxes)} slices, TLS walls {sum(np.isfinite(w[0]) for b in boxes for w in b['walls'])}", flush=True)
        gt = np.loadtxt(f"{G}/{cfg['gt']}") if cfg["gt"] else None
        for arm, runs in cfg["arms"].items():
            for run in runs:
                tag = f"{key}|{arm}|{run.replace(D + '/', '')}"
                if tag in res and not force: r = res[tag]
                else:
                    try: PC = load_pcd_ascii(f"{run}/{cfg['sub']}/global_pcd_lidar.pcd")
                    except Exception as e: print("   missing", run, e); continue
                    r = score_cloud(PC, tree, boxes); opt = np.loadtxt(f"{run}/{cfg['sub']}/optimized_poses_tum.txt")
                    r["ape"] = ape(gt, opt) if gt is not None else None; r["n_pose"] = int(len(opt))
                    res = json.load(open(OUTJ)) if os.path.exists(OUTJ) else {}; res[tag] = r; json.dump(res, open(OUTJ, "w"), indent=0)
                print(f"  {arm:18s} {run.replace(D + '/', ''):48s} nn {r['nn_med']*100:5.1f} cm <30 {100*r['nn_in30']:5.1f}% | wall found {100*r['wall_found']:5.1f}% off {r['wall_off_med']*100:5.1f} (p90 {r['wall_off_p90']*100:5.1f}) sig {r['wall_sig_med']*100:4.1f} (TLS {r['wall_sig_tls']*100:4.1f}) | floor off {r['floor_off_med']*100:5.1f} (p90 {r['floor_off_p90']*100:5.1f}) sig {r['floor_sig_med']*100:4.1f} | APE {r['ape'] if r['ape'] is None else round(r['ape'],3)}", flush=True)
        # TLS self-noise floor: TLS scored in its own boxes is 0 offset by construction; print its sigma only
        print(f"  TLS wall sigma median {np.nanmedian([w[1] for b in boxes for w in b['walls']])*100:.1f} cm, floor sigma median {np.nanmedian([b['floor'][1] for b in boxes])*100:.1f} cm", flush=True)

if __name__ == "__main__": main()
