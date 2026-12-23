#!/usr/bin/env python3
"""FIG R2: distance travelled per 10 s window, trajectory / radar. Radar = independent speed sensor. All four sequences."""
import os as _os  # [repo] data location: set UROP_ROOT to the lab data folder (contains data/, presentation/)
UROP_ROOT = _os.environ.get("UROP_ROOT", ".")
TOOLS_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
U = f"{UROP_ROOT}"; D = f"{U}/data/results"; sys.path.insert(0, _os.path.join(TOOLS_DIR, "closing_2026-11"))
import radar_xval as X
P = f"{D}/paloc_ros2"
SETS = {"corri": ("CorriLoop (2025, LIO)", -0.05, {"bundled FAST-LIO2 odometry": (f"{D}/paloc_corriloop_oldfe_loopstd/rep1/CorriLoop/odom_tum.txt", "#dc2626"), "FAST-LIVO2 odometry (LIO)": (f"{P}/r2std_corri_rep1/CorriLoop/odom_tum.txt", "#7c3aed"),
                                                 "PALoc output (FE swap + stabilized BE)": (f"{P}/r2std_corri_rep1/CorriLoop/optimized_poses_tum.txt", "#d97706"), "GaRLILEO GT": (f"{U}/data/groundtruth/CorriLoop_gt.txt", "#2563eb")}),
        "bicorr": ("BiCorridor (2025, LIO)", -0.05, {"bundled FAST-LIO2 odometry": (f"{D}/paloc_bicorridor_oldfe_loopstd/rep1/BiCorridor/odom_tum.txt", "#dc2626"), "FAST-LIVO2 odometry (LIO)": (f"{P}/r2std_bicorr_rep3/BiCorridor/odom_tum.txt", "#7c3aed"),
                                                  "PALoc output (FE swap + stabilized BE)": (f"{P}/r2std_bicorr_rep3/BiCorridor/optimized_poses_tum.txt", "#d97706"), "GaRLILEO GT": (f"{U}/data/groundtruth/BiCorridor_gt.txt", "#2563eb")}),
        "12f": ("12F (2026, camera ON)", -0.13, {"FAST-LIVO2 odometry (camera ON)": (f"{P}/r2livo_ol100_12f_extlevel/12th_floor/odom_tum.txt", "#7c3aed"), "PALoc output (official run)": (f"{P}/r2livo_ol100_12f_extlevel/12th_floor/optimized_poses_tum.txt", "#d97706")}),
        "1213": ("12→13F (2026, camera ON)", -0.13, {"FAST-LIVO2 odometry (camera ON)": (f"{P}/r2livo_ol100_1213_relax_loopfit015/1213th_floor/odom_tum.txt", "#7c3aed"), "PALoc output (official run)": (f"{P}/r2livo_ol100_1213_relax_loopfit015/1213th_floor/optimized_poses_tum.txt", "#d97706")})}
import os
extra = f"{P}/r2closing_1213_initfix_strict/1213th_floor/optimized_poses_tum.txt"
if os.path.exists(extra): SETS["1213"][2]["PALoc output (corrected start, strict gate)"] = (extra, "#059669")
fig, axs = plt.subplots(2, 2, figsize=(17, 9.5)); summ = {}
for ax, (key, (title, toff, trajs)) in zip(axs.flat, SETS.items()):
    X.CFG[key]["trajs"] = {n: f for n, (f, c) in trajs.items()}; e, res = X.run(key, toff=toff, verbose=False); t00 = min(r["tg"][0] for r in res.values())
    for n, r in res.items():
        tt = r["tg"] - t00; xs, ys = [], []
        for a in np.arange(0, tt[-1] - 10, 5):
            m = (tt >= a) & (tt < a + 10)
            if m.sum() < 100: continue
            so = np.trapezoid(np.linalg.norm(r["vb"][m, :2], axis=1), tt[m]); sr = np.trapezoid(np.linalg.norm(r["vr"][m, :2], axis=1), tt[m])
            if sr > 3: xs.append(a + 5); ys.append(so / sr)
        ys = np.array(ys); summ[(key, n)] = (np.median(ys), ys.min(), ys.max()); ax.plot(xs, ys, "-o", ms=3, lw=1.5, color=trajs[n][1], label=f"{n}: median {np.median(ys):.3f}, range {ys.min():.2f}–{ys.max():.2f}")
    ax.axhline(1, color="k", lw=0.8); ax.axhspan(0.97, 1.03, color="k", alpha=0.06); ax.set_ylim(0.55, 1.25); ax.grid(alpha=0.3); ax.legend(fontsize=8.5, loc="lower right"); ax.set_xlabel("time [s]"); ax.set_ylabel("distance in 10 s window: trajectory / radar")
    ax.set_title(title, loc="left", fontsize=11)
fig.suptitle("Radar Doppler ego-speed as an independent odometer: ratio of distance travelled (trajectory ÷ radar) per 10 s window. Gray band = ±3 %.\n1.0 = agrees with radar; below 1 = the trajectory moved less than the radar measured.", fontsize=11.5)
fig.tight_layout(rect=[0, 0, 1, 0.94]); fig.savefig(f"{U}/presentation/closing_2026-11/figs/figR2_radar_vs_trajectories.png", dpi=120)
for k, v in summ.items(): print(k, [round(float(x), 3) for x in v])
