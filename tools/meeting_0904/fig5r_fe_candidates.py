#!/usr/bin/env python3
"""FIG5R-FE: front-end candidate selection, R3LIVE vs FAST-LIVO2 (08-27 controlled experiment, NaN-cleaned bags, ROS1 code).
 12F (single floor, 123 s): both complete; end z-drift FAST-LIVO2 3-4 cm vs R3LIVE 9-17 cm.
 12->13F (stairs, 277 s): FAST-LIVO2 captures the +4.2 m floor change (LIO x2, LIVO x1); R3LIVE diverges at the stair
 start (t~131-133 s) in all 6 runs: offset -0.08/0 x camera on/off, max_iteration 2/5 -> not a tuning issue.
R3LIVE trajectories were recorded at 0.3x playback with wall-clock stamps -> bag time = (t - t0) * 0.3."""
import os as _os  # [repo] data location: set UROP_ROOT to the lab data folder (contains data/, presentation/)
UROP_ROOT = _os.environ.get("UROP_ROOT", ".")
TOOLS_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt

AB = f"{UROP_ROOT}/data/results/livo/ab"
OUT = f"{UROP_ROOT}/presentation/meeting_0904/figs"
def fl2(f):
    a = np.loadtxt(f"{AB}/{f}"); return a[:,0]-a[0,0], a[:,3]
def r3(f):
    a = np.loadtxt(f"{AB}/{f}"); return (a[:,0]-a[0,0])*0.3, a[:,3]

BL, BL2, RD, RDS = "royalblue", "#7fa7e8", "crimson", ["crimson", "#d94a5f", "#b3202f", "#e57384", "#8e1424", "#f08f9c"]
fig, axs = plt.subplots(1, 3, figsize=(15, 4.4), gridspec_kw=dict(width_ratios=[1.0, 1.3, 1.3]))

# (a) 12F single floor
ax = axs[0]
for f, c, lbl in [("G_1.txt", BL, "FAST-LIVO2 (LIO)"), ("H_1.txt", BL2, "FAST-LIVO2 (LIVO, camera on)"),
                  ("R3_12F_LIO_1.tum", RD, "R3LIVE (LIO)"), ("R3_12F_LIVO_1.tum", "#e57384", "R3LIVE (LIVO, camera on)")]:
    t, z = fl2(f) if f.endswith(".txt") else r3(f)
    ax.plot(t, z, color=c, lw=1.2, label=f"{lbl}: end z {z[-1]*100:+.0f} cm")
ax.axhline(0, color="k", lw=0.6, ls=":"); ax.set_ylim(-1.0, 1.0)
ax.set_title("12F flat floor: both complete (end z 3–4 vs 9–17 cm)", fontsize=11)
ax.set_xlabel("time [s]"); ax.set_ylabel("z [m]"); ax.grid(alpha=0.3); ax.legend(fontsize=8.5, loc="upper left")

# (b) 12->13F stairs, full
ax = axs[1]
R3RUNS = [("R3_1213_LIVO_1.tum", "offset −0.08, camera on, rep1"), ("R3_1213_LIVO_2.tum", "offset −0.08, camera on, rep2"),
          ("R3S_m008_noimg.tum", "offset −0.08, camera off"), ("R3S_dt0_img.tum", "offset 0, camera on"),
          ("R3S_dt0_noimg.tum", "offset 0, camera off"), ("R3S_iter5_noimg.tum", "offset 0, camera off, max_iter 5")]
tb = []
for (f, lbl), c in zip(R3RUNS, RDS):
    t, z = r3(f); i = int(np.argmax(z < -5)); tb.append(t[i])
    ax.plot(t, z, color=c, lw=1.0, label=f"R3LIVE — {lbl}" if False else None)
ax.plot([], [], color=RD, lw=1.5, label=f"R3LIVE (LIO/LIVO), 6 settings: all diverge at t≈{np.mean(tb):.0f} s")
for k, (f, c) in enumerate([("FL2_1213_LIO_1.txt", BL), ("FL2_1213_LIO_2.txt", "#2f5dd0"), ("FL2_1213_LIVO_1.txt", BL2)]):
    t, z = fl2(f); ax.plot(t, z, color=c, lw=1.4, label=(f"FAST-LIVO2 (LIO ×2, LIVO ×1): end z {z[-1]:+.2f} m" if k == 0 else None))
ax.axvline(131.3, color="0.4", ls=":", lw=1); ax.text(129, -12, "stairs start\n(t ≈ 131 s)", fontsize=8, color="0.3", va="top", ha="right")
ax.set_ylim(-60, 18); ax.set_xlim(0, 280)
ax.set_title("12→13F stairs: FAST-LIVO2 +4.2 m, R3LIVE diverges", fontsize=11)
ax.set_xlabel("time [s]"); ax.set_ylabel("z [m]"); ax.grid(alpha=0.3); ax.legend(fontsize=8.5, loc="upper right")

# (c) zoom on the break
ax = axs[2]
for (f, lbl), c in zip(R3RUNS, RDS):
    t, z = r3(f); ax.plot(t, z, color=c, lw=1.0)
for f, c in [("FL2_1213_LIO_1.txt", BL), ("FL2_1213_LIO_2.txt", "#2f5dd0"), ("FL2_1213_LIVO_1.txt", BL2)]:
    t, z = fl2(f); ax.plot(t, z, color=c, lw=1.4)
ax.axvline(131.3, color="0.4", ls=":", lw=1); ax.set_xlim(115, 160); ax.set_ylim(-6, 6)
ax.set_title("stair entry zoom: all R3LIVE runs break at t≈132 s", fontsize=11)
ax.set_xlabel("time [s]"); ax.set_ylabel("z [m]"); ax.grid(alpha=0.3)
ax.text(0.97, 0.05, "blue: FAST-LIVO2 climbs the stairs\nred: R3LIVE falls through the floor", transform=ax.transAxes, fontsize=8.5, va="bottom", ha="right")

fig.suptitle("Front-end candidates on our 2026 Spot bags — 12F / 12→13F (Ouster OS1-32 + camera, no GT): R3LIVE vs FAST-LIVO2", fontsize=11.5)
fig.tight_layout(rect=[0, 0, 1, 0.92]); fig.savefig(f"{OUT}/fig5r_fe_candidates.png", dpi=150)
print("R3LIVE break times [s]:", [f"{x:.1f}" for x in tb]); print("done")
