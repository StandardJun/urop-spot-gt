#!/usr/bin/env python3
"""FIG15 v2 (2026-09-17): pipeline diagram re-checked against the code (src/PALoc_ros2/paloc_ros2/src/paloc.cpp).
Fixes vs v1: (1) FE LiDAR update -> visual update is sequential; (2) no keyframe selection: one node per scan;
(3) loop candidate search is fed by node poses, not by the local-map crop; (4) the outlier (jump) gate is only on the
map factor, loop factors do not pass through it; (5) the inter-floor check runs BEFORE the loop ICP, the fitness check
is PALoc's own; (6) initial pose + no-motion factor added, gravity factor not drawn (AddGravityFactor is never called);
(7) the purple camera-parameter box removed; the FE->PALoc adapter is shown instead. v1 is kept untouched."""
import os as _os  # [repo] data location: set UROP_ROOT to the lab data folder (contains data/, presentation/)
UROP_ROOT = _os.environ.get("UROP_ROOT", ".")
TOOLS_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
C_FE, C_BE, C_ADD, C_IN, INK = "#d97706", "#2a78d6", "#7c3aed", "#52514e", "#0b0b0b"
W, H = 19.5, 8.2
fig, ax = plt.subplots(figsize=(W, H)); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
def box(x, y, w, h, text, color, fs=9.0, fill="#ffffff", lw=1.6, bold=False, tc=INK, rot=0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fill, ec=color, lw=lw))
    if text: ax.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=fs, color=tc, fontweight="bold" if bold else "normal", linespacing=1.3, rotation=rot)
def arrow(x1, y1, x2, y2, color=INK, lw=1.4, ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12, color=color, lw=lw, ls=ls, shrinkA=0, shrinkB=0))
def poly(pts, color=INK, lw=1.4, ls="-"):
    xs, ys = zip(*pts[:-1]); ax.plot(xs, ys, color=color, lw=lw, ls=ls, solid_capstyle="round"); arrow(*pts[-2], *pts[-1], color=color, lw=lw, ls=ls)
# ---- inputs
box(0.3, 5.95, 1.6, 0.75, "Ouster LiDAR\n10 Hz", C_IN); box(0.3, 4.85, 1.6, 0.75, "IMU\n100 Hz", C_IN); box(0.3, 3.75, 1.6, 0.75, "Camera 10 Hz\n(2026 only)", C_IN)
box(0.3, 1.3, 1.6, 0.9, "TLS prior map\n(Leica, 2025)", C_IN, fill="#f3f4f6")
# ---- group backgrounds first (so that arrows drawn later stay visible)
ax.add_patch(FancyBboxPatch((2.4, 2.9), 5.8, 4.6, boxstyle="round,pad=0.02,rounding_size=0.15", fc="#fff7ed", ec=C_FE, lw=2))
ax.add_patch(FancyBboxPatch((9.8, 0.5), 9.4, 7.0, boxstyle="round,pad=0.02,rounding_size=0.15", fc="#eff6ff", ec=C_BE, lw=2))
# ---- front-end
ax.text(2.55, 7.2, "Front-end: FAST-LIVO2\n(replaced the bundled FAST-LIO2)", fontsize=10.5, color=C_FE, fontweight="bold", va="center")
box(2.7, 5.75, 2.4, 0.85, "IMU propagation\n+ point-wise deskew", C_FE); box(5.55, 5.75, 2.4, 0.85, "① LiDAR update\n(voxel plane map, ESIKF)", C_FE)
box(2.7, 4.4, 2.4, 0.85, "② Visual update\n(sparse patch alignment;\nskipped when no camera)", C_FE, fs=8.6); box(5.55, 4.4, 2.4, 0.85, "State: pose, velocity,\nbias, covariance", C_FE)
box(2.7, 3.1, 5.25, 0.95, "+ adapter to PALoc's input contract:\nbody-frame scan · LiDAR-time stamps ·\nESIKF covariance (rot, pos order)", C_ADD, fs=8.6)
arrow(1.9, 6.32, 2.7, 6.3); arrow(1.9, 5.22, 2.7, 6.05); arrow(1.9, 4.12, 2.7, 4.75)
arrow(5.1, 6.17, 5.55, 6.17); poly([(6.75, 5.75), (6.75, 5.5), (3.9, 5.5), (3.9, 5.25)]); arrow(5.1, 4.82, 5.55, 4.82); arrow(6.75, 4.4, 6.75, 4.05)
# ---- FE -> BE
poly([(7.95, 3.55), (9.0, 3.55), (9.0, 5.45), (10.3, 5.45)], lw=2)
ax.text(8.98, 6.1, "odometry pose\n+ covariance\n+ body-frame scan", ha="center", va="center", fontsize=8.2, color=INK)
# ---- back-end
ax.text(9.95, 7.2, "Back-end: PALoc factor graph (GTSAM iSAM2)", fontsize=10.5, color=C_BE, fontweight="bold", va="center")
box(10.3, 6.0, 3.7, 0.9, "+ initial pose in map frame (offline):\nwhole-trajectory accumulated-cloud scoring\n+ (along, lateral, yaw) grid search", C_ADD, fs=8.4)
arrow(11.45, 6.0, 11.45, 5.65)
# row A: odometry
box(10.3, 4.85, 2.3, 0.8, "time sync: odometry\n+ scan + IMU →\none node per scan (10 Hz)", C_BE, fs=8.4)
box(12.9, 4.85, 2.4, 0.8, "odometry factor (node→node)\n+ no-motion factor\nwhen stationary", C_BE, fs=8.4)
arrow(12.6, 5.25, 12.9, 5.25); arrow(15.3, 5.25, 18.1, 5.25)
# row B: loop
box(10.3, 3.45, 2.3, 0.8, "loop candidate search\n(radius + time gap\non node positions)", C_BE, fs=8.4)
box(12.9, 3.45, 2.4, 0.8, "Loop Closure Guard\ninter-floor check |Δz| > 2 m\n(PALoc default: 10 m)", C_ADD, fs=8.4)
box(15.6, 3.45, 2.2, 0.8, "loop factor:\nnode↔node ICP\n(fitness check)", C_BE, fs=8.4)
arrow(11.45, 4.85, 11.45, 4.25); arrow(12.6, 3.85, 12.9, 3.85); arrow(15.3, 3.85, 15.6, 3.85); arrow(17.8, 3.85, 18.1, 3.85)
# row C: map
box(10.3, 2.05, 2.3, 0.8, "", C_BE)
ax.text(11.45, 2.58, "local map crop\nfrom TLS map", ha="center", va="center", fontsize=8.6, color=INK, linespacing=1.25)
ax.text(11.45, 2.2, "+ Z-Crop ±2.5 m (this floor)", ha="center", va="center", fontsize=8.0, color=C_ADD, fontweight="bold")
box(12.9, 2.05, 2.4, 0.8, "map factor: scan↔map ICP\n(point-to-plane,\ndegeneracy-aware)", C_BE, fs=8.4)
box(15.6, 2.05, 2.2, 0.8, "+ Outlier Gate\nreject jump vs. odometry\nprediction (z / xy / rot)", C_ADD, fs=8.4)
arrow(12.6, 2.45, 12.9, 2.45); arrow(15.3, 2.45, 15.6, 2.45); arrow(17.8, 2.45, 18.1, 2.45)
poly([(10.3, 5.05), (10.05, 5.05), (10.05, 2.65), (10.3, 2.65)])
poly([(1.9, 1.75), (9.55, 1.75), (9.55, 2.3), (10.3, 2.3)], color=C_IN, ls="--")
# optimizer + output
box(18.1, 2.05, 0.9, 3.6, "iSAM2 optimization", C_BE, fs=9.5, bold=True, rot=90)
box(14.8, 0.75, 4.2, 0.85, "GT trajectory + per-pose covariance\n+ accumulated map", INK, fs=8.8, bold=True); arrow(18.55, 2.05, 18.55, 1.6)
ax.text(0.3, 0.2, "orange = front-end (odometry), blue = back-end (original PALoc), purple = our changes. "
        "The camera exists only in the 2026 sequences; 2025 GaRLILEO bags have no camera → LIO mode (visual update skipped).", fontsize=8.5, color=C_IN)
out = f"{UROP_ROOT}/presentation/meeting_0904/figs/fig15_pipeline_diagram_v2.png"
fig.savefig(out, dpi=170, bbox_inches="tight"); print("saved", out)
