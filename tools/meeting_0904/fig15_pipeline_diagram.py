#!/usr/bin/env python3
"""FIG15: our PALoc pipeline as modified — front-end (FAST-LIVO2) and back-end (PALoc factor graph) with the
additions highlighted. Drawn in the spirit of PALoc paper Fig. 2 / FAST-LIVO2 Fig. 2, but reflecting our system."""
import os as _os  # [repo] data location: set UROP_ROOT to the lab data folder (contains data/, presentation/)
UROP_ROOT = _os.environ.get("UROP_ROOT", ".")
TOOLS_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
C_FE, C_BE, C_ADD, C_IN, C_OUT, INK = "#d97706", "#2a78d6", "#7c3aed", "#52514e", "#0b0b0b", "#0b0b0b"
fig, ax = plt.subplots(figsize=(18, 7.6)); ax.set_xlim(0, 18); ax.set_ylim(0, 7.6); ax.axis("off")
def box(x, y, w, h, text, color, fs=9.5, fill="#ffffff", lw=1.6, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fill, ec=color, lw=lw))
    ax.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=fs, color=INK, fontweight="bold" if bold else "normal", linespacing=1.35)
def arrow(x1, y1, x2, y2, color=INK, lw=1.4, ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12, color=color, lw=lw, ls=ls))
# sensors
box(0.3, 5.3, 1.6, 0.75, "Ouster LiDAR\n10 Hz", C_IN); box(0.3, 4.2, 1.6, 0.75, "IMU\n100 Hz", C_IN); box(0.3, 3.1, 1.6, 0.75, "Camera 10 Hz\n(2026 only)", C_IN)
box(0.3, 1.3, 1.6, 0.9, "TLS prior map\n(Leica, 2025)", C_IN, fill="#f3f4f6")
# FE group
ax.add_patch(FancyBboxPatch((2.4, 2.4), 5.9, 4.5, boxstyle="round,pad=0.02,rounding_size=0.15", fc="#fff7ed", ec=C_FE, lw=2))
ax.text(2.55, 6.65, "Front-end: FAST-LIVO2\n(replaced the bundled FAST-LIO2)", fontsize=10.5, color=C_FE, fontweight="bold", va="center")
box(2.7, 5.0, 2.4, 0.85, "IMU propagation\n+ point-wise deskew", C_FE); box(5.6, 5.0, 2.4, 0.85, "LiDAR–map registration\n(voxel plane map, ESIKF)", C_FE)
box(2.7, 3.8, 2.4, 0.85, "Visual patch alignment\n(VIO, when camera on)", C_FE); box(5.6, 3.8, 2.4, 0.85, "State: pose, velocity,\nbias, covariance", C_FE)
box(2.7, 2.55, 5.3, 0.95, "our camera-ON settings: exposure estimation off,\noutlier_threshold 100 (rejects reflection / passer-by patches)", C_ADD, fs=8.8)
arrow(1.9, 5.67, 2.7, 5.5); arrow(1.9, 4.57, 2.7, 5.3); arrow(1.9, 3.47, 2.7, 4.2); arrow(5.1, 5.42, 5.6, 5.42); arrow(6.8, 5.0, 6.8, 4.65); arrow(5.1, 4.22, 5.6, 4.22)
# FE -> BE
arrow(8.3, 4.5, 9.4, 4.5, lw=2); ax.text(8.85, 4.95, "odometry pose\n+ covariance\n+ body scan", ha="center", fontsize=8.5, color=INK)
# BE group
ax.add_patch(FancyBboxPatch((9.4, 0.5), 8.3, 6.4, boxstyle="round,pad=0.02,rounding_size=0.15", fc="#eff6ff", ec=C_BE, lw=2))
ax.text(9.55, 6.65, "Back-end: PALoc factor graph (GTSAM iSAM2)", fontsize=10.5, color=C_BE, fontweight="bold", va="center")
box(9.7, 5.2, 2.1, 0.8, "keyframe\nselection", C_BE); box(12.2, 5.2, 2.3, 0.8, "odometry factor\n(between keyframes)", C_BE); box(15.1, 5.2, 2.3, 0.8, "iSAM2\noptimization", C_BE, bold=True)
box(9.7, 3.6, 2.1, 0.8, "local map crop\nfrom TLS map", C_BE); box(12.2, 3.6, 2.3, 0.8, "map factor:\nscan↔map ICP (P2Pl)", C_BE)
box(9.7, 2.0, 2.1, 0.8, "loop candidate\nsearch (radius/time)", C_BE); box(12.2, 2.0, 2.3, 0.8, "loop factor:\nkeyframe↔keyframe ICP", C_BE)
# our additions
box(15.1, 3.6, 2.3, 0.8, "+ jump gate\n(z / xy / rot)", C_ADD, fs=8.8); box(15.1, 2.0, 2.3, 0.8, "+ inter-floor guard\n+ fitness gate", C_ADD, fs=8.8)
ax.text(10.75, 3.3, "+ z-crop ±2.5 m", fontsize=8.8, color=C_ADD, ha="center", fontweight="bold")
arrow(11.8, 5.6, 12.2, 5.6); arrow(14.5, 5.6, 15.1, 5.6); arrow(11.8, 4.0, 12.2, 4.0); arrow(14.5, 4.0, 15.1, 4.0); arrow(16.25, 4.4, 16.25, 5.2, C_ADD)
arrow(11.8, 2.4, 12.2, 2.4); arrow(14.5, 2.4, 15.1, 2.4); arrow(16.25, 2.8, 16.25, 3.6, C_ADD)
ax.plot([1.9, 9.5, 9.5], [1.75, 1.75, 4.0], color=C_IN, lw=1.4, ls="--"); ax.annotate("", xy=(9.7, 4.0), xytext=(9.5, 4.0), arrowprops=dict(arrowstyle="-|>", color=C_IN, lw=1.4)); arrow(10.75, 5.2, 10.75, 4.4); arrow(10.75, 3.6, 10.75, 2.8)
# outputs
box(12.2, 0.7, 2.3, 0.95, "GT trajectory\n+ per-pose covariance\n+ accumulated map", C_OUT, fs=8.5, bold=True); ax.annotate("", xy=(14.5, 1.2), xytext=(17.5, 5.6), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.4, connectionstyle="angle,angleA=90,angleB=0,rad=0"))
ax.text(0.3, 0.25, "orange = front-end (odometry), blue = back-end (prior-map localization), purple = our additions. Camera ON only for 2026 sequences (2025 GaRLILEO bags have no camera → LIO mode).", fontsize=8.5, color=C_IN)
fig.savefig(f"{UROP_ROOT}/presentation/meeting_0904/figs/fig15_pipeline_diagram.png", dpi=170, bbox_inches="tight"); print("saved fig15")
