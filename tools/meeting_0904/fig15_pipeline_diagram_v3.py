#!/usr/bin/env python3
"""FIG15 v3 (2026-09-17): same content as v2 (checked against paloc.cpp), redrawn concisely in the style of PALoc paper Fig. 2
(bold Times-like font, pastel fills per branch, thin black borders, blue orthogonal arrows with small labels, dashed green frame).
Our changes are marked by a thick purple border. Omitted on purpose: no-motion factor (unchanged PALoc), gravity factor (never called)."""
import os as _os  # [repo] data location: set UROP_ROOT to the lab data folder (contains data/, presentation/)
UROP_ROOT = _os.environ.get("UROP_ROOT", ".")
TOOLS_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
plt.rcParams["font.family"] = "Liberation Serif"   # metric-compatible with Times New Roman
PINK, GREY, YEL, BLUE_F, GREEN = "#FBE5D6", "#F2F2F2", "#FFF2CC", "#DEEBF7", "#C5E0B4"
ARW, OURS, FRAME, INK = "#4472C4", "#7030A0", "#548235", "#000000"
W, H = 17.3, 5.5
fig, ax = plt.subplots(figsize=(W, H)); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
BW, BH = 2.25, 0.95
X = [1.45, 4.3, 7.15, 10.0, 12.85, 15.7]; Y = {1: 4.35, 2: 2.8, 3: 1.25}
def box(c, r, text, fill, ours=False, fs=14.5):
    x, y = X[c] - BW/2, Y[r] - BH/2
    ax.add_patch(FancyBboxPatch((x, y), BW, BH, boxstyle="round,pad=0.0,rounding_size=0.13", fc=fill, ec=OURS if ours else INK, lw=3.0 if ours else 1.3, zorder=3))
    ax.text(X[c], Y[r], text, ha="center", va="center", fontsize=fs, fontweight="bold", color=INK, linespacing=1.05, zorder=4)
def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=17, color=ARW, lw=2.6, shrinkA=0, shrinkB=0, zorder=2))
def h(c1, c2, r): arrow(X[c1] + BW/2, Y[r], X[c2] - BW/2, Y[r])
def v(c, r1, r2):
    s = 1 if Y[r2] > Y[r1] else -1; arrow(X[c], Y[r1] + s*BH/2, X[c], Y[r2] - s*BH/2)
def label(x, y, t, ha="center", fs=10.8): ax.text(x, y, t, ha=ha, va="center", fontsize=fs, fontweight="bold", color=INK, linespacing=1.0)
# frame + title
ax.add_patch(Rectangle((0.12, 0.18), W - 0.24, H - 0.36, fill=False, ec=FRAME, lw=1.6, ls=(0, (5, 4))))
ax.text(W - 0.3, 0.47, "System Overview", ha="right", va="center", fontsize=21, fontweight="bold", fontstyle="italic", color=INK)
# row 1: prior-map branch
box(0, 1, "Prior Map\n(TLS)", PINK); box(1, 1, "Initialization\n(whole trajectory)", PINK, ours=True, fs=13.5); box(2, 1, "Local Map\n(Z-Crop)", PINK, ours=True)
box(3, 1, "Degeneracy-aware\nPoint-to-Plane ICP", PINK, fs=13.5); box(4, 1, "Outlier Gate", PINK, ours=True)
# row 2: odometry branch
box(0, 2, "LiDAR, IMU,\nCamera", GREY); box(1, 2, "FAST-LIVO2\nOdometry", GREY, ours=True); box(2, 2, "Relative Pose\nResiduals", YEL)
box(4, 2, "Factor Graph\nOptimization", GREEN); box(5, 2, "Trajectory\n+ Covariance", GREEN)
# row 3: loop branch
box(2, 3, "Loop\nCandidates", BLUE_F); box(3, 3, "Loop Closure\nGuard", BLUE_F, ours=True); box(4, 3, "Loop ICP", BLUE_F)
# arrows
for c in range(4): h(c, c + 1, 1)
h(0, 1, 2); h(1, 2, 2); h(4, 5, 2); h(2, 3, 3); h(3, 4, 3)
arrow(X[2] + BW/2, Y[2], X[4] - BW/2, Y[2]); label(X[3], Y[2] + 0.2, "Between pose factor")
v(1, 2, 1); label(X[1] + 0.12, (Y[1] + Y[2])/2, "Point cloud", ha="left")
v(2, 2, 1); label(X[2] + 0.12, (Y[1] + Y[2])/2, "Predict pose", ha="left")
v(4, 1, 2); label(X[4] - 0.12, (Y[1] + Y[2])/2, "Map factor", ha="right")
v(2, 2, 3); label(X[2] + 0.12, (Y[2] + Y[3])/2, "Nodes", ha="left")
v(4, 3, 2); label(X[4] - 0.12, (Y[2] + Y[3])/2, "Loop factor", ha="right")
label((X[4] + X[5])/2, Y[2] - 0.2, "Pose")
# legend (row 3, left)
ax.add_patch(FancyBboxPatch((0.45, Y[3] - 0.17), 0.62, 0.34, boxstyle="round,pad=0.0,rounding_size=0.07", fc="#FFFFFF", ec=OURS, lw=3.0, zorder=3))
label(1.22, Y[3], "changed or added\nin this work", ha="left", fs=12)
out = f"{UROP_ROOT}/presentation/meeting_0904/figs/fig15_pipeline_diagram_v3.png"
fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white"); print("saved", out)
