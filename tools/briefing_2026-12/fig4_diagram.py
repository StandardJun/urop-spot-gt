#!/usr/bin/env python3
"""fig4: where BTC was plugged into PALoc (block diagram)."""
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import b5_common as C
fig, ax = plt.subplots(figsize=(17, 7.6)); ax.set_xlim(0, 17); ax.set_ylim(0, 7.6); ax.axis("off")
def box(x, y, w, h, t, fc, ec="k", fs=10.5, lw=1.3): ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06", fc=fc, ec=ec, lw=lw)); ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs)
def arr(x0, y0, x1, y1, c="k", ls="-"): ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=c, lw=1.6, ls=ls))
box(0.2, 5.6, 2.6, 1.3, "LiDAR + IMU + camera\n(Spot, Ouster)", "#eeeeee"); box(3.5, 5.6, 2.8, 1.3, "FE: FAST-LIVO2\n(camera ON)\nodometry + scan", "#cfe2f3"); arr(2.86, 6.25, 3.44, 6.25)
box(13.2, 5.3, 3.5, 1.9, "PALoc factor graph (iSAM2)\nodometry factor\nmap factor (scan vs TLS)\nloop factor", "#d9ead3", fs=11.5); arr(6.36, 6.25, 13.14, 6.25); ax.text(9.7, 6.42, "odometry factor / map factor (unchanged)", ha="center", fontsize=10)
ax.text(0.2, 4.55, "Before (arm 'Before'): original loop module", fontsize=12, fontweight="bold", color="#2166ac")
box(0.2, 3.1, 3.4, 1.15, "candidate search (FE scans + poses):\nkeyframes within 10 m (current\nestimate), older than 40 s", "#dbe9f6"); box(4.3, 3.1, 3.0, 1.15, "filters: spacing,\nheight difference < 2 m", "#dbe9f6"); box(8.0, 3.1, 3.6, 1.15, "ICP between the two submaps\naccept if residual < limit\n(0.3 default, 0.15 on 1213)", "#dbe9f6")
arr(3.66, 3.67, 4.24, 3.67); arr(7.36, 3.67, 7.94, 3.67); arr(11.66, 3.67, 14.2, 5.24, "#2166ac")
ax.text(0.2, 2.3, "After (arms 'BTC untuned' / 'BTC tuned'): candidate search replaced by BTC", fontsize=12, fontweight="bold", color="#d7191c")
box(0.2, 0.5, 3.4, 1.5, "BTC descriptor (FE scans + poses)\n1 s submaps (10 scans)\nbinary triangle descriptor\n-> match + relative pose", "#f8d7da", ec="#d7191c", lw=2); box(4.3, 0.5, 3.0, 1.5, "tuned arm only:\nscore >= 0.7\nposition gate 10 m / 2 m", "#fff2cc", ec="#b8860b", lw=2)
box(8.0, 0.5, 3.6, 1.5, "same ICP check, started\nfrom the BTC pose\ntuned arm only: reject if the\nloop moves the pose > 1.5 m", "#dbe9f6"); arr(3.66, 1.25, 4.24, 1.25); arr(7.36, 1.25, 7.94, 1.25); arr(11.66, 1.25, 15.2, 5.24, "#d7191c")
ax.text(12.0, 0.25, "untuned arm: BTC default config, no gates (BTC + ICP only)\ntuned arm: similarity 0.6, 3 projection planes, voxel 0.25 m, plane thr 0.005 + the yellow gates", fontsize=9.5, ha="left", va="bottom")
ax.set_title("Where BTC was plugged in: only the loop candidate search of PALoc is replaced; FE, map factor and the ICP check stay the same", fontsize=13)
fig.tight_layout(); fig.savefig(f"{C.OUT}/figs/fig4_btc_integration.png", dpi=100)
