#!/usr/bin/env python3
"""FIG1: BiCorridor floor-separation before/after. FIG2: CorriLoop wall doubling zoom.

Density renders from PALoc accumulated maps (global_pcd_lidar.pcd).
Old FE = built-in FAST-LIO2 odometry; New FE = FAST-LIVO2 odometry.
"""
import os as _os  # [repo] data location: set UROP_ROOT to the lab data folder (contains data/, presentation/)
UROP_ROOT = _os.environ.get("UROP_ROOT", ".")
TOOLS_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys, numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = f"{UROP_ROOT}/data/results"
OUT = f"{UROP_ROOT}/presentation/meeting_0904/figs"

def load_pcd(path):
    with open(path, "rb") as f:
        n = 0
        while True:
            n += 1
            if f.readline().decode("ascii", "replace").startswith("DATA"):
                break
    df = pd.read_csv(path, skiprows=n, sep=" ", header=None,
                     names=["x", "y", "z", "i"], dtype=np.float32,
                     engine="c", na_filter=False)
    return df[["x", "y", "z"]].to_numpy()

def dens(ax, a, b, rng, binsize, vmax=None):
    bins = [max(int((rng[0][1]-rng[0][0])/binsize), 10),
            max(int((rng[1][1]-rng[1][0])/binsize), 10)]
    h, xe, ye = np.histogram2d(a, b, bins=bins, range=rng)
    ax.imshow(np.log1p(h.T), origin="lower", cmap="gray_r", vmax=vmax,
              extent=[xe[0], xe[-1], ye[0], ye[-1]], aspect="equal",
              interpolation="nearest")

def fig1():
    old = load_pcd(f"{BASE}/paloc_bicorridor_official/rep1/BiCorridor/global_pcd_lidar.pcd")
    new = load_pcd(f"{BASE}/paloc_ros2/r2std_bicorr_rep3/BiCorridor/global_pcd_lidar.pcd")
    fig, axs = plt.subplots(2, 1, figsize=(14, 8.5), sharex=True)
    rng = [[-12, 21], [-2.5, 7.0]]
    for ax, P, ttl in [
        (axs[0], old, "BEFORE — original PALoc: built-in FAST-LIO2 FE + original back-end (loop ON, loopZOffset 10 m, no guards)  (APE RMSE 2.43 m)"),
        (axs[1], new, "AFTER — FAST-LIVO2 FE + stabilized back-end (loop ON with loopZOffset 2 m, jump guards, z-crop)  (APE RMSE 0.10 m)")]:
        m = (P[:,1] > -45) & (P[:,1] < 10)   # keep corridor band only
        dens(ax, P[m,0], P[m,2], rng, 0.03)
        ax.set_ylabel("z [m]")
        ax.set_title(ttl, fontsize=12, loc="left")
    axs[0].annotate("two floors collapsed into one\n(inter-floor re-snap — fixed by back-end z-crop;\nresidual 2 m drift fixed by the FE swap)",
                    xy=(8, 1.0), xytext=(9.5, 4.8), fontsize=11, color="crimson",
                    arrowprops=dict(arrowstyle="->", color="crimson"))
    axs[1].annotate("13F", xy=(-9, 4.6), fontsize=12, color="royalblue")
    axs[1].annotate("12F", xy=(-9, 0.4), fontsize=12, color="royalblue")
    axs[1].annotate("floor transition +4.2 m preserved", xy=(5, 2.4),
                    fontsize=11, color="royalblue")
    axs[1].set_xlabel("x [m]  (side view, accumulated PALoc map)")
    fig.suptitle("BiCorridor (12F→13F stair sequence): accumulated map, side view", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(f"{OUT}/fig1_bicorr_floor_separation.png", dpi=150)
    plt.close(fig); del old, new
    print("fig1 done", flush=True)

def fig2():
    old = load_pcd(f"{BASE}/paloc_corriloop_official/rep2/CorriLoop/global_pcd_lidar.pcd")
    new = load_pcd(f"{BASE}/paloc_ros2/r2paloc_corri_rep1/CorriLoop/global_pcd_lidar.pcd")
    # zoom: left vertical corridor
    zx, zy = [-7.5, 1.5], [-28, -12]
    fig, axs = plt.subplots(2, 3, figsize=(16, 9),
                            gridspec_kw={"width_ratios": [1.1, 1.1, 1.4]})
    for r, (P, ttl, col) in enumerate([
            (old, "BEFORE (FAST-LIO2 FE, rep w/ RMSE 1.58 m)", "crimson"),
            (new, "AFTER (FAST-LIVO2 FE, RMSE 0.10 m)", "royalblue")]):
        # (a) full top-down
        dens(axs[r,0], P[:,0], P[:,1], [[-10, 22], [-44, 7]], 0.06)
        axs[r,0].add_patch(plt.Rectangle((zx[0], zy[0]), zx[1]-zx[0], zy[1]-zy[0],
                           fill=False, edgecolor=col, linewidth=1.6))
        axs[r,0].set_title(f"{ttl}\ntop-down", fontsize=10, loc="left")
        # (b) zoom top-down
        m = (P[:,0]>zx[0]) & (P[:,0]<zx[1]) & (P[:,1]>zy[0]) & (P[:,1]<zy[1])
        dens(axs[r,1], P[m,0], P[m,1], [zx, zy], 0.02)
        axs[r,1].set_title("zoom: corridor walls", fontsize=10, loc="left")
        axs[r,1].plot([zx[0]+0.5, zx[0]+1.5], [zy[0]+0.8]*2, color=col, lw=3)
        axs[r,1].text(zx[0]+0.5, zy[0]+1.1, "1 m", color=col, fontsize=9)
        # (c) wall cross-section profile: histogram across x within the zoom band
        mm = m & (P[:,2] > 0.5) & (P[:,2] < 5.5)
        axs[r,2].hist(P[mm,0], bins=np.arange(zx[0], zx[1], 0.02), color=col, alpha=0.85)
        axs[r,2].set_title("wall cross-section (point count vs x)", fontsize=10, loc="left")
        axs[r,2].set_xlabel("x [m]"); axs[r,2].grid(alpha=0.3)
    fig.suptitle("CorriLoop: same corridor, before/after front-end swap — wall ghosting vs crisp walls",
                 fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(f"{OUT}/fig2_corri_wall_doubling.png", dpi=150)
    plt.close(fig)
    print("fig2 done", flush=True)

if "1" in sys.argv: fig1()
if "2" in sys.argv: fig2()
