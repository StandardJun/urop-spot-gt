#!/usr/bin/env python3
"""FIG11: PALoc reported covariance is overconfident. (a) CorriLoop rep1: actual position error vs reported 3σ over time,
(b) NEES histogram vs χ²(3) expectation, (c) per-run 3σ violation rate vs expected 0.3%."""
import os as _os  # [repo] data location: set UROP_ROOT to the lab data folder (contains data/, presentation/)
UROP_ROOT = _os.environ.get("UROP_ROOT", ".")
TOOLS_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as Rot
from scipy.stats import chi2
D = f"{UROP_ROOT}"; OUT = f"{D}/presentation/meeting_0904/figs"
C_ERR, C_SIG, C_EXP = "#d97706", "#2a78d6", "#7c3aed"
def associate(gt, est, max_dt=0.05):
    ti, tj = gt[:,0], est[:,0]; idx = np.searchsorted(ti, tj).clip(1, len(ti)-1)
    idx = np.where(np.abs(ti[idx-1]-tj) < np.abs(ti[idx]-tj), idx-1, idx); ok = np.abs(ti[idx]-tj) <= max_dt
    return gt[idx[ok]], est[ok]
def umeyama(src, dst):
    mu_s, mu_d = src.mean(0), dst.mean(0); H = (src-mu_s).T @ (dst-mu_d); Uu, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ Uu.T)); R = Vt.T @ np.diag([1,1,d]) @ Uu.T; return R, mu_d - R @ mu_s
def analyze(run, seq, gt):
    P = np.loadtxt(f"{D}/data/results/paloc_ros2/{run}/{seq}/pose_graph_3d_result.txt"); G = np.loadtxt(f"{D}/data/groundtruth/{gt}")
    est = np.column_stack([P[:,0], P[:,1:4]]); g, e = associate(G, est); ids = np.searchsorted(P[:,0], e[:,0])
    R, t = umeyama(e[:,1:4], g[:,1:4]); err_w = g[:,1:4] - (e[:,1:4] @ R.T + t)
    q = P[ids][:,4:8]; Rb = Rot.from_quat(np.column_stack([q[:,1],q[:,2],q[:,3],q[:,0]])).as_matrix()
    St = P[ids][:,8:44].reshape(-1,6,6)[:,3:6,3:6]; err_b = np.einsum("nji,nj->ni", R @ Rb, err_w)
    sig = np.sqrt(np.einsum("nii->ni", St)); nees = np.einsum("ni,nij,nj->n", err_b, np.linalg.inv(St), err_b)
    return dict(t=e[:,0]-e[0,0], err=np.linalg.norm(err_b, axis=1), sig3=3*np.sqrt(np.einsum("nii->n", St)), sig=sig, err_b=err_b, nees=nees,
                viol=100*np.mean(np.any(np.abs(err_b) > 3*sig, 1)), rmse=np.sqrt((err_w**2).sum(1).mean()))
RUNS = [("r2std_corri_rep1","CorriLoop","CorriLoop_gt.txt","CorriLoop rep1"),("r2std_corri_rep2","CorriLoop","CorriLoop_gt.txt","CorriLoop rep2"),
        ("r2std_bicorr_rep3","BiCorridor","BiCorridor_gt.txt","BiCorridor rep3"),("r2std_bicorr_rep4","BiCorridor","BiCorridor_gt.txt","BiCorridor rep4")]
res = {lab: analyze(r, s, g) for r, s, g, lab in RUNS}
fig = plt.figure(figsize=(14, 9)); gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1.15], width_ratios=[1.3, 1])
a = res["CorriLoop rep1"]
# (a1) lateral (body-y) error vs reported 3σ_y — the axis PALoc is most confident about
ax = fig.add_subplot(gs[0, :]); ey = np.abs(a["err_b"][:, 1]); s3 = 3 * a["sig"][:, 1]
ax.fill_between(a["t"], 0, s3, color=C_SIG, alpha=0.25, linewidth=0, label="reported 3σ (body-y, across-corridor)")
ax.plot(a["t"], s3, color=C_SIG, lw=1.1); ax.plot(a["t"], ey, color=C_ERR, lw=1.2, label="actual |error| body-y vs GT")
ax.set_yscale("log"); ax.set_ylim(2e-3, 1.0); ax.set_xlim(a["t"][0], a["t"][-1]); ax.grid(alpha=0.3, which="both"); ax.set_ylabel("[m] (log)", fontsize=9)
ax.set_title(f"(a) CorriLoop rep1 (new pipeline, RMSE {a['rmse']:.3f} m): across-corridor error vs the reported 3σ for that axis — outside 3σ on some axis for {a['viol']:.0f}% of poses (expected 0.3%)", fontsize=10, loc="left")
ax.legend(fontsize=8.5, loc="lower right", framealpha=0.9, ncol=2); ax.spines[["top","right"]].set_visible(False); ax.tick_params(labelbottom=False)
# (a2) NEES over time
ax = fig.add_subplot(gs[1, :], sharex=ax); ax.plot(a["t"], a["nees"], color=C_ERR, lw=1.0, label="NEES = eᵀΣ⁻¹e (3-D position)")
ax.axhline(11.34, color=C_EXP, lw=1.5, ls="--", label="χ²(3) 99% bound = 11.34: an honest Σ keeps 99% of poses below this line")
ax.set_yscale("log"); ax.set_ylim(0.05, 5e3); ax.grid(alpha=0.3, which="both"); ax.set_xlabel("time [s]", fontsize=9); ax.set_ylabel("NEES (log)", fontsize=9)
ax.set_title(f"(a′) normalized error over time: above the 99% bound for {100*np.mean(a['nees']>11.34):.0f}% of the run", fontsize=10, loc="left")
ax.legend(fontsize=8.5, loc="lower right", framealpha=0.9); ax.spines[["top","right"]].set_visible(False)
# (b) NEES distribution on log axis, expectation drawn as a sampled histogram with the same bins
ax = fig.add_subplot(gs[2, 0]); bins = np.logspace(-1.5, 3.5, 50); rng = np.random.default_rng(0)
samp = chi2.rvs(3, size=400000, random_state=rng); ax.hist(samp, bins=bins, weights=np.full(len(samp), 1/len(samp)), color=C_EXP, alpha=0.25, linewidth=0, label="expected if Σ honest: χ²(3), median 2.4")
for lab, col in (("CorriLoop rep1", C_ERR), ("BiCorridor rep3", "#b45309")):
    ax.hist(res[lab]["nees"], bins=bins, weights=np.full(len(res[lab]["nees"]), 1/len(res[lab]["nees"])), histtype="step", lw=1.7, color=col, label=f"measured — {lab} (median {np.median(res[lab]['nees']):.0f})")
ax.axvline(11.34, color=C_EXP, ls="--", lw=1.2); ax.set_xscale("log"); ax.set_xlabel("NEES (log)", fontsize=9); ax.set_ylabel("fraction of poses per bin", fontsize=9); ax.grid(alpha=0.3, which="both")
ax.set_title("(b) NEES distribution: 20–30× to the right of the honest expectation", fontsize=10, loc="left"); ax.legend(fontsize=8, loc="upper right"); ax.spines[["top","right"]].set_visible(False)
# (c) violation bars
ax = fig.add_subplot(gs[2, 1]); labs = list(res); v = [res[l]["viol"] for l in labs]; x = np.arange(len(labs))
ax.bar(x, v, 0.55, color=C_ERR, label="measured: poses outside 3σ on any axis")
ax.axhline(0.3, color=C_EXP, lw=1.6, ls="--", label="expected 0.3%")
for i, val in enumerate(v): ax.text(i, val + 2, f"{val:.0f}%", ha="center", fontsize=9)
ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=8.5); ax.set_ylim(0, 130); ax.set_yticks([0, 25, 50, 75, 100]); ax.set_ylabel("% of poses outside 3σ", fontsize=9); ax.grid(axis="y", alpha=0.3); ax.set_axisbelow(True)
ax.set_title("(c) all four standard runs: 82–91% outside 3σ", fontsize=10, loc="left"); ax.legend(fontsize=8.5, loc="upper center", ncol=2, framealpha=0.9); ax.spines[["top","right"]].set_visible(False)
fig.suptitle("PALoc's reported per-pose covariance is overconfident: σ ≈ 1–2 cm while the error ≈ 10 cm. Its direction is informative (σ grows in corridors), its magnitude is not.\n"
             "Checked on the 2025 GaRLILEO GT sequences (CorriLoop, BiCorridor), SE(3) alignment as in evo -a; tool: tools/cov_consistency.py", fontsize=10.5)
fig.tight_layout(rect=[0, 0, 1, 0.93]); fig.savefig(f"{OUT}/fig11_cov_overconfidence.png", dpi=150); print("saved fig11")
