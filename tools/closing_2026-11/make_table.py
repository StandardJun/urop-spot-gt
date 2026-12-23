#!/usr/bin/env python3
"""Aggregate indep_scores.json into a markdown table (median over runs per arm)."""
import os as _os  # [repo] data location: set UROP_ROOT to the lab data folder (contains data/, presentation/)
UROP_ROOT = _os.environ.get("UROP_ROOT", ".")
TOOLS_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import json, numpy as np
U = f"{UROP_ROOT}/presentation/closing_2026-11"; J = json.load(open(f"{U}/indep_scores.json"))
names = {"corri": "CorriLoop", "bicorr": "BiCorridor", "12f": "12F", "1213": "1213"}
arms = {"1_original": "① 원본", "2_fe_only": "② FE만", "3_fe_be": "③ FE+BE", "4_bundledFE_stdBE": "(참고) 번들 FE + 표준 BE", "5_bundledFE_stdBE_extrinsicEst": "(참고) 번들 FE + 표준 BE + extrinsic 추정", "6_fe_be_initfix_relax": "③′ 시작 위치 보정(완화 가드)", "6_fe_be_initfix_strict": "③″ 시작 위치 보정(표준 가드)"}
print("| 시퀀스 | arm | n | 지도→TLS 중앙값 [cm] | <30 cm [%] | TLS 벽 중 찾은 비율 [%] | 벽 오프셋 중앙값 / p90 [cm] | 벽 σ [cm] (TLS) | 바닥 오프셋 [cm] | APE vs GT [m] |"); print("|---|---|---|---|---|---|---|---|---|---|")
for k, nm in names.items():
    for a, an in arms.items():
        R = [v for t, v in J.items() if t.startswith(f"{k}|{a}|")]
        if not R: continue
        md = lambda f: float(np.median([r[f] for r in R])); rg = lambda f, s=1: f"{min(r[f] for r in R)*s:.1f}–{max(r[f] for r in R)*s:.1f}"
        ape = "—" if R[0]["ape"] is None else (f"{md('ape'):.2f} ({min(r['ape'] for r in R):.2f}–{max(r['ape'] for r in R):.2f})" if len(R) > 1 else f"{R[0]['ape']:.2f}")
        print(f"| {nm} | {an} | {len(R)} | {md('nn_med')*100:.1f} | {md('nn_in30')*100:.0f}" + (f" ({rg('nn_in30',100).replace('.0','')})" if len(R) > 1 else "") + f" | {md('wall_found')*100:.0f} | {md('wall_off_med')*100:.1f} / {md('wall_off_p90')*100:.1f} | {md('wall_sig_med')*100:.1f} ({md('wall_sig_tls')*100:.1f}) | {md('floor_off_med')*100:.1f} | {ape} |")
