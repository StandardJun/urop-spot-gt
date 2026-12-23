#!/usr/bin/env python3
"""Point every figure script at the 09-04 standard runs (FAST-LIVO2 FE + loop ON + guards), then the caller regenerates."""
import os as _os  # [repo] data location: set UROP_ROOT to the lab data folder (contains data/, presentation/)
UROP_ROOT = _os.environ.get("UROP_ROOT", ".")
TOOLS_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import re, pathlib
T = pathlib.Path(_os.path.join(TOOLS_DIR, "meeting_0904"))
R = "{D}/results/paloc_ros2"
subs = {
 "fig_map_compare.py": [('f"{BASE}/paloc_ros2/r2paloc_bicorr_rep2/BiCorridor/global_pcd_lidar.pcd"', 'f"{BASE}/paloc_ros2/r2std_bicorr_rep1/BiCorridor/global_pcd_lidar.pcd"')],
 "fig2_wall_evidence.py": [('f"{BASE}/paloc_ros2/r2paloc_corri_rep1/CorriLoop/global_pcd_lidar.pcd"', 'f"{BASE}/paloc_ros2/r2std_corri_rep1/CorriLoop/global_pcd_lidar.pcd"')],
 "fig3_traj.py": [('new=f"{D}/results/paloc_ros2/r2paloc_bicorr_rep2/BiCorridor/optimized_poses_tum.txt"', 'new=f"{D}/results/paloc_ros2/r2std_bicorr_rep1/BiCorridor/optimized_poses_tum.txt"'),
                  ('new=f"{D}/results/paloc_ros2/r2paloc_corri_rep1/CorriLoop/optimized_poses_tum.txt"', 'new=f"{D}/results/paloc_ros2/r2std_corri_rep1/CorriLoop/optimized_poses_tum.txt"')],
 "anim_traj.py": [('new=f"{D}/results/paloc_ros2/r2paloc_bicorr_rep2/BiCorridor/optimized_poses_tum.txt"', 'new=f"{D}/results/paloc_ros2/r2std_bicorr_rep1/BiCorridor/optimized_poses_tum.txt"'),
                  ('new=f"{D}/results/paloc_ros2/r2paloc_corri_rep1/CorriLoop/optimized_poses_tum.txt"', 'new=f"{D}/results/paloc_ros2/r2std_corri_rep1/CorriLoop/optimized_poses_tum.txt"')],
 "fig7_anim_urop.py": [('run=f"{D}/results/paloc_ros2/r2paloc_12f_yaw180_s15/12th_floor"', 'run=f"{D}/results/paloc_ros2/r2std_12f_rep1/12th_floor"'),
                       ('run=f"{D}/results/paloc_ros2/r2paloc_1213_yaw180/1213th_floor"', 'run=f"{D}/results/paloc_ros2/r2std_1213_rep1/1213th_floor"')],
 "fig10_urop_wall_profile.py": [('RUNS = {"12f": f"{D}/results/paloc_ros2/r2paloc_12f_yaw180_s15/12th_floor",', 'RUNS = {"12f": f"{D}/results/paloc_ros2/r2std_12f_rep1/12th_floor",'),
                                ('"1213": f"{D}/results/paloc_ros2/r2paloc_1213_yaw180/1213th_floor"}', '"1213": f"{D}/results/paloc_ros2/r2std_1213_rep1/1213th_floor"}')],
 "score_ablation.py": [('f"{D}/results/paloc_bicorridor_oldfe_patched/rep1/BiCorridor"', 'f"{D}/results/paloc_bicorridor_oldfe_loopstd/rep1/BiCorridor"'),
                       ('f"{D}/results/paloc_ros2/r2paloc_bicorr_rep2/BiCorridor"', 'f"{D}/results/paloc_ros2/r2std_bicorr_rep1/BiCorridor"'),
                       ('f"{D}/results/paloc_corriloop_oldfe_patched/rep1/CorriLoop"', 'f"{D}/results/paloc_corriloop_oldfe_loopstd/rep1/CorriLoop"'),
                       ('f"{D}/results/paloc_ros2/r2paloc_corri_rep1/CorriLoop"', 'f"{D}/results/paloc_ros2/r2std_corri_rep1/CorriLoop"')],
 "fig9_false_loops.py": [('f"{D}/results/paloc_extfe/bicorr_LZonly_rep1"', 'f"{D}/results/paloc_extfe/bicorr_LZonly_rep1"')],  # guarded example stays (ROS1 run, same config)
}
for fn, pairs in subs.items():
    p = T / fn; s = p.read_text(); n = 0
    for a, b in pairs:
        if a in s: s = s.replace(a, b); n += 1
        else: print(f"  [warn] {fn}: pattern not found: {a[:60]}...")
    p.write_text(s); print(f"{fn}: {n}/{len(pairs)} paths switched")
