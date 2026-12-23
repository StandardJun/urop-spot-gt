# Per-sensor ground truth for a legged robot, from a TLS prior map (PALoc-based)

**Getting map-anchored reference trajectories for a Boston Dynamics Spot (LiDAR / IMU / camera / radar) in multi-floor indoor corridors: PALoc with a FAST-LIVO2 front-end, three back-end guards, and validation that does not rely on trajectory GT.**

[한국어 README](README.ko.md)

UROP (Undergraduate Research Opportunities Program) · SNU RPM Lab · Jun–Dec 2026
Advisor: Prof. Ayoung Kim · Mentor: Wooseong Yang

<p align="center">
  <img src="docs/figs/hero.png" width="900" alt="System overview: TLS prior map + FAST-LIVO2 odometry into the PALoc factor graph; purple boxes are the parts changed in this work"/>
</p>

> **Conditions — read before the numbers**
> - **Sensor mode.** The 2025 GaRLILEO sequences (CorriLoop, BiCorridor) have no camera topic, so FAST-LIVO2 ran in **LIO mode** (LiDAR + IMU). The 2026 sequences (12F, 1213) ran **camera ON** (exposure estimation off, outlier threshold 100).
> - **GT is circular for 2025.** The 2025 GT was produced by the dataset authors with PALoc + FAST-LIO2, i.e. the same family of method. APE against it is a reference, not an upper bound on our error.
> - **No GT for 2026.** 12F and 1213 are checked only against the TLS prior map and against radar Doppler ego-speed.
> - **Runs per condition.** 5 for the 2025 sequences, 1 for the 2026 sequences.
> - **Sequence-specific workarounds** are in the 2026 results: initial-pose levelling on 12F, loop-ICP fitness threshold 0.15 on 1213.
> - **Not verified:** absolute accuracy on 2026, live (real-time) operation, outdoor scenes.
> - **Correction.** A September claim that the 1213 front-end "over-travels ~10 % in the first corridor" was wrong. The cause was a ~2.5 m error in PALoc's start position along the corridor (see [Radar cross-check](#radar-cross-check-and-the-1213-start-position)).

## Goal

The lab needs per-sensor ground-truth trajectories for navigation datasets recorded with a Spot robot. The approach is PALoc ([JokerJohn/PALoc](https://github.com/JokerJohn/PALoc)): odometry plus scan-to-map ICP against a terrestrial laser scan (TLS) of the building, fused in a GTSAM factor graph. Out of the box it failed on our data: crashes, multi-metre drift in corridors, and floor "re-snaps" on stairs. This repository holds what was changed and how the result was checked.

## What was done

<p align="center">
  <img src="docs/figs/pipeline_detail.png" width="900" alt="Detailed pipeline: front-end FAST-LIVO2 with adapter, back-end PALoc factor graph with z-crop, loop guard and outlier gate"/>
</p>

1. **Root cause of the crashes: NaN points.** FAST-LIVO2, PALoc and R3LIVE all failed on the same bags. Inspecting the bags offline showed that Ouster no-return points were stored as NaN, not zero. NaN slips through the blind-range filter (comparisons with NaN are always false) and collapses voxel downsampling (10,668 → 288 points per scan). Rewriting NaN to zero (`_clean.bag`) took FAST-LIVO2 from a 25 km blow-up to 0.25 m and PALoc from 4/5 runs crashing to none. It also showed that an earlier tuned LiDAR time offset (−0.08 s) was fitted to the failure; the value measured independently (gyro vs. LiDAR rotation) is 0.
2. **Front-end swap: bundled FAST-LIO2 → FAST-LIVO2.** Three candidates (FAST-LIO2, R3LIVE, FAST-LIVO2) were run under identical conditions; only FAST-LIVO2 reproduced the +4.2 m stair transition consistently. Plugging it into PALoc needed an adapter for four input conventions (body-frame scan, LiDAR-end timestamps, filled-in covariance, covariance block order; [`patches/fast_livo2_ros2/`](patches/fast_livo2_ros2/)). Input odometry error vs. GT dropped from 2.0 → 0.17 m (CorriLoop) and 2.35 → 0.20 m (BiCorridor), LIO mode.
3. **PALoc ROS2 (Humble) port.** The ROS layer was replaced by a compatibility shim (`ros1_compat.hpp`) and a mechanical source converter (`gen_paloc_ros2.py`); the GTSAM / PCL / Open3D core was not edited by the converter. The port gives trajectories identical to the ROS1 build on 12F / 1213 (0.0 cm difference) and lets the front-end and back-end share one ROS2 container.
4. **Back-end guards (three).**
   - *Local-map z-crop (±2.5 m)*: PALoc cropped the TLS local map in x/y only, so the identical floor below was a valid ICP target. Restricting it to the current floor took BiCorridor from 15.8 m to 0.29 m APE by itself. 2.5 m comes from the 4.2 m floor height.
   - *Loop height gate (2 m)*: an existing PALoc check whose default (10 m) let 12F↔13F loops through. With 2 m, accepted inter-floor loops on BiCorridor went 90 → 0.
   - *Map-factor jump gate*: reject a scan-to-map factor whose correction vs. the odometry prediction exceeds z 0.3 m / xy 1.5 m / 1.7°.
   These are magnitude thresholds. They are guards against known failure modes, not a probabilistic test, and they cannot separate a slide along a degenerate corridor axis from an outlier.
5. **Initial pose from the whole trajectory.** A single scan cannot tell a corridor pose from one shifted along the corridor or rotated 180°. The initial pose is now scored by laying the whole accumulated odometry cloud on the TLS map over an (along, lateral, yaw) grid. Both 2026 sequences then land fully on the map (12F map-factor acceptances 69 → 1140).
6. **Camera ON for 2026.** Switching the camera on with default settings made odometry ~10× worse (glossy floors reflecting ceiling lights, exposure estimation). With exposure estimation off and image point covariance / outlier threshold 100, 1213 front-end odometry error (vs. the TLS-anchored trajectory, t ≥ 45 s) went from 36.0 cm (LIO) to 16.8 cm; 12F stayed equivalent (12.5 vs 13.3 cm).
7. **Independent validation against the TLS map** — four sequences × three conditions, plus the GaRLILEO GT trajectory scored with the same ruler ([below](#results)).
8. **Radar Doppler cross-check**, which found and fixed the 1213 start-position error ([below](#radar-cross-check-and-the-1213-start-position)).
9. **BTC loop detection** (mentor's suggestion), evaluated offline and inside the PALoc graph ([below](#btc-loop-detection)).

## Results

The judge is the TLS map. Conditions: ① original PALoc (bundled FAST-LIO2 + original back-end), ② front-end swap only, ③ front-end swap + back-end guards.

| Sequence (mode, runs/arm) | Condition | TLS walls found | Median wall offset | Map → TLS < 30 cm | Reference: APE vs GT |
|---|---|---|---|---|---|
| CorriLoop (LIO, n=5) | ① / ② / ③ | 100 / 100 / 100 % | 9.3 / 3.1 / 3.0 cm | 90 / 94 / 94 % | 0.33 / 0.12 / 0.10 m |
| BiCorridor, stairs (LIO, n=5) | ① / ② / ③ | 49 / 54 / 100 % | 9.4 / 3.7 / 2.4 cm | 61 / 45 / 94 % | 3.42 / 15.4 / 0.11 m |
| 12F (camera ON, n=1) | ① / ② / ③ | 100 / 94 / 100 % | 2.4 / 10.9 / 1.8 cm | 95 / 69 / 94 % | no GT |
| 1213, stairs (camera ON, n=1) | ① / ② / ③ | 47 / 47 / 97 % | 3.3 / 3.7 / 2.3 cm | 94 / 84 / 95 % | no GT |

Medians over runs for n=5. 1213 ③ is the September official run (relaxed jump gate, loop fitness 0.15).

- ③ passes on all four sequences without using GT. ① and ② lose the floor on the stair sequences.
- ① also passes on 12F, so the original pipeline is not always worse.
- Scored with the same TLS ruler, the GaRLILEO GT trajectory is in the same class as ours (wall σ 2.3–2.4 cm vs 2.7–3.1 cm). "0.10 m vs GT" is the difference between two trajectories, not our error bound.
- The bundled FAST-LIO2 is also bad by TLS and radar. The cause was not found; online extrinsic estimation helps CorriLoop (1.01 → 0.49 m) but breaks BiCorridor. The dataset authors' FAST-LIO2 settings would be needed to reproduce their GT pipeline.

<p align="center">
  <img src="docs/figs/ablation_3arm_n5.png" width="900" alt="APE vs GT for each run, three conditions, CorriLoop and BiCorridor, LIO mode, n=5"/>
</p>
<p align="center"><sub>APE vs GaRLILEO GT, every run shown (LIO mode, n=5 per condition). The GT is PALoc-derived; read as reference.</sub></p>

<p align="center">
  <img src="docs/figs/tls_wall_overlay_4seq.png" width="900" alt="Accumulated map vs TLS wall profile, 4 sequences x 3 conditions"/>
</p>
<p align="center"><sub>Cross-corridor profile of our accumulated map (colour) over the TLS map (grey) for the same slice. One sheet on the TLS wall = aligned.</sub></p>

<p align="center">
  <img src="docs/figs/false_loops_interfloor.png" width="700" alt="BiCorridor: 90 false 12F-13F loops with the default gate, 0 with a 2 m gate"/>
</p>
<p align="center"><sub>BiCorridor, FAST-LIVO2 front-end (LIO): with PALoc's default 10 m loop gate, 90 loops tie 13F nodes to 12F nodes and the graph collapses; with 2 m, none.</sub></p>

### Radar cross-check and the 1213 start position

- Radar Doppler ego-speed agrees with trajectory speed within 1–2 % (forward-speed RMS difference 4–5 cm/s), so it works as an independent odometer.
- 1213 first corridor (0–40 s): the radar sides with the front-end odometry (ratio 0.98–0.99). The PALoc output travelled 17–18 % less during 20–40 s.
- TLS check: shifting the odometry trajectory rigidly by 2.5 m (no scale change) puts 86 % of scan points within 10 cm of the TLS; PALoc's own poses give 76 %.
- Cause: **PALoc's start position was ~2.5 m off along the corridor.** That is the degenerate direction, so scan-to-map ICP could not correct it until a cross-corridor pulled it in.
- Re-run with the corrected start (1 run): first-corridor PALoc / radar ratio 0.82–1.08 → 0.96–1.01; after 45 s the trajectory differs from the previous official run by a median 1 mm; and 1213 now **passes with the standard jump gate** (map → TLS 4.1 cm, 95.8 % within 30 cm), where in September it needed a relaxed gate.

<p align="center">
  <img src="docs/figs/radar_1213_first_corridor.png" width="900" alt="1213 first corridor: radar speed vs odometry vs PALoc; rigid slide test against TLS"/>
</p>
<p align="center"><img src="docs/figs/radar_vs_trajectories.png" width="900" alt="Trajectory / radar distance ratio per 10 s window, four sequences"/></p>

### BTC loop detection

[BTC](https://github.com/hku-mars/btc_descriptor) was tested as a replacement for PALoc's radius-search loop candidates (1 run per arm; BTC candidates precomputed from past submaps only, then re-verified by PALoc's loop ICP).

- Alone, BTC mostly returns wrong matches in this building: identical 12F / 13F layouts (102 inter-floor matches on each two-floor sequence) and symmetric corridors matched to the opposite side.
- Untuned BTC in the graph wrecks three of four trajectories (e.g. CorriLoop APE 16.1 m). Tuned BTC behind PALoc's distance / height gates still failed on CorriLoop: one wrong loop (5.3 m shift along a corridor) passed both gates and ICP.
- Adding a loop-correction limit (1.5 m, same as the map-factor gate) brings all four sequences back to the baseline level — **no sequence improved over the baseline**, since the prior-map factors already hold the trajectory. On 1213 it recovered 2 loops without the 0.15 fitness workaround (1 run, 2 loops; one of them asked for a 1.04 m correction and was not separately verified).

<p align="center"><img src="docs/figs/btc_arms_planview.png" width="800" alt="Four loop-detection arms on four sequences over the TLS map"/></p>

## Limitations

1. 12F / 1213 have no GT; validation is indirect (TLS + radar).
2. TLS-based metrics cannot see errors along the corridor axis. This is why the 1213 start-position error went unnoticed through September. 12F shows no sign of the same problem in the radar ratio.
3. The 1213 loop-fitness threshold 0.15 and the 12F initial-pose levelling are per-sequence adjustments.
4. PALoc's reported covariance is about 1/5 of the actual error. A global ×5 scale is the first-order fix; it was not applied.
5. Slow z wobble: true body-height variation ~0.5 cm, estimate ~1.2 cm.
6. Run-to-run spread of PALoc (BiCorridor, 5 runs: 0.10–0.19 m).
7. Why the bundled FAST-LIO2 performs badly is not explained.
8. Radar time offset and extrinsic are not precisely calibrated; there is no radar extrinsic for the 2025 rig.

Not done: a degeneracy-aware χ² map-factor gate (prototype in [`patches/paloc_ros2/patch_paloc_degen_gate.py`](patches/paloc_ros2/patch_paloc_degen_gate.py), off by default, not evaluated after the start-position fix), a radar velocity factor, a floor-plane / leg-kinematics height factor, outdoor tests.

## Repository layout

```
patches/
  paloc_ros1/        diff against upstream PALoc (guards, initial-pose option, ICP acceptance params)
  paloc_ros2/        ROS2 port generator + shim, post-generation edits (BTC loop-file hook, degeneracy-gate prototype)
  fast_livo2_ros2/   adapter patches applied to FAST-LIVO2-ROS2 inside the container
  btc/               one-line Ceres 1.14 fix + offline BTC replay driver
configs/
  fast_livo2/        front-end yaml used for the official runs (LIO for 2025, camera ON for 2026)
  paloc_ros2/        back-end yaml of the official runs (+ btc_arms/ for the BTC comparison)
  btc/               BTC configs (default indoor, tuned)
  scripts/           container run scripts (run_paloc_ros2.sh, chain_*.sh)
docker/              Dockerfiles: livo2_ros2 (FAST-LIVO2 + PALoc ROS2, Humble), paloc_ros1 (Noetic)
tools/
  closing_2026-11/   TLS independent scoring, GT-vs-ours, radar extraction / ego-speed / cross-check, start-slide test
  closing_2026-12/   BTC prep / evaluation / loop-file export / arm scoring
  briefing_2026-12/  briefing figures (ablation, BTC stages)
  meeting_0904/      September diagnostics: initial-pose search, wall σ, covariance consistency, z wobble, ablation scoring
  pipeline/          FE output → PALoc input bag merge, Ouster field-layout fixer
docs/figs/           figures used here
```

Official runs and their configs:

| Sequence | Front-end config | PALoc config |
|---|---|---|
| CorriLoop | `GARLILEO_LIO.yaml` | `corriloop_std.yaml` |
| BiCorridor | `GARLILEO_LIO.yaml` | `bicorridor_std.yaml` |
| 12F | `UROP_12F_LIVO_std.yaml` | `urop_12f_std_extlevel.yaml` |
| 1213 (Sept official / Nov recommended) | `UROP_1213_LIVO_std.yaml` | `urop_1213_std_relax_loopfit015.yaml` / `urop_1213_initfix_strict_loopfit015.yaml` |

## Reproducing

**The data is not included and is not public** (Spot bags, the TLS prior map, calibration and GaRLILEO GT belong to the lab / dataset authors). With access to it:

1. Build the `livo2_ros2` image (`docker/livo2_ros2/Dockerfile`), then run `install_paloc_deps.sh` inside (GTSAM 4.2a9, Open3D 0.17).
2. Build the PALoc ROS2 port: apply `patches/paloc_ros1/paloc_ros1.diff` to PALoc at commit `6dc6722`, run `python3 patches/paloc_ros2/gen_paloc_ros2.py <PALoc/paloc> <ros2_ws/src/paloc_ros2>`, apply `patches/paloc_ros2/paloc_ros2_post_generation.diff`, then `colcon build --packages-select paloc_ros2`. Apply `patches/fast_livo2_ros2/patch_v4.py` (covariance order fix) on top of the patches the Dockerfile applies.
3. Clean the bags (NaN → 0), run the front-end (`configs/scripts/run_ros2.sh`), merge its output with IMU into a PALoc input bag (`tools/pipeline/fe_to_ros2_input.py`), then run PALoc (`configs/scripts/run_paloc_ros2.sh <tag> <params.yaml> <bag>`). Container paths (`/root/data/...`) are hard-coded in the scripts and yaml.
4. Analysis scripts are plain Python (numpy, scipy, matplotlib, open3d, rosbags). Point them at the data folder with `UROP_ROOT=/path/to/UROP python3 tools/closing_2026-11/indep_score.py all`.

The scripts are research code written during the project: comments are partly in Korean, and some expect the exact folder layout of the lab data.

## Acknowledgements

- Prof. Ayoung Kim and mentor Wooseong Yang, SNU RPM Lab, for the project, the data and the feedback.
- The GaRLILEO dataset authors for the 2025 Spot sequences and GT.
- Upstream code: [PALoc](https://github.com/JokerJohn/PALoc) (X. Hu et al.), [FAST-LIVO2](https://github.com/hku-mars/FAST-LIVO2) and its [ROS2 port](https://github.com/VIS4ROB-lab/FAST-LIVO2-ROS2), [BTC](https://github.com/hku-mars/btc_descriptor), [GTSAM](https://github.com/borglab/gtsam), [Open3D](https://github.com/isl-org/Open3D).

## License

Own code and documentation: MIT ([LICENSE](LICENSE)). Files under `patches/` modify or derive from third-party code and follow the upstream licenses; see [`patches/README.md`](patches/README.md).
