# patches/

Changes to third-party code. **Files here follow the license of the upstream project they modify**, not the MIT
license of the rest of this repository.

| Folder | Upstream | Upstream license | What is here |
|---|---|---|---|
| `paloc_ros1/` | [JokerJohn/PALoc](https://github.com/JokerJohn/PALoc) @ `6dc6722` | MIT (declared in the upstream README badge; the repository has no LICENSE file) | `paloc_ros1.diff`: map-factor jump gate, local-map z-crop, minimum local-map size, `refineInitialPose` switch, relaxed ICP acceptance params, launch paths changed to container paths |
| `paloc_ros2/` | PALoc (as above) | MIT (as above) | `gen_paloc_ros2.py` + `static/` (ROS1→ROS2 Humble converter and `ros1_compat.hpp` shim, CMake, package.xml), `paloc_ros2_post_generation.diff` (hand edits made after generation), `patch_paloc_degen_gate.py` (degeneracy-aware χ² gate prototype, off by default), `ros1_to_ros2_params.py` |
| `fast_livo2_ros2/` | [VIS4ROB-lab/FAST-LIVO2-ROS2](https://github.com/VIS4ROB-lab/FAST-LIVO2-ROS2) (port of [hku-mars/FAST-LIVO2](https://github.com/hku-mars/FAST-LIVO2)) | **GPL-2.0** | Python scripts that patch the cloned source inside the container: body-frame scan topic + LiDAR-end stamp (`patch_body.py`, `patch_v2.py`), ESIKF covariance into the odometry message (`patch_v3.py`, order fixed by `patch_v4.py`), optional floor-patch exclusion for the visual map (`patch_v5_floor.py`, env `LIVO_EXCLUDE_FLOOR=1`, not used in the official runs) |
| `btc/` | [hku-mars/btc_descriptor](https://github.com/hku-mars/btc_descriptor) @ `742af15` | none stated upstream | `btc_ceres114.diff` (one line: `Manifold` → `LocalParameterization` for Ceres 1.14), `offline/` (offline replay driver `btc_offline.cpp` written for this project; it links against upstream `btc.cpp`) |

`docker/livo2_ros2/patch_{body,v2,v3}.py` are copies of the same FAST-LIVO2 patches (the Dockerfile `COPY`s them) and are GPL-2.0 as well.

## Build order for the PALoc ROS2 port

```bash
git clone https://github.com/JokerJohn/PALoc && cd PALoc && git checkout 6dc6722
git apply ../urop-spot-gt/patches/paloc_ros1/paloc_ros1.diff
python3 ../urop-spot-gt/patches/paloc_ros2/gen_paloc_ros2.py paloc ~/ros2_ws/src/paloc_ros2
cd ~/ros2_ws/src && patch -p1 < .../patches/paloc_ros2/paloc_ros2_post_generation.diff
```

The post-generation diff adds the BTC loop-file hook (`pgo.btcLoopFile`, `btcMinScore`, `btcUseGates`, `btcMaxCorr`;
empty = original behaviour) and the χ² gate prototype (`pgo.mapGateChi2`, 0 = off). It also hard-codes the local-map
z-crop to ±2.5 m in the ROS2 tree (the ROS1 diff exposes it as `pgo/localMapZCrop`, default 2.5); this is the state
the official ROS2 runs were built from.
