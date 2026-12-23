#!/usr/bin/env python3
"""FAST-LIVO2-ROS2 patch v5: optionally exclude floor points from the visual sparse map (env LIVO_EXCLUDE_FLOOR=1).
Reason: glossy corridor floors reflect ceiling lights; the reflection texture lives at a virtual depth, not the LiDAR
floor depth, so direct photometric alignment on those patches biases translation (12F collapse at t>=40 s)."""
root = "/root/ros2_ws/src/FAST-LIVO2-ROS2/"
p = root + "src/vio.cpp"; s = open(p).read()
if "LIVO_EXCLUDE_FLOOR" not in s:
    helper = '''
// [patch v5] floor exclusion for the visual map (glossy-floor reflections have wrong depth for direct alignment)
static bool livo_exclude_floor_enabled() { static int v = -1; if (v < 0) { const char *e = getenv("LIVO_EXCLUDE_FLOOR"); v = (e && e[0] == '1') ? 1 : 0; printf("[ VIO ] floor exclusion: %s\\n", v ? "ON" : "off"); } return v == 1; }
static inline bool livo_is_floor_point(const V3D &pt_w, const V3D &normal_w, const V3D &cam_pos_w)
{ return std::fabs(normal_w[2]) > 0.85 && pt_w[2] < cam_pos_w[2] - 0.3; }
'''
    s = s.replace("void VIOManager::generateVisualMapPoints(cv::Mat img, vector<pointWithVar> &pg)\n{", helper + "\nvoid VIOManager::generateVisualMapPoints(cv::Mat img, vector<pointWithVar> &pg)\n{", 1)
    s = s.replace('''    if (pg[i].normal == V3D(0, 0, 0)) continue;

    V3D pt = pg[i].point_w;
    V2D pc(new_frame_->w2c(pt));
''', '''    if (pg[i].normal == V3D(0, 0, 0)) continue;

    V3D pt = pg[i].point_w;
    if (livo_exclude_floor_enabled() && livo_is_floor_point(pt, pg[i].normal, new_frame_->pos())) continue;
    V2D pc(new_frame_->w2c(pt));
''', 1)
    s = s.replace('''    V3D pt = visual_submap->add_from_voxel_map[j].point_w;
    V2D pc(new_frame_->w2c(pt));
''', '''    V3D pt = visual_submap->add_from_voxel_map[j].point_w;
    if (livo_exclude_floor_enabled() && livo_is_floor_point(pt, visual_submap->add_from_voxel_map[j].normal, new_frame_->pos())) continue;
    V2D pc(new_frame_->w2c(pt));
''', 1)
    open(p, "w").write(s)
print("patched:", s.count("livo_is_floor_point("))
