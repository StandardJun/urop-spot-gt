// Offline BTC loop detection replay (UROP closing, 2026-12-01).
// Usage: btc_offline <config.yaml> <submap_dir> <num_submaps> <out.csv>
// Submaps are float32 [x y z i] .bin files already expressed in the odometry world frame (as BTC expects).
#include <fstream>
#include <iomanip>
#include <iostream>
#include "include/btc.h"

int main(int argc, char **argv) {
  if (argc < 5) { std::cerr << "usage: btc_offline cfg dir N out.csv\n"; return 1; }
  ConfigSetting cfg; std::string cfg_path = argv[1]; load_config_setting(cfg_path, cfg);
  std::string dir = argv[2]; int N = std::atoi(argv[3]);
  std::ofstream out(argv[4]);
  out << "id,n_pts,n_btc,match,score,r00,r01,r02,r10,r11,r12,r20,r21,r22,tx,ty,tz,t_desc_ms,t_query_ms\n" << std::setprecision(9);
  BtcDescManager mgr(cfg); mgr.print_debug_info_ = (std::getenv("BTC_DEBUG") != nullptr);  // BTC_DEBUG=1: per-candidate votes/scores (2026-12-07)
  for (int i = 0; i < N; ++i) {
    std::stringstream ss; ss << dir << "/" << std::setfill('0') << std::setw(6) << i << ".bin";
    std::ifstream f(ss.str(), std::ios::binary); if (!f) { std::cerr << "missing " << ss.str() << "\n"; break; }
    f.seekg(0, std::ios::end); size_t n = f.tellg() / (4 * sizeof(float)); f.seekg(0);
    std::vector<float> buf(n * 4); f.read((char *)buf.data(), buf.size() * sizeof(float));
    pcl::PointCloud<pcl::PointXYZI>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZI>()); cloud->resize(n);
    for (size_t k = 0; k < n; ++k) { auto &p = cloud->points[k]; p.x = buf[4*k]; p.y = buf[4*k+1]; p.z = buf[4*k+2]; p.intensity = buf[4*k+3]; }
    auto t0 = std::chrono::high_resolution_clock::now();
    std::vector<BTC> btcs; mgr.GenerateBtcDescs(cloud, i, btcs);
    auto t1 = std::chrono::high_resolution_clock::now();
    std::pair<int, double> res(-1, 0); std::pair<Eigen::Vector3d, Eigen::Matrix3d> T; T.first.setZero(); T.second.setIdentity();
    std::vector<std::pair<BTC, BTC>> pairs;
    if (mgr.print_debug_info_) std::cout << "[Query] id:" << i << std::endl;
    if (i > cfg.skip_near_num_ && !btcs.empty()) mgr.SearchLoop(btcs, res, T, pairs);
    auto t2 = std::chrono::high_resolution_clock::now();
    mgr.AddBtcDescs(btcs);
    down_sampling_voxel(*cloud, 0.5); mgr.key_cloud_vec_.push_back(cloud);
    out << i << "," << n << "," << btcs.size() << "," << res.first << "," << res.second;
    for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) out << "," << T.second(a, b);
    for (int a = 0; a < 3; ++a) out << "," << T.first[a];
    out << "," << std::chrono::duration<double, std::milli>(t1 - t0).count() << "," << std::chrono::duration<double, std::milli>(t2 - t1).count() << "\n" << std::flush;
  }
  return 0;
}
