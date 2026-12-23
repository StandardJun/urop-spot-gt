#!/usr/bin/env python3
"""PALoc (ROS2 port) patch: degeneracy-aware chi-square gate for the map factor (extends PALoc's degeneracy-aware map factor).
Instead of fixed thresholds (dz/dxy/drot), the ICP correction is decomposed along the eigenvectors of the ICP Hessian J^T J:
  * components along degenerate directions (eigenvalue small) are DROPPED (odometry kept there),
  * the remaining components are tested with a Mahalanobis (chi-square) test using the Hessian scaled by mapCovScale
    (the measured over-confidence factor of PALoc's covariance, ~25 from 3-sigma/NEES on GT sequences),
  * the factor covariance handed to GTSAM is the scaled inverse Hessian with large variance added along dropped directions.
Params (pgo/): mapGateChi2 (0 = off, else chi2 threshold, e.g. 16.8 for 6 dof @99%), mapCovScale (k, default 25),
mapDegenRatio (eigenvalue ratio below which a direction is degenerate, default 0.1), mapDegenInflate (variance added, default 100 m^2 / rad^2)."""
import re
import sys
root = (sys.argv[1].rstrip("/") + "/") if len(sys.argv) > 1 else "/root/ros2_ws/src/paloc_ros2/"  # usage: patch_paloc_degen_gate.py <paloc_ros2 dir>
h = open(root + "include/base_type.hpp").read()
if "mapGateChi2" not in h:
    h = h.replace("extern double icpAcceptFitness;", "extern double icpAcceptFitness;\nextern double mapGateChi2;    // [degen gate] 0 = off; else chi2 threshold on projected ICP correction\nextern double mapCovScale;    // [degen gate] covariance over-confidence scale k\nextern double mapDegenRatio;  // [degen gate] eigenvalue ratio (to max) below which a direction is degenerate\nextern double mapDegenInflate; // [degen gate] variance added along dropped directions")
    open(root + "include/base_type.hpp", "w").write(h)
c = open(root + "src/base_type.cpp").read()
if "mapGateChi2" not in c:
    c = c.replace("double icpAcceptFitness;", "double icpAcceptFitness;\ndouble mapGateChi2;\ndouble mapCovScale;\ndouble mapDegenRatio;\ndouble mapDegenInflate;", 1)
    c = c.replace('    nh.param<double>("pgo/icpAcceptFitness", icpAcceptFitness, 0.0);', '    nh.param<double>("pgo/icpAcceptFitness", icpAcceptFitness, 0.0);\n    nh.param<double>("pgo/mapGateChi2", mapGateChi2, 0.0);\n    nh.param<double>("pgo/mapCovScale", mapCovScale, 25.0);\n    nh.param<double>("pgo/mapDegenRatio", mapDegenRatio, 0.1);\n    nh.param<double>("pgo/mapDegenInflate", mapDegenInflate, 100.0);', 1)
    open(root + "src/base_type.cpp", "w").write(c)
# paloc.h: expose the last Hessian
ph = open(root + "include/paloc.h").read()
if "lastMapHessian" not in ph:
    ph = ph.replace("    Eigen::Vector3d eigen_values_ratio_xyz{0, 0, 0};", "    Eigen::Vector3d eigen_values_ratio_xyz{0, 0, 0};\n    Eigen::Matrix<float, 6, 6> lastMapHessian = Eigen::Matrix<float, 6, 6>::Zero();  // [degen gate] J^T J of the last map ICP (order: yaw, roll, pitch, z, x, y)", 1)
    open(root + "include/paloc.h", "w").write(ph)
p = open(root + "src/paloc.cpp").read()
if "DEGEN GATE" not in p:
    # 1) store Hessian at iteration 0 of the map ICP (the block that computes matE/matV)
    p = p.replace("        if (iterCount == 0) {\n            Eigen::SelfAdjointEigenSolver<Eigen::Matrix<float, 6, 6>> esolver(matAtA);", "        if (iterCount == 0) {\n            lastMapHessian = matAtA;  // [degen gate]\n            Eigen::SelfAdjointEigenSolver<Eigen::Matrix<float, 6, 6>> esolver(matAtA);", 1)
    # 2) replace the fixed jump guard + factor construction
    old_start = p.index("    if (isOptimzed) {\n        double jdx = predict_pose6d.x - pre_icp_pose.x")
    old_end = p.index("    /** Important: you must make sure the icp result is correct, or the grpah will crashed */", old_start)
    new_guard = '''    // [degen gate] noise model built here so that the chi2 branch can override it
    Eigen::Matrix<double, 6, 6> map_factor_cov = icp_cov.matrix().cast<double>();
    if (isOptimzed && mapGateChi2 > 0.0) {
        // ---- DEGEN GATE: decompose the ICP correction along the Hessian eigenvectors ----
        Eigen::Matrix3d Rpre = Pose6D2Matrix(pre_icp_pose).block<3, 3>(0, 0);
        Eigen::Matrix3d Rpost = Pose6D2Matrix(predict_pose6d).block<3, 3>(0, 0);
        Eigen::Vector3d dt_xyz(predict_pose6d.x - pre_icp_pose.x, predict_pose6d.y - pre_icp_pose.y, predict_pose6d.z - pre_icp_pose.z);
        Eigen::AngleAxisd dR(Rpost * Rpre.transpose()); Eigen::Vector3d dr_xyz = dR.axis() * dR.angle();   // world-frame rotation vector (x,y,z)
        // Hessian blocks in matA order: rot [yaw(z), roll(x), pitch(y)], trans [z, x, y]  -> permute to (x,y,z)
        Eigen::Matrix<double, 6, 6> H = lastMapHessian.cast<double>();
        Eigen::Matrix3d Hr_zxy = H.block<3, 3>(0, 0), Ht_zxy = H.block<3, 3>(3, 3);
        Eigen::Matrix3d P; P << 0, 1, 0,  0, 0, 1,  1, 0, 0;   // (x,y,z) = P * (z,x,y)
        Eigen::Matrix3d Hr = P * Hr_zxy * P.transpose(), Ht = P * Ht_zxy * P.transpose();
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> er(Hr), et(Ht);
        double chi2 = 0.0; int kept = 0; Eigen::Vector3d dt_keep = Eigen::Vector3d::Zero(), dr_keep = Eigen::Vector3d::Zero();
        Eigen::Matrix3d cov_t = Eigen::Matrix3d::Zero(), cov_r = Eigen::Matrix3d::Zero();
        for (int i = 0; i < 3; ++i) {
            double lt = et.eigenvalues()(i), lr = er.eigenvalues()(i);
            Eigen::Vector3d vt = et.eigenvectors().col(i), vr = er.eigenvectors().col(i);
            bool degen_t = lt < mapDegenRatio * et.eigenvalues().maxCoeff() || lt < 100.0;
            bool degen_r = lr < mapDegenRatio * er.eigenvalues().maxCoeff() || lr < 100.0;
            double ct = vt.dot(dt_xyz), cr = vr.dot(dr_xyz);
            if (!degen_t) { dt_keep += ct * vt; chi2 += ct * ct * lt / mapCovScale; kept++; cov_t += vt * vt.transpose() * (mapCovScale / lt); }
            else          { cov_t += vt * vt.transpose() * (mapCovScale / std::max(lt, 1e-3) + mapDegenInflate); }
            if (!degen_r) { dr_keep += cr * vr; chi2 += cr * cr * lr / mapCovScale; kept++; cov_r += vr * vr.transpose() * (mapCovScale / lr); }
            else          { cov_r += vr * vr.transpose() * (mapCovScale / std::max(lr, 1e-3) + mapDegenInflate); }
        }
        if (kept == 0 || chi2 > mapGateChi2) {
            keyMeasures.at(curr_node_idx).global_pose.valid = false;
            std::cout << BOLDYELLOW << "DEGEN GATE REJECT node " << curr_node_idx << " chi2 " << chi2 << " kept " << kept
                      << " |dt| " << dt_xyz.norm() << " |dr| " << dr_xyz.norm() << std::endl;
            return;
        }
        // rebuild the factor pose = prediction + kept components only
        Eigen::Matrix3d Rk = Eigen::AngleAxisd(dr_keep.norm(), dr_keep.norm() > 1e-9 ? dr_keep.normalized() : Eigen::Vector3d::UnitZ()).toRotationMatrix() * Rpre;
        Eigen::Matrix4d Tk = Eigen::Matrix4d::Identity(); Tk.block<3, 3>(0, 0) = Rk;
        Tk(0, 3) = pre_icp_pose.x + dt_keep(0); Tk(1, 3) = pre_icp_pose.y + dt_keep(1); Tk(2, 3) = pre_icp_pose.z + dt_keep(2);
        predict_pose6d = Matrix2Pose6D(Tk);
        map_factor_cov.setZero(); map_factor_cov.block<3, 3>(0, 0) = cov_r; map_factor_cov.block<3, 3>(3, 3) = cov_t;   // gtsam order: rot(x,y,z), trans(x,y,z)
        std::cout << BOLDGREEN << "DEGEN GATE ACCEPT node " << curr_node_idx << " chi2 " << chi2 << " kept " << kept
                  << " dropped_t " << (dt_xyz - dt_keep).norm() << " dropped_r " << (dr_xyz - dr_keep).norm() << std::endl;
    } else if (isOptimzed) {
        double jdx = predict_pose6d.x - pre_icp_pose.x, jdy = predict_pose6d.y - pre_icp_pose.y;
        double jdz = std::fabs(predict_pose6d.z - pre_icp_pose.z);
        double jdxy = std::sqrt(jdx * jdx + jdy * jdy);
        Eigen::Matrix3d Rpre = Pose6D2Matrix(pre_icp_pose).block<3, 3>(0, 0);
        Eigen::Matrix3d Rpost = Pose6D2Matrix(predict_pose6d).block<3, 3>(0, 0);
        double jrot = Eigen::AngleAxisd(Rpre.transpose() * Rpost).angle();
        if (jdz > mapJumpZMax || jdxy > mapJumpXYMax || jrot > mapJumpRotMax) {
            keyMeasures.at(curr_node_idx).global_pose.valid = false;
            std::cout << BOLDYELLOW << "MAP FACTOR JUMP REJECT node " << curr_node_idx
                      << " dz " << jdz << " dxy " << jdxy << " drot " << jrot << std::endl;
            return;
        }
    }

'''
    p = p[:old_start] + new_guard + p[old_end:]
    # 3) use map_factor_cov for the factor noise (first occurrence after the guard)
    i = p.index("    /** Important: you must make sure the icp result is correct, or the grpah will crashed */", old_start)
    j = p.index("priorMapPoseGaussianNoise = noiseModel::Gaussian::Covariance(icp_cov.matrix().cast<double>());", i)
    p = p[:j] + "priorMapPoseGaussianNoise = noiseModel::Gaussian::Covariance(map_factor_cov);" + p[j + len("priorMapPoseGaussianNoise = noiseModel::Gaussian::Covariance(icp_cov.matrix().cast<double>());"):]
    open(root + "src/paloc.cpp", "w").write(p)
print("patched:", "DEGEN GATE" in open(root + "src/paloc.cpp").read(), "mapGateChi2" in open(root + "src/base_type.cpp").read())
