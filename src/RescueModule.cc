#include "RescueModule.h"
#include <iostream>
#include <cmath>
#include <cstdlib>      // ← 新增:getenv, atof
#include <string>       // ← 新增
#include <algorithm>    // ← 新增:std::sort
#include <chrono>

RescueModule::RescueModule(LoFTRMatcher* matcher, const cv::Mat& K, const cv::Mat& D, bool input_is_undistorted)
    : matcher_(matcher), K_(K.clone()), D_(D.clone()),
      input_is_undistorted_(input_is_undistorted)
{
    if (K_.rows != 3 || K_.cols != 3) {
        throw std::runtime_error("RescueModule: K must be 3x3");
    }
    
    const char* refine_env = std::getenv("LOFTR_REFINE");
    use_refine_ = (refine_env != nullptr && std::string(refine_env) == "1");
    
    const char* conf_env = std::getenv("LOFTR_CONF_TH");
    if (conf_env != nullptr) {
        conf_threshold_ = (float)std::atof(conf_env);
        if (conf_threshold_ < 0.0f) conf_threshold_ = 0.0f;
        if (conf_threshold_ > 1.0f) conf_threshold_ = 1.0f;
    }
    
    if (use_refine_) {
        std::cout << "[RescueModule] REFINE 模式 ENABLED (conf_th=" 
                  << conf_threshold_ << ")" << std::endl;
    }
        const char* edge_env = std::getenv("LOFTR_EDGE");
    use_edge_ = (edge_env != nullptr && std::string(edge_env) == "1");
    
    const char* er = std::getenv("LOFTR_EDGE_R");
    if (er) { edge_search_r_ = (float)std::atof(er); 
              if (edge_search_r_ < 1.0f) edge_search_r_ = 1.0f;
              if (edge_search_r_ > 8.0f) edge_search_r_ = 8.0f; }
    
    const char* et = std::getenv("LOFTR_EDGE_TH");
    if (et) { edge_grad_th_ = (float)std::atof(et); }
    
    if (use_edge_) {
        std::cout << "[RescueModule] EDGE 吸附 ENABLED (r=" << edge_search_r_
                  << " grad_th=" << edge_grad_th_ << ")" << std::endl;
    }
    
    const char* ud_env = std::getenv("LOFTR_UNDIST");
    use_undist_ = (ud_env != nullptr && std::string(ud_env) == "1");
    if (use_undist_) {
        std::cout << "[RescueModule] UNDIST ENABLED, D = " << D_.t() << std::endl;
    }
}


void RescueModule::linkLoFTRToMapPoints(
    const std::vector<cv::Point2f>& loftr_anchor_kpts,
    const std::vector<cv::Point2f>& loftr_lost_kpts,
    const std::vector<cv::Point2f>& orb_anchor_kpts,
    const std::vector<cv::Point3f>& map_points_3d,
    std::vector<cv::Point3f>& out_object_points,
    std::vector<cv::Point2f>& out_image_points)
{
    out_object_points.clear();
    out_image_points.clear();
    
    // 用 OpenCV FLANN 加速最近鄰搜尋
    // 把 orb_anchor_kpts 變成 query-able 結構
    if (orb_anchor_kpts.empty()) return;
    
    cv::Mat orb_pts_mat(orb_anchor_kpts.size(), 2, CV_32F);
    for (size_t i = 0; i < orb_anchor_kpts.size(); i++) {
        orb_pts_mat.at<float>(i, 0) = orb_anchor_kpts[i].x;
        orb_pts_mat.at<float>(i, 1) = orb_anchor_kpts[i].y;
    }
    
    cv::flann::Index kdtree(orb_pts_mat, cv::flann::KDTreeIndexParams(1));
    
    // 對每個 LoFTR anchor 點,找最近的 ORB anchor 點
    cv::Mat query(1, 2, CV_32F);
    cv::Mat indices(1, 1, CV_32S);
    cv::Mat dists(1, 1, CV_32F);
    
    float threshold_sq = link_px_threshold_ * link_px_threshold_;
    
    for (size_t i = 0; i < loftr_anchor_kpts.size(); i++) {
        query.at<float>(0, 0) = loftr_anchor_kpts[i].x;
        query.at<float>(0, 1) = loftr_anchor_kpts[i].y;
        
        kdtree.knnSearch(query, indices, dists, 1, cv::flann::SearchParams(32));
        
        float dist_sq = dists.at<float>(0, 0);
        if (dist_sq < threshold_sq) {
            int orb_idx = indices.at<int>(0, 0);
            // 建立對應:這個 3D 點對應 lost 幀上的 LoFTR 2D
            out_object_points.push_back(map_points_3d[orb_idx]);
            out_image_points.push_back(loftr_lost_kpts[i]);
        }
    }
}


RescueModule::RescueResult RescueModule::rescue(
    const AnchorInfo& anchor, const cv::Mat& lost_image)
{
    RescueResult result;
    
    // ====== Step 1: LoFTR 配對 anchor 跟 lost ======
    auto match_result = matcher_->match(anchor.image, lost_image);
    result.n_loftr_matches = match_result.kpts0.size();
    // DEBUG:印出 LoFTR 配出的 anchor 端座標範圍
    if (!match_result.kpts0.empty()) {
        float xmin = 1e9, xmax = -1e9, ymin = 1e9, ymax = -1e9;
        for (const auto& p : match_result.kpts0) {
            if (p.x < xmin) xmin = p.x;
            if (p.x > xmax) xmax = p.x;
            if (p.y < ymin) ymin = p.y;
            if (p.y > ymax) ymax = p.y;
        }
        std::cout << "[Debug] LoFTR anchor 範圍: x=[" << xmin << "," << xmax 
                  << "] y=[" << ymin << "," << ymax << "]"
                  << " N=" << match_result.kpts0.size() << std::endl;
    }
    
    if (result.n_loftr_matches < min_inliers_) {
        std::cerr << "[RescueModule] LoFTR 配對太少: " 
                  << result.n_loftr_matches << std::endl;
        return result;
    }
    
    // ====== Step 2: 銜接 3D-2D ======
    std::vector<cv::Point3f> obj_pts;
    std::vector<cv::Point2f> img_pts;
    linkLoFTRToMapPoints(
        match_result.kpts0,           // LoFTR 的 anchor 2D
        match_result.kpts1,           // LoFTR 的 lost 2D
        anchor.orb_keypoints,         // ORB 的 anchor 2D
        anchor.map_points,            // 對應的 3D 世界座標
        obj_pts, img_pts
    );
    
    result.n_linked = obj_pts.size();
    result.link_rate = static_cast<float>(result.n_linked) / result.n_loftr_matches;
    
    if (result.n_linked < min_inliers_) {
        std::cerr << "[RescueModule] 銜接後的點太少: " 
                  << result.n_linked << std::endl;
        return result;
    }
    
    // ====== Step 3: PnP RANSAC ======
    cv::Mat dist_for_pnp = input_is_undistorted_ ? 
        cv::Mat::zeros(4, 1, CV_64F) : D_;

    cv::Mat rvec, tvec, inliers;
    bool pnp_ok = cv::solvePnPRansac(
        obj_pts, img_pts, K_, D_,
        rvec, tvec,
        false,                          // useExtrinsicGuess
        500,                            // iterations
        pnp_reproj_threshold_,          // reprojection error threshold (px)
        0.999,                          // confidence
        inliers,
        cv::SOLVEPNP_EPNP
    );
    
    if (!pnp_ok || inliers.rows < min_inliers_) {
        std::cerr << "[RescueModule] PnP 失敗或 inlier 不足: " 
                  << inliers.rows << std::endl;
        return result;
    }
    
    result.n_pnp_inliers = inliers.rows;
    result.pnp_inlier_rate = static_cast<float>(inliers.rows) / obj_pts.size();
    
    // ====== Step 4: 組裝 T_cw(camera-from-world)====== 
    // cv::solvePnP 的 rvec/tvec 直接是 world → camera 變換
    // 所以這就是 T_cw,符合 ORB-SLAM3 SetPose 期望的格式
    cv::Mat R;
    cv::Rodrigues(rvec, R);
    
    cv::Mat T_cw = cv::Mat::eye(4, 4, CV_64F);
    R.copyTo(T_cw(cv::Rect(0, 0, 3, 3)));
    tvec.copyTo(T_cw(cv::Rect(3, 0, 1, 3)));
    
    bool has_nan = false;
    for (int i = 0; i < 4 && !has_nan; i++) {
        for (int j = 0; j < 4 && !has_nan; j++) {
            if (!std::isfinite(T_cw.at<double>(i, j))) {
                has_nan = true;
            }
        }
    }
    if (has_nan) {
        std::cerr << "[RescueModule] PnP 結果含 NaN,放棄救援" << std::endl;
        result.success = false;
        return result;
    }

    result.T_world_lost = T_cw;  // 注意:這是 T_cw,不是 T_world_lost(命名要改但實質正確)
    result.success = true;
    
    return result;
}

float RescueModule::bilinearAt(const cv::Mat& m, float x, float y)
{
    if (x < 0 || y < 0 || x >= m.cols - 1 || y >= m.rows - 1) return 0.0f;
    int x0 = (int)x, y0 = (int)y;
    float ax = x - x0, ay = y - y0;
    float v00 = m.at<float>(y0,   x0);
    float v10 = m.at<float>(y0,   x0+1);
    float v01 = m.at<float>(y0+1, x0);
    float v11 = m.at<float>(y0+1, x0+1);
    return (1-ax)*(1-ay)*v00 + ax*(1-ay)*v10 + (1-ax)*ay*v01 + ax*ay*v11;
}

cv::Point2f RescueModule::snapToEdge(const cv::Mat& gx, const cv::Mat& gy,
                                     const cv::Mat& mag, cv::Point2f pt,
                                     cv::Point2f& out_dir) const
{
    out_dir = cv::Point2f(0.0f, 0.0f);
    
    int u = (int)std::round(pt.x);
    int v = (int)std::round(pt.y);
    if (u < 1 || v < 1 || u >= mag.cols-1 || v >= mag.rows-1) return pt;
    
    float m0 = mag.at<float>(v, u);
    if (m0 < edge_grad_th_) return pt;   // 梯度太弱,附近沒邊緣,不動
    
    // 梯度方向 = 垂直邊緣的方向
    float ggx = gx.at<float>(v, u);
    float ggy = gy.at<float>(v, u);
    float norm = std::sqrt(ggx*ggx + ggy*ggy);
    if (norm < 1e-6f) return pt;
    float nx = ggx / norm, ny = ggy / norm;
    out_dir = cv::Point2f(nx, ny);
    
    // 只沿梯度方向搜尋最強邊緣(subpixel)
    float best_m = m0;
    cv::Point2f best = pt;
    for (float t = -edge_search_r_; t <= edge_search_r_; t += 0.5f) {
        if (std::fabs(t) < 1e-6f) continue;
        float px = pt.x + nx * t;
        float py = pt.y + ny * t;
        float m = bilinearAt(mag, px, py);
        if (m > best_m) {
            best_m = m;
            best = cv::Point2f(px, py);
        }
    }
    return best;
}

RescueModule::RescueResult RescueModule::rescueRGBD(
    const AnchorInfoRGBD& anchor, 
    const cv::Mat& lost_image) 
{
    RescueResult result;
    result.success = false;
    
    // Step 1: LoFTR 配對
    auto ms = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
        return std::chrono::duration<float, std::milli>(b - a).count(); };
    auto T0 = std::chrono::steady_clock::now();
    auto match_result = matcher_->match(anchor.image, lost_image);
    auto T1 = std::chrono::steady_clock::now();
    result.t_loftr = ms(T0, T1);
    result.n_loftr_matches = match_result.kpts0.size();
    result.match_kpts1 = match_result.kpts1;          // ← 新增
    result.match_conf  = match_result.confidence;     // ← 新增
    if (!match_result.confidence.empty()) {
        std::vector<float> cvec = match_result.confidence;
        std::sort(cvec.begin(), cvec.end());
        size_t cn = cvec.size();
        std::cerr << "[CONF] n=" << cn
                  << " min=" << cvec[0]
                  << " p25=" << cvec[cn/4]
                  << " median=" << cvec[cn/2]
                  << " p75=" << cvec[cn*3/4]
                  << " max=" << cvec[cn-1] << std::endl;
    }
    
    if ((int)result.n_loftr_matches < min_inliers_) {
        std::cerr << "[RescueModule-RGBD] LoFTR 配對太少: " 
                  << result.n_loftr_matches << std::endl;
        return result;
    }
    
    // Step 2: 用 anchor depth 投影 LoFTR 對應點成 3D
    double fx = anchor.K.at<double>(0, 0);
    double fy = anchor.K.at<double>(1, 1);
    double cx = anchor.K.at<double>(0, 2);
    double cy = anchor.K.at<double>(1, 2);
    
    // T_world_anchor 是 4x4 CV_64F,拆成 R 跟 t
    cv::Mat R_wa_cv = anchor.T_world_anchor(cv::Rect(0, 0, 3, 3));
    cv::Mat t_wa_cv = anchor.T_world_anchor(cv::Rect(3, 0, 1, 3));
    
    // ===== 邊緣吸附:預先算兩張影像的梯度場 =====
    cv::Mat a_gx, a_gy, a_mag, l_gx, l_gy, l_mag;
    if (use_edge_) {
        cv::Mat a_blur, l_blur;
        cv::GaussianBlur(anchor.image, a_blur, cv::Size(3,3), 0);
        cv::GaussianBlur(lost_image,   l_blur, cv::Size(3,3), 0);
        cv::Sobel(a_blur, a_gx, CV_32F, 1, 0, 3);
        cv::Sobel(a_blur, a_gy, CV_32F, 0, 1, 3);
        cv::Sobel(l_blur, l_gx, CV_32F, 1, 0, 3);
        cv::Sobel(l_blur, l_gy, CV_32F, 0, 1, 3);
        cv::magnitude(a_gx, a_gy, a_mag);
        cv::magnitude(l_gx, l_gy, l_mag);
    }
    int n_snapped = 0, n_dir_reject = 0;
    double sum_shift = 0.0;

    bool do_undist = use_undist_ && !D_.empty() && cv::countNonZero(D_) > 0;
    auto undist = [&](const cv::Point2f& p) -> cv::Point2f {
        if (!do_undist) return p;
        std::vector<cv::Point2f> in{p}, out;
        cv::undistortPoints(in, out, anchor.K, D_, cv::noArray(), anchor.K);
        return out[0];
    };
    std::vector<cv::Point3f> pts3d_world;
    std::vector<cv::Point2f> pts2d_lost;

    int n_conf_filtered = 0;
    for (size_t i = 0; i < match_result.kpts0.size(); i++) {
        // confidence 篩選
        if (use_refine_ && i < match_result.confidence.size() 
            && match_result.confidence[i] < conf_threshold_) {
            n_conf_filtered++;
            continue;
        }

        cv::Point2f pa = match_result.kpts0[i];   // anchor 端
        cv::Point2f pl = match_result.kpts1[i];   // lost 端
        
        // ★ 邊緣吸附
        if (use_edge_) {
            cv::Point2f da, dl;
            cv::Point2f pa_new = snapToEdge(a_gx, a_gy, a_mag, pa, da);
            cv::Point2f pl_new = snapToEdge(l_gx, l_gy, l_mag, pl, dl);
            
            // 兩端都有吸附到邊緣才採用
            bool a_moved = (da.x != 0.0f || da.y != 0.0f);
            bool l_moved = (dl.x != 0.0f || dl.y != 0.0f);
            
            if (a_moved && l_moved) {
                // 梯度方向一致性檢查(同一條邊緣在兩幀方向應相近)
                float cosang = da.x*dl.x + da.y*dl.y;
                if (std::fabs(cosang) < edge_dir_tol_) {
                    n_dir_reject++;
                    continue;   // 方向差太多,可能吸到不同邊緣,丟棄
                }
                sum_shift += cv::norm(pa_new - pa) + cv::norm(pl_new - pl);
                n_snapped++;
                pa = pa_new;
                pl = pl_new;
            }
        }

        int u = (int)std::round(pa.x);
        int v = (int)std::round(pa.y);
        // 邊界檢查
        if (u < 0 || u >= anchor.depth.cols || 
            v < 0 || v >= anchor.depth.rows)
            continue;
        
        // 讀 depth(TUM fr3: uint16,實際 depth = raw * depth_map_factor)
        uint16_t raw_depth = anchor.depth.at<uint16_t>(v, u);
        if (raw_depth == 0) continue;   // 無效 depth(遮擋、反射)
        
        float d = raw_depth * anchor.depth_map_factor;
        
        // Depth sanity check(TUM fr3 室內,合理範圍 0.1~8 米)
        if (d <= 0.1f || d > 8.0f) continue;
        
        // 反投影到 anchor 相機座標系
        cv::Point2f pa_u = undist(pa);
        double X_a = (pa_u.x - cx) * d / fx;
        double Y_a = (pa_u.y - cy) * d / fy;
        double Z_a = d;
        
        // 轉到世界座標系: P_world = R_wa * P_anchor + t_wa
        cv::Mat P_a = (cv::Mat_<double>(3, 1) << X_a, Y_a, Z_a);
        cv::Mat P_w = R_wa_cv * P_a + t_wa_cv;
        
        pts3d_world.push_back(cv::Point3f(
            (float)P_w.at<double>(0),
            (float)P_w.at<double>(1),
            (float)P_w.at<double>(2)));
        pts2d_lost.push_back(undist(pl));   // 吸附後再去畸變   // ← 用吸附後的 lost 點
    }
    
    if (use_refine_ && n_conf_filtered > 0) {
        std::cerr << "[REFINE] conf 篩掉 " << n_conf_filtered 
                  << " / " << match_result.kpts0.size() << std::endl;
    }
    if (use_edge_ && n_snapped > 0) {
        std::cerr << "[EDGE] 吸附 " << n_snapped << "/" << match_result.kpts0.size()
                  << " 平均移動 " << (sum_shift / (2.0*n_snapped)) << "px"
                  << " 方向不一致丟棄 " << n_dir_reject << std::endl;
    }
    result.n_linked = pts3d_world.size();
    auto T2 = std::chrono::steady_clock::now();
    result.t_lift = ms(T1, T2);
    result.link_rate = result.n_loftr_matches > 0 
                       ? (float)result.n_linked / result.n_loftr_matches 
                       : 0.0f;
    
    if ((int)result.n_linked < min_inliers_) {
        std::cerr << "[RescueModule-RGBD] 有效 depth 對應太少: " 
                  << result.n_linked << std::endl;
        return result;
    }
    
    // Step 3: PnP RANSAC
    cv::Mat rvec, tvec;
    std::vector<int> inliers;
    cv::Mat D_zero = cv::Mat::zeros(4, 1, CV_64F);
    
    bool pnp_ok = cv::solvePnPRansac(
        pts3d_world, pts2d_lost, anchor.K, D_zero,
        rvec, tvec, false, 100, pnp_reproj_threshold_, 
        0.99, inliers, cv::SOLVEPNP_EPNP);
    
    result.n_pnp_inliers = inliers.size();
    // PnP 精修:用全部 inlier 做 LM 優化
    if (use_refine_ && pnp_ok && inliers.size() >= 6) {
        std::vector<cv::Point3f> in3d;
        std::vector<cv::Point2f> in2d;
        in3d.reserve(inliers.size());
        in2d.reserve(inliers.size());
        for (size_t k = 0; k < inliers.size(); k++) {
            in3d.push_back(pts3d_world[inliers[k]]);
            in2d.push_back(pts2d_lost[inliers[k]]);
        }
        cv::solvePnPRefineLM(in3d, in2d, anchor.K, D_zero, rvec, tvec);
    }
    result.t_pnp = ms(T2, std::chrono::steady_clock::now());
    result.pnp_inlier_rate = result.n_linked > 0 
                             ? (float)result.n_pnp_inliers / result.n_linked 
                             : 0.0f;
    
    if (!pnp_ok || (int)result.n_pnp_inliers < min_inliers_) {
        return result;
    }
    
    // Step 4: 組裝 T_cw
    cv::Mat R;
    cv::Rodrigues(rvec, R);
    
    cv::Mat T_cw = cv::Mat::eye(4, 4, CV_64F);
    R.copyTo(T_cw.rowRange(0, 3).colRange(0, 3));
    tvec.copyTo(T_cw.rowRange(0, 3).col(3));
    
    // NaN 防護
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++) {
            if (!std::isfinite(T_cw.at<double>(i, j))) {
                std::cerr << "[RescueModule-RGBD] PnP 結果含 NaN,放棄救援" 
                          << std::endl;
                return result;
            }
        }
    }
    
    result.T_world_lost = T_cw;
    result.success = true;
    return result;
}
