#include "AnchorManager.h"
#include "KeyFrame.h"
#include "MapPoint.h"
#include <iostream>


AnchorManager::AnchorManager(const cv::Mat& K, const cv::Mat& D, int max_cache)
    : K_(K.clone()), D_(D.clone()), max_cache_(max_cache)
{
    if (K_.type() != CV_64F) K_.convertTo(K_, CV_64F);
    if (D_.type() != CV_64F) D_.convertTo(D_, CV_64F);
}


cv::Mat AnchorManager::undistortImage(const cv::Mat& src) const {
    cv::Mat dst;
    cv::undistort(src, dst, K_, D_, K_);
    return dst;
}


void AnchorManager::onKeyFrameAdded(ORB_SLAM3::KeyFrame* kf, const cv::Mat& image) {
    if (!kf || image.empty()) return;
    
    std::lock_guard<std::mutex> lock(mutex_);
    
    long unsigned int id = kf->mnId;
    
    // 如果已存在,跳過(不重複)
    if (image_cache_.find(id) != image_cache_.end()) return;
    
    // 做 undistort 後存進 cache
    cv::Mat undistorted = undistortImage(image);
    image_cache_[id] = undistorted;
    kf_cache_[id] = kf; 
    cache_order_.push_back(id);
    
    // FIFO 滿了就移除最舊的
    while ((int)cache_order_.size() > max_cache_) {
        long unsigned int oldest_id = cache_order_.front();
        cache_order_.erase(cache_order_.begin());
        image_cache_.erase(oldest_id);
        kf_cache_.erase(oldest_id);
    }
}


bool AnchorManager::buildAnchorInfo(ORB_SLAM3::KeyFrame* kf, 
                                     RescueModule::AnchorInfo& out) {
    if (!kf) return false;
    
    std::lock_guard<std::mutex> lock(mutex_);
    
    // === 1. 取得去畸變影像 ===
    auto it = image_cache_.find(kf->mnId);
    if (it == image_cache_.end()) {
        std::cerr << "[AnchorManager] KF " << kf->mnId 
                  << " 不在 image cache 中(可能已被淘汰)" << std::endl;
        return false;
    }
    out.image = it->second;
    
    // === 2. 取得 anchor pose T_world_anchor(從 ORB-SLAM3 拿)===
    // ORB-SLAM3 給的是 T_cw (camera-from-world),要 invert 拿 T_wc (world-from-camera)
    Sophus::SE3f T_cw = kf->GetPose();
    Sophus::SE3f T_wc = T_cw.inverse();
    
    // 轉成 cv::Mat 4x4(雙精度)
    Eigen::Matrix4f T_wc_eigen = T_wc.matrix();
    cv::Mat T_wc_mat(4, 4, CV_64F);
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++) {
            T_wc_mat.at<double>(i, j) = T_wc_eigen(i, j);
        }
    }
    out.T_world_anchor = T_wc_mat;
    
    // === 3. 取得 MapPoints 跟對應的 ORB keypoints ===
    std::vector<ORB_SLAM3::MapPoint*> map_points = kf->GetMapPointMatches();
    const std::vector<cv::KeyPoint>& keys_un = kf->mvKeysUn;  // 已去畸變
    
    out.map_points.clear();
    out.orb_keypoints.clear();
    out.map_points.reserve(map_points.size());
    out.orb_keypoints.reserve(map_points.size());
    
    int n_valid = 0;
    for (size_t i = 0; i < map_points.size(); i++) {
        ORB_SLAM3::MapPoint* mp = map_points[i];
        
        // 過濾 nullptr 跟 bad MapPoint
        if (!mp) continue;
        if (mp->isBad()) continue;
        if (i >= keys_un.size()) continue;
        
        // 取得 3D 世界座標
        Eigen::Vector3f pos = mp->GetWorldPos();
        out.map_points.emplace_back(pos.x(), pos.y(), pos.z());
        
        // 對應的 2D ORB 觀測(已去畸變的 pixel 座標)
        out.orb_keypoints.emplace_back(keys_un[i].pt.x, keys_un[i].pt.y);
        
        n_valid++;
    }
    
    if (n_valid < 10) {
        std::cerr << "[AnchorManager] KF " << kf->mnId 
                  << " 有效 MapPoint 太少: " << n_valid << std::endl;
        return false;
    }

        if (!out.orb_keypoints.empty()) {
        float xmin = 1e9, xmax = -1e9, ymin = 1e9, ymax = -1e9;
        for (const auto& p : out.orb_keypoints) {
            if (p.x < xmin) xmin = p.x;
            if (p.x > xmax) xmax = p.x;
            if (p.y < ymin) ymin = p.y;
            if (p.y > ymax) ymax = p.y;
        }
        std::cout << "[Debug] anchor ORB 範圍: x=[" << xmin << "," << xmax 
                  << "] y=[" << ymin << "," << ymax << "]"
                  << " N=" << out.orb_keypoints.size() << std::endl;
    }
    
    return true;
}

ORB_SLAM3::KeyFrame* AnchorManager::getLatestCachedKF() const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (cache_order_.empty()) return nullptr;
    
    // 從新到舊找,跳過 bad KF
    for (auto it = cache_order_.rbegin(); it != cache_order_.rend(); ++it) {
        auto kf_it = kf_cache_.find(*it);
        if (kf_it != kf_cache_.end() && kf_it->second && !kf_it->second->isBad()) {
            return kf_it->second;
        }
    }
    return nullptr;
}


std::vector<ORB_SLAM3::KeyFrame*> AnchorManager::getRecentCachedKFs(int K, int stride) const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<ORB_SLAM3::KeyFrame*> result;
    if (cache_order_.empty() || K <= 0) return result;
    if (stride < 1) stride = 1;
    
    int n = (int)cache_order_.size();
    // 由新到舊,每隔 stride 取一個
    for (int offset = 0; offset < n && (int)result.size() < K; offset += stride) {
        int idx = n - 1 - offset;
        if (idx < 0) break;
        
        auto kf_it = kf_cache_.find(cache_order_[idx]);
        if (kf_it != kf_cache_.end() && kf_it->second && !kf_it->second->isBad()) {
            result.push_back(kf_it->second);
        }
    }
    return result;
}

// ========== RGB-D 版本 ==========

void AnchorManager::onKeyFrameAddedRGBD(
    ORB_SLAM3::KeyFrame* kf, 
    const cv::Mat& image, 
    const cv::Mat& depth) 
{
    if (!kf || image.empty() || depth.empty()) return;
    
    std::lock_guard<std::mutex> lock(mutex_);
    
    long unsigned int id = kf->mnId;
    
    // 如果已存在,跳過(不重複)
    if (image_cache_.find(id) != image_cache_.end()) return;
    
    // RGB-D 影像已 rectified(TUM3 distortion=0),直接存不做 undistort
    image_cache_[id] = image.clone();
    kf_cache_[id] = kf;
    depth_cache_[id] = depth.clone();
    cache_order_.push_back(id);
    
    // FIFO 滿了就移除最舊的
    while ((int)cache_order_.size() > max_cache_) {
        long unsigned int oldest_id = cache_order_.front();
        cache_order_.erase(cache_order_.begin());
        image_cache_.erase(oldest_id);
        kf_cache_.erase(oldest_id);
        depth_cache_.erase(oldest_id);
    }
}


bool AnchorManager::buildAnchorInfoRGBD(
    ORB_SLAM3::KeyFrame* kf, 
    RescueModule::AnchorInfoRGBD& out,
    float depth_map_factor) 
{
    if (!kf) return false;
    
    std::lock_guard<std::mutex> lock(mutex_);
    
    // === 1. 取得 RGB 影像 ===
    auto img_it = image_cache_.find(kf->mnId);
    if (img_it == image_cache_.end()) {
        std::cerr << "[AnchorManager-RGBD] KF " << kf->mnId 
                  << " 不在 image cache 中" << std::endl;
        return false;
    }
    out.image = img_it->second;
    
    // === 2. 取得 depth 影像 ===
    auto depth_it = depth_cache_.find(kf->mnId);
    if (depth_it == depth_cache_.end()) {
        std::cerr << "[AnchorManager-RGBD] KF " << kf->mnId 
                  << " 不在 depth cache 中" << std::endl;
        return false;
    }
    out.depth = depth_it->second;
    
    // === 3. 取得 anchor pose T_world_anchor ===
    Sophus::SE3f T_cw = kf->GetPose();
    Sophus::SE3f T_wc = T_cw.inverse();
    
    Eigen::Matrix4f T_wc_eigen = T_wc.matrix();
    cv::Mat T_wc_mat(4, 4, CV_64F);
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++) {
            T_wc_mat.at<double>(i, j) = T_wc_eigen(i, j);
        }
    }
    out.T_world_anchor = T_wc_mat;
    
    // === 4. 拷貝 K 跟 depth_map_factor ===
    out.K = K_;
    out.depth_map_factor = depth_map_factor;
    
    return true;
}

// ================= Stereo dense =================
static const float kStereoDepthFactor = 1.0f / 5000.0f;   // 跟 TUM 一樣的 uint16 編碼

void AnchorManager::onKeyFrameAddedStereo(ORB_SLAM3::KeyFrame* kf,
                                          const cv::Mat& left_rect,
                                          const cv::Mat& right_rect)
{
    if (!kf || left_rect.empty() || right_rect.empty()) return;

    // 原本的 cache(含 FIFO 淘汰)照舊,舊路徑不受影響
    onKeyFrameAdded(kf, left_rect);

    auto toGray = [](const cv::Mat& src) {
        cv::Mat g;
        if (src.channels() == 3)      cv::cvtColor(src, g, cv::COLOR_BGR2GRAY);
        else if (src.channels() == 4) cv::cvtColor(src, g, cv::COLOR_BGRA2GRAY);
        else                          g = src.clone();
        return g;
    };

    std::lock_guard<std::mutex> lock(mutex_);
    stereo_left_cache_[kf->mnId]  = toGray(left_rect);
    stereo_right_cache_[kf->mnId] = toGray(right_rect);

    // 跟著原本的 cache 一起淘汰:image_cache_ 已經沒有的 KF 就刪掉
    for (auto it = stereo_left_cache_.begin(); it != stereo_left_cache_.end(); ) {
        if (image_cache_.find(it->first) == image_cache_.end()) {
            stereo_right_cache_.erase(it->first);
            stereo_depth_cache_.erase(it->first);
            it = stereo_left_cache_.erase(it);
        } else {
            ++it;
        }
    }
}

bool AnchorManager::buildAnchorInfoStereoDense(ORB_SLAM3::KeyFrame* kf,
                                               RescueModule::AnchorInfoRGBD& out,
                                               const cv::Mat& K_rect,
                                               float bf,
                                               float max_depth)
{
    if (!kf || K_rect.empty() || bf <= 0.f) return false;

    std::lock_guard<std::mutex> lock(mutex_);

    auto l_it = stereo_left_cache_.find(kf->mnId);
    auto r_it = stereo_right_cache_.find(kf->mnId);
    if (l_it == stereo_left_cache_.end() || r_it == stereo_right_cache_.end()) {
        std::cerr << "[AnchorManager-StereoDense] KF " << kf->mnId
                  << " 不在 stereo cache 中" << std::endl;
        return false;
    }
    const cv::Mat& L = l_it->second;
    const cv::Mat& R = r_it->second;

    cv::Mat depth16;
    auto d_it = stereo_depth_cache_.find(kf->mnId);
    if (d_it != stereo_depth_cache_.end()) {
        depth16 = d_it->second;
    } else {
        const int blockSize = 5;
        const int numDisp   = 96;   // 16 的倍數;最小深度約 bf / 96
        cv::Ptr<cv::StereoSGBM> sgbm = cv::StereoSGBM::create(
            0, numDisp, blockSize,
            8  * blockSize * blockSize,   // P1
            32 * blockSize * blockSize,   // P2
            1,                            // disp12MaxDiff:左右一致性檢查
            0,                            // preFilterCap
            10,                           // uniquenessRatio
            100, 2,                       // speckleWindowSize, speckleRange
            cv::StereoSGBM::MODE_SGBM);

        cv::Mat disp16s;
        sgbm->compute(L, R, disp16s);     // CV_16S,視差 ×16

        depth16 = cv::Mat::zeros(L.size(), CV_16UC1);
        int n_valid = 0;
        for (int v = 0; v < disp16s.rows; ++v) {
            const short* dp = disp16s.ptr<short>(v);
            uint16_t*    zp = depth16.ptr<uint16_t>(v);
            for (int u = 0; u < disp16s.cols; ++u) {
                const float d = dp[u] / 16.0f;
                if (d < 1.0f) continue;                  // 無效或太遠
                const float z = bf / d;
                if (z <= 0.f || z > max_depth) continue; // 遠處誤差大,丟掉
                const float raw = z / kStereoDepthFactor;
                zp[u] = static_cast<uint16_t>(std::min(raw + 0.5f, 65535.0f));
                ++n_valid;
            }
        }
        stereo_depth_cache_[kf->mnId] = depth16;
        std::cout << "[AnchorManager-StereoDense] KF " << kf->mnId
                  << " 有效深度 " << n_valid << " / " << L.total()
                  << " (" << 100.0 * n_valid / L.total() << "%)" << std::endl;
    }

    out.image = L;
    out.depth = depth16;

    // anchor pose T_world_anchor,跟 buildAnchorInfoRGBD 一樣
    Sophus::SE3f T_wc = kf->GetPose().inverse();
    Eigen::Matrix4f M = T_wc.matrix();
    cv::Mat T(4, 4, CV_64F);
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            T.at<double>(i, j) = M(i, j);
    out.T_world_anchor = T;

    K_rect.convertTo(out.K, CV_64F);
    out.depth_map_factor = kStereoDepthFactor;
    return true;
}
