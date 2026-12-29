#ifndef ANCHOR_MANAGER_H
#define ANCHOR_MANAGER_H

#include <map>
#include <mutex>
#include <opencv2/opencv.hpp>
#include "RescueModule.h"

// Forward declarations(避免循環 include)
namespace ORB_SLAM3 {
    class KeyFrame;
}


/**
 * AnchorManager: 管理 LoFTR 救援需要的 anchor 資料
 * 
 * 兩個責任:
 *   1. 在 ORB-SLAM3 建立 KF 時 cache 該 KF 的去畸變影像
 *   2. 需要救援時,從指定 KF 組出 RescueModule::AnchorInfo
 * 
 * Thread safety: 內部用 mutex 保護 image cache,
 *                因為 KF 建立(Tracking thread)跟救援查詢(Tracking thread)
 *                同一執行緒所以本來就安全,但保留 mutex 為將來多執行緒擴充
 */
class AnchorManager {
public:

    /**
     * 從 cache 拿時間上最新的 KF(剛 cache 進去的最後一個)
     * @return 如果 cache 不空回傳 KF pointer,否則 nullptr
     */
    ORB_SLAM3::KeyFrame* getLatestCachedKF() const;

    /**
     * 間隔抽樣取多個 anchor KF(由新到舊)
     * @param K       最多取幾個
     * @param stride  間隔(每隔幾個取一個)
     * @return        健康的 KF 清單(可能少於 K 個)
     */
    std::vector<ORB_SLAM3::KeyFrame*> getRecentCachedKFs(int K, int stride) const;

    /**
     * 建構子
     * @param K            3x3 內參(原始尺寸)CV_64F
     * @param D            畸變參數(4 個 plumb_bob 參數)CV_64F
     * @param max_cache    最多保留多少 KF 的影像(預設 20,FIFO)
     */
    AnchorManager(const cv::Mat& K, const cv::Mat& D, int max_cache = 20);
    
    /**
     * 在 ORB-SLAM3 新增 KF 時呼叫。
     * 把影像 undistort 後存進 cache。
     * 
     * @param kf      新增的 KeyFrame
     * @param image   該 KF 的原始左目影像(含畸變)
     */
    void onKeyFrameAdded(ORB_SLAM3::KeyFrame* kf, const cv::Mat& image);

    /**
     * RGB-D 版本:同時 cache RGB 影像跟 depth 影像
     * @param kf      新增的 KeyFrame
     * @param image   RGB 影像(給 LoFTR 用)
     * @param depth   Depth 影像(給投影用,uint16 CV_16UC1)
     */
    void onKeyFrameAddedRGBD(ORB_SLAM3::KeyFrame* kf, 
                              const cv::Mat& image, 
                              const cv::Mat& depth);
    
    /**
     * 從 KF + cache 組出 RescueModule::AnchorInfo
     * 
     * @param kf  anchor KeyFrame
     * @param out 輸出的 AnchorInfo(填好的:image、map_points、orb_keypoints、T_world_anchor)
     * @return    成功與否(KF 沒在 cache 中、沒有 MapPoint 等情況回 false)
     */
    bool buildAnchorInfo(ORB_SLAM3::KeyFrame* kf, RescueModule::AnchorInfo& out);
    
    /**
     * RGB-D 版本:從 KF + depth cache 組出 RescueModule::AnchorInfoRGBD
     * 不需要 MapPoint(用 depth 直接算 3D)
     * 
     * @param kf                anchor KeyFrame
     * @param out               輸出的 AnchorInfoRGBD
     * @param depth_map_factor  depth 轉換係數(TUM fr3: 1/5000)
     * @return                  成功與否(KF 沒在 cache 或 depth 沒 cache 回 false)
     */
    bool buildAnchorInfoRGBD(ORB_SLAM3::KeyFrame* kf, 
                              RescueModule::AnchorInfoRGBD& out,
                              float depth_map_factor);

        /**
     * Stereo dense 版本:cache 一對 rectified 灰階影像(不做 undistort)
     * 內部會先呼叫 onKeyFrameAdded(),原本的 cache 與 FIFO 淘汰照舊
     */
    void onKeyFrameAddedStereo(ORB_SLAM3::KeyFrame* kf,
                               const cv::Mat& left_rect,
                               const cv::Mat& right_rect);

    /**
     * Stereo dense 版本:用 SGBM 算 anchor 稠密深度,輸出成 AnchorInfoRGBD
     * 之後可以直接丟給 rescueRGBD()
     * @param K_rect     rectified 左相機內參 3x3
     * @param bf         fx * baseline
     * @param max_depth  深度上限(m),例如 Tracking::mThDepth
     */
    bool buildAnchorInfoStereoDense(ORB_SLAM3::KeyFrame* kf,
                                    RescueModule::AnchorInfoRGBD& out,
                                    const cv::Mat& K_rect,
                                    float bf,
                                    float max_depth);

    
    /**
     * 取得內參(去畸變座標系下的內參,跟原始 K 相同因為我們用相同的 K 做 undistort)
     */
    const cv::Mat& getK() const { return K_; }
    
    /**
     * 取得「去畸變後」用於 PnP 的畸變參數(全 0,因為點已去畸變)
     */
    cv::Mat getZeroDistortion() const {
        return cv::Mat::zeros(4, 1, CV_64F);
    }
    
    // 統計
    size_t cacheSize() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return image_cache_.size();
    }
    
private:
    cv::Mat K_;
    cv::Mat D_;
    int max_cache_;
    
    // KF id → 去畸變後的影像
    std::map<long unsigned int, cv::Mat> image_cache_;
    std::map<long unsigned int, ORB_SLAM3::KeyFrame*> kf_cache_;
    std::map<long unsigned int, cv::Mat> depth_cache_;   // ← RGB-D 用 
    // 維護 FIFO 順序(用 list-like 結構)
    std::vector<long unsigned int> cache_order_;
    
    std::map<long unsigned int, cv::Mat> stereo_left_cache_;    // ← Stereo dense 用
    std::map<long unsigned int, cv::Mat> stereo_right_cache_;
    std::map<long unsigned int, cv::Mat> stereo_depth_cache_;   // 算過就存,避免重算

    mutable std::mutex mutex_;
    
    // 內部:把影像做 undistort,輸出去畸變影像
    cv::Mat undistortImage(const cv::Mat& src) const;
};

#endif  // ANCHOR_MANAGER_H
