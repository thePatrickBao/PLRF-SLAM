#ifndef RESCUE_MODULE_H
#define RESCUE_MODULE_H

#include <vector>
#include <opencv2/opencv.hpp>
#include "LoFTRMatcher.h"


/**
 * RescueModule: 用 LoFTR + PnP 救援 tracking 失敗的幀
 * 
 * 整合進 ORB-SLAM3 後,輸入是:
 *   - Anchor KeyFrame 的影像 + MapPoints + 它們在 anchor 的 2D ORB 位置 + Anchor pose
 *   - Current lost frame 的影像
 *   - 內參
 * 
 * 輸出:
 *   - Lost frame 的世界 pose
 *   - 救援是否成功
 */
class RescueModule {
public:
    /**
     * Anchor 資訊封包(從 ORB-SLAM3 KeyFrame 拿)
     */
    struct AnchorInfo {
        cv::Mat image;                          // anchor 左目影像
        cv::Mat T_world_anchor;                 // 4x4 anchor 在世界座標的 pose
        std::vector<cv::Point3f> map_points;    // 3D 點(世界座標)
        std::vector<cv::Point2f> orb_keypoints; // 對應的 ORB 2D 觀測(anchor 影像上)
    };

    /**
     * RGB-D 版本的 Anchor 資訊(不需要 MapPoint,用 depth 直接算 3D)
     */
    struct AnchorInfoRGBD {
        cv::Mat image;                          // anchor RGB(灰階)影像
        cv::Mat depth;                          // anchor depth 影像(uint16 PNG,實際 depth = pixel_value * depth_map_factor)
        cv::Mat T_world_anchor;                 // 4x4 anchor 在世界座標的 pose (CV_64F)
        cv::Mat K;                              // 3x3 相機內參 (CV_64F)
        float depth_map_factor;                 // depth 轉換係數(TUM fr3: 1/5000 = 0.0002)
    };
    
    /**
     * 救援結果
     */
    struct RescueResult {
        bool success = false;
        cv::Mat T_world_lost;                   // 4x4 lost 幀的世界 pose
        int n_loftr_matches = 0;                // LoFTR 跨幀配對數
        int n_linked = 0;                       // 銜接成功的 3D-2D 對應數
        int n_pnp_inliers = 0;                  // PnP RANSAC inlier 數
        float link_rate = 0.0f;                 // 銜接率
        float pnp_inlier_rate = 0.0f;
        std::vector<cv::Point2f> match_kpts1;   // 當前幀上的 LoFTR 配對點(原始解析度)
        std::vector<float> match_conf;          // 對應的 confidence           // PnP inlier 率
        float t_loftr = 0.0f, t_lift = 0.0f, t_pnp = 0.0f;   // ms
    };

    
    /**
     * 建構子
     * @param matcher LoFTRMatcher 實例(外部管理生命週期)
     * @param K       3x3 相機內參矩陣 CV_64F
     * @param D       畸變參數(EuRoC 4 個 plumb_bob 參數)CV_64F
     */
    RescueModule(LoFTRMatcher* matcher, const cv::Mat& K, const cv::Mat& D,
             bool input_is_undistorted = false);
    
    /**
     * 執行救援
     */
    RescueResult rescue(const AnchorInfo& anchor, const cv::Mat& lost_image);

    /**
     * RGB-D 版本:用 anchor depth 直接投影 LoFTR 對應點成 3D
     * 繞過 ORB MapPoint 銜接(fr3_cabinet 等紋理稀疏場景銜接率 < 1%)
     * 
     * @param anchor       AnchorInfoRGBD(含 image + depth + T_world_anchor + K + depth_factor)
     * @param lost_image   當前 lost frame 的影像
     * @return             RescueResult
     */
    RescueResult rescueRGBD(const AnchorInfoRGBD& anchor, const cv::Mat& lost_image);
    
    // 可調參數
    void setLinkPixelThreshold(float px) { link_px_threshold_ = px; }
    void setPnpReprojThreshold(float px) { pnp_reproj_threshold_ = px; }
    void setMinInliers(int n) { min_inliers_ = n; }
    
private:
    LoFTRMatcher* matcher_;
    cv::Mat K_;
    cv::Mat D_;
    bool input_is_undistorted_;
    
    float link_px_threshold_ = 2.0f;     // 最近鄰銜接距離(像素)
    float pnp_reproj_threshold_ = 3.0f;  // PnP RANSAC reprojection 閾值
    int min_inliers_ = 15;
    bool use_refine_ = false;            // ← LOFTR_REFINE:conf 篩選 + PnP 精修
    float conf_threshold_ = 0.5f;
    bool use_edge_ = false;              // ← LOFTR_EDGE:邊緣吸附開關
    float edge_search_r_ = 3.0f;         // ← LOFTR_EDGE_R:搜尋半徑(pixel)
    float edge_grad_th_ = 30.0f;         // ← LOFTR_EDGE_TH:梯度強度門檻
    float edge_dir_tol_ = 0.5f;          // ← 兩端梯度方向一致性容忍(cos 值)
    bool use_undist_ = false;            // LOFTR_UNDIST
    // 邊緣吸附:沿梯度方向把點移到最強邊緣
    cv::Point2f snapToEdge(const cv::Mat& gx, const cv::Mat& gy,
                           const cv::Mat& mag, cv::Point2f pt,
                           cv::Point2f& out_dir) const;
    
    // 雙線性插值取值
    static float bilinearAt(const cv::Mat& m, float x, float y);        // ← LOFTR_CONF_TH:LoFTR confidence 閾值               // 救援成功需要的最少 inlier 數
    
    /**
     * 把 LoFTR anchor 點跟 ORB anchor 點做最近鄰銜接
     * 銜接後的 (object_points, image_points) 直接可丟給 solvePnP
     */
    void linkLoFTRToMapPoints(
        const std::vector<cv::Point2f>& loftr_anchor_kpts,
        const std::vector<cv::Point2f>& loftr_lost_kpts,
        const std::vector<cv::Point2f>& orb_anchor_kpts,
        const std::vector<cv::Point3f>& map_points_3d,
        std::vector<cv::Point3f>& out_object_points,
        std::vector<cv::Point2f>& out_image_points
    );
};

#endif  // RESCUE_MODULE_H
