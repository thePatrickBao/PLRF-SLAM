#ifndef LOFTR_MATCHER_H
#define LOFTR_MATCHER_H

#include <string>
#include <vector>
#include <memory>
#include <opencv2/opencv.hpp>
#include <onnxruntime_cxx_api.h>


/**
 * LoFTR feature matcher using ONNX Runtime.
 * 
 * 用法:
 *   LoFTRMatcher matcher("loftr_indoor.onnx");
 *   auto result = matcher.match(img0, img1);
 *   // result.kpts0[i] in img0 corresponds to result.kpts1[i] in img1
 *   // 座標在原始影像尺寸下(matcher 內部處理 resize 跟還原)
 */
class LoFTRMatcher {
public:
    /**
     * Match 結果結構
     * kpts0: anchor 影像的 2D 對應點(在原始尺寸座標系下)
     * kpts1: lost 影像的對應 2D 點
     * confidence: 每對配對的信賴度
     * inference_ms: 純 ONNX 推論時間(毫秒)
     */
    struct MatchResult {
        std::vector<cv::Point2f> kpts0;
        std::vector<cv::Point2f> kpts1;
        std::vector<float> confidence;
        int64_t inference_ms = 0;
    };
    
    /**
     * 建構子。載入 ONNX 模型,初始化 GPU(如果可用)。
     * 
     * @param onnx_path     loftr_indoor.onnx 的路徑
     * @param target_h      LoFTR 內部用的高度(必須 8 倍數,預設 480)
     * @param target_w      LoFTR 內部用的寬度(必須 8 倍數,預設 744)
     * @param use_gpu       是否啟用 CUDA(預設 true,失敗會 fallback 到 CPU)
     */
    LoFTRMatcher(const std::string& onnx_path,
                 int target_h = 480,
                 int target_w = 744,
                 bool use_gpu = true);
    
    ~LoFTRMatcher() = default;
    
    // 禁止 copy(ONNX session 不能複製)
    LoFTRMatcher(const LoFTRMatcher&) = delete;
    LoFTRMatcher& operator=(const LoFTRMatcher&) = delete;
    
    /**
     * 配對兩張影像。
     * 
     * @param img0   anchor 影像(灰階或彩色都可,內部轉灰階)
     * @param img1   lost 影像
     * @return MatchResult,座標已還原到輸入影像的原始尺寸
     */
    MatchResult match(const cv::Mat& img0, const cv::Mat& img1);
    
    // 查詢 LoFTR 內部尺寸
    int targetHeight() const { return target_h_; }
    int targetWidth() const { return target_w_; }
    bool isUsingGPU() const { return using_gpu_; }
    
private:
    // ONNX Runtime 相關
    std::unique_ptr<Ort::Env> env_;
    std::unique_ptr<Ort::Session> session_;
    Ort::MemoryInfo memory_info_;
    
    // LoFTR 配置
    int target_h_;
    int target_w_;
    bool using_gpu_;
    
    // 影像預處理:resize 到 (target_h_, target_w_),灰階,normalize 到 [0,1]
    std::vector<float> preprocess(const cv::Mat& img) const;
};

#endif  // LOFTR_MATCHER_H
