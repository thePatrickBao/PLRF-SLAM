#include "LoFTRMatcher.h"
#include <chrono>
#include <iostream>
#include <cstring>


LoFTRMatcher::LoFTRMatcher(const std::string& onnx_path,
                           int target_h,
                           int target_w,
                           bool use_gpu)
    : memory_info_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)),
      target_h_(target_h),
      target_w_(target_w),
      using_gpu_(false)
{
    // 8 倍數檢查(LoFTR coarse grid 在 1/8 解析度)
    if (target_h % 8 != 0 || target_w % 8 != 0) {
        throw std::runtime_error("LoFTRMatcher: target_h/target_w must be multiples of 8");
    }
    
    env_ = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "LoFTRMatcher");
    
    Ort::SessionOptions session_options;
    
    // 嘗試啟用 GPU
    if (use_gpu) {
        try {
            OrtCUDAProviderOptions cuda_options{};
            cuda_options.device_id = 0;
            session_options.AppendExecutionProvider_CUDA(cuda_options);
            using_gpu_ = true;
        } catch (const Ort::Exception& e) {
            std::cerr << "LoFTRMatcher: GPU initialization failed, fallback to CPU. "
                      << e.what() << std::endl;
            using_gpu_ = false;
        }
    }
    
    // 載入模型
    session_ = std::make_unique<Ort::Session>(*env_, onnx_path.c_str(), session_options);
    
    std::cout << "[LoFTRMatcher] Loaded " << onnx_path
              << " (target: " << target_h_ << "x" << target_w_
              << ", " << (using_gpu_ ? "GPU" : "CPU") << ")" << std::endl;
    cv::Mat dummy = cv::Mat::zeros(480, 640, CV_8U);
        auto t0 = std::chrono::steady_clock::now();
        match(dummy, dummy);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "[LoFTRMatcher] warm-up " << ms << " ms" << std::endl;          
}


std::vector<float> LoFTRMatcher::preprocess(const cv::Mat& img) const {
    // 轉灰階
    cv::Mat gray;
    if (img.channels() == 1) {
        gray = img;
    } else if (img.channels() == 3) {
        cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);
    } else {
        throw std::runtime_error("LoFTRMatcher: unsupported channel count");
    }
    
    // resize 到 LoFTR 內部尺寸
    cv::Mat resized;
    cv::resize(gray, resized, cv::Size(target_w_, target_h_));
    
    // 轉 float32 並 normalize 到 [0,1]
    cv::Mat img_float;
    resized.convertTo(img_float, CV_32F, 1.0 / 255.0);
    
    // 拷貝到 vector(NCHW 排列:1*1*H*W,因為 channel=1 所以直接 H*W)
    std::vector<float> tensor_data(target_h_ * target_w_);
    std::memcpy(tensor_data.data(), img_float.data,
                target_h_ * target_w_ * sizeof(float));
    
    return tensor_data;
}


LoFTRMatcher::MatchResult LoFTRMatcher::match(const cv::Mat& img0, const cv::Mat& img1) {
    // 記錄原始尺寸(用於座標還原)
    float scale_x_0 = static_cast<float>(img0.cols) / target_w_;
    float scale_y_0 = static_cast<float>(img0.rows) / target_h_;
    float scale_x_1 = static_cast<float>(img1.cols) / target_w_;
    float scale_y_1 = static_cast<float>(img1.rows) / target_h_;
    
    // 預處理
    auto data0 = preprocess(img0);
    auto data1 = preprocess(img1);
    
    // 建立 input tensors
    std::vector<int64_t> input_shape = {1, 1, target_h_, target_w_};
    
    std::vector<Ort::Value> input_tensors;
    input_tensors.push_back(Ort::Value::CreateTensor<float>(
        memory_info_, data0.data(), data0.size(),
        input_shape.data(), input_shape.size()));
    input_tensors.push_back(Ort::Value::CreateTensor<float>(
        memory_info_, data1.data(), data1.size(),
        input_shape.data(), input_shape.size()));
    
    const char* input_names[] = {"image0", "image1"};
    const char* output_names[] = {"keypoints0", "keypoints1", "confidence"};
    
    // 推論 + 計時
    auto t_start = std::chrono::high_resolution_clock::now();
    auto output_tensors = session_->Run(
        Ort::RunOptions{nullptr},
        input_names, input_tensors.data(), input_tensors.size(),
        output_names, 3
    );
    auto t_end = std::chrono::high_resolution_clock::now();
    
    MatchResult result;
    result.inference_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        t_end - t_start).count();
    
    // 解析輸出
    auto kpts0_shape = output_tensors[0].GetTensorTypeAndShapeInfo().GetShape();
    int n = static_cast<int>(kpts0_shape[0]);
    
    float* kpts0_data = output_tensors[0].GetTensorMutableData<float>();
    float* kpts1_data = output_tensors[1].GetTensorMutableData<float>();
    float* conf_data = output_tensors[2].GetTensorMutableData<float>();
    
    result.kpts0.reserve(n);
    result.kpts1.reserve(n);
    result.confidence.reserve(n);
    
    // 還原座標到原始影像尺寸
    for (int i = 0; i < n; i++) {
        result.kpts0.emplace_back(
            kpts0_data[i*2]   * scale_x_0,
            kpts0_data[i*2+1] * scale_y_0
        );
        result.kpts1.emplace_back(
            kpts1_data[i*2]   * scale_x_1,
            kpts1_data[i*2+1] * scale_y_1
        );
        result.confidence.push_back(conf_data[i]);
    }
    
    return result;
}
