#pragma once

#include <string>
#include <vector>
#include <memory>
#include <chrono>

#include <onnxruntime/core/session/onnxruntime_cxx_api.h>
#include <opencv2/core.hpp>

namespace yolov8_onnx_infer {

// ---------------------------------------------------------------------------
// Detection result from a single forward pass
// ---------------------------------------------------------------------------
struct Detection {
  int   class_id;
  float confidence;
  cv::Rect2f box;        // normalised [0,1] in input-image space
  cv::Rect   box_px;     // pixel coords in the original frame
};

// ---------------------------------------------------------------------------
// Inference latency snapshot (microseconds)
// ---------------------------------------------------------------------------
struct LatencyStats {
  int64_t preprocess_us  = 0;
  int64_t infer_us       = 0;
  int64_t postprocess_us = 0;
  int64_t total_us       = 0;
};

// ---------------------------------------------------------------------------
// YOLOv8 ONNX Runtime detector
//
//  - Supports YOLOv8n / s / m exported with:
//      yolo export model=yolov8n.pt format=onnx imgsz=640
//  - Single-batch, letterbox pre-processing
//  - NMS applied in post-processing
//  - Optionally runs on CUDA EP if available, falls back to CPU
// ---------------------------------------------------------------------------
class YOLOv8Detector {
 public:
  struct Config {
    std::string model_path;
    int         input_width   = 640;
    int         input_height  = 640;
    float       conf_threshold = 0.25f;
    float       nms_threshold  = 0.45f;
    bool        use_cuda       = false;   // set true to try CUDA EP first
    int         num_threads    = 4;       // intra-op threads (CPU EP)
  };

  explicit YOLOv8Detector(const Config& cfg);
  ~YOLOv8Detector() = default;

  // Non-copyable
  YOLOv8Detector(const YOLOv8Detector&)            = delete;
  YOLOv8Detector& operator=(const YOLOv8Detector&) = delete;

  // Run inference on a BGR frame; returns detections in original pixel coords.
  std::vector<Detection> detect(const cv::Mat& frame,
                                LatencyStats*  stats = nullptr);

  // Draw bounding boxes + labels on a copy of the frame.
  static cv::Mat draw(const cv::Mat&              frame,
                      const std::vector<Detection>& dets,
                      const std::vector<std::string>& class_names = {});

  // Input shape reported by the model (NCHW).
  std::vector<int64_t> input_shape() const { return input_shape_; }

 private:
  // Pre-processing: letterbox resize + BGR→RGB + HWC→NCHW + normalise to [0,1]
  cv::Mat preprocess(const cv::Mat& frame,
                     float& scale,
                     int& pad_x, int& pad_y) const;

  // Post-processing: parse raw output tensor, apply conf+NMS filters
  std::vector<Detection> postprocess(const float*         raw,
                                     int64_t              num_dets,
                                     int64_t              num_attrs,
                                     const cv::Size&      orig_size,
                                     float                scale,
                                     int                  pad_x,
                                     int                  pad_y) const;

  Config                                cfg_;
  Ort::Env                              env_;
  Ort::SessionOptions                   session_opts_;
  std::unique_ptr<Ort::Session>         session_;
  Ort::AllocatorWithDefaultOptions      allocator_;
  std::vector<int64_t>                  input_shape_;
  std::string                           input_name_;
  std::string                           output_name_;
};

}  // namespace yolov8_onnx_infer
