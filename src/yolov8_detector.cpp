#include "yolov8_onnx_infer/yolov8_detector.hpp"

#include <algorithm>
#include <cstring>
#include <numeric>
#include <stdexcept>

#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>

namespace yolov8_onnx_infer {

// ---------------------------------------------------------------------------
// Construction
// ---------------------------------------------------------------------------
YOLOv8Detector::YOLOv8Detector(const Config& cfg)
    : cfg_(cfg),
      env_(ORT_LOGGING_LEVEL_WARNING, "yolov8_onnx_infer") {

  session_opts_.SetIntraOpNumThreads(cfg_.num_threads);
  session_opts_.SetGraphOptimizationLevel(
      GraphOptimizationLevel::ORT_ENABLE_ALL);

  // Try CUDA execution provider first (silently falls back to CPU if unavailable)
  if (cfg_.use_cuda) {
    OrtCUDAProviderOptions cuda_opts{};
    cuda_opts.device_id = 0;
    try {
      session_opts_.AppendExecutionProvider_CUDA(cuda_opts);
    } catch (const Ort::Exception& e) {
      // CUDA EP not available; CPU EP will be used automatically
      (void)e;
    }
  }

  session_ = std::make_unique<Ort::Session>(
      env_, cfg_.model_path.c_str(), session_opts_);

  // Inspect input node
  {
    auto name_alloc = session_->GetInputNameAllocated(0, allocator_);
    input_name_     = std::string(name_alloc.get());
    input_shape_    = session_->GetInputTypeInfo(0)
                          .GetTensorTypeAndShapeInfo()
                          .GetShape();
    // Replace dynamic batch dim (-1) with 1
    if (!input_shape_.empty() && input_shape_[0] < 0)
      input_shape_[0] = 1;
  }

  // Inspect output node
  {
    auto name_alloc = session_->GetOutputNameAllocated(0, allocator_);
    output_name_    = std::string(name_alloc.get());
  }
}

// ---------------------------------------------------------------------------
// Public: detect()
// ---------------------------------------------------------------------------
std::vector<Detection> YOLOv8Detector::detect(const cv::Mat& frame,
                                               LatencyStats*  stats) {
  using Clock = std::chrono::steady_clock;

  auto t0 = Clock::now();

  float scale = 1.0f;
  int   pad_x = 0, pad_y = 0;
  cv::Mat blob = preprocess(frame, scale, pad_x, pad_y);

  auto t1 = Clock::now();

  // Build input tensor (data already float32, NCHW)
  std::vector<int64_t> shape = {1, 3,
                                 static_cast<int64_t>(cfg_.input_height),
                                 static_cast<int64_t>(cfg_.input_width)};

  Ort::MemoryInfo mem_info =
      Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

  Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
      mem_info,
      reinterpret_cast<float*>(blob.data),
      blob.total() * blob.elemSize() / sizeof(float),
      shape.data(), shape.size());

  const char* input_names[]  = {input_name_.c_str()};
  const char* output_names[] = {output_name_.c_str()};

  auto output_tensors = session_->Run(
      Ort::RunOptions{nullptr},
      input_names, &input_tensor, 1,
      output_names, 1);

  auto t2 = Clock::now();

  // Output shape: [1, num_attrs, num_dets]  (YOLOv8 transposed export)
  auto out_shape = output_tensors[0]
                       .GetTensorTypeAndShapeInfo()
                       .GetShape();

  // out_shape: {1, num_attrs, num_dets}
  int64_t num_attrs = out_shape[1];
  int64_t num_dets  = out_shape[2];

  const float* raw = output_tensors[0].GetTensorData<float>();

  auto dets = postprocess(raw, num_dets, num_attrs,
                           frame.size(), scale, pad_x, pad_y);

  auto t3 = Clock::now();

  if (stats) {
    auto us = [](auto a, auto b) {
      return std::chrono::duration_cast<std::chrono::microseconds>(b - a).count();
    };
    stats->preprocess_us  = us(t0, t1);
    stats->infer_us       = us(t1, t2);
    stats->postprocess_us = us(t2, t3);
    stats->total_us       = us(t0, t3);
  }

  return dets;
}

// ---------------------------------------------------------------------------
// Private: preprocess()
//   Letterbox resize → RGB float32 NCHW, normalised [0, 1]
// ---------------------------------------------------------------------------
cv::Mat YOLOv8Detector::preprocess(const cv::Mat& frame,
                                    float& scale,
                                    int& pad_x, int& pad_y) const {
  int tw = cfg_.input_width;
  int th = cfg_.input_height;

  float sw = static_cast<float>(tw) / frame.cols;
  float sh = static_cast<float>(th) / frame.rows;
  scale     = std::min(sw, sh);

  int new_w = static_cast<int>(std::round(frame.cols * scale));
  int new_h = static_cast<int>(std::round(frame.rows * scale));

  pad_x = (tw - new_w) / 2;
  pad_y = (th - new_h) / 2;

  cv::Mat resized;
  cv::resize(frame, resized, {new_w, new_h}, 0, 0, cv::INTER_LINEAR);

  cv::Mat padded(th, tw, CV_8UC3, cv::Scalar(114, 114, 114));
  resized.copyTo(padded(cv::Rect(pad_x, pad_y, new_w, new_h)));

  // BGR → RGB
  cv::Mat rgb;
  cv::cvtColor(padded, rgb, cv::COLOR_BGR2RGB);

  // HWC → NCHW float32 [0, 1]
  // Output shape: 3 × H × W  (single-batch, allocated contiguously)
  cv::Mat blob(1, 3 * th * tw, CV_32F);
  std::vector<cv::Mat> channels(3);
  for (int c = 0; c < 3; ++c)
    channels[c] = cv::Mat(th, tw, CV_32F,
                           blob.ptr<float>(0) + c * th * tw);

  cv::split(rgb, channels);  // fills channels in-place via shared memory
  blob /= 255.0f;

  // Reshape to NCHW for the tensor builder
  blob = blob.reshape(0, {1, 3, th, tw});
  return blob;
}

// ---------------------------------------------------------------------------
// Private: postprocess()
//   YOLOv8 exports output as [1, num_attrs, num_dets] where:
//     rows 0-3  : cx, cy, w, h  (normalised to input image size)
//     rows 4+   : class scores
// ---------------------------------------------------------------------------
std::vector<Detection> YOLOv8Detector::postprocess(
    const float*    raw,
    int64_t         num_dets,
    int64_t         num_attrs,
    const cv::Size& orig_size,
    float           scale,
    int             pad_x,
    int             pad_y) const {

  int num_classes = static_cast<int>(num_attrs) - 4;

  std::vector<cv::Rect2d> boxes;
  std::vector<float>      scores;
  std::vector<int>        class_ids;

  for (int d = 0; d < static_cast<int>(num_dets); ++d) {
    // Tensor is column-major in ONNX: access element [attr][det]
    float cx = raw[0 * num_dets + d];
    float cy = raw[1 * num_dets + d];
    float bw = raw[2 * num_dets + d];
    float bh = raw[3 * num_dets + d];

    // Find best class
    float best_score = 0.0f;
    int   best_cls   = 0;
    for (int c = 0; c < num_classes; ++c) {
      float s = raw[(4 + c) * num_dets + d];
      if (s > best_score) { best_score = s; best_cls = c; }
    }

    if (best_score < cfg_.conf_threshold) continue;

    // Convert from input-image pixels to original-image pixels
    float x1 = (cx - bw * 0.5f - pad_x) / scale;
    float y1 = (cy - bh * 0.5f - pad_y) / scale;
    float x2 = (cx + bw * 0.5f - pad_x) / scale;
    float y2 = (cy + bh * 0.5f - pad_y) / scale;

    // Clamp
    x1 = std::max(0.0f, x1);
    y1 = std::max(0.0f, y1);
    x2 = std::min(static_cast<float>(orig_size.width),  x2);
    y2 = std::min(static_cast<float>(orig_size.height), y2);

    boxes.emplace_back(x1, y1, x2 - x1, y2 - y1);
    scores.push_back(best_score);
    class_ids.push_back(best_cls);
  }

  // NMS
  std::vector<int> indices;
  cv::dnn::NMSBoxes(boxes, scores, cfg_.conf_threshold, cfg_.nms_threshold, indices);

  std::vector<Detection> results;
  results.reserve(indices.size());
  for (int idx : indices) {
    Detection det;
    det.class_id    = class_ids[idx];
    det.confidence  = scores[idx];
    det.box         = {static_cast<float>(boxes[idx].x),
                       static_cast<float>(boxes[idx].y),
                       static_cast<float>(boxes[idx].width),
                       static_cast<float>(boxes[idx].height)};
    det.box_px      = {static_cast<int>(boxes[idx].x),
                       static_cast<int>(boxes[idx].y),
                       static_cast<int>(boxes[idx].width),
                       static_cast<int>(boxes[idx].height)};
    results.push_back(det);
  }
  return results;
}

// ---------------------------------------------------------------------------
// Static: draw()
// ---------------------------------------------------------------------------
cv::Mat YOLOv8Detector::draw(const cv::Mat&                frame,
                              const std::vector<Detection>& dets,
                              const std::vector<std::string>& class_names) {
  cv::Mat out = frame.clone();
  for (const auto& d : dets) {
    cv::rectangle(out, d.box_px, {0, 255, 0}, 2);

    std::string label;
    if (!class_names.empty() &&
        d.class_id < static_cast<int>(class_names.size()))
      label = class_names[d.class_id] + " ";
    label += cv::format("%.2f", d.confidence);

    int baseline = 0;
    cv::Size sz  = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX,
                                   0.55, 1, &baseline);
    cv::Point tl = {d.box_px.x, std::max(d.box_px.y - 4, sz.height)};
    cv::rectangle(out,
                  tl + cv::Point{0, baseline},
                  tl + cv::Point{sz.width, -sz.height},
                  {0, 255, 0}, cv::FILLED);
    cv::putText(out, label, tl,
                cv::FONT_HERSHEY_SIMPLEX, 0.55, {0, 0, 0}, 1);
  }
  return out;
}

}  // namespace yolov8_onnx_infer
