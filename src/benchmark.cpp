/**
 * benchmark.cpp
 * -------------
 * Standalone CLI tool (no ROS 2 required) that runs YOLOv8 ONNX inference
 * on a video file or webcam and prints per-frame latency statistics.
 *
 * Usage
 * -----
 *   ./yolov8_benchmark --model yolov8n.onnx --source video.mp4
 *   ./yolov8_benchmark --model yolov8n.onnx --source 0          (webcam)
 *   ./yolov8_benchmark --model yolov8n.onnx --source video.mp4 \
 *                      --conf 0.3 --nms 0.45 --threads 4 --cuda
 *
 * Output (per frame + summary table)
 * -----------------------------------
 *   frame | preproc ms | infer ms | postproc ms | total ms | dets
 *   ---------------------------------------------------------------
 *   ...
 *   Summary: N frames | mean X ms | p50 X ms | p95 X ms | min X ms | max X ms
 */

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

#include <opencv2/highgui.hpp>
#include <opencv2/videoio.hpp>

#include "yolov8_onnx_infer/yolov8_detector.hpp"

// ---------------------------------------------------------------------------
// Minimal CLI argument parser
// ---------------------------------------------------------------------------
struct Args {
  std::string model;
  std::string source  = "0";
  float       conf    = 0.25f;
  float       nms     = 0.45f;
  int         threads = 4;
  bool        cuda    = false;
  bool        display = false;
  int         max_frames = 0;   // 0 = unlimited
};

static Args parse_args(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    std::string k = argv[i];
    auto val = [&]() -> std::string {
      if (i + 1 >= argc) throw std::runtime_error("Missing value for " + k);
      return argv[++i];
    };
    if      (k == "--model")      a.model      = val();
    else if (k == "--source")     a.source     = val();
    else if (k == "--conf")       a.conf       = std::stof(val());
    else if (k == "--nms")        a.nms        = std::stof(val());
    else if (k == "--threads")    a.threads    = std::stoi(val());
    else if (k == "--max-frames") a.max_frames = std::stoi(val());
    else if (k == "--cuda")       a.cuda       = true;
    else if (k == "--display")    a.display    = true;
    else if (k == "--help") {
      std::cout <<
        "Usage: yolov8_benchmark --model <path.onnx> --source <video|int>\n"
        "  --conf       confidence threshold (default 0.25)\n"
        "  --nms        NMS threshold        (default 0.45)\n"
        "  --threads    CPU intra-op threads (default 4)\n"
        "  --max-frames stop after N frames  (default: all)\n"
        "  --cuda       enable CUDA EP\n"
        "  --display    show annotated window\n";
      std::exit(0);
    }
  }
  if (a.model.empty()) {
    std::cerr << "Error: --model is required\n";
    std::exit(1);
  }
  return a;
}

// ---------------------------------------------------------------------------
// Percentile helper
// ---------------------------------------------------------------------------
static double percentile(std::vector<double> v, double pct) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  double idx = pct / 100.0 * (v.size() - 1);
  size_t lo  = static_cast<size_t>(idx);
  double frac = idx - lo;
  if (lo + 1 >= v.size()) return v.back();
  return v[lo] * (1.0 - frac) + v[lo + 1] * frac;
}

// ---------------------------------------------------------------------------
int main(int argc, char** argv) {
  Args args = parse_args(argc, argv);

  // Build detector
  yolov8_onnx_infer::YOLOv8Detector::Config cfg;
  cfg.model_path     = args.model;
  cfg.conf_threshold = args.conf;
  cfg.nms_threshold  = args.nms;
  cfg.num_threads    = args.threads;
  cfg.use_cuda       = args.cuda;

  std::cout << "[benchmark] Loading model: " << cfg.model_path << " ...\n";
  yolov8_onnx_infer::YOLOv8Detector detector(cfg);
  std::cout << "[benchmark] Model loaded.\n\n";

  // Open source
  cv::VideoCapture cap;
  bool is_webcam = (args.source.size() == 1 && std::isdigit(args.source[0]));
  if (is_webcam)
    cap.open(std::stoi(args.source));
  else
    cap.open(args.source);

  if (!cap.isOpened()) {
    std::cerr << "Error: cannot open source: " << args.source << "\n";
    return 1;
  }

  // Header
  std::printf("%-7s | %-10s | %-9s | %-12s | %-9s | %s\n",
              "frame", "preproc ms", "infer ms", "postproc ms",
              "total ms", "dets");
  std::printf("%s\n", std::string(70, '-').c_str());

  std::vector<double> totals;
  std::vector<double> infers;
  int frame_idx = 0;

  cv::Mat frame;
  while (cap.read(frame)) {
    if (args.max_frames > 0 && frame_idx >= args.max_frames) break;

    yolov8_onnx_infer::LatencyStats stats;
    auto dets = detector.detect(frame, &stats);

    double pre_ms  = stats.preprocess_us  / 1000.0;
    double inf_ms  = stats.infer_us       / 1000.0;
    double post_ms = stats.postprocess_us / 1000.0;
    double tot_ms  = stats.total_us       / 1000.0;

    totals.push_back(tot_ms);
    infers.push_back(inf_ms);

    std::printf("%-7d | %-10.2f | %-9.2f | %-12.2f | %-9.2f | %zu\n",
                frame_idx, pre_ms, inf_ms, post_ms, tot_ms, dets.size());

    if (args.display) {
      cv::Mat annotated = yolov8_onnx_infer::YOLOv8Detector::draw(frame, dets);
      cv::imshow("yolov8_benchmark", annotated);
      if (cv::waitKey(1) == 27) break;   // ESC to quit
    }

    ++frame_idx;
  }

  if (totals.empty()) {
    std::cerr << "No frames processed.\n";
    return 1;
  }

  // Summary
  double mean_total = std::accumulate(totals.begin(), totals.end(), 0.0)
                      / totals.size();
  double mean_infer = std::accumulate(infers.begin(), infers.end(), 0.0)
                      / infers.size();

  std::printf("\n%s\n", std::string(70, '=').c_str());
  std::printf("Summary (%d frames)\n", frame_idx);
  std::printf("  Total latency  -- mean: %6.2f ms | p50: %6.2f ms | "
              "p95: %6.2f ms | min: %6.2f ms | max: %6.2f ms\n",
              mean_total,
              percentile(totals, 50),
              percentile(totals, 95),
              *std::min_element(totals.begin(), totals.end()),
              *std::max_element(totals.begin(), totals.end()));
  std::printf("  Inference only -- mean: %6.2f ms | p50: %6.2f ms | "
              "p95: %6.2f ms\n",
              mean_infer,
              percentile(infers, 50),
              percentile(infers, 95));
  std::printf("  Throughput     -- %.1f FPS (mean total latency)\n",
              1000.0 / mean_total);

  return 0;
}
