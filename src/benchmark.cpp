/**
 * benchmark.cpp
 * -------------
 * Standalone CLI tool (no ROS 2 required) that runs YOLOv8 ONNX inference
 * on a video file, webcam, or GStreamer pipeline and prints per-frame
 * latency statistics.
 *
 * Usage
 * -----
 *   ./yolov8_benchmark --model yolov8n.onnx --source video.mp4
 *   ./yolov8_benchmark --model yolov8n.onnx --source 0           (webcam)
 *   ./yolov8_benchmark --model yolov8n.onnx --source 0 \
 *                      --conf 0.3 --nms 0.45 --threads 4 --cuda
 *
 *   GStreamer input (requires --gst flag):
 *   ./yolov8_benchmark --model yolov8n.onnx \
 *       --gst "v4l2src device=/dev/video0 ! video/x-raw,width=1280,height=720 \
 *              ! videoconvert ! appsink"
 *
 *   RTSP stream via GStreamer:
 *   ./yolov8_benchmark --model yolov8n.onnx \
 *       --gst "rtspsrc location=rtsp://192.168.1.1/stream latency=0 \
 *              ! rtph264depay ! avdec_h264 ! videoconvert ! appsink"
 *
 *   NVIDIA Jetson camera via GStreamer:
 *   ./yolov8_benchmark --model yolov8n.onnx \
 *       --gst "nvarguscamerasrc ! nvvidconv ! video/x-raw,format=BGRx \
 *              ! videoconvert ! video/x-raw,format=BGR ! appsink"
 *
 * Output (per frame + summary table)
 * -----------------------------------
 *   frame | preproc ms | infer ms | postproc ms | total ms | dets
 *   ---------------------------------------------------------------
 *   ...
 *   Summary: N frames | mean X ms | p50 X ms | p95 X ms | min X ms | max X ms
 *
 * Build
 * -----
 *   cmake -B build -DONNXRUNTIME_ROOT_DIR=$ONNXRUNTIME_ROOT_DIR
 *   cmake --build build -j$(nproc)
 *
 *   GStreamer support is detected automatically via pkg-config.
 *   If gstreamer-1.0 and gstreamer-app-1.0 are found, HAVE_GSTREAMER is
 *   defined and --gst is available. Otherwise --gst will produce a warning
 *   at runtime and fall back to --source.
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

// GStreamer headers -- included only when detected by CMake
#ifdef HAVE_GSTREAMER
#  include <gst/gst.h>
#  include <gst/app/gstappsink.h>
#endif

#include "yolov8_onnx_infer/yolov8_detector.hpp"

// ---------------------------------------------------------------------------
// Minimal CLI argument parser
// ---------------------------------------------------------------------------
struct Args {
  std::string model;
  std::string source     = "0";
  std::string gst_pipeline;        // non-empty => use GStreamer input
  float       conf       = 0.25f;
  float       nms        = 0.45f;
  int         threads    = 4;
  bool        cuda       = false;
  bool        display    = false;
  int         max_frames = 0;      // 0 = unlimited
};

static Args parse_args(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    std::string k = argv[i];
    auto val = [&]() -> std::string {
      if (i + 1 >= argc) throw std::runtime_error("Missing value for " + k);
      return argv[++i];
    };
    if      (k == "--model")      a.model         = val();
    else if (k == "--source")     a.source         = val();
    else if (k == "--gst")        a.gst_pipeline   = val();
    else if (k == "--conf")       a.conf           = std::stof(val());
    else if (k == "--nms")        a.nms            = std::stof(val());
    else if (k == "--threads")    a.threads        = std::stoi(val());
    else if (k == "--max-frames") a.max_frames     = std::stoi(val());
    else if (k == "--cuda")       a.cuda           = true;
    else if (k == "--display")    a.display        = true;
    else if (k == "--help") {
      std::cout <<
        "Usage: yolov8_benchmark --model <path.onnx> [options]\n"
        "\n"
        "Input (pick one):\n"
        "  --source  <video|int>   file path or webcam index (default: 0)\n"
        "  --gst     <pipeline>    GStreamer pipeline string ending in appsink\n"
        "\n"
        "Inference:\n"
        "  --conf       confidence threshold (default 0.25)\n"
        "  --nms        NMS threshold        (default 0.45)\n"
        "  --threads    CPU intra-op threads (default 4)\n"
        "  --max-frames stop after N frames  (default: all)\n"
        "  --cuda       enable CUDA EP\n"
        "\n"
        "Output:\n"
        "  --display    show annotated window\n"
        "\n"
        "GStreamer pipeline examples:\n"
        "  v4l2src: \"v4l2src device=/dev/video0 ! video/x-raw,width=640,height=480"
        " ! videoconvert ! appsink\"\n"
        "  RTSP:    \"rtspsrc location=rtsp://host/stream latency=0 ! rtph264depay"
        " ! avdec_h264 ! videoconvert ! appsink\"\n"
        "  Jetson:  \"nvarguscamerasrc ! nvvidconv ! video/x-raw,format=BGRx"
        " ! videoconvert ! video/x-raw,format=BGR ! appsink\"\n";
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
  double idx  = pct / 100.0 * (static_cast<double>(v.size()) - 1);
  size_t lo   = static_cast<size_t>(idx);
  double frac = idx - static_cast<double>(lo);
  if (lo + 1 >= v.size()) return v.back();
  return v[lo] * (1.0 - frac) + v[lo + 1] * frac;
}

// ---------------------------------------------------------------------------
// GStreamer frame source
//
// Wraps a GStreamer appsink pipeline into the same pull-frame interface
// used by cv::VideoCapture so the main loop is input-agnostic.
// ---------------------------------------------------------------------------
#ifdef HAVE_GSTREAMER

class GStreamerSource {
 public:
  explicit GStreamerSource(const std::string& pipeline_str) {
    gst_init(nullptr, nullptr);

    // Append caps and appsink settings if the user's pipeline already ends
    // with "appsink" but without caps; we force BGR so OpenCV can read it.
    std::string full_pipe = pipeline_str;
    // If the pipeline already ends with "appsink" we inject our properties.
    // We look for "appsink" as the last element and append properties.
    auto pos = full_pipe.rfind("appsink");
    if (pos != std::string::npos) {
      // Check whether caps are already set after appsink
      std::string after = full_pipe.substr(pos);
      if (after.find("caps") == std::string::npos &&
          after.find("video/x-raw") == std::string::npos) {
        // Insert a videoconvert + caps to guarantee BGR output for OpenCV
        full_pipe.insert(pos, "videoconvert ! video/x-raw,format=BGR ! ");
      }
    } else {
      // User forgot appsink -- append the full tail
      full_pipe += " ! videoconvert ! video/x-raw,format=BGR ! appsink";
    }

    std::cerr << "[gst] Pipeline: " << full_pipe << "\n";

    GError* err = nullptr;
    pipeline_ = gst_parse_launch(full_pipe.c_str(), &err);
    if (!pipeline_ || err) {
      std::string msg = err ? err->message : "unknown error";
      if (err) g_error_free(err);
      throw std::runtime_error("[gst] Failed to parse pipeline: " + msg);
    }

    // Retrieve the appsink element
    appsink_ = gst_bin_get_by_name(GST_BIN(pipeline_), "appsink0");
    if (!appsink_) {
      // Try any appsink in the pipeline
      GstIterator* it = gst_bin_iterate_sinks(GST_BIN(pipeline_));
      GValue val = G_VALUE_INIT;
      if (gst_iterator_next(it, &val) == GST_ITERATOR_OK) {
        appsink_ = GST_ELEMENT(g_value_get_object(&val));
        gst_object_ref(appsink_);
        g_value_unset(&val);
      }
      gst_iterator_free(it);
    }
    if (!appsink_) {
      throw std::runtime_error("[gst] No appsink element found in pipeline.");
    }

    // Configure appsink: synchronous, drop old frames, emit signals off
    g_object_set(appsink_,
                 "emit-signals", FALSE,
                 "sync",         FALSE,
                 "drop",         TRUE,
                 "max-buffers",  1,
                 nullptr);

    GstStateChangeReturn ret =
        gst_element_set_state(pipeline_, GST_STATE_PLAYING);
    if (ret == GST_STATE_CHANGE_FAILURE) {
      throw std::runtime_error("[gst] Failed to set pipeline to PLAYING.");
    }

    // Negotiate caps to get frame dimensions
    GstPad* pad = gst_element_get_static_pad(appsink_, "sink");
    GstCaps* caps = nullptr;
    for (int i = 0; i < 50 && !caps; ++i) {   // wait up to 500 ms
      caps = gst_pad_get_current_caps(pad);
      if (!caps) g_usleep(10000);
    }
    if (caps) {
      GstStructure* s = gst_caps_get_structure(caps, 0);
      gst_structure_get_int(s, "width",  &width_);
      gst_structure_get_int(s, "height", &height_);
      gst_caps_unref(caps);
      std::cerr << "[gst] Negotiated: " << width_ << "x" << height_ << "\n";
    }
    gst_object_unref(pad);
  }

  ~GStreamerSource() {
    if (pipeline_) {
      gst_element_set_state(pipeline_, GST_STATE_NULL);
      gst_object_unref(pipeline_);
    }
  }

  // Returns false when EOS or on error (mirrors VideoCapture::read)
  bool read(cv::Mat& frame) {
    GstSample* sample = gst_app_sink_try_pull_sample(
        GST_APP_SINK(appsink_), GST_SECOND);   // 1 s timeout

    if (!sample) return false;

    GstBuffer* buf    = gst_sample_get_buffer(sample);
    GstMapInfo map;
    if (!gst_buffer_map(buf, &map, GST_MAP_READ)) {
      gst_sample_unref(sample);
      return false;
    }

    // Wrap GStreamer memory directly into cv::Mat (zero-copy)
    cv::Mat tmp(height_, width_, CV_8UC3,
                reinterpret_cast<void*>(map.data));
    tmp.copyTo(frame);    // own the data before releasing the GStreamer buffer

    gst_buffer_unmap(buf, &map);
    gst_sample_unref(sample);
    return !frame.empty();
  }

  bool isOpened() const { return pipeline_ != nullptr; }

 private:
  GstElement* pipeline_ = nullptr;
  GstElement* appsink_  = nullptr;
  int         width_    = 640;
  int         height_   = 480;
};

#endif  // HAVE_GSTREAMER

// ---------------------------------------------------------------------------
// Inference loop -- shared between VideoCapture and GStreamer sources
// ---------------------------------------------------------------------------
static int run_inference(
    yolov8_onnx_infer::YOLOv8Detector& detector,
    std::function<bool(cv::Mat&)>       read_frame,
    int                                 max_frames,
    bool                                display)
{
  std::printf("%-7s | %-10s | %-9s | %-12s | %-9s | %s\n",
              "frame", "preproc ms", "infer ms", "postproc ms",
              "total ms", "dets");
  std::printf("%s\n", std::string(70, '-').c_str());

  std::vector<double> totals;
  std::vector<double> infers;
  int frame_idx = 0;

  cv::Mat frame;
  while (read_frame(frame)) {
    if (max_frames > 0 && frame_idx >= max_frames) break;

    yolov8_onnx_infer::LatencyStats stats;
    auto dets = detector.detect(frame, &stats);

    double pre_ms  = static_cast<double>(stats.preprocess_us)  / 1000.0;
    double inf_ms  = static_cast<double>(stats.infer_us)       / 1000.0;
    double post_ms = static_cast<double>(stats.postprocess_us) / 1000.0;
    double tot_ms  = static_cast<double>(stats.total_us)       / 1000.0;

    totals.push_back(tot_ms);
    infers.push_back(inf_ms);

    std::printf("%-7d | %-10.2f | %-9.2f | %-12.2f | %-9.2f | %zu\n",
                frame_idx, pre_ms, inf_ms, post_ms, tot_ms, dets.size());

    if (display) {
      cv::Mat annotated =
          yolov8_onnx_infer::YOLOv8Detector::draw(frame, dets);
      cv::imshow("yolov8_benchmark", annotated);
      if (cv::waitKey(1) == 27) break;   // ESC to quit
    }

    ++frame_idx;
  }

  if (totals.empty()) {
    std::cerr << "No frames processed.\n";
    return 1;
  }

  double mean_total = std::accumulate(totals.begin(), totals.end(), 0.0)
                      / static_cast<double>(totals.size());
  double mean_infer = std::accumulate(infers.begin(), infers.end(), 0.0)
                      / static_cast<double>(infers.size());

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

// ---------------------------------------------------------------------------
// main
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

  // ---- GStreamer path ----
  if (!args.gst_pipeline.empty()) {
#ifdef HAVE_GSTREAMER
    std::cout << "[benchmark] Input: GStreamer pipeline\n";
    GStreamerSource src(args.gst_pipeline);
    if (!src.isOpened()) {
      std::cerr << "Error: GStreamer pipeline failed to open.\n";
      return 1;
    }
    return run_inference(
        detector,
        [&](cv::Mat& f) { return src.read(f); },
        args.max_frames,
        args.display);
#else
    std::cerr << "Warning: built without GStreamer support "
                 "(gstreamer-1.0 and gstreamer-app-1.0 not found at "
                 "CMake time). Falling back to --source.\n";
#endif
  }

  // ---- VideoCapture path (file / webcam) ----
  std::cout << "[benchmark] Input: " << args.source << "\n";
  cv::VideoCapture cap;
  bool is_webcam = (args.source.size() == 1 &&
                    std::isdigit(static_cast<unsigned char>(args.source[0])));
  if (is_webcam)
    cap.open(std::stoi(args.source));
  else
    cap.open(args.source);

  if (!cap.isOpened()) {
    std::cerr << "Error: cannot open source: " << args.source << "\n";
    return 1;
  }

  return run_inference(
      detector,
      [&](cv::Mat& f) { return cap.read(f); },
      args.max_frames,
      args.display);
}
