/**
 * test_detector.cpp
 * -----------------
 * Unit tests for YOLOv8Detector using a synthetic black frame.
 *
 * Tests do NOT require a real ONNX model: they validate the pre/post
 * processing paths and the latency struct plumbing.
 *
 * Run (after cmake build):
 *   ctest --test-dir build -V
 *   -- or --
 *   ./build/test_detector
 */

#include <cassert>
#include <iostream>
#include <stdexcept>
#include <string>

#include <opencv2/core.hpp>

// We only test the draw() static method and latency struct here without
// loading a real model, so no ONNX Runtime session is needed.

// Pull in just the header types
#include "yolov8_onnx_infer/yolov8_detector.hpp"

static int tests_run  = 0;
static int tests_pass = 0;

#define CHECK(cond, msg)                                      \
  do {                                                        \
    ++tests_run;                                              \
    if (!(cond)) {                                            \
      std::cerr << "[FAIL] " << msg << "\n";                 \
    } else {                                                  \
      ++tests_pass;                                           \
      std::cout << "[PASS] " << msg << "\n";                 \
    }                                                         \
  } while (0)

// ---------------------------------------------------------------------------
// test: LatencyStats zero-init
// ---------------------------------------------------------------------------
static void test_latency_struct() {
  yolov8_onnx_infer::LatencyStats s;
  CHECK(s.preprocess_us  == 0, "LatencyStats::preprocess_us default == 0");
  CHECK(s.infer_us       == 0, "LatencyStats::infer_us default == 0");
  CHECK(s.postprocess_us == 0, "LatencyStats::postprocess_us default == 0");
  CHECK(s.total_us       == 0, "LatencyStats::total_us default == 0");
}

// ---------------------------------------------------------------------------
// test: Detection fields
// ---------------------------------------------------------------------------
static void test_detection_struct() {
  yolov8_onnx_infer::Detection d;
  d.class_id   = 2;
  d.confidence = 0.87f;
  d.box_px     = {10, 20, 100, 80};

  CHECK(d.class_id   == 2,    "Detection::class_id round-trip");
  CHECK(d.confidence > 0.86f, "Detection::confidence round-trip");
  CHECK(d.box_px.x   == 10,   "Detection::box_px.x");
  CHECK(d.box_px.width == 100, "Detection::box_px.width");
}

// ---------------------------------------------------------------------------
// test: draw() on empty detection list
// ---------------------------------------------------------------------------
static void test_draw_empty() {
  cv::Mat frame(480, 640, CV_8UC3, cv::Scalar(0, 0, 0));
  std::vector<yolov8_onnx_infer::Detection> empty_dets;

  cv::Mat out = yolov8_onnx_infer::YOLOv8Detector::draw(frame, empty_dets);

  CHECK(!out.empty(),              "draw() returns non-empty Mat");
  CHECK(out.rows == frame.rows,    "draw() output rows match");
  CHECK(out.cols == frame.cols,    "draw() output cols match");
  CHECK(out.type() == frame.type(),"draw() output type matches");
}

// ---------------------------------------------------------------------------
// test: draw() with one detection + class name
// ---------------------------------------------------------------------------
static void test_draw_one_detection() {
  cv::Mat frame(480, 640, CV_8UC3, cv::Scalar(50, 50, 50));

  yolov8_onnx_infer::Detection det;
  det.class_id   = 0;
  det.confidence = 0.91f;
  det.box_px     = {100, 100, 200, 150};

  std::vector<std::string> names = {"obstacle"};
  cv::Mat out = yolov8_onnx_infer::YOLOv8Detector::draw(
      frame, {det}, names);

  // The annotated frame should differ from the original (box drawn)
  cv::Mat diff;
  cv::absdiff(frame, out, diff);
  double non_zero = cv::countNonZero(diff.reshape(1));
  CHECK(non_zero > 0, "draw() with detection modifies output frame");
}

// ---------------------------------------------------------------------------
// test: Config defaults
// ---------------------------------------------------------------------------
static void test_config_defaults() {
  yolov8_onnx_infer::YOLOv8Detector::Config cfg;
  cfg.model_path = "dummy.onnx";   // not loaded here

  CHECK(cfg.input_width    == 640,   "Config::input_width default 640");
  CHECK(cfg.input_height   == 640,   "Config::input_height default 640");
  CHECK(cfg.conf_threshold  < 0.3f,  "Config::conf_threshold default < 0.3");
  CHECK(cfg.nms_threshold   < 0.5f,  "Config::nms_threshold default < 0.5");
  CHECK(cfg.use_cuda        == false, "Config::use_cuda default false");
  CHECK(cfg.num_threads     == 4,    "Config::num_threads default 4");
}

// ---------------------------------------------------------------------------
int main() {
  std::cout << "=== yolov8_onnx_infer unit tests ===\n\n";

  test_latency_struct();
  test_detection_struct();
  test_draw_empty();
  test_draw_one_detection();
  test_config_defaults();

  std::cout << "\n" << tests_pass << " / " << tests_run << " tests passed.\n";
  return (tests_pass == tests_run) ? 0 : 1;
}
