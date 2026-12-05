/**
 * vision_node.cpp
 * ---------------
 * ROS 2 node: wraps YOLOv8Detector and publishes on the SAME topics as the
 * Python vision_detector.py node in forward_clear_ep, making this a
 * drop-in C++ replacement for real-world deployment.
 *
 * Subscribed topics
 * -----------------
 *   /camera/image_raw   (sensor_msgs/Image)
 *
 * Published topics
 * ----------------
 *   /obstacle_detected  (std_msgs/Bool)
 *   /obstacle_centroid  (geometry_msgs/Point)
 *   /debug/image        (sensor_msgs/Image)   -- annotated, optional
 *   /infer/latency_ms   (std_msgs/Float32)    -- total inference latency
 *
 * Parameters
 * ----------
 *   model_path         : path to YOLOv8n.onnx (required)
 *   input_width        : 640
 *   input_height       : 640
 *   conf_threshold     : 0.25
 *   nms_threshold      : 0.45
 *   use_cuda           : false
 *   num_threads        : 4
 *   debug_image        : true
 *   target_class_ids   : [] (empty = all classes trigger detection)
 */

#include <memory>
#include <string>
#include <vector>
#include <chrono>

#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/image.hpp"
#include "std_msgs/msg/bool.hpp"
#include "std_msgs/msg/float32.hpp"
#include "std_msgs/msg/string.hpp"
#include "geometry_msgs/msg/point.hpp"
#include "cv_bridge/cv_bridge.h"
#include <opencv2/imgproc.hpp>

#include "yolov8_onnx_infer/yolov8_detector.hpp"

using namespace std::chrono_literals;

class VisionNode : public rclcpp::Node {
 public:
  VisionNode() : Node("vision_node") {
    // ----------------------------------------------------------------
    // Parameters
    // ----------------------------------------------------------------
    this->declare_parameter<std::string>("model_path",       "");
    this->declare_parameter<int>        ("input_width",      640);
    this->declare_parameter<int>        ("input_height",     640);
    this->declare_parameter<double>     ("conf_threshold",   0.25);
    this->declare_parameter<double>     ("nms_threshold",    0.45);
    this->declare_parameter<bool>       ("use_cuda",         false);
    this->declare_parameter<int>        ("num_threads",      4);
    this->declare_parameter<bool>       ("debug_image",      true);
    this->declare_parameter<std::vector<int64_t>>("target_class_ids", {});

    std::string model_path = this->get_parameter("model_path").as_string();
    if (model_path.empty()) {
      RCLCPP_FATAL(get_logger(),
                   "Parameter 'model_path' must be set. "
                   "Export with: yolo export model=yolov8n.pt format=onnx");
      throw std::runtime_error("model_path not set");
    }

    yolov8_onnx_infer::YOLOv8Detector::Config cfg;
    cfg.model_path      = model_path;
    cfg.input_width     = this->get_parameter("input_width").as_int();
    cfg.input_height    = this->get_parameter("input_height").as_int();
    cfg.conf_threshold  = static_cast<float>(
        this->get_parameter("conf_threshold").as_double());
    cfg.nms_threshold   = static_cast<float>(
        this->get_parameter("nms_threshold").as_double());
    cfg.use_cuda        = this->get_parameter("use_cuda").as_bool();
    cfg.num_threads     = this->get_parameter("num_threads").as_int();

    debug_image_        = this->get_parameter("debug_image").as_bool();
    target_class_ids_   = this->get_parameter("target_class_ids")
                              .as_integer_array();

    detector_ = std::make_unique<yolov8_onnx_infer::YOLOv8Detector>(cfg);

    RCLCPP_INFO(get_logger(),
                "YOLOv8 ONNX detector ready | model=%s | CUDA=%s | threads=%d",
                model_path.c_str(),
                cfg.use_cuda ? "true" : "false",
                cfg.num_threads);

    // ----------------------------------------------------------------
    // Publishers
    // ----------------------------------------------------------------
    pub_detected_  = create_publisher<std_msgs::msg::Bool>(
        "/obstacle_detected", rclcpp::QoS(10));
    pub_centroid_  = create_publisher<geometry_msgs::msg::Point>(
        "/obstacle_centroid", rclcpp::QoS(10));
    pub_latency_   = create_publisher<std_msgs::msg::Float32>(
        "/infer/latency_ms",  rclcpp::QoS(10));
    if (debug_image_)
      pub_debug_ = create_publisher<sensor_msgs::msg::Image>(
          "/debug/image", rclcpp::QoS(1));

    // ----------------------------------------------------------------
    // Subscriber
    // ----------------------------------------------------------------
    sub_image_ = create_subscription<sensor_msgs::msg::Image>(
        "/camera/image_raw",
        rclcpp::QoS(10),
        [this](const sensor_msgs::msg::Image::SharedPtr msg) {
          this->image_callback(msg);
        });

    RCLCPP_INFO(get_logger(), "Subscribed to /camera/image_raw");
  }

 private:
  // ----------------------------------------------------------------
  void image_callback(const sensor_msgs::msg::Image::SharedPtr& msg) {
    cv::Mat frame;
    try {
      frame = cv_bridge::toCvCopy(msg, "bgr8")->image;
    } catch (const cv_bridge::Exception& e) {
      RCLCPP_ERROR(get_logger(), "cv_bridge: %s", e.what());
      return;
    }

    yolov8_onnx_infer::LatencyStats stats;
    auto dets = detector_->detect(frame, &stats);

    // Filter by class if target_class_ids is non-empty
    if (!target_class_ids_.empty()) {
      dets.erase(std::remove_if(dets.begin(), dets.end(),
                   [&](const yolov8_onnx_infer::Detection& d) {
                     return std::find(target_class_ids_.begin(),
                                      target_class_ids_.end(),
                                      d.class_id) == target_class_ids_.end();
                   }), dets.end());
    }

    // ---- Compute centroid of the most-confident detection -----------
    bool    detected = !dets.empty();
    float   cx = 0.0f, cy = 0.0f;

    if (detected) {
      auto best = std::max_element(dets.begin(), dets.end(),
                    [](const auto& a, const auto& b){
                      return a.confidence < b.confidence; });
      cx = best->box_px.x + best->box_px.width  * 0.5f;
      cy = best->box_px.y + best->box_px.height * 0.5f;
    }

    // ---- Publish ---------------------------------------------------
    {
      std_msgs::msg::Bool flag;
      flag.data = detected;
      pub_detected_->publish(flag);
    }
    {
      geometry_msgs::msg::Point pt;
      pt.x = cx; pt.y = cy; pt.z = 0.0;
      pub_centroid_->publish(pt);
    }
    {
      std_msgs::msg::Float32 lat;
      lat.data = static_cast<float>(stats.total_us) / 1000.0f;  // ms
      pub_latency_->publish(lat);
    }

    // ---- Debug image -----------------------------------------------
    if (debug_image_ && pub_debug_) {
      cv::Mat annotated = yolov8_onnx_infer::YOLOv8Detector::draw(frame, dets);

      // Overlay latency
      std::string lat_str = "Infer: " +
          std::to_string(stats.infer_us / 1000) + " ms  Total: " +
          std::to_string(stats.total_us / 1000) + " ms";
      cv::putText(annotated, lat_str, {10, 24},
                  cv::FONT_HERSHEY_SIMPLEX, 0.65, {0, 255, 255}, 2);

      auto dbg_msg = cv_bridge::CvImage(msg->header, "bgr8", annotated).toImageMsg();
      pub_debug_->publish(*dbg_msg);
    }

    RCLCPP_DEBUG(get_logger(),
                 "Detected=%s | cx=%.0f cy=%.0f | total=%.1f ms",
                 detected ? "YES" : "NO", cx, cy,
                 stats.total_us / 1000.0f);
  }

  // ----------------------------------------------------------------
  std::unique_ptr<yolov8_onnx_infer::YOLOv8Detector> detector_;

  rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr        pub_detected_;
  rclcpp::Publisher<geometry_msgs::msg::Point>::SharedPtr  pub_centroid_;
  rclcpp::Publisher<std_msgs::msg::Float32>::SharedPtr     pub_latency_;
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr    pub_debug_;
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr sub_image_;

  bool                  debug_image_ = true;
  std::vector<int64_t>  target_class_ids_;
};

// ---------------------------------------------------------------------------
int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  try {
    rclcpp::spin(std::make_shared<VisionNode>());
  } catch (const std::exception& e) {
    RCLCPP_FATAL(rclcpp::get_logger("vision_node"), "Fatal: %s", e.what());
    return 1;
  }
  rclcpp::shutdown();
  return 0;
}
