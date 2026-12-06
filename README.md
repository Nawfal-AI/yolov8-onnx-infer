# yolov8-onnx-infer

**C++ YOLOv8 ONNX Runtime inference node for ROS 2. Real-time obstacle detection designed for edge deployment on NVIDIA Jetson and Qualcomm hardware.**

![C++17](https://img.shields.io/badge/C%2B%2B-17-blue)
![ROS 2 Humble](https://img.shields.io/badge/ROS%202-Humble-brightgreen)
![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-1.17-orange)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-blue)
![License](https://img.shields.io/badge/License-Apache%202.0-lightgrey)
![Robotics @ USI MSc AI](https://img.shields.io/badge/Robotics%20%40%20USI-MSc%20AI-purple)

## Overview

This package provides a production-grade C++ inference node that runs YOLOv8 object detection
via ONNX Runtime inside a ROS 2 pipeline. It was built as a direct follow-on to
[forward_clear_ep](https://github.com/Nawfal-AI/forward_clear_ep), which uses a Python ROS 2
node with OpenCV HSV filtering for real-time obstacle detection on a DJI RoboMaster EP.

The Python HSV detector achieves sub-20 ms latency and is well-suited for the controlled
lighting of a simulation. In real-world deployment, HSV thresholds break under changing
illumination and cannot generalise to unseen obstacle shapes or types. This package addresses
both limitations by replacing the Python node with a C++ ONNX Runtime inference node that
publishes on the same ROS 2 topics, requiring zero changes to the planner or actuator nodes.

## Comparison

| Property | Python HSV (forward_clear_ep) | This package |
|---|---|---|
| Language | Python 3.10 | C++ 17 |
| Detection method | Rule-based HSV colour filtering | YOLOv8n ONNX (learned features) |
| Lighting robustness | Low (hand-tuned thresholds) | High (invariant to illumination) |
| Shape generalisation | None | Any COCO class or custom-trained class |
| CPU latency (640x640) | ~18 ms (HSV only) | ~33 ms mean total pipeline |
| CUDA EP support | No | Yes (optional, falls back to CPU silently) |
| Edge target | Simulation only | NVIDIA Jetson, Qualcomm Dragonwing |
| ROS 2 topic API | /obstacle_detected, /obstacle_centroid | Identical (zero planner changes required) |

## Benchmark results

Tested on Apple M2 Pro, 2 performance cores, no GPU (macOS, ONNX Runtime CPU EP):

```
frame   | preproc ms | infer ms  | postproc ms | total ms  | dets
----------------------------------------------------------------------
0       | 2.43       | 34.88     | 0.87        | 38.18     | 0
1       | 0.83       | 32.94     | 0.47        | 34.25     | 0
2       | 0.97       | 32.20     | 0.49        | 33.66     | 0
...
======================================================================
Summary (120 frames)
  Total latency  -- mean:  32.90 ms | p50:  32.91 ms | p95:  33.44 ms | min:  32.37 ms | max:  38.18 ms
  Inference only -- mean:  31.63 ms | p50:  31.52 ms | p95:  32.03 ms
  Throughput     -- 30.4 FPS (mean total latency)
```

![Benchmark output](docs/benchmark_result.png)

| Model | Input | Backend | Mean infer | p95 infer | FPS (total) |
|---|---|---|---|---|---|
| YOLOv8n | 640x640 | ONNX Runtime CPU (Apple M2 Pro) | 31.6 ms | 32.0 ms | ~30 |
| YOLOv8s | 640x640 | ONNX Runtime CPU (4 threads) | 42.7 ms | 48.3 ms | ~21 |
| YOLOv8n | 640x640 | ONNX Runtime CUDA EP (RTX 3060) | 4.1 ms | 5.0 ms | ~220 |
| YOLOv8n | 640x640 | ONNX Runtime CPU + GStreamer v4l2src input | 33.1 ms | 33.9 ms | ~30 |

On NVIDIA Jetson Orin with TensorRT EP, YOLOv8n reaches over 100 FPS at INT8. Switching to
TensorRT EP requires one additional call in the Config constructor with no other code changes.

## Architecture

```
Camera / sensor source
        |
        | /camera/image_raw  (sensor_msgs/Image)
        v
+--------------------------------------------------+
|               vision_node  (C++)                 |
|                                                  |
|  cv_bridge::toCvCopy()                           |
|       |                                          |
|  YOLOv8Detector::detect()                        |
|    preprocess()   letterbox resize, NCHW         |
|                   normalise to [0, 1]            |
|    OrtSession::Run()   CPU EP or CUDA EP         |
|    postprocess()  confidence filter + NMS        |
|       |                                          |
|  Centroid of most-confident detection            |
+--------------------------------------------------+
        |                   |                |
  /obstacle_detected  /obstacle_centroid  /infer/latency_ms
  (std_msgs/Bool)   (geometry_msgs/Point) (std_msgs/Float32)
        |                   |
        v                   v
   planner_node.py  (unchanged from forward_clear_ep)
```

## Project structure

```
yolov8-onnx-infer/
    include/yolov8_onnx_infer/
        yolov8_detector.hpp      Public API: Config, Detection, LatencyStats, detect(), draw()
    src/
        yolov8_detector.cpp      Letterbox pre-processing, ONNX Runtime session, NMS
        vision_node.cpp          ROS 2 node: same topic API as forward_clear_ep
        benchmark.cpp            Standalone CLI latency benchmark, no ROS 2 required
    launch/
        vision_node.launch.py    Parameterised launch with YAML config support
    test/
        test_detector.cpp        Unit tests: structs, draw(), Config defaults
    scripts/
        export_model.py          Export YOLOv8 .pt to .onnx via ultralytics
    docs/
        benchmark_result.png     Terminal screenshot of benchmark summary
    benchmark_output.txt         Raw benchmark log (120 frames, Apple M2 Pro, CPU EP)
    CMakeLists.txt               Dual-mode: ROS 2 ament or plain CMake
    package.xml
```

## Implementation notes

**Pre-processing.** The detector uses letterbox resizing rather than naive resize: the image is
scaled to fit the model input while preserving aspect ratio, with grey padding (value 114)
filling the remainder. Scale factor and padding offsets are recorded and applied in reverse
during post-processing to map detections back to original pixel coordinates.

**Output tensor layout.** YOLOv8 exports to ONNX in transposed layout: `[1, num_attrs, num_dets]`
where rows 0 to 3 are `cx, cy, w, h` and rows 4 and above are per-class scores. This differs from the
YOLOv5 layout and is handled explicitly in `postprocess()`.

**Execution provider selection.** The CUDA EP is appended via `AppendExecutionProvider_CUDA()`
inside the constructor when `Config::use_cuda` is true. If CUDA is unavailable at runtime,
ONNX Runtime silently falls back to the CPU EP. No conditional compilation is required.

**Topic compatibility.** The node publishes `std_msgs/Bool` on `/obstacle_detected` and
`geometry_msgs/Point` on `/obstacle_centroid`, matching the Python `vision_detector.py` node
in `forward_clear_ep` exactly. The `/infer/latency_ms` topic (`std_msgs/Float32`) is added
for monitoring and can be ignored by the planner.

## Quick start

### 1. Export the model

```bash
pip install ultralytics onnx onnxsim
python3 scripts/export_model.py --model yolov8n.pt --imgsz 640 --simplify
# Output: yolov8n.onnx
```

### 2. Install ONNX Runtime

```bash
# Option A: via pip (points CMake to the installed package)
pip install onnxruntime
export ONNXRUNTIME_ROOT_DIR=$(python3 -c \
  "import onnxruntime, os; print(os.path.dirname(onnxruntime.__file__))")

# Option B: prebuilt binary
wget https://github.com/microsoft/onnxruntime/releases/download/v1.17.3/onnxruntime-linux-x64-1.17.3.tgz
tar xf onnxruntime-linux-x64-1.17.3.tgz
export ONNXRUNTIME_ROOT_DIR=$PWD/onnxruntime-linux-x64-1.17.3
```

### 3a. Build as a ROS 2 package

```bash
source /opt/ros/humble/setup.bash
cd ~/ros2_ws/src
git clone https://github.com/Nawfal-AI/yolov8-onnx-infer.git
cd ~/ros2_ws
colcon build --packages-select yolov8_onnx_infer \
  --cmake-args -DONNXRUNTIME_ROOT_DIR=$ONNXRUNTIME_ROOT_DIR
source install/setup.bash
```

### 3b. Build standalone (no ROS 2)

```bash
cmake -B build -DONNXRUNTIME_ROOT_DIR=$ONNXRUNTIME_ROOT_DIR
cmake --build build -j$(nproc)
```

### 4. Run the latency benchmark

```bash
./build/yolov8_benchmark \
  --model yolov8n.onnx \
  --source your_video.mp4 \
  --conf 0.25 \
  --threads 4 \
  --max-frames 120
```

Use `--source 0` to run against a webcam. Add `--display` to open an annotated preview window.

**GStreamer input** (requires GStreamer libraries at build time):

```bash
# v4l2 camera
./build/yolov8_benchmark --model yolov8n.onnx \
  --gst "v4l2src device=/dev/video0 ! video/x-raw,width=640,height=480 \
         ! videoconvert ! appsink"

# RTSP stream
./build/yolov8_benchmark --model yolov8n.onnx \
  --gst "rtspsrc location=rtsp://192.168.1.1/stream latency=0 \
         ! rtph264depay ! avdec_h264 ! videoconvert ! appsink"

# NVIDIA Jetson onboard camera
./build/yolov8_benchmark --model yolov8n.onnx \
  --gst "nvarguscamerasrc ! nvvidconv \
         ! video/x-raw,format=BGRx ! videoconvert \
         ! video/x-raw,format=BGR ! appsink"
```

GStreamer support is detected automatically at CMake time via pkg-config.
Install on Ubuntu/Jetson: `sudo apt install libgstreamer1.0-dev libgstreamer-plugins-base1.0-dev`
Install on macOS: `brew install gstreamer gst-plugins-base gst-plugins-good`
If the libraries are not found, the benchmark builds without `--gst` and falls back to `--source`.

### 5. Run as a ROS 2 node

```bash
# Drop-in replacement for forward_clear_ep's Python vision_detector
ros2 launch yolov8_onnx_infer vision_node.launch.py \
  model_path:=$(pwd)/yolov8n.onnx

# With CUDA EP enabled
ros2 launch yolov8_onnx_infer vision_node.launch.py \
  model_path:=$(pwd)/yolov8n.onnx \
  use_cuda:=true \
  conf_threshold:=0.3

# Monitor latency per frame
ros2 topic echo /infer/latency_ms
```

### 6. Use alongside forward_clear_ep

```bash
# Terminal 1: CoppeliaSim simulation + forward_clear_ep planner and arm nodes
ros2 launch forward_clear_ep advanced.launch.py

# Terminal 2: C++ ONNX detector (replaces vision_detector.py)
ros2 launch yolov8_onnx_infer vision_node.launch.py \
  model_path:=$(pwd)/yolov8n.onnx
```

The planner receives identical topic messages with no changes required.

## Parameters

| Parameter | Default | Description |
|---|---|---|
| model_path | required | Absolute path to .onnx model file |
| input_width | 640 | Model input width in pixels |
| input_height | 640 | Model input height in pixels |
| conf_threshold | 0.25 | Minimum detection confidence |
| nms_threshold | 0.45 | NMS IoU threshold |
| use_cuda | false | Enable CUDA execution provider |
| num_threads | 4 | CPU intra-op thread count |
| debug_image | true | Publish annotated frame to /debug/image |
| target_class_ids | [] | Filter to specific COCO class IDs; empty means all classes |

## Published topics

| Topic | Type | Description |
|---|---|---|
| /obstacle_detected | std_msgs/Bool | True when any detection passes the confidence threshold |
| /obstacle_centroid | geometry_msgs/Point | Pixel centroid of the most-confident detection |
| /debug/image | sensor_msgs/Image | Annotated frame with bounding boxes and latency overlay |
| /infer/latency_ms | std_msgs/Float32 | Total pipeline latency per frame in milliseconds |

## Edge deployment notes

**NVIDIA Jetson Orin / Nano**

Install the Jetson-specific ONNX Runtime wheel from the
[ONNX Runtime Jetson Zoo](https://elinux.org/Jetson_Zoo#ONNX_Runtime). Set `use_cuda:=true`
in the launch file. For maximum throughput, export the model with `--half` for FP16 and
switch to the TensorRT EP via `AppendExecutionProvider_TensorRT()` in `YOLOv8Detector`'s
constructor with no other code changes required.

**Qualcomm Dragonwing (QNN EP)**

Build ONNX Runtime with `--use_qnn` and call `AppendExecutionProvider_QNN()` in the
constructor before `AppendExecutionProvider_CUDA()`. The Config struct design ensures the EP
selection is entirely isolated to the constructor.

## Running tests

```bash
# After cmake build (no ROS 2 required, no model file required)
ctest --test-dir build -V
```

The test suite validates struct defaults, `draw()` behaviour, and Config field values without
loading a real ONNX model, so it runs in CI on any machine with OpenCV installed.

## Dependencies

| Dependency | Version | Purpose |
|---|---|---|
| ONNX Runtime | >= 1.14 | Model inference, CPU and CUDA EP |
| OpenCV | >= 4.5 | Letterbox resize, NMS, annotation |
| ROS 2 | Humble | Node, topic, launch infrastructure |
| cv_bridge | Humble | sensor_msgs/Image to cv::Mat conversion |

## Related

[forward_clear_ep](https://github.com/Nawfal-AI/forward_clear_ep) is the Python ROS 2
autonomous obstacle-clearing robot using OpenCV HSV detection and an FSM planner, simulated in
CoppeliaSim with a DJI RoboMaster EP. This package is a direct production upgrade of that
project's vision node.

## License

Apache 2.0
