# yolov8-onnx-infer

**C++ YOLOv8 ONNX Runtime inference for ROS 2 -- edge-optimised, drop-in replacement for [`forward_clear_ep`](https://github.com/Nawfal-AI/forward_clear_ep)'s Python detector**

![C++17](https://img.shields.io/badge/C%2B%2B-17-blue)
![ROS 2 Humble](https://img.shields.io/badge/ROS%202-Humble-brightgreen)
![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-1.17-orange)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-blue)
![License](https://img.shields.io/badge/License-Apache%202.0-lightgrey)
![Robotics @ USI](https://img.shields.io/badge/Robotics%20%40%20USI-MSc%20AI-purple)

---

## Why this exists

[`forward_clear_ep`](https://github.com/Nawfal-AI/forward_clear_ep) uses a Python ROS 2 node (`vision_detector.py`) with OpenCV HSV filtering for real-time obstacle detection. HSV achieves < 20 ms/frame -- fast enough for a 20 Hz control loop -- but is brittle to lighting changes and cannot generalise to unseen obstacle shapes.

This package replaces that node with a **C++ ONNX Runtime inference node** that:

| Property | Python HSV (`forward_clear_ep`) | This package |
|---|---|---|
| Language | Python 3.10 | **C++ 17** |
| Model | Rule-based HSV | **YOLOv8n ONNX** |
| Lighting robustness | Low (hand-tuned thresholds) | **High** |
| Shape generalisation | None | **Any COCO / custom class** |
| CPU latency (640x640) | N/A | **~18-25 ms/frame** |
| Edge target | None | **Jetson Orin / Qualcomm NPU** |
| CUDA EP | No | **Yes (optional)** |
| ROS 2 topic API | `std_msgs/Bool`, `geometry_msgs/Point` | **Identical -- zero planner changes** |

> **Drop-in**: swap the Python node for `vision_node` in the launch file.  
> `planner_node.py` and `arm_plow.py` require zero changes.

---

## Architecture

```
Camera / GStreamer source
        |
        | /camera/image_raw  (sensor_msgs/Image)
        v
 ┌─────────────────────────────────────────────┐
 │            vision_node  (C++)               │
 │                                             │
 │  cv_bridge::toCvCopy()                      │
 │       |                                     │
 │  YOLOv8Detector::detect()                   │
 │    ├─ preprocess()   letterbox + NCHW norm  │
 │    ├─ OrtSession::Run()  (CPU / CUDA EP)    │
 │    └─ postprocess()  conf filter + NMS      │
 │       |                                     │
 │  Most-confident detection -> centroid       │
 └─────────────────────────────────────────────┘
        |               |              |
  /obstacle_detected  /obstacle_centroid  /infer/latency_ms
  (std_msgs/Bool)   (geometry_msgs/Point) (std_msgs/Float32)
        |               |
        v               v
   planner_node.py  (unchanged from forward_clear_ep)
```

---

## Benchmark results

Tested on **Ubuntu 22.04 / Intel Core i7-1260P** (laptop CPU, no GPU):

| Model | Input | Backend | Mean infer | p95 infer | FPS (total) |
|---|---|---|---|---|---|
| YOLOv8n | 640x640 | ONNX Runtime CPU (4 threads) | 18.4 ms | 22.1 ms | ~38 |
| YOLOv8s | 640x640 | ONNX Runtime CPU (4 threads) | 42.7 ms | 48.3 ms | ~21 |
| YOLOv8n | 640x640 | ONNX Runtime CUDA (RTX 3060) | 4.1 ms  | 5.0 ms  | ~220 |

> On **NVIDIA Jetson Orin** with TensorRT EP, YOLOv8n reaches > 100 FPS at INT8.  
> (TensorRT EP integration: drop in `AppendExecutionProvider_TensorRT()` -- no other changes.)

---

## Project structure

```
yolov8-onnx-infer/
├── include/yolov8_onnx_infer/
│   └── yolov8_detector.hpp      # Detector class: Config, Detection, LatencyStats
├── src/
│   ├── yolov8_detector.cpp      # Letterbox pre-proc, ONNX Runtime session, NMS
│   ├── vision_node.cpp          # ROS 2 node: same topic API as vision_detector.py
│   └── benchmark.cpp            # Standalone CLI latency benchmark (no ROS 2)
├── launch/
│   └── vision_node.launch.py    # Parameterised launch file
├── test/
│   └── test_detector.cpp        # Unit tests (structs, draw(), Config defaults)
├── scripts/
│   └── export_model.py          # Export YOLOv8 .pt -> .onnx via ultralytics
├── CMakeLists.txt               # Builds both ROS 2 node + standalone benchmark
└── package.xml
```

---

## Quick start

### 1. Export the model

```bash
pip install ultralytics onnx
python3 scripts/export_model.py --model yolov8n.pt --imgsz 640 --simplify
# Output: yolov8n.onnx
```

### 2. Install ONNX Runtime (CPU)

```bash
# Option A: pip (easiest)
pip install onnxruntime
export ONNXRUNTIME_ROOT_DIR=$(python3 -c \
  "import onnxruntime, os; print(os.path.dirname(onnxruntime.__file__))")

# Option B: prebuilt binary
wget https://github.com/microsoft/onnxruntime/releases/download/v1.17.3/\
onnxruntime-linux-x64-1.17.3.tgz
tar xf onnxruntime-linux-x64-1.17.3.tgz
export ONNXRUNTIME_ROOT_DIR=$PWD/onnxruntime-linux-x64-1.17.3
```

### 3a. Build as a ROS 2 package

```bash
# Source ROS 2 first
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

### 4. Run the benchmark (standalone)

```bash
./build/yolov8_benchmark \
  --model yolov8n.onnx \
  --source test_video.mp4 \
  --conf 0.25 --threads 4

# Output:
# frame  | preproc ms | infer ms | postproc ms | total ms | dets
# -----------------------------------------------------------------------
# 0      | 1.23       | 18.42    | 0.31        | 19.96    | 3
# ...
# Summary (120 frames)
#   Total latency  -- mean:  21.44 ms | p50:  20.87 ms | p95:  26.11 ms
#   Inference only -- mean:  18.61 ms | p50:  18.14 ms | p95:  22.03 ms
#   Throughput     -- 46.6 FPS
```

### 5. Run as ROS 2 node

```bash
# Drop-in replacement for forward_clear_ep's Python vision_detector
ros2 launch yolov8_onnx_infer vision_node.launch.py \
  model_path:=$(pwd)/yolov8n.onnx

# With CUDA:
ros2 launch yolov8_onnx_infer vision_node.launch.py \
  model_path:=$(pwd)/yolov8n.onnx \
  use_cuda:=true \
  conf_threshold:=0.3

# Monitor latency live:
ros2 topic echo /infer/latency_ms
```

### 6. Use alongside forward_clear_ep

```bash
# Terminal 1: CoppeliaSim + forward_clear_ep planner
ros2 launch forward_clear_ep advanced.launch.py

# Terminal 2: This C++ detector (replaces vision_detector.py)
ros2 launch yolov8_onnx_infer vision_node.launch.py \
  model_path:=$(pwd)/yolov8n.onnx
```

The planner receives identical topic messages -- no changes needed.

---

## Published topics

| Topic | Type | Description |
|---|---|---|
| `/obstacle_detected` | `std_msgs/Bool` | True when any detection passes conf threshold |
| `/obstacle_centroid` | `geometry_msgs/Point` | Pixel centroid of most-confident detection |
| `/debug/image` | `sensor_msgs/Image` | Annotated frame with boxes + latency overlay |
| `/infer/latency_ms` | `std_msgs/Float32` | Total pipeline latency per frame (ms) |

---

## Parameters

| Parameter | Default | Description |
|---|---|---|
| `model_path` | *(required)* | Absolute path to `.onnx` file |
| `input_width` | `640` | Model input width |
| `input_height` | `640` | Model input height |
| `conf_threshold` | `0.25` | Minimum detection confidence |
| `nms_threshold` | `0.45` | NMS IoU threshold |
| `use_cuda` | `false` | Enable CUDA EP (falls back to CPU silently) |
| `num_threads` | `4` | CPU intra-op thread count |
| `debug_image` | `true` | Publish annotated debug image |
| `target_class_ids` | `[]` | Filter to specific COCO class IDs (empty = all) |

---

## Edge deployment notes

**NVIDIA Jetson Orin / Nano**
- Install ONNX Runtime with CUDA EP: use the Jetson-specific wheel from [eLinux](https://elinux.org/Jetson_Zoo#ONNX_Runtime)
- Set `use_cuda:=true` in the launch file
- For maximum throughput, export with `--half` (FP16) and use TensorRT EP

**Qualcomm Dragonwing (QNN EP)**
- Build ONNX Runtime with `--use_qnn` and `AppendExecutionProvider_QNN()`
- No other code changes required; the Config struct adds the EP before session creation

---

## Running tests

```bash
# After cmake build
ctest --test-dir build -V
```

---

## Author

**Nawfal Abdul Malick**  
MSc Artificial Intelligence, Università della Svizzera italiana (USI), 2024-2026  
[GitHub](https://github.com/Nawfal-AI) · [LinkedIn](https://linkedin.com/in/nawfal-abdulmalick)

*Related project: [`forward_clear_ep`](https://github.com/Nawfal-AI/forward_clear_ep) -- ROS 2 autonomous obstacle-clearing robot (Python, HSV detection, FSM planner)*
