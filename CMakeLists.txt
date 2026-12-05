cmake_minimum_required(VERSION 3.14)
project(yolov8_onnx_infer VERSION 1.0.0 LANGUAGES CXX)

# ---------------------------------------------------------------------------
# C++ standard
# ---------------------------------------------------------------------------
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Optimise release builds
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
add_compile_options(-O3 -Wall -Wextra -Wpedantic)

# ---------------------------------------------------------------------------
# Dependencies
# ---------------------------------------------------------------------------

# --- ONNX Runtime ---
# Point CMAKE_PREFIX_PATH or ONNXRUNTIME_ROOT_DIR at your onnxruntime install.
# Install (CPU):
#   pip install onnxruntime  --  or  --
#   wget https://github.com/microsoft/onnxruntime/releases/download/v1.17.3/
#        onnxruntime-linux-x64-1.17.3.tgz && tar xf ...
find_path(ONNXRUNTIME_INCLUDE_DIR
  NAMES onnxruntime/core/session/onnxruntime_cxx_api.h
  HINTS
    ${ONNXRUNTIME_ROOT_DIR}/include
    /usr/local/include
    /usr/include
    $ENV{HOME}/.local/include
)
find_library(ONNXRUNTIME_LIB
  NAMES onnxruntime
  HINTS
    ${ONNXRUNTIME_ROOT_DIR}/lib
    /usr/local/lib
    /usr/lib
    $ENV{HOME}/.local/lib
)
if(NOT ONNXRUNTIME_INCLUDE_DIR OR NOT ONNXRUNTIME_LIB)
  message(FATAL_ERROR
    "ONNX Runtime not found. Set -DONNXRUNTIME_ROOT_DIR=<path>.\n"
    "  Download: https://github.com/microsoft/onnxruntime/releases")
endif()
message(STATUS "ONNX Runtime: ${ONNXRUNTIME_LIB}")

# --- OpenCV ---
find_package(OpenCV REQUIRED COMPONENTS core imgproc dnn highgui videoio)
message(STATUS "OpenCV: ${OpenCV_VERSION}")

# ---------------------------------------------------------------------------
# Shared detector library  (used by both ROS 2 node and standalone benchmark)
# ---------------------------------------------------------------------------
add_library(yolov8_detector SHARED
  src/yolov8_detector.cpp
)
target_include_directories(yolov8_detector
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
    ${ONNXRUNTIME_INCLUDE_DIR}
    ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(yolov8_detector
  PUBLIC
    ${ONNXRUNTIME_LIB}
    ${OpenCV_LIBS}
)

# ---------------------------------------------------------------------------
# Standalone benchmark binary  (no ROS 2 required)
# ---------------------------------------------------------------------------
add_executable(yolov8_benchmark src/benchmark.cpp)
target_link_libraries(yolov8_benchmark PRIVATE yolov8_detector)

# ---------------------------------------------------------------------------
# ROS 2 vision node  (compiled only when ROS 2 / ament_cmake is available)
# ---------------------------------------------------------------------------
find_package(ament_cmake QUIET)
if(ament_cmake_FOUND)
  message(STATUS "ament_cmake found -- building ROS 2 vision_node")

  find_package(rclcpp      REQUIRED)
  find_package(sensor_msgs REQUIRED)
  find_package(std_msgs    REQUIRED)
  find_package(geometry_msgs REQUIRED)
  find_package(cv_bridge   REQUIRED)

  add_executable(vision_node src/vision_node.cpp)
  target_link_libraries(vision_node PRIVATE yolov8_detector)
  ament_target_dependencies(vision_node
    rclcpp sensor_msgs std_msgs geometry_msgs cv_bridge)

  # Install
  install(TARGETS yolov8_detector yolov8_benchmark vision_node
    ARCHIVE DESTINATION lib
    LIBRARY DESTINATION lib
    RUNTIME DESTINATION lib/${PROJECT_NAME})

  install(DIRECTORY include/ DESTINATION include)
  install(DIRECTORY launch/   DESTINATION share/${PROJECT_NAME}/launch)
  install(DIRECTORY config/   DESTINATION share/${PROJECT_NAME}/config)

  ament_package()
else()
  message(STATUS "ament_cmake not found -- skipping ROS 2 vision_node")

  install(TARGETS yolov8_detector yolov8_benchmark
    ARCHIVE DESTINATION lib
    LIBRARY DESTINATION lib
    RUNTIME DESTINATION bin)

  install(DIRECTORY include/ DESTINATION include)
endif()
