cmake_minimum_required(VERSION 3.18)

project(yolov8_onnx_infer VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

add_compile_options(-O3 -Wall -Wextra)

# --------------------------------------------------
# ONNX Runtime
# Supports three discovery modes (in order of priority):
#   1. -DONNXRUNTIME_ROOT_DIR=<path>  (prebuilt tarball or pip install)
#   2. Homebrew on macOS
#   3. System-wide installation (/usr/local or /usr)
# --------------------------------------------------

if(DEFINED ONNXRUNTIME_ROOT_DIR)
    # pip install path: headers live one level up from the .so
    find_path(ONNXRUNTIME_INCLUDE_DIR
        NAMES onnxruntime_cxx_api.h
        PATHS
            ${ONNXRUNTIME_ROOT_DIR}/include/onnxruntime
            ${ONNXRUNTIME_ROOT_DIR}/include
            ${ONNXRUNTIME_ROOT_DIR}
        NO_DEFAULT_PATH
    )
    find_library(ONNXRUNTIME_LIB
        NAMES onnxruntime
        PATHS ${ONNXRUNTIME_ROOT_DIR}/lib ${ONNXRUNTIME_ROOT_DIR}
        NO_DEFAULT_PATH
    )
else()
    find_path(ONNXRUNTIME_INCLUDE_DIR
        NAMES onnxruntime_cxx_api.h
        PATHS
            /opt/homebrew/opt/onnxruntime/include/onnxruntime
            /opt/homebrew/opt/onnxruntime/include
            /opt/homebrew/Cellar/onnxruntime/*/include/onnxruntime
            /opt/homebrew/Cellar/onnxruntime/*/include
            /usr/local/include/onnxruntime
            /usr/include/onnxruntime
    )
    find_library(ONNXRUNTIME_LIB
        NAMES onnxruntime
        PATHS
            /opt/homebrew/opt/onnxruntime/lib
            /usr/local/lib
            /usr/lib
    )
endif()

if(NOT ONNXRUNTIME_INCLUDE_DIR OR NOT ONNXRUNTIME_LIB)
    message(FATAL_ERROR
        "ONNX Runtime not found.\n"
        "Options:\n"
        "  pip install onnxruntime\n"
        "  export ONNXRUNTIME_ROOT_DIR=$(python3 -c \
\"import onnxruntime, os; print(os.path.dirname(onnxruntime.__file__))\")\n"
        "  cmake -B build -DONNXRUNTIME_ROOT_DIR=\$ONNXRUNTIME_ROOT_DIR"
    )
endif()

message(STATUS "ONNX Runtime include: ${ONNXRUNTIME_INCLUDE_DIR}")
message(STATUS "ONNX Runtime library: ${ONNXRUNTIME_LIB}")

# --------------------------------------------------
# OpenCV
# --------------------------------------------------

find_package(OpenCV REQUIRED COMPONENTS
    core imgproc imgcodecs dnn highgui videoio)

message(STATUS "OpenCV version: ${OpenCV_VERSION}")

# --------------------------------------------------
# GStreamer (optional)
# Enables the --gst flag in the benchmark CLI.
# Required packages: gstreamer-1.0, gstreamer-app-1.0
# Install on Ubuntu/Debian:
#   sudo apt install libgstreamer1.0-dev libgstreamer-plugins-base1.0-dev
# Install on macOS via Homebrew:
#   brew install gstreamer gst-plugins-base gst-plugins-good
# --------------------------------------------------

find_package(PkgConfig QUIET)
set(HAVE_GSTREAMER FALSE)

if(PkgConfig_FOUND)
    pkg_check_modules(GST QUIET
        gstreamer-1.0>=1.14
        gstreamer-app-1.0>=1.14
    )
    if(GST_FOUND)
        set(HAVE_GSTREAMER TRUE)
        message(STATUS "GStreamer found: ${GST_VERSION} -- --gst flag enabled")
    else()
        message(STATUS "GStreamer not found -- benchmark built without --gst support")
        message(STATUS "  To enable: sudo apt install libgstreamer1.0-dev libgstreamer-plugins-base1.0-dev")
    endif()
else()
    message(STATUS "pkg-config not found -- GStreamer detection skipped")
endif()

# --------------------------------------------------
# Detector shared library
# --------------------------------------------------

add_library(yolov8_detector SHARED
    src/yolov8_detector.cpp
)

target_include_directories(yolov8_detector PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${ONNXRUNTIME_INCLUDE_DIR}
    ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(yolov8_detector PUBLIC
    ${ONNXRUNTIME_LIB}
    ${OpenCV_LIBS}
)

# --------------------------------------------------
# Benchmark CLI
# --------------------------------------------------

add_executable(yolov8_benchmark
    src/benchmark.cpp
)

target_link_libraries(yolov8_benchmark PRIVATE yolov8_detector)

if(HAVE_GSTREAMER)
    target_compile_definitions(yolov8_benchmark PRIVATE HAVE_GSTREAMER)
    target_include_directories(yolov8_benchmark PRIVATE ${GST_INCLUDE_DIRS})
    target_link_libraries(yolov8_benchmark PRIVATE ${GST_LIBRARIES})
    target_link_options(yolov8_benchmark PRIVATE ${GST_LDFLAGS_OTHER})
endif()

# --------------------------------------------------
# Optional ROS 2 support
# --------------------------------------------------

find_package(ament_cmake QUIET)

if(ament_cmake_FOUND)
    find_package(rclcpp REQUIRED)
    find_package(sensor_msgs REQUIRED)
    find_package(std_msgs REQUIRED)
    find_package(geometry_msgs REQUIRED)
    find_package(cv_bridge REQUIRED)

    add_executable(vision_node src/vision_node.cpp)
    target_link_libraries(vision_node PRIVATE yolov8_detector)
    ament_target_dependencies(vision_node
        rclcpp sensor_msgs std_msgs geometry_msgs cv_bridge)

    install(TARGETS yolov8_detector yolov8_benchmark vision_node
        ARCHIVE DESTINATION lib
        LIBRARY DESTINATION lib
        RUNTIME DESTINATION lib/${PROJECT_NAME}
    )
    install(DIRECTORY include/ DESTINATION include)
    ament_package()
else()
    message(STATUS "ROS 2 not found -- building standalone benchmark only")

    install(TARGETS yolov8_detector yolov8_benchmark
        ARCHIVE DESTINATION lib
        LIBRARY DESTINATION lib
        RUNTIME DESTINATION bin
    )
    install(DIRECTORY include/ DESTINATION include)
endif()
