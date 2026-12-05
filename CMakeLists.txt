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
# ONNX Runtime (Homebrew)
# --------------------------------------------------

find_path(ONNXRUNTIME_INCLUDE_DIR
    NAMES onnxruntime_cxx_api.h
    PATHS
        /opt/homebrew/opt/onnxruntime/include/onnxruntime
        /opt/homebrew/opt/onnxruntime/include
        /opt/homebrew/Cellar/onnxruntime/*/include/onnxruntime
        /opt/homebrew/Cellar/onnxruntime/*/include
)

find_library(ONNXRUNTIME_LIB
    NAMES onnxruntime
    PATHS
        /opt/homebrew/opt/onnxruntime/lib
)

if(NOT ONNXRUNTIME_INCLUDE_DIR OR NOT ONNXRUNTIME_LIB)
    message(FATAL_ERROR
        "ONNX Runtime headers or library not found. Check Homebrew installation."
    )
endif()

message(STATUS "ONNX Runtime include: ${ONNXRUNTIME_INCLUDE_DIR}")
message(STATUS "ONNX Runtime library: ${ONNXRUNTIME_LIB}")

# --------------------------------------------------
# OpenCV
# --------------------------------------------------

find_package(OpenCV REQUIRED COMPONENTS
    core
    imgproc
    imgcodecs
    dnn
    highgui
    videoio
)

message(STATUS "OpenCV version: ${OpenCV_VERSION}")
message(STATUS "OpenCV include: ${OpenCV_INCLUDE_DIRS}")

# --------------------------------------------------
# Detector library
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
# Benchmark executable
# --------------------------------------------------

add_executable(yolov8_benchmark
    src/benchmark.cpp
)

target_link_libraries(yolov8_benchmark PRIVATE
    yolov8_detector
)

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
        rclcpp
        sensor_msgs
        std_msgs
        geometry_msgs
        cv_bridge
    )

    install(TARGETS yolov8_detector yolov8_benchmark vision_node
        ARCHIVE DESTINATION lib
        LIBRARY DESTINATION lib
        RUNTIME DESTINATION lib/${PROJECT_NAME}
    )

    install(DIRECTORY include/ DESTINATION include)

    ament_package()
else()
    message(STATUS "ROS 2 not found. Building standalone benchmark.")

    install(TARGETS yolov8_detector yolov8_benchmark
        ARCHIVE DESTINATION lib
        LIBRARY DESTINATION lib
        RUNTIME DESTINATION bin
    )

    install(DIRECTORY include/ DESTINATION include)
endif()
