"""
vision_node.launch.py
---------------------
Launch the C++ YOLOv8 ONNX inference node.

Equivalent Python-side command
-------------------------------
  ros2 launch yolov8_onnx_infer vision_node.launch.py \\
      model_path:=/path/to/yolov8n.onnx

Override individual params at the command line:
  ros2 launch yolov8_onnx_infer vision_node.launch.py \\
      model_path:=/path/to/yolov8n.onnx \\
      conf_threshold:=0.3 \\
      use_cuda:=true \\
      debug_image:=false
"""

import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    pkg_share = FindPackageShare("yolov8_onnx_infer")

    # ----------------------------------------------------------------
    # Declare launch arguments
    # ----------------------------------------------------------------
    args = [
        DeclareLaunchArgument(
            "model_path",
            default_value="",
            description="Absolute path to YOLOv8 ONNX model file"),
        DeclareLaunchArgument(
            "input_width",  default_value="640",
            description="Model input width (px)"),
        DeclareLaunchArgument(
            "input_height", default_value="640",
            description="Model input height (px)"),
        DeclareLaunchArgument(
            "conf_threshold", default_value="0.25",
            description="Detection confidence threshold"),
        DeclareLaunchArgument(
            "nms_threshold",  default_value="0.45",
            description="NMS IoU threshold"),
        DeclareLaunchArgument(
            "use_cuda",   default_value="false",
            description="Use CUDA execution provider"),
        DeclareLaunchArgument(
            "num_threads", default_value="4",
            description="CPU intra-op thread count"),
        DeclareLaunchArgument(
            "debug_image", default_value="true",
            description="Publish annotated debug image to /debug/image"),
        DeclareLaunchArgument(
            "target_class_ids", default_value="[]",
            description="COCO class IDs to treat as obstacles (empty = all)"),
    ]

    # ----------------------------------------------------------------
    # Node
    # ----------------------------------------------------------------
    vision_node = Node(
        package="yolov8_onnx_infer",
        executable="vision_node",
        name="vision_node",
        output="screen",
        parameters=[{
            "model_path":       LaunchConfiguration("model_path"),
            "input_width":      LaunchConfiguration("input_width"),
            "input_height":     LaunchConfiguration("input_height"),
            "conf_threshold":   LaunchConfiguration("conf_threshold"),
            "nms_threshold":    LaunchConfiguration("nms_threshold"),
            "use_cuda":         LaunchConfiguration("use_cuda"),
            "num_threads":      LaunchConfiguration("num_threads"),
            "debug_image":      LaunchConfiguration("debug_image"),
            "target_class_ids": LaunchConfiguration("target_class_ids"),
        }],
        remappings=[
            # Remap camera topic if your hardware uses a different name
            # ("/camera/image_raw", "/your_camera/image_raw"),
        ],
    )

    return LaunchDescription(args + [vision_node])
