"""
Launch file for Spatial-RAG Latent Publisher Node

Usage:
    ros2 launch spatial_rag_ros latent_publisher.launch.py
    ros2 launch spatial_rag_ros latent_publisher.launch.py model_path:=/path/to/model.pt
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    # Get package share directory
    pkg_share = get_package_share_directory("spatial_rag_ros")

    # Default config file path
    default_config = os.path.join(pkg_share, "config", "params.yaml")

    # Declare launch arguments
    model_path_arg = DeclareLaunchArgument(
        "model_path", default_value="", description="Path to TorchScript model file"
    )

    z_dim_arg = DeclareLaunchArgument(
        "z_dim", default_value="32", description="Latent dimension"
    )

    action_dim_arg = DeclareLaunchArgument(
        "action_dim", default_value="2", description="Action dimension"
    )

    image_size_arg = DeclareLaunchArgument(
        "image_size", default_value="64", description="Input image size"
    )

    publish_rate_arg = DeclareLaunchArgument(
        "publish_rate", default_value="20.0", description="Publishing rate in Hz"
    )

    camera_topic_arg = DeclareLaunchArgument(
        "camera_topic",
        default_value="/camera/image_raw",
        description="Camera topic to subscribe to",
    )

    device_arg = DeclareLaunchArgument(
        "device",
        default_value="",
        description="PyTorch device (cuda/cpu, auto if empty)",
    )

    # Create the node
    latent_publisher_node = Node(
        package="spatial_rag_ros",
        executable="latent_publisher",
        name="latent_publisher",
        output="screen",
        parameters=[
            {
                "model_path": LaunchConfiguration("model_path"),
                "z_dim": LaunchConfiguration("z_dim"),
                "action_dim": LaunchConfiguration("action_dim"),
                "image_size": LaunchConfiguration("image_size"),
                "publish_rate": LaunchConfiguration("publish_rate"),
                "camera_topic": LaunchConfiguration("camera_topic"),
                "device": LaunchConfiguration("device"),
                "use_transition": True,
            }
        ],
        remappings=[
            # Remap topics if needed
            # ('/camera/image_raw', '/my_robot/camera/rgb'),
        ],
    )

    return LaunchDescription(
        [
            model_path_arg,
            z_dim_arg,
            action_dim_arg,
            image_size_arg,
            publish_rate_arg,
            camera_topic_arg,
            device_arg,
            latent_publisher_node,
        ]
    )
