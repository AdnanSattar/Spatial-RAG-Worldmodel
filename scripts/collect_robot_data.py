#!/usr/bin/env python3
"""
Robot Data Collection Script for Spatial-RAG World Model

Collects camera images, actions, and poses from a robot for training.
Supports ROS2, direct camera access, and file-based collection.

Usage:
    # ROS2 (recommended)
    python scripts/collect_robot_data.py --mode ros2 --topic /camera/image_raw --output data/robot_trajectories

    # Direct camera
    python scripts/collect_robot_data.py --mode camera --camera-id 0 --output data/robot_trajectories

    # From existing images
    python scripts/collect_robot_data.py --mode files --image-dir path/to/images --output data/robot_trajectories
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
from tqdm import tqdm

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))


class RobotDataCollector:
    """Base class for robot data collection."""

    def __init__(self, output_dir: str):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.episode_id = 0
        self.step = 0
        self.trajectory = []

    def start_episode(self):
        """Start a new episode."""
        self.episode_id += 1
        self.step = 0
        self.trajectory = []
        print(f"📹 Started episode {self.episode_id}")

    def add_step(
        self,
        image: Image.Image,
        action: List[float],
        pose: Optional[Dict[str, float]] = None,
        metadata: Optional[Dict] = None,
    ):
        """Add a step to current episode."""
        step_data = {
            "id": f"ep{self.episode_id}_step{self.step}",
            "image": image,
            "action": action,
            "pose": pose or {"x": 0.0, "y": 0.0, "z": 0.0},
            "metadata": metadata or {},
            "timestamp": time.time(),
        }
        self.trajectory.append(step_data)
        self.step += 1

    def save_episode(self):
        """Save current episode to disk."""
        if len(self.trajectory) < 2:
            print("⚠️  Episode too short, skipping")
            return

        episode_dir = self.output_dir / f"episode_{self.episode_id:04d}"
        episode_dir.mkdir(exist_ok=True)

        # Save images and create metadata
        metadata = {
            "episode_id": self.episode_id,
            "num_steps": len(self.trajectory),
            "steps": [],
        }

        for i, step_data in enumerate(self.trajectory):
            # Save image
            img_path = episode_dir / f"step_{i:04d}.png"
            step_data["image"].save(img_path)

            # Add to metadata
            metadata["steps"].append(
                {
                    "id": step_data["id"],
                    "image_path": f"step_{i:04d}.png",
                    "action": step_data["action"],
                    "pose": step_data["pose"],
                    "metadata": step_data["metadata"],
                    "timestamp": step_data["timestamp"],
                }
            )

        # Save metadata
        metadata_path = episode_dir / "metadata.json"
        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)

        print(f"💾 Saved episode {self.episode_id} ({len(self.trajectory)} steps)")

    def collect(self, num_episodes: int = 10, steps_per_episode: int = 20):
        """Collect data for specified number of episodes."""
        print(f"🤖 Collecting {num_episodes} episodes, {steps_per_episode} steps each")
        print("Press Ctrl+C to stop early")

        try:
            for ep in range(num_episodes):
                self.start_episode()

                for step in range(steps_per_episode):
                    # Get data from robot
                    image, action, pose = self.get_robot_data()

                    if image is None:
                        print("⚠️  Failed to get image, skipping step")
                        continue

                    self.add_step(image, action, pose)

                    # Small delay
                    time.sleep(0.1)

                self.save_episode()

        except KeyboardInterrupt:
            print("\n⚠️  Collection interrupted by user")
            if len(self.trajectory) > 0:
                self.save_episode()

    def get_robot_data(self) -> Tuple[Optional[Image.Image], List[float], Optional[Dict]]:
        """Get data from robot. Override in subclasses."""
        raise NotImplementedError


class ROS2Collector(RobotDataCollector):
    """Collect data from ROS2 topics."""

    def __init__(self, output_dir: str, image_topic: str = "/camera/image_raw"):
        super().__init__(output_dir)
        self.image_topic = image_topic
        self.latest_image = None
        self.latest_action = [0.0, 0.0]  # Default zero action
        self.latest_pose = None

        try:
            import rclpy
            from cv_bridge import CvBridge
            from geometry_msgs.msg import PoseStamped
            from rclpy.node import Node
            from sensor_msgs.msg import Image as ROSImage
            from std_msgs.msg import Float32MultiArray

            rclpy.init()
            self.node = Node("spatial_rag_data_collector")
            self.bridge = CvBridge()

            # Subscribe to camera
            self.node.create_subscription(
                ROSImage, image_topic, self.image_callback, 10
            )

            # Subscribe to actions (if available)
            self.node.create_subscription(
                Float32MultiArray, "/actions", self.action_callback, 10
            )

            # Subscribe to pose (if available)
            self.node.create_subscription(
                PoseStamped, "/pose", self.pose_callback, 10
            )

            print(f"✅ ROS2 collector initialized, subscribed to {image_topic}")

        except ImportError:
            print("❌ ROS2 not available. Install: pip install rclpy cv-bridge")
            sys.exit(1)

    def image_callback(self, msg):
        """Callback for camera images."""
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, "rgb8")
            self.latest_image = Image.fromarray(cv_image)
        except Exception as e:
            print(f"⚠️  Image conversion error: {e}")

    def action_callback(self, msg):
        """Callback for action commands."""
        self.latest_action = list(msg.data)

    def pose_callback(self, msg):
        """Callback for pose updates."""
        self.latest_pose = {
            "x": float(msg.pose.position.x),
            "y": float(msg.pose.position.y),
            "z": float(msg.pose.position.z),
        }

    def get_robot_data(self):
        """Get latest data from ROS2."""
        import rclpy

        # Spin to get latest messages
        rclpy.spin_once(self.node, timeout_sec=0.1)

        return self.latest_image, self.latest_action, self.latest_pose


class CameraCollector(RobotDataCollector):
    """Collect data from direct camera access."""

    def __init__(self, output_dir: str, camera_id: int = 0):
        super().__init__(output_dir)
        self.camera_id = camera_id

        try:
            import cv2

            self.cap = cv2.VideoCapture(camera_id)
            if not self.cap.isOpened():
                raise RuntimeError(f"Could not open camera {camera_id}")

            print(f"✅ Camera collector initialized (camera {camera_id})")

        except ImportError:
            print("❌ OpenCV not available. Install: pip install opencv-python")
            sys.exit(1)

    def get_robot_data(self):
        """Get image from camera."""
        import cv2

        ret, frame = self.cap.read()
        if not ret:
            return None, [0.0, 0.0], None

        # Convert BGR to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(frame_rgb)

        # Default zero action (user can provide actions manually)
        action = [0.0, 0.0]
        pose = None

        return image, action, pose


class FileCollector(RobotDataCollector):
    """Collect data from existing image files."""

    def __init__(self, output_dir: str, image_dir: str):
        super().__init__(output_dir)
        self.image_files = sorted(Path(image_dir).glob("*.jpg")) + sorted(
            Path(image_dir).glob("*.png")
        )

        if len(self.image_files) == 0:
            raise ValueError(f"No images found in {image_dir}")

        print(f"✅ File collector initialized ({len(self.image_files)} images)")

    def get_robot_data(self):
        """Get next image from files."""
        if self.step >= len(self.image_files):
            return None, [0.0, 0.0], None

        image_path = self.image_files[self.step]
        image = Image.open(image_path)

        # Default zero action
        action = [0.0, 0.0]
        pose = None

        return image, action, pose


def main():
    parser = argparse.ArgumentParser(description="Collect robot data for Spatial-RAG")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["ros2", "camera", "files"],
        required=True,
        help="Collection mode",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/robot_trajectories",
        help="Output directory",
    )
    parser.add_argument(
        "--episodes", type=int, default=10, help="Number of episodes"
    )
    parser.add_argument(
        "--steps", type=int, default=20, help="Steps per episode"
    )

    # ROS2 options
    parser.add_argument(
        "--topic",
        type=str,
        default="/camera/image_raw",
        help="ROS2 image topic (for ros2 mode)",
    )

    # Camera options
    parser.add_argument(
        "--camera-id", type=int, default=0, help="Camera ID (for camera mode)"
    )

    # File options
    parser.add_argument(
        "--image-dir",
        type=str,
        help="Directory with images (for files mode)",
    )

    args = parser.parse_args()

    # Create collector based on mode
    if args.mode == "ros2":
        collector = ROS2Collector(args.output, args.topic)
    elif args.mode == "camera":
        collector = CameraCollector(args.output, args.camera_id)
    elif args.mode == "files":
        if not args.image_dir:
            print("❌ --image-dir required for files mode")
            sys.exit(1)
        collector = FileCollector(args.output, args.image_dir)

    # Collect data
    collector.collect(num_episodes=args.episodes, steps_per_episode=args.steps)

    print("\n" + "=" * 60)
    print("✅ DATA COLLECTION COMPLETE")
    print("=" * 60)
    print(f"Output: {args.output}")
    print("\n💡 Next steps:")
    print("   1. Convert to training format: python scripts/convert_robot_data.py")
    print("   2. Train model: python scripts/train_synthetic.py --data-path <converted_data>")
    print("=" * 60)


if __name__ == "__main__":
    main()

