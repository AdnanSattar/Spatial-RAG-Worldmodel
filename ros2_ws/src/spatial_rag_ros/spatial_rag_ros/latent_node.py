#!/usr/bin/env python3
"""
Spatial-RAG Latent Publisher Node

ROS2 node that:
1. Subscribes to camera images
2. Encodes images to latent vectors using the world model encoder
3. Publishes latent vectors on /latent topic
4. Optionally subscribes to /actions for transition prediction

Compatible with ROS2 Humble (LTS).

Usage:
    ros2 run spatial_rag_ros latent_publisher
    ros2 run spatial_rag_ros latent_publisher --ros-args -p model_path:=/path/to/model.pt
"""

import os
import sys
from typing import Optional

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import Float32MultiArray, MultiArrayDimension

# Try importing torch and model components
try:
    import torch

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("[WARN] PyTorch not available. Running in dummy mode.")

# Try importing cv_bridge for image conversion
try:
    from cv_bridge import CvBridge

    CV_BRIDGE_AVAILABLE = True
except ImportError:
    CV_BRIDGE_AVAILABLE = False
    print("[WARN] cv_bridge not available. Using raw image data.")


class LatentPublisher(Node):
    """
    ROS2 node for publishing latent encodings from camera images.

    Subscribes:
        /camera/image_raw (sensor_msgs/Image): Input camera images
        /actions (std_msgs/Float32MultiArray): Action commands (optional)
        /pose (geometry_msgs/PoseStamped): Agent pose (optional)

    Publishes:
        /latent (std_msgs/Float32MultiArray): Encoded latent vectors
        /latent_next (std_msgs/Float32MultiArray): Predicted next latent (if actions provided)

    Parameters:
        model_path (str): Path to TorchScript model file
        z_dim (int): Latent dimension (default: 32)
        action_dim (int): Action dimension (default: 2)
        image_size (int): Expected input image size (default: 64)
        publish_rate (float): Publishing rate in Hz (default: 20.0)
        device (str): PyTorch device (cuda/cpu, auto-detected if empty)
    """

    def __init__(self):
        super().__init__("latent_publisher")

        # Declare parameters
        self.declare_parameter("model_path", "")
        self.declare_parameter("z_dim", 32)
        self.declare_parameter("action_dim", 2)
        self.declare_parameter("image_size", 64)
        self.declare_parameter("publish_rate", 20.0)
        self.declare_parameter("device", "")
        self.declare_parameter("camera_topic", "/camera/image_raw")
        self.declare_parameter("use_transition", True)

        # Get parameters
        self.model_path = (
            self.get_parameter("model_path").get_parameter_value().string_value
        )
        self.z_dim = self.get_parameter("z_dim").get_parameter_value().integer_value
        self.action_dim = (
            self.get_parameter("action_dim").get_parameter_value().integer_value
        )
        self.image_size = (
            self.get_parameter("image_size").get_parameter_value().integer_value
        )
        self.publish_rate = (
            self.get_parameter("publish_rate").get_parameter_value().double_value
        )
        self.device_str = (
            self.get_parameter("device").get_parameter_value().string_value
        )
        self.camera_topic = (
            self.get_parameter("camera_topic").get_parameter_value().string_value
        )
        self.use_transition = (
            self.get_parameter("use_transition").get_parameter_value().bool_value
        )

        self.get_logger().info(f"Latent Publisher initializing...")
        self.get_logger().info(f"  z_dim: {self.z_dim}")
        self.get_logger().info(f"  action_dim: {self.action_dim}")
        self.get_logger().info(f"  image_size: {self.image_size}")
        self.get_logger().info(f"  publish_rate: {self.publish_rate} Hz")

        # Initialize device
        if TORCH_AVAILABLE:
            if self.device_str:
                self.device = torch.device(self.device_str)
            else:
                self.device = torch.device(
                    "cuda" if torch.cuda.is_available() else "cpu"
                )
            self.get_logger().info(f"  device: {self.device}")
        else:
            self.device = None

        # Initialize model
        self.model = None
        self.encoder = None
        self._load_model()

        # Initialize cv_bridge
        self.bridge = CvBridge() if CV_BRIDGE_AVAILABLE else None

        # State variables
        self.current_latent: Optional[np.ndarray] = None
        self.current_action: Optional[np.ndarray] = None
        self.current_pose: Optional[dict] = None
        self.current_image: Optional[np.ndarray] = None

        # QoS profiles
        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        reliable_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )

        # Publishers
        self.latent_pub = self.create_publisher(
            Float32MultiArray, "/latent", reliable_qos
        )
        self.latent_next_pub = self.create_publisher(
            Float32MultiArray, "/latent_next", reliable_qos
        )

        # Subscribers
        self.image_sub = self.create_subscription(
            Image, self.camera_topic, self.image_callback, sensor_qos
        )
        self.action_sub = self.create_subscription(
            Float32MultiArray, "/actions", self.action_callback, reliable_qos
        )
        self.pose_sub = self.create_subscription(
            PoseStamped, "/pose", self.pose_callback, sensor_qos
        )

        # Timer for regular publishing
        timer_period = 1.0 / self.publish_rate
        self.timer = self.create_timer(timer_period, self.timer_callback)

        self.get_logger().info("Latent Publisher ready!")

    def _load_model(self):
        """Load the TorchScript model."""
        if not TORCH_AVAILABLE:
            self.get_logger().warn("PyTorch not available, using dummy encoder")
            return

        if not self.model_path or not os.path.exists(self.model_path):
            self.get_logger().warn(
                f"Model not found at {self.model_path}, using dummy encoder"
            )
            return

        try:
            self.get_logger().info(f"Loading model from {self.model_path}")
            self.model = torch.jit.load(self.model_path, map_location=self.device)
            self.model.eval()
            self.get_logger().info("Model loaded successfully")
        except Exception as e:
            self.get_logger().error(f"Failed to load model: {e}")
            self.model = None

    def image_callback(self, msg: Image):
        """Handle incoming camera images."""
        try:
            if self.bridge:
                # Use cv_bridge for conversion
                cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="rgb8")
                self.current_image = cv_image
            else:
                # Manual conversion from raw data
                height = msg.height
                width = msg.width
                data = np.frombuffer(msg.data, dtype=np.uint8)

                if msg.encoding == "rgb8":
                    self.current_image = data.reshape((height, width, 3))
                elif msg.encoding == "bgr8":
                    self.current_image = data.reshape((height, width, 3))[:, :, ::-1]
                else:
                    self.get_logger().warn(f"Unsupported encoding: {msg.encoding}")
                    return

        except Exception as e:
            self.get_logger().error(f"Image conversion failed: {e}")

    def action_callback(self, msg: Float32MultiArray):
        """Handle incoming action commands."""
        self.current_action = np.array(msg.data, dtype=np.float32)

    def pose_callback(self, msg: PoseStamped):
        """Handle incoming pose updates."""
        self.current_pose = {
            "x": msg.pose.position.x,
            "y": msg.pose.position.y,
            "z": msg.pose.position.z,
        }

    def timer_callback(self):
        """Regular timer callback for latent publishing."""
        # Encode current image if available
        if self.current_image is not None:
            self.current_latent = self._encode_image(self.current_image)
        else:
            # Generate dummy latent for testing
            self.current_latent = self._generate_dummy_latent()

        if self.current_latent is None:
            return

        # Publish latent
        self._publish_latent(self.latent_pub, self.current_latent)

        # Predict next latent if action is available
        if self.use_transition and self.current_action is not None:
            next_latent = self._predict_next(self.current_latent, self.current_action)
            if next_latent is not None:
                self._publish_latent(self.latent_next_pub, next_latent)

    def _encode_image(self, image: np.ndarray) -> Optional[np.ndarray]:
        """Encode image to latent vector."""
        if not TORCH_AVAILABLE:
            return self._generate_dummy_latent()

        try:
            # Resize image
            from PIL import Image as PILImage

            pil_img = PILImage.fromarray(image).resize(
                (self.image_size, self.image_size)
            )
            img_array = np.array(pil_img).astype(np.float32) / 255.0

            # Convert to tensor [1, C, H, W]
            img_tensor = torch.from_numpy(img_array).permute(2, 0, 1).unsqueeze(0)
            img_tensor = img_tensor.to(self.device)

            with torch.no_grad():
                if self.model is not None:
                    # Use full model (encoder + transition wrapper)
                    # For encoding only, pass zero action and retrieved
                    dummy_action = torch.zeros(1, self.action_dim, device=self.device)
                    dummy_retrieved = torch.zeros(1, 8, self.z_dim, device=self.device)
                    z = self.model(img_tensor, dummy_action, dummy_retrieved)
                else:
                    # Dummy encoding
                    z = torch.randn(1, self.z_dim, device=self.device)

            return z.squeeze(0).cpu().numpy()

        except Exception as e:
            self.get_logger().error(f"Encoding failed: {e}")
            return self._generate_dummy_latent()

    def _predict_next(self, z: np.ndarray, action: np.ndarray) -> Optional[np.ndarray]:
        """Predict next latent state."""
        if not TORCH_AVAILABLE or self.model is None:
            # Dummy prediction: add noise to current latent
            return z + np.random.randn(*z.shape) * 0.1

        try:
            # Convert to tensors
            z_tensor = torch.from_numpy(z).unsqueeze(0).to(self.device)
            action_tensor = torch.from_numpy(action).unsqueeze(0).to(self.device)
            dummy_retrieved = torch.zeros(1, 8, self.z_dim, device=self.device)

            # Create dummy image (model expects img, action, retrieved)
            dummy_img = torch.zeros(
                1, 3, self.image_size, self.image_size, device=self.device
            )

            with torch.no_grad():
                z_next = self.model(dummy_img, action_tensor, dummy_retrieved)

            return z_next.squeeze(0).cpu().numpy()

        except Exception as e:
            self.get_logger().error(f"Prediction failed: {e}")
            return None

    def _generate_dummy_latent(self) -> np.ndarray:
        """Generate dummy latent for testing without camera."""
        return np.random.randn(self.z_dim).astype(np.float32) * 0.1

    def _publish_latent(self, publisher, latent: np.ndarray):
        """Publish latent vector as Float32MultiArray."""
        msg = Float32MultiArray()
        msg.data = latent.tolist()
        msg.layout.dim = [
            MultiArrayDimension(label="z", size=len(latent), stride=len(latent))
        ]
        publisher.publish(msg)


def main(args=None):
    """Main entry point."""
    rclpy.init(args=args)

    node = LatentPublisher()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


def main_standalone():
    """Standalone entry point with command-line args (for Docker)."""
    import argparse

    parser = argparse.ArgumentParser(description="Spatial-RAG Latent Publisher")
    parser.add_argument(
        "--model-path", type=str, default="", help="Path to TorchScript model"
    )
    parser.add_argument("--z-dim", type=int, default=32, help="Latent dimension")
    parser.add_argument("--action-dim", type=int, default=2, help="Action dimension")
    parser.add_argument("--image-size", type=int, default=64, help="Image size")
    parser.add_argument(
        "--publish-rate", type=float, default=20.0, help="Publish rate Hz"
    )
    parser.add_argument(
        "--camera-topic", type=str, default="/camera/image_raw", help="Camera topic"
    )
    parser.add_argument("--device", type=str, default="", help="Device (cpu/cuda)")
    args = parser.parse_args()

    # Convert args to ROS2 parameter format
    ros_args = [
        "--ros-args",
        "-p",
        f"model_path:={args.model_path}",
        "-p",
        f"z_dim:={args.z_dim}",
        "-p",
        f"action_dim:={args.action_dim}",
        "-p",
        f"image_size:={args.image_size}",
        "-p",
        f"publish_rate:={args.publish_rate}",
        "-p",
        f"camera_topic:={args.camera_topic}",
    ]
    if args.device:
        ros_args.extend(["-p", f"device:={args.device}"])

    main(ros_args)


if __name__ == "__main__":
    # Check if running with --model-path (standalone mode) or via ros2 run
    if len(sys.argv) > 1 and sys.argv[1].startswith("--"):
        main_standalone()
    else:
        main()
