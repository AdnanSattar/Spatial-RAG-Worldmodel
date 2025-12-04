#!/usr/bin/env python3
"""
Webcam Bridge Node for ROS2

HTTP server that receives webcam frames from Windows host
and publishes them to ROS2 topics.

This allows Windows webcam → Docker ROS2 integration.

Usage:
    # In Docker container
    python3 webcam_bridge_node.py --port 8081

    # From Windows host
    python scripts/webcam_bridge.py --mode ros2 --ros2-url http://localhost:8081
"""

import argparse
import base64
import io
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Float32MultiArray, Header


class WebcamBridgeNode(Node):
    """ROS2 node that publishes images received via HTTP."""

    def __init__(self):
        super().__init__("webcam_bridge")

        # Publishers
        self.image_pub = self.create_publisher(Image, "/camera/image_raw", 10)

        # Stats
        self.frame_count = 0
        self.last_frame_time = time.time()

        self.get_logger().info("Webcam Bridge Node initialized")
        self.get_logger().info("Waiting for frames from HTTP bridge...")

    def publish_image(self, image_data: bytes, width: int, height: int, encoding: str):
        """Publish image data to ROS2 topic."""
        msg = Image()
        msg.header = Header()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "camera"

        msg.height = height
        msg.width = width
        msg.encoding = encoding
        msg.is_bigendian = 0
        msg.step = width * 3  # RGB8 = 3 bytes per pixel
        msg.data = list(image_data)

        self.image_pub.publish(msg)

        self.frame_count += 1
        if self.frame_count % 10 == 0:
            fps = 10 / (time.time() - self.last_frame_time)
            self.get_logger().info(
                f"Published {self.frame_count} frames, FPS: {fps:.1f}"
            )
            self.last_frame_time = time.time()


# Global node reference for HTTP handler
ros_node = None


class BridgeHTTPHandler(BaseHTTPRequestHandler):
    """HTTP handler for receiving webcam frames."""

    def log_message(self, format, *args):
        """Suppress default logging."""
        pass

    def do_POST(self):
        """Handle POST requests."""
        global ros_node

        if self.path == "/publish/camera":
            try:
                content_length = int(self.headers["Content-Length"])
                post_data = self.rfile.read(content_length)
                data = json.loads(post_data.decode("utf-8"))

                # Decode base64 image
                image_b64 = data.get("image", "")
                width = data.get("width", 64)
                height = data.get("height", 64)
                encoding = data.get("encoding", "rgb8")

                if image_b64:
                    # Decode base64 to bytes
                    from PIL import Image as PILImage

                    img_bytes = base64.b64decode(image_b64)
                    img = PILImage.open(io.BytesIO(img_bytes)).convert("RGB")
                    img = img.resize((width, height))
                    img_data = np.array(img).tobytes()

                    # Publish to ROS2
                    if ros_node:
                        ros_node.publish_image(img_data, width, height, encoding)

                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(json.dumps({"status": "ok"}).encode())
                else:
                    self.send_response(400)
                    self.end_headers()

            except Exception as e:
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"error": str(e)}).encode())

        else:
            self.send_response(404)
            self.end_headers()

    def do_GET(self):
        """Handle GET requests (health check)."""
        if self.path == "/health":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            response = {
                "status": "ok",
                "frames_received": ros_node.frame_count if ros_node else 0,
            }
            self.wfile.write(json.dumps(response).encode())
        else:
            self.send_response(404)
            self.end_headers()


def run_http_server(port):
    """Run HTTP server in a thread."""
    server = HTTPServer(("0.0.0.0", port), BridgeHTTPHandler)
    print(f"[HTTP] Bridge server listening on port {port}")
    server.serve_forever()


def main():
    global ros_node

    parser = argparse.ArgumentParser(description="Webcam Bridge Node")
    parser.add_argument("--port", type=int, default=8081, help="HTTP server port")
    args = parser.parse_args()

    # Initialize ROS2
    rclpy.init()
    ros_node = WebcamBridgeNode()

    # Start HTTP server in background thread
    http_thread = threading.Thread(
        target=run_http_server, args=(args.port,), daemon=True
    )
    http_thread.start()

    print(f"[ROS2] Webcam bridge ready!")
    print(f"[ROS2] Send frames to: http://localhost:{args.port}/publish/camera")

    try:
        rclpy.spin(ros_node)
    except KeyboardInterrupt:
        pass
    finally:
        ros_node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
