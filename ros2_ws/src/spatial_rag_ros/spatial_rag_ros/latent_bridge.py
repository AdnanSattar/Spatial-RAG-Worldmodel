#!/usr/bin/env python3
"""
HTTP-to-ROS2 Latent Bridge

Receives latent vectors via HTTP POST and publishes them to ROS2 /latent topic.
This allows the Windows webcam_bridge.py to forward latent vectors to ROS2.
"""

import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray


class LatentBridgeNode(Node):
    """ROS2 node that publishes latent vectors received via HTTP."""

    def __init__(self):
        super().__init__("latent_bridge")

        # Publishers
        self.latent_pub = self.create_publisher(Float32MultiArray, "/latent", 10)
        self.latent_next_pub = self.create_publisher(
            Float32MultiArray, "/latent_next", 10
        )

        self.get_logger().info("Latent Bridge Node initialized")

    def publish_latent(self, latent_vector: list, is_prediction: bool = False):
        """Publish a latent vector to the appropriate topic."""
        msg = Float32MultiArray()
        msg.data = [float(x) for x in latent_vector]

        if is_prediction:
            self.latent_next_pub.publish(msg)
            self.get_logger().debug(f"Published latent_next: dim={len(latent_vector)}")
        else:
            self.latent_pub.publish(msg)
            self.get_logger().debug(f"Published latent: dim={len(latent_vector)}")


# Global node reference for HTTP handler
ros_node = None


class LatentHTTPHandler(BaseHTTPRequestHandler):
    """HTTP handler for receiving latent vectors."""

    def log_message(self, format, *args):
        # Suppress HTTP logging
        pass

    def do_POST(self):
        global ros_node

        if self.path == "/latent":
            try:
                content_length = int(self.headers["Content-Length"])
                post_data = self.rfile.read(content_length)
                data = json.loads(post_data.decode("utf-8"))

                latent = data.get("latent", [])
                latent_next = data.get("latent_next", None)

                if ros_node and latent:
                    ros_node.publish_latent(latent, is_prediction=False)

                if ros_node and latent_next:
                    ros_node.publish_latent(latent_next, is_prediction=True)

                self.send_response(200)
                self.send_header("Content-type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"status": "ok"}).encode())

            except Exception as e:
                self.send_response(500)
                self.send_header("Content-type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"error": str(e)}).encode())
        else:
            self.send_response(404)
            self.end_headers()

    def do_GET(self):
        if self.path == "/health":
            self.send_response(200)
            self.send_header("Content-type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"status": "healthy"}).encode())
        else:
            self.send_response(404)
            self.end_headers()


def run_http_server(port: int):
    """Run the HTTP server in a separate thread."""
    server = HTTPServer(("0.0.0.0", port), LatentHTTPHandler)
    print(f"[Bridge] HTTP server listening on port {port}")
    server.serve_forever()


def main(args=None):
    global ros_node

    parser = argparse.ArgumentParser(description="HTTP-to-ROS2 Latent Bridge")
    parser.add_argument("--port", type=int, default=8082, help="HTTP port to listen on")
    parsed_args, ros_args = parser.parse_known_args()

    rclpy.init(args=ros_args)
    ros_node = LatentBridgeNode()

    # Start HTTP server in background thread
    http_thread = threading.Thread(
        target=run_http_server, args=(parsed_args.port,), daemon=True
    )
    http_thread.start()

    ros_node.get_logger().info(f"Latent Bridge ready on port {parsed_args.port}")
    ros_node.get_logger().info(
        'POST /latent with {"latent": [...], "latent_next": [...]}'
    )

    try:
        rclpy.spin(ros_node)
    except KeyboardInterrupt:
        pass
    finally:
        ros_node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
