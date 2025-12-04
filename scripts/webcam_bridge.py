#!/usr/bin/env python3
"""
Webcam Bridge for Spatial-RAG

Captures frames from Windows webcam and sends to:
1. FastAPI server for encoding
2. ROS2 topics (via bridge node)

This script runs on Windows (outside Docker) and bridges
the webcam to the Docker/ROS2 environment.

Usage:
    # Stream to FastAPI (simplest)
    python scripts/webcam_bridge.py --mode api --camera 0

    # Stream with live display
    python scripts/webcam_bridge.py --mode api --camera 0 --display

    # Save frames for testing
    python scripts/webcam_bridge.py --mode save --camera 0 --output data/webcam_frames
"""

import argparse
import base64
import io
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import requests
from PIL import Image


def capture_frame(cap, size=64):
    """Capture and preprocess a frame from webcam."""
    ret, frame = cap.read()
    if not ret:
        return None, None

    # Convert BGR to RGB
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Resize for model
    frame_resized = cv2.resize(frame_rgb, (size, size))

    return frame, frame_resized


def frame_to_base64(frame):
    """Convert numpy frame to base64 string."""
    pil_img = Image.fromarray(frame)
    buffer = io.BytesIO()
    pil_img.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def stream_to_api(
    camera_id, api_url, fps=10, display=False, size=64, ros2_bridge_url=None
):
    """Stream webcam frames to FastAPI server and optionally forward to ROS2."""
    print(f"Opening camera {camera_id}...")
    cap = cv2.VideoCapture(camera_id)

    if not cap.isOpened():
        print(f"ERROR: Could not open camera {camera_id}")
        print("Try different camera IDs: 0, 1, 2...")
        return

    # Set camera resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print(f"Streaming to {api_url} at {fps} FPS")
    if ros2_bridge_url:
        print(f"Forwarding latent vectors to ROS2: {ros2_bridge_url}")
    print("Press Ctrl+C to stop")

    frame_delay = 1.0 / fps
    frame_count = 0
    start_time = time.time()

    try:
        while True:
            loop_start = time.time()

            # Capture frame
            frame_display, frame_small = capture_frame(cap, size)
            if frame_display is None:
                continue

            frame_count += 1

            # Send to API
            try:
                # Convert to base64 for streaming endpoint
                img_b64 = frame_to_base64(frame_small)

                response = requests.post(
                    f"{api_url}/webcam/stream-encode",
                    json={"image_b64": img_b64, "predict_next": True},
                    timeout=5,
                )

                if response.status_code == 200:
                    result = response.json()
                    latent = result.get("z", [])
                    latent_next = result.get("z_next", None)

                    # Forward to ROS2 bridge if enabled
                    if ros2_bridge_url and latent:
                        try:
                            ros2_payload = {"latent": latent}
                            if latent_next:
                                ros2_payload["latent_next"] = latent_next
                            requests.post(
                                f"{ros2_bridge_url}/latent",
                                json=ros2_payload,
                                timeout=1,
                            )
                        except requests.exceptions.RequestException:
                            pass  # Don't block on ROS2 errors

                    # Print latent summary
                    if latent:
                        mean_val = sum(latent) / len(latent)
                        ros2_status = " → ROS2" if ros2_bridge_url else ""
                        pred_status = " +pred" if latent_next else ""
                        print(
                            f"\rFrame {frame_count}: z={mean_val:.4f}, "
                            f"FPS={frame_count/(time.time()-start_time):.1f}{ros2_status}{pred_status}",
                            end="",
                        )
                else:
                    print(f"\rAPI error: {response.status_code}", end="")

            except requests.exceptions.RequestException as e:
                print(f"\rConnection error: {e}", end="")

            # Display if requested
            if display:
                # Add latent info to display
                cv2.putText(
                    frame_display,
                    f"Frame: {frame_count}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2,
                )
                cv2.imshow("Webcam Bridge", frame_display)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            # Maintain target FPS
            elapsed = time.time() - loop_start
            if elapsed < frame_delay:
                time.sleep(frame_delay - elapsed)

    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        cap.release()
        if display:
            cv2.destroyAllWindows()

    total_time = time.time() - start_time
    print(f"\nProcessed {frame_count} frames in {total_time:.1f}s")
    print(f"Average FPS: {frame_count/total_time:.1f}")


def stream_to_ros2(camera_id, ros2_bridge_url, fps=20, display=False, size=64):
    """Stream webcam frames to ROS2 bridge endpoint."""
    print(f"Opening camera {camera_id}...")
    cap = cv2.VideoCapture(camera_id)

    if not cap.isOpened():
        print(f"ERROR: Could not open camera {camera_id}")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print(f"Streaming to ROS2 bridge at {fps} FPS")
    print("Press Ctrl+C to stop")

    frame_delay = 1.0 / fps
    frame_count = 0

    try:
        while True:
            loop_start = time.time()

            frame_display, frame_small = capture_frame(cap, size)
            if frame_display is None:
                continue

            frame_count += 1

            # Send to ROS2 bridge
            try:
                img_base64 = frame_to_base64(frame_small)
                payload = {
                    "image": img_base64,
                    "width": size,
                    "height": size,
                    "encoding": "rgb8",
                    "timestamp": time.time(),
                }

                response = requests.post(
                    f"{ros2_bridge_url}/publish/camera",
                    json=payload,
                    timeout=2,
                )

                if response.status_code == 200:
                    print(f"\rFrame {frame_count} published", end="")

            except requests.exceptions.RequestException as e:
                print(f"\rBridge error: {e}", end="")

            if display:
                cv2.imshow("Webcam Bridge", frame_display)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            elapsed = time.time() - loop_start
            if elapsed < frame_delay:
                time.sleep(frame_delay - elapsed)

    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        cap.release()
        if display:
            cv2.destroyAllWindows()


def save_frames(camera_id, output_dir, num_frames=100, fps=2, size=64):
    """Save webcam frames to disk for testing."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    print(f"Opening camera {camera_id}...")
    cap = cv2.VideoCapture(camera_id)

    if not cap.isOpened():
        print(f"ERROR: Could not open camera {camera_id}")
        return

    print(f"Saving {num_frames} frames to {output_dir}")
    frame_delay = 1.0 / fps

    for i in range(num_frames):
        ret, frame = cap.read()
        if not ret:
            continue

        # Save full and resized
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_resized = cv2.resize(frame_rgb, (size, size))

        # Save resized frame
        img = Image.fromarray(frame_resized)
        img.save(output_path / f"frame_{i:04d}.png")

        print(f"\rSaved frame {i+1}/{num_frames}", end="")
        time.sleep(frame_delay)

    cap.release()
    print(f"\nSaved {num_frames} frames to {output_dir}")


def list_cameras():
    """List available cameras."""
    print("Checking available cameras...")
    available = []

    for i in range(10):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                available.append((i, width, height))
                print(f"  Camera {i}: {width}x{height}")
            cap.release()

    if not available:
        print("  No cameras found!")
    return available


def main():
    parser = argparse.ArgumentParser(description="Webcam Bridge for Spatial-RAG")
    parser.add_argument(
        "--mode",
        choices=["api", "ros2", "save", "list"],
        default="api",
        help="Streaming mode",
    )
    parser.add_argument("--camera", type=int, default=0, help="Camera ID")
    parser.add_argument(
        "--api-url",
        default="http://localhost:8080",
        help="FastAPI server URL",
    )
    parser.add_argument(
        "--ros2-url",
        default="http://localhost:8081",
        help="ROS2 image bridge URL (for ros2 mode)",
    )
    parser.add_argument(
        "--ros2-bridge",
        default=None,
        help="ROS2 latent bridge URL for forwarding (e.g., http://localhost:8082)",
    )
    parser.add_argument("--fps", type=int, default=10, help="Target FPS")
    parser.add_argument("--size", type=int, default=64, help="Image size")
    parser.add_argument("--display", action="store_true", help="Show preview window")
    parser.add_argument("--output", default="data/webcam_frames", help="Output dir")
    parser.add_argument("--frames", type=int, default=100, help="Frames to save")

    args = parser.parse_args()

    if args.mode == "list":
        list_cameras()
    elif args.mode == "api":
        stream_to_api(
            args.camera,
            args.api_url,
            fps=args.fps,
            display=args.display,
            size=args.size,
            ros2_bridge_url=args.ros2_bridge,
        )
    elif args.mode == "ros2":
        stream_to_ros2(
            args.camera,
            args.ros2_url,
            fps=args.fps,
            display=args.display,
            size=args.size,
        )
    elif args.mode == "save":
        save_frames(
            args.camera,
            args.output,
            num_frames=args.frames,
            fps=args.fps,
            size=args.size,
        )


if __name__ == "__main__":
    main()
