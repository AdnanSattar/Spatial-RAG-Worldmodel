#!/usr/bin/env python3
"""
Low-Latency Inference Runner for Spatial-RAG World Model

Loads a TorchScript-exported model and runs a tight inference loop
targeting 10ms cadence (100 Hz). Reports detailed latency statistics.

Use cases:
- Benchmark model inference speed
- Validate real-time control loop feasibility
- Test different hardware (CPU vs GPU)

Usage:
    python scripts/runner_inference.py --model artifacts/encoder_transition.pt
    python scripts/runner_inference.py --model artifacts/encoder_transition.pt --target-ms 10 --steps 1000
"""

import argparse
import os
import sys
import time
from typing import List, Optional, Tuple

import numpy as np
import torch

# Add src to path for optional imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


class InferenceRunner:
    """
    High-performance inference runner for TorchScript models.

    Implements a control loop that:
    1. Runs model inference
    2. Measures latency
    3. Sleeps to maintain target cadence
    4. Reports statistics

    Designed for real-time robotics control validation.
    """

    def __init__(
        self,
        model_path: str,
        device: Optional[str] = None,
        z_dim: int = 32,
        action_dim: int = 2,
        topk: int = 8,
        image_size: int = 64,
    ):
        """
        Initialize the inference runner.

        Args:
            model_path: Path to TorchScript model
            device: Device string (cuda/cpu), auto-detected if None
            z_dim: Latent dimension
            action_dim: Action dimension
            topk: Number of retrieved context vectors
            image_size: Input image size
        """
        self.model_path = model_path
        self.z_dim = z_dim
        self.action_dim = action_dim
        self.topk = topk
        self.image_size = image_size

        # Device selection
        if device:
            self.device = torch.device(device)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        print(f"[Runner] Device: {self.device}")
        print(f"[Runner] Model: {model_path}")

        # Load model
        self.model = self._load_model(model_path)

        # Pre-allocate tensors for zero-allocation inference
        self._setup_tensors()

    def _load_model(self, path: str) -> torch.jit.ScriptModule:
        """Load TorchScript model."""
        if not os.path.exists(path):
            raise FileNotFoundError(f"Model not found: {path}")

        print(f"[Runner] Loading model...")
        model = torch.jit.load(path, map_location=self.device)
        model.eval()

        # Determine model type by checking input count
        self.model_type = "combined"  # Default assumption

        print(f"[Runner] Model loaded successfully")
        return model

    def _setup_tensors(self):
        """Pre-allocate tensors for inference."""
        # Combined model inputs: img, action, retrieved
        self.img_tensor = torch.zeros(
            1,
            3,
            self.image_size,
            self.image_size,
            device=self.device,
            dtype=torch.float32,
        )
        self.action_tensor = torch.zeros(
            1, self.action_dim, device=self.device, dtype=torch.float32
        )
        self.retrieved_tensor = torch.zeros(
            1, self.topk, self.z_dim, device=self.device, dtype=torch.float32
        )

        # Output buffer
        self.output_tensor = None

    def warmup(self, iterations: int = 20):
        """
        Warm up the model with dummy inference.

        This ensures CUDA kernels are compiled and cached.
        """
        print(f"[Runner] Warming up ({iterations} iterations)...")

        with torch.no_grad():
            for _ in range(iterations):
                try:
                    self.output_tensor = self.model(
                        self.img_tensor, self.action_tensor, self.retrieved_tensor
                    )
                except TypeError:
                    # Encoder-only model
                    self.model_type = "encoder"
                    self.output_tensor = self.model(self.img_tensor)

        if self.device.type == "cuda":
            torch.cuda.synchronize()

        print(f"[Runner] Warmup complete. Model type: {self.model_type}")

    def run_inference(self) -> torch.Tensor:
        """Run single inference step (no timing)."""
        with torch.no_grad():
            if self.model_type == "combined":
                return self.model(
                    self.img_tensor, self.action_tensor, self.retrieved_tensor
                )
            else:
                return self.model(self.img_tensor)

    def run_loop(
        self,
        steps: int = 200,
        target_ms: float = 10.0,
        print_interval: int = 50,
    ) -> dict:
        """
        Run inference loop targeting specified cadence.

        Args:
            steps: Number of inference steps
            target_ms: Target loop time in milliseconds
            print_interval: Print progress every N steps

        Returns:
            Dictionary with latency statistics
        """
        print(f"\n[Runner] Starting {steps} steps @ {target_ms}ms target")
        print("-" * 50)

        latencies_ms: List[float] = []
        loop_times_ms: List[float] = []
        deadline_misses = 0

        target_s = target_ms / 1000.0

        for step in range(steps):
            loop_start = time.perf_counter()

            # Run inference
            inference_start = time.perf_counter()

            output = self.run_inference()

            if self.device.type == "cuda":
                torch.cuda.synchronize()

            inference_end = time.perf_counter()

            # Record latency
            inference_ms = (inference_end - inference_start) * 1000.0
            latencies_ms.append(inference_ms)

            # Calculate sleep time to maintain cadence
            elapsed = inference_end - loop_start
            sleep_time = max(0.0, target_s - elapsed)

            if sleep_time > 0:
                time.sleep(sleep_time)
            else:
                deadline_misses += 1

            loop_end = time.perf_counter()
            loop_times_ms.append((loop_end - loop_start) * 1000.0)

            # Progress reporting
            if (step + 1) % print_interval == 0:
                recent_latency = np.mean(latencies_ms[-print_interval:])
                print(
                    f"  Step {step + 1}/{steps}: " f"avg latency {recent_latency:.3f}ms"
                )

        print("-" * 50)

        # Compute statistics
        stats = self._compute_stats(latencies_ms, loop_times_ms, deadline_misses)
        self._print_stats(stats)

        return stats

    def _compute_stats(
        self,
        latencies_ms: List[float],
        loop_times_ms: List[float],
        deadline_misses: int,
    ) -> dict:
        """Compute latency statistics."""
        latencies = np.array(latencies_ms)
        loop_times = np.array(loop_times_ms)

        return {
            "count": len(latencies_ms),
            "deadline_misses": deadline_misses,
            "miss_rate": deadline_misses / len(latencies_ms),
            "inference": {
                "mean_ms": float(np.mean(latencies)),
                "std_ms": float(np.std(latencies)),
                "min_ms": float(np.min(latencies)),
                "max_ms": float(np.max(latencies)),
                "p50_ms": float(np.percentile(latencies, 50)),
                "p90_ms": float(np.percentile(latencies, 90)),
                "p95_ms": float(np.percentile(latencies, 95)),
                "p99_ms": float(np.percentile(latencies, 99)),
            },
            "loop": {
                "mean_ms": float(np.mean(loop_times)),
                "std_ms": float(np.std(loop_times)),
                "min_ms": float(np.min(loop_times)),
                "max_ms": float(np.max(loop_times)),
            },
            "throughput_hz": 1000.0 / float(np.mean(latencies)),
        }

    def _print_stats(self, stats: dict):
        """Print statistics in readable format."""
        print("\n[Results] Inference Latency:")
        inf = stats["inference"]
        print(f"  Mean:   {inf['mean_ms']:7.3f} ms")
        print(f"  Std:    {inf['std_ms']:7.3f} ms")
        print(f"  Min:    {inf['min_ms']:7.3f} ms")
        print(f"  Max:    {inf['max_ms']:7.3f} ms")
        print(f"  P50:    {inf['p50_ms']:7.3f} ms")
        print(f"  P90:    {inf['p90_ms']:7.3f} ms")
        print(f"  P95:    {inf['p95_ms']:7.3f} ms")
        print(f"  P99:    {inf['p99_ms']:7.3f} ms")

        print(f"\n[Results] Loop Performance:")
        loop = stats["loop"]
        print(f"  Mean loop time: {loop['mean_ms']:.3f} ms")
        print(
            f"  Deadline misses: {stats['deadline_misses']} "
            f"({stats['miss_rate']*100:.1f}%)"
        )

        print(f"\n[Results] Max throughput: {stats['throughput_hz']:.1f} Hz")

        # Feasibility assessment
        if inf["p95_ms"] < 10.0:
            print("\n✓ Suitable for 100 Hz control loop")
        elif inf["p95_ms"] < 20.0:
            print("\n~ Suitable for 50 Hz control loop")
        elif inf["p95_ms"] < 50.0:
            print("\n~ Suitable for 20 Hz control loop")
        else:
            print("\n✗ May need optimization for real-time control")

    def set_image(self, image: np.ndarray):
        """
        Set input image from numpy array.

        Args:
            image: Image array [H, W, C] or [C, H, W], values 0-255 or 0-1
        """
        if image.dtype == np.uint8:
            image = image.astype(np.float32) / 255.0

        if image.shape[-1] == 3:  # HWC -> CHW
            image = image.transpose(2, 0, 1)

        self.img_tensor[0] = torch.from_numpy(image)

    def set_action(self, action: np.ndarray):
        """Set action vector."""
        self.action_tensor[0] = torch.from_numpy(action.astype(np.float32))

    def set_retrieved(self, retrieved: np.ndarray):
        """Set retrieved context vectors."""
        self.retrieved_tensor[0] = torch.from_numpy(retrieved.astype(np.float32))


def run_comparison(runner: InferenceRunner, steps: int = 200):
    """Compare different batch sizes and scenarios."""
    print("\n" + "=" * 60)
    print("Running comparison benchmarks")
    print("=" * 60)

    # Standard inference
    print("\n[Scenario 1] Standard inference with retrieval context")
    runner.retrieved_tensor.normal_()  # Random retrieved context
    stats1 = runner.run_loop(steps=steps, target_ms=10.0)

    # No retrieval (zeros)
    print("\n[Scenario 2] Inference without retrieval (zeros)")
    runner.retrieved_tensor.zero_()
    stats2 = runner.run_loop(steps=steps, target_ms=10.0)

    # Summary
    print("\n" + "=" * 60)
    print("Comparison Summary")
    print("=" * 60)
    print(f"  With retrieval:    {stats1['inference']['mean_ms']:.3f} ms")
    print(f"  Without retrieval: {stats2['inference']['mean_ms']:.3f} ms")


def main():
    parser = argparse.ArgumentParser(
        description="Low-latency inference runner for TorchScript models"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="artifacts/encoder_transition.pt",
        help="Path to TorchScript model",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="",
        help="Device (cuda/cpu), auto-detected if empty",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=200,
        help="Number of inference steps",
    )
    parser.add_argument(
        "--target-ms",
        type=float,
        default=10.0,
        help="Target loop time in milliseconds",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=20,
        help="Number of warmup iterations",
    )
    parser.add_argument(
        "--z-dim",
        type=int,
        default=32,
        help="Latent dimension",
    )
    parser.add_argument(
        "--action-dim",
        type=int,
        default=2,
        help="Action dimension",
    )
    parser.add_argument(
        "--topk",
        type=int,
        default=8,
        help="Number of retrieved context vectors",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=64,
        help="Input image size",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Run comparison benchmarks",
    )
    parser.add_argument(
        "--image",
        type=str,
        default="",
        help="Path to test image (optional)",
    )

    args = parser.parse_args()

    # Check model exists
    if not os.path.exists(args.model):
        print(f"Error: Model not found at {args.model}")
        print("Run export_torchscript.py first to create the model.")
        sys.exit(1)

    # Create runner
    runner = InferenceRunner(
        model_path=args.model,
        device=args.device or None,
        z_dim=args.z_dim,
        action_dim=args.action_dim,
        topk=args.topk,
        image_size=args.image_size,
    )

    # Load test image if provided
    if args.image and os.path.exists(args.image):
        from PIL import Image

        img = Image.open(args.image).convert("RGB")
        img = img.resize((args.image_size, args.image_size))
        img_np = np.array(img)
        runner.set_image(img_np)
        print(f"[Runner] Loaded test image: {args.image}")

    # Warmup
    runner.warmup(iterations=args.warmup)

    # Run benchmark
    if args.compare:
        run_comparison(runner, steps=args.steps)
    else:
        stats = runner.run_loop(
            steps=args.steps,
            target_ms=args.target_ms,
        )

    print("\nRunner complete.")


if __name__ == "__main__":
    main()
