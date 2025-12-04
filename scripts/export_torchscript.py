#!/usr/bin/env python3
"""
TorchScript Export Pipeline for Spatial-RAG World Model

Exports encoder + transition model into a single traced TorchScript module
for optimized inference. The exported model can be used with:
- Python (torch.jit.load)
- C++ (libtorch)
- Triton Inference Server
- ONNX conversion

Usage:
    python scripts/export_torchscript.py --out artifacts/encoder_transition.pt
    python scripts/export_torchscript.py --checkpoint checkpoints/model.pt --z-dim 512
"""

import argparse
import os
import sys
import time
from typing import Optional, Tuple

import torch
import torch.nn as nn

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.models.encoder import CNNEncoder, TinyEncoder
from src.models.transition import TransitionModel


class EncoderTransitionWrapper(nn.Module):
    """
    Wrapper module that combines encoder and transition for TorchScript tracing.

    Takes an image tensor, action, and optional retrieved context,
    and returns the predicted next latent state.

    This wrapper is designed to be traced (not scripted) for maximum compatibility.
    """

    def __init__(
        self,
        encoder: nn.Module,
        transition: nn.Module,
        z_dim: int,
        action_dim: int,
    ):
        super().__init__()
        self.encoder = encoder
        self.transition = transition
        self.z_dim = z_dim
        self.action_dim = action_dim

    def forward(
        self,
        img: torch.Tensor,
        action: torch.Tensor,
        retrieved: torch.Tensor,
    ) -> torch.Tensor:
        """
        Forward pass combining encoding and transition.

        Args:
            img: Input image tensor [B, C, H, W]
            action: Action vector [B, action_dim]
            retrieved: Retrieved latent context [B, K, z_dim]
                      Pass zeros tensor if no retrieval

        Returns:
            z_next: Predicted next latent [B, z_dim]
        """
        # Encode image to latent
        z, _ = self.encoder(img)

        # Check if retrieved is all zeros (no retrieval case)
        # For tracing, we always pass through transition with retrieved
        z_next, _ = self.transition(z, action, retrieved_z=retrieved)

        return z_next


class EncoderOnlyWrapper(nn.Module):
    """Wrapper for exporting just the encoder."""

    def __init__(self, encoder: nn.Module):
        super().__init__()
        self.encoder = encoder

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        """Encode image to latent."""
        z, _ = self.encoder(img)
        return z


class TransitionOnlyWrapper(nn.Module):
    """Wrapper for exporting just the transition model."""

    def __init__(self, transition: nn.Module):
        super().__init__()
        self.transition = transition

    def forward(
        self,
        z: torch.Tensor,
        action: torch.Tensor,
        retrieved: torch.Tensor,
    ) -> torch.Tensor:
        """Predict next latent from current state and action."""
        z_next, _ = self.transition(z, action, retrieved_z=retrieved)
        return z_next


def load_checkpoint(
    checkpoint_path: str,
    encoder: nn.Module,
    transition: nn.Module,
    device: torch.device,
) -> Tuple[nn.Module, nn.Module]:
    """Load model weights from checkpoint."""
    if not os.path.exists(checkpoint_path):
        print(f"[WARNING] Checkpoint not found: {checkpoint_path}")
        return encoder, transition

    print(f"Loading checkpoint from {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location=device)

    # Handle different checkpoint formats
    if "encoder" in ckpt:
        try:
            encoder.load_state_dict(ckpt["encoder"], strict=False)
            print("  - Encoder weights loaded")
        except Exception as e:
            print(f"  - Could not load encoder: {e}")

    if "transition" in ckpt:
        try:
            transition.load_state_dict(ckpt["transition"], strict=False)
            print("  - Transition weights loaded")
        except Exception as e:
            print(f"  - Could not load transition: {e}")

    return encoder, transition


def export_combined_model(
    encoder: nn.Module,
    transition: nn.Module,
    z_dim: int,
    action_dim: int,
    image_size: int,
    topk: int,
    output_path: str,
    device: torch.device,
):
    """Export combined encoder + transition model."""
    print("\nExporting combined encoder+transition model...")

    # Create wrapper
    wrapper = (
        EncoderTransitionWrapper(
            encoder=encoder,
            transition=transition,
            z_dim=z_dim,
            action_dim=action_dim,
        )
        .to(device)
        .eval()
    )

    # Create example inputs for tracing
    batch_size = 1
    dummy_img = torch.randn(batch_size, 3, image_size, image_size, device=device)
    dummy_action = torch.randn(batch_size, action_dim, device=device)
    dummy_retrieved = torch.zeros(batch_size, topk, z_dim, device=device)

    # Trace the model
    print(f"  - Tracing with image size {image_size}x{image_size}")
    print(f"  - Z dimension: {z_dim}")
    print(f"  - Action dimension: {action_dim}")
    print(f"  - Retrieved context: {topk} x {z_dim}")

    with torch.no_grad():
        traced = torch.jit.trace(
            wrapper,
            (dummy_img, dummy_action, dummy_retrieved),
            strict=False,
        )

    # Optimize for inference
    traced = torch.jit.optimize_for_inference(traced)

    # Save
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    traced.save(output_path)
    print(f"  - Saved to {output_path}")

    # Verify
    print("\nVerifying exported model...")
    loaded = torch.jit.load(output_path, map_location=device)
    with torch.no_grad():
        output = loaded(dummy_img, dummy_action, dummy_retrieved)
    print(f"  - Output shape: {output.shape}")
    print(f"  - Output range: [{output.min():.4f}, {output.max():.4f}]")

    return output_path


def export_encoder_only(
    encoder: nn.Module,
    image_size: int,
    output_path: str,
    device: torch.device,
):
    """Export encoder-only model."""
    print("\nExporting encoder-only model...")

    wrapper = EncoderOnlyWrapper(encoder).to(device).eval()

    dummy_img = torch.randn(1, 3, image_size, image_size, device=device)

    with torch.no_grad():
        traced = torch.jit.trace(wrapper, dummy_img, strict=False)

    traced = torch.jit.optimize_for_inference(traced)
    traced.save(output_path)
    print(f"  - Saved to {output_path}")

    return output_path


def export_transition_only(
    transition: nn.Module,
    z_dim: int,
    action_dim: int,
    topk: int,
    output_path: str,
    device: torch.device,
):
    """Export transition-only model."""
    print("\nExporting transition-only model...")

    wrapper = TransitionOnlyWrapper(transition).to(device).eval()

    dummy_z = torch.randn(1, z_dim, device=device)
    dummy_action = torch.randn(1, action_dim, device=device)
    dummy_retrieved = torch.zeros(1, topk, z_dim, device=device)

    with torch.no_grad():
        traced = torch.jit.trace(
            wrapper,
            (dummy_z, dummy_action, dummy_retrieved),
            strict=False,
        )

    traced = torch.jit.optimize_for_inference(traced)
    traced.save(output_path)
    print(f"  - Saved to {output_path}")

    return output_path


def benchmark_model(
    model_path: str, device: torch.device, warmup: int = 10, runs: int = 100
):
    """Benchmark inference latency of exported model."""
    print(f"\nBenchmarking {model_path}...")

    model = torch.jit.load(model_path, map_location=device)
    model.eval()

    # Infer input shapes from model
    # For combined model: img, action, retrieved
    dummy_img = torch.randn(1, 3, 64, 64, device=device)
    dummy_action = torch.randn(1, 2, device=device)
    dummy_retrieved = torch.zeros(1, 8, 32, device=device)

    # Warmup
    with torch.no_grad():
        for _ in range(warmup):
            try:
                _ = model(dummy_img, dummy_action, dummy_retrieved)
            except TypeError:
                # Might be encoder-only
                _ = model(dummy_img)
                break

    # Benchmark
    if device.type == "cuda":
        torch.cuda.synchronize()

    latencies = []
    with torch.no_grad():
        for _ in range(runs):
            t0 = time.perf_counter()
            try:
                _ = model(dummy_img, dummy_action, dummy_retrieved)
            except TypeError:
                _ = model(dummy_img)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            latencies.append((t1 - t0) * 1000)

    import statistics

    print(f"  - Mean latency: {statistics.mean(latencies):.3f} ms")
    print(f"  - Std latency:  {statistics.stdev(latencies):.3f} ms")
    print(f"  - Min latency:  {min(latencies):.3f} ms")
    print(f"  - Max latency:  {max(latencies):.3f} ms")


def main():
    parser = argparse.ArgumentParser(
        description="Export Spatial-RAG models to TorchScript"
    )
    parser.add_argument(
        "--out",
        type=str,
        default="artifacts/encoder_transition.pt",
        help="Output path for exported model",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="",
        help="Path to checkpoint file (optional)",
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
        "--image-size",
        type=int,
        default=64,
        help="Input image size (H=W)",
    )
    parser.add_argument(
        "--topk",
        type=int,
        default=8,
        help="Number of retrieved context vectors",
    )
    parser.add_argument(
        "--use-tiny",
        action="store_true",
        default=True,
        help="Use TinyEncoder (faster, for prototyping)",
    )
    parser.add_argument(
        "--use-resnet",
        action="store_true",
        help="Use full ResNet encoder",
    )
    parser.add_argument(
        "--export-separate",
        action="store_true",
        help="Also export encoder and transition as separate models",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run inference benchmark after export",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="",
        help="Device (cuda/cpu, auto-detected if not specified)",
    )

    args = parser.parse_args()

    # Device selection
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Create models
    if args.use_resnet:
        print("Using ResNet18 encoder")
        encoder = CNNEncoder(z_dim=args.z_dim, pretrained=False)
    else:
        print("Using TinyEncoder")
        encoder = TinyEncoder(z_dim=args.z_dim)

    transition = TransitionModel(
        z_dim=args.z_dim,
        action_dim=args.action_dim,
        hidden_dim=256,
        n_layers=1,
        n_heads=4,
    )

    # Load checkpoint if provided
    if args.checkpoint:
        encoder, transition = load_checkpoint(
            args.checkpoint, encoder, transition, device
        )

    # Move to device
    encoder = encoder.to(device).eval()
    transition = transition.to(device).eval()

    # Export combined model
    export_combined_model(
        encoder=encoder,
        transition=transition,
        z_dim=args.z_dim,
        action_dim=args.action_dim,
        image_size=args.image_size,
        topk=args.topk,
        output_path=args.out,
        device=device,
    )

    # Export separate models if requested
    if args.export_separate:
        base_path = os.path.splitext(args.out)[0]

        export_encoder_only(
            encoder=encoder,
            image_size=args.image_size,
            output_path=f"{base_path}_encoder.pt",
            device=device,
        )

        export_transition_only(
            transition=transition,
            z_dim=args.z_dim,
            action_dim=args.action_dim,
            topk=args.topk,
            output_path=f"{base_path}_transition.pt",
            device=device,
        )

    # Benchmark if requested
    if args.benchmark:
        benchmark_model(args.out, device)

    print("\nExport complete!")
    print(f"Model saved to: {args.out}")
    print("\nUsage:")
    print(f"  model = torch.jit.load('{args.out}')")
    print("  z_next = model(img, action, retrieved)")


if __name__ == "__main__":
    main()
