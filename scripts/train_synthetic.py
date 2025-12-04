#!/usr/bin/env python3
"""
Train Spatial-RAG World Model with Synthetic Data

Quick training script for testing and demonstration.
Uses tiny models for fast iteration.

Usage:
    python scripts/train_synthetic.py --epochs 20 --batch-size 32
"""

import argparse
import os
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch

from src.trainers.train_worldmodel import train_tiny


def main():
    parser = argparse.ArgumentParser(
        description="Train Spatial-RAG with synthetic data"
    )
    parser.add_argument(
        "--data-path",
        type=str,
        default="data/trajectories",
        help="Path to trajectory dataset",
    )
    parser.add_argument(
        "--epochs", type=int, default=20, help="Number of training epochs"
    )
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument(
        "--z-dim",
        type=int,
        default=32,
        help="Latent dimension (use 32 for tiny models)",
    )
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Device (cpu or cuda)",
    )
    parser.add_argument(
        "--no-retrieval",
        action="store_true",
        help="Disable retrieval-augmented training",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default="checkpoints",
        help="Directory to save checkpoints",
    )

    args = parser.parse_args()

    # Check if data exists
    if not os.path.exists(args.data_path):
        print(f"❌ Data path not found: {args.data_path}")
        print("💡 Generate synthetic data first:")
        print(f"   python scripts/simulate_env.py --out {args.data_path} --n 1200")
        sys.exit(1)

    # Create checkpoint directory
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    print("=" * 60)
    print("SPATIAL-RAG WORLD MODEL TRAINING")
    print("=" * 60)
    print(f"Data path:     {args.data_path}")
    print(f"Epochs:        {args.epochs}")
    print(f"Batch size:    {args.batch_size}")
    print(f"Z dimension:   {args.z_dim}")
    print(f"Learning rate: {args.lr}")
    print(f"Device:        {args.device}")
    print(f"Retrieval:     {not args.no_retrieval}")
    print("=" * 60)

    # Train
    results = train_tiny(
        data_path=args.data_path,
        epochs=args.epochs,
        batch_size=args.batch_size,
        z_dim=args.z_dim,
        lr=args.lr,
        use_retrieval=not args.no_retrieval,
        device=args.device,
    )

    # Save checkpoint
    checkpoint_path = os.path.join(args.checkpoint_dir, "model.pt")
    torch.save(
        {
            "encoder": results["encoder"].state_dict(),
            "transition": results["transition"].state_dict(),
            "decoder": results["decoder"].state_dict(),
            "z_dim": args.z_dim,
            "action_dim": 2,
            "losses": results["losses"],
            "final_loss": results["final_loss"],
        },
        checkpoint_path,
    )

    print("\n" + "=" * 60)
    print("✅ TRAINING COMPLETE")
    print("=" * 60)
    print(f"Final loss:    {results['final_loss']:.6f}")
    print(f"Checkpoint:    {checkpoint_path}")
    print("\n💡 Next steps:")
    print("   1. Test the model: python scripts/export_torchscript.py")
    print("   2. Restart API: docker compose restart api")
    print("   3. Try rollout in UI: http://localhost:3000")
    print("=" * 60)


if __name__ == "__main__":
    main()
