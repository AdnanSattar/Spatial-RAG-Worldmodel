#!/usr/bin/env python3
"""
Train Policy Network for Autonomous Robot Control

Training modes:
1. Imitation Learning (Behavior Cloning) - Learn from expert demonstrations
2. Reinforcement Learning (PPO) - Learn from rewards

Usage:
    # Train from demonstrations (ROS2 bag file)
    python scripts/train_policy.py --mode imitation --data robot_data/

    # Train with reinforcement learning (requires simulator)
    python scripts/train_policy.py --mode ppo --episodes 1000
"""

import argparse
import json
import os

# Add parent directory to path
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).parent.parent))

from ros2_ws.src.spatial_rag_ros.spatial_rag_ros.policy_network import (
    GoalConditionedPolicy,
    PolicyNetwork,
    imitation_loss,
)

# ============================================================================
# Dataset for Imitation Learning
# ============================================================================


class DemonstrationDataset(Dataset):
    """Dataset of expert demonstrations for behavior cloning."""

    def __init__(self, data_path: str):
        self.data_path = Path(data_path)
        self.samples = []

        # Load all demonstration files
        for file_path in self.data_path.glob("*.json"):
            with open(file_path) as f:
                data = json.load(f)
                self.samples.extend(data)

        # Also try loading from .npy files
        for file_path in self.data_path.glob("*.npy"):
            data = np.load(file_path, allow_pickle=True)
            if isinstance(data, np.ndarray) and len(data.shape) == 0:
                data = data.item()
            if isinstance(data, dict):
                self.samples.append(data)
            elif isinstance(data, list):
                self.samples.extend(data)

        print(f"Loaded {len(self.samples)} demonstration samples")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sample = self.samples[idx]

        z_current = torch.tensor(sample["z_current"], dtype=torch.float32)
        z_next = torch.tensor(
            sample.get("z_next", sample["z_current"]), dtype=torch.float32
        )
        action = torch.tensor(sample["action"], dtype=torch.float32)

        return z_current, z_next, action


def create_synthetic_demonstrations(
    num_samples: int = 1000,
    latent_dim: int = 32,
    action_dim: int = 2,
    output_path: str = "data/synthetic_demos",
) -> str:
    """
    Create synthetic demonstrations for testing.

    Simple rules:
    - If first latent dim > 0: go forward
    - If first latent dim < 0: turn
    """
    os.makedirs(output_path, exist_ok=True)

    samples = []
    for i in range(num_samples):
        z_current = np.random.randn(latent_dim).astype(np.float32)
        z_next = z_current + np.random.randn(latent_dim).astype(np.float32) * 0.1

        # Simple expert policy
        if z_current[0] > 0:
            action = np.array([0.5, 0.0], dtype=np.float32)  # Forward
        else:
            action = np.array([0.1, 0.5], dtype=np.float32)  # Turn

        samples.append(
            {
                "z_current": z_current.tolist(),
                "z_next": z_next.tolist(),
                "action": action.tolist(),
            }
        )

    # Save
    output_file = Path(output_path) / "synthetic_demos.json"
    with open(output_file, "w") as f:
        json.dump(samples, f)

    print(f"Created {num_samples} synthetic demonstrations at {output_file}")
    return output_path


# ============================================================================
# Training Functions
# ============================================================================


def train_imitation(
    policy: PolicyNetwork,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 100,
    lr: float = 1e-3,
    device: str = "cpu",
    save_path: str = "checkpoints/policy.pt",
) -> Dict:
    """
    Train policy using behavior cloning (imitation learning).
    """
    policy = policy.to(device)
    optimizer = optim.AdamW(policy.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_loss = float("inf")
    history = {"train_loss": [], "val_loss": []}

    print(f"\n{'='*60}")
    print(f"Training Policy Network (Behavior Cloning)")
    print(f"{'='*60}")
    print(f"Device: {device}")
    print(f"Epochs: {epochs}")
    print(f"Learning rate: {lr}")
    print(f"{'='*60}\n")

    for epoch in range(epochs):
        # Training
        policy.train()
        train_losses = []

        for z_current, z_next, expert_action in train_loader:
            z_current = z_current.to(device)
            z_next = z_next.to(device)
            expert_action = expert_action.to(device)

            optimizer.zero_grad()
            loss = imitation_loss(policy, z_current, z_next, expert_action)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()

            train_losses.append(loss.item())

        # Validation
        policy.eval()
        val_losses = []

        with torch.no_grad():
            for z_current, z_next, expert_action in val_loader:
                z_current = z_current.to(device)
                z_next = z_next.to(device)
                expert_action = expert_action.to(device)

                loss = imitation_loss(policy, z_current, z_next, expert_action)
                val_losses.append(loss.item())

        train_loss = np.mean(train_losses)
        val_loss = np.mean(val_losses)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            torch.save(policy.state_dict(), save_path)

        scheduler.step()

        if (epoch + 1) % 10 == 0:
            print(
                f"Epoch {epoch+1:3d}/{epochs} | "
                f"Train Loss: {train_loss:.6f} | "
                f"Val Loss: {val_loss:.6f} | "
                f"Best: {best_val_loss:.6f}"
            )

    print(f"\n{'='*60}")
    print(f"Training complete! Best val loss: {best_val_loss:.6f}")
    print(f"Model saved to: {save_path}")
    print(f"{'='*60}\n")

    return history


# ============================================================================
# Evaluation
# ============================================================================


def evaluate_policy(
    policy: PolicyNetwork,
    test_loader: DataLoader,
    device: str = "cpu",
) -> Dict:
    """Evaluate policy on test data."""
    policy = policy.to(device)
    policy.eval()

    total_loss = 0.0
    total_samples = 0

    all_pred_actions = []
    all_expert_actions = []

    with torch.no_grad():
        for z_current, z_next, expert_action in test_loader:
            z_current = z_current.to(device)
            z_next = z_next.to(device)
            expert_action = expert_action.to(device)

            pred_action = policy(z_current, z_next)
            loss = F.mse_loss(pred_action, expert_action, reduction="sum")

            total_loss += loss.item()
            total_samples += z_current.size(0)

            all_pred_actions.append(pred_action.cpu().numpy())
            all_expert_actions.append(expert_action.cpu().numpy())

    all_pred_actions = np.concatenate(all_pred_actions)
    all_expert_actions = np.concatenate(all_expert_actions)

    mse = total_loss / total_samples
    mae = np.mean(np.abs(all_pred_actions - all_expert_actions))

    print(f"\n{'='*60}")
    print(f"Policy Evaluation Results")
    print(f"{'='*60}")
    print(f"MSE: {mse:.6f}")
    print(f"MAE: {mae:.6f}")
    print(f"Samples: {total_samples}")
    print(f"{'='*60}\n")

    return {
        "mse": mse,
        "mae": mae,
        "samples": total_samples,
    }


# ============================================================================
# Main
# ============================================================================


def main():
    parser = argparse.ArgumentParser(description="Train Policy Network")
    parser.add_argument(
        "--mode",
        choices=["imitation", "ppo", "synthetic"],
        default="synthetic",
        help="Training mode",
    )
    parser.add_argument(
        "--data",
        type=str,
        default="data/demonstrations",
        help="Path to demonstration data",
    )
    parser.add_argument("--epochs", type=int, default=100, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--latent-dim", type=int, default=32, help="Latent dimension")
    parser.add_argument("--action-dim", type=int, default=2, help="Action dimension")
    parser.add_argument("--device", type=str, default="cpu", help="Device")
    parser.add_argument(
        "--output",
        type=str,
        default="checkpoints/policy.pt",
        help="Output path for trained model",
    )
    parser.add_argument(
        "--synthetic-samples",
        type=int,
        default=5000,
        help="Number of synthetic samples to generate",
    )

    args = parser.parse_args()

    print(f"\n{'='*60}")
    print(f"Policy Network Training")
    print(f"{'='*60}")
    print(f"Mode: {args.mode}")
    print(f"Data path: {args.data}")
    print(f"{'='*60}\n")

    # Generate synthetic data if needed
    if args.mode == "synthetic":
        args.data = create_synthetic_demonstrations(
            num_samples=args.synthetic_samples,
            latent_dim=args.latent_dim,
            action_dim=args.action_dim,
        )
        args.mode = "imitation"

    if args.mode == "imitation":
        # Load data
        dataset = DemonstrationDataset(args.data)

        # Split into train/val
        train_size = int(0.8 * len(dataset))
        val_size = len(dataset) - train_size
        train_dataset, val_dataset = torch.utils.data.random_split(
            dataset, [train_size, val_size]
        )

        train_loader = DataLoader(
            train_dataset, batch_size=args.batch_size, shuffle=True
        )
        val_loader = DataLoader(val_dataset, batch_size=args.batch_size)

        # Create policy
        policy = PolicyNetwork(
            latent_dim=args.latent_dim,
            action_dim=args.action_dim,
        )

        # Train
        history = train_imitation(
            policy=policy,
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=args.epochs,
            lr=args.lr,
            device=args.device,
            save_path=args.output,
        )

        # Evaluate
        evaluate_policy(policy, val_loader, device=args.device)

    elif args.mode == "ppo":
        print("PPO training not yet implemented.")
        print("For RL training, you need:")
        print("  1. A simulator environment")
        print("  2. Reward function design")
        print("  3. PPO implementation (use stable-baselines3)")

    print("\nDone!")


if __name__ == "__main__":
    main()
