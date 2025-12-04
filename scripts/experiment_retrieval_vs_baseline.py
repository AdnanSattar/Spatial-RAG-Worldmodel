#!/usr/bin/env python3
"""
Experiment: Baseline vs Retrieval-Conditioned World Model

Compares 1-step latent prediction accuracy between:
1. Baseline transition model (no retrieval)
2. Retrieval-conditioned transition model (Spatial-RAG)

Outputs:
    logs/experiment_results.csv with per-epoch metrics

Usage:
    python scripts/experiment_retrieval_vs_baseline.py
"""

import csv
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.datasets.trajectory_dataset import TrajectoryDataset, collate_trajectory_batch

# ============================================================================
# Tiny Models for Quick Experiments
# ============================================================================


class TinyEncoder(nn.Module):
    """Lightweight encoder for experiments."""

    def __init__(self, z_dim: int = 32):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.fc = nn.Linear(128, z_dim)

    def forward(self, x):
        h = self.conv(x)
        h = h.view(h.size(0), -1)
        return self.fc(h)


class BaselineTransition(nn.Module):
    """Baseline transition without retrieval."""

    def __init__(self, z_dim: int = 32, action_dim: int = 2):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(z_dim + action_dim, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, z_dim),
        )
        self.layer_norm = nn.LayerNorm(z_dim)

    def forward(self, z, a):
        x = torch.cat([z, a], dim=-1)
        out = self.fc(x) + z  # Residual
        return self.layer_norm(out)


class RetrievalTransition(nn.Module):
    """Retrieval-conditioned transition model."""

    def __init__(self, z_dim: int = 32, action_dim: int = 2, k: int = 4):
        super().__init__()
        self.k = k
        self.fc1 = nn.Sequential(
            nn.Linear(z_dim + action_dim, 128), nn.ReLU(inplace=True)
        )
        self.proj = nn.Linear(128, z_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=z_dim, num_heads=4, batch_first=True
        )
        self.out = nn.Sequential(nn.Linear(z_dim, z_dim), nn.LayerNorm(z_dim))

    def forward(self, z, a, retrieved):
        h = self.fc1(torch.cat([z, a], dim=-1))
        h = self.proj(h)

        # Cross-attention with retrieved latents
        q = h.unsqueeze(1)  # [B, 1, z_dim]
        attn_out, _ = self.attn(query=q, key=retrieved, value=retrieved)
        attn_out = attn_out.squeeze(1)

        # Residual connection
        out = self.out(attn_out + z)
        return out


# ============================================================================
# Faiss Memory for Retrieval
# ============================================================================


class FaissMemory:
    """Simple Faiss-based memory for retrieval."""

    def __init__(self, z_dim: int):
        import faiss

        self.z_dim = z_dim
        self.index = faiss.IndexFlatIP(z_dim)
        self.vecs = []

    def add(self, vecs: np.ndarray):
        """Add normalized vectors."""
        import faiss

        vecs = vecs.astype("float32")
        faiss.normalize_L2(vecs)
        self.index.add(vecs)
        self.vecs.append(vecs)

    def search(self, query: np.ndarray, k: int = 4) -> np.ndarray:
        """Search for k nearest neighbors."""
        import faiss

        query = query.astype("float32").copy()
        faiss.normalize_L2(query)

        D, I = self.index.search(query, k)

        # Get all stored vectors
        all_vecs = np.vstack(self.vecs) if self.vecs else np.zeros((0, self.z_dim))

        retrieved = []
        for row in I:
            valid_idx = row[row >= 0]
            if len(valid_idx) == 0:
                retrieved.append(np.zeros((k, self.z_dim), dtype=np.float32))
            else:
                vecs = all_vecs[valid_idx]
                if len(vecs) < k:
                    pad = np.zeros((k - len(vecs), self.z_dim), dtype=np.float32)
                    vecs = np.vstack([vecs, pad])
                retrieved.append(vecs)

        return np.stack(retrieved, axis=0)


# ============================================================================
# Training Functions
# ============================================================================


def train_baseline_epoch(loader, encoder, transition, optimizer, device):
    """Train baseline model for one epoch."""
    encoder.train()
    transition.train()

    total_loss = 0.0
    n_batches = 0

    for batch in loader:
        obs_t = batch["obs_t"].to(device)
        obs_t1 = batch["obs_t1"].to(device)
        actions = batch["action_t"].to(device)

        # Encode
        z_t = encoder(obs_t)
        with torch.no_grad():
            z_t1_true = encoder(obs_t1)

        # Predict
        z_t1_pred = transition(z_t, actions)

        # Loss
        loss = F.mse_loss(z_t1_pred, z_t1_true)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(n_batches, 1)


def train_retrieval_epoch(loader, encoder, transition, optimizer, memory, device, k=4):
    """Train retrieval model for one epoch."""
    encoder.train()
    transition.train()

    total_loss = 0.0
    n_batches = 0

    for batch in loader:
        obs_t = batch["obs_t"].to(device)
        obs_t1 = batch["obs_t1"].to(device)
        actions = batch["action_t"].to(device)

        # Encode
        z_t = encoder(obs_t)
        with torch.no_grad():
            z_t1_true = encoder(obs_t1)

        # Add to memory
        z_np = z_t.detach().cpu().numpy()
        memory.add(z_np)

        # Retrieve
        if memory.index.ntotal >= k:
            retrieved_np = memory.search(z_np, k=k)
            retrieved = torch.from_numpy(retrieved_np).to(device)
        else:
            retrieved = torch.zeros(z_t.size(0), k, z_t.size(1), device=device)

        # Predict with retrieval
        z_t1_pred = transition(z_t, actions, retrieved)

        # Loss
        loss = F.mse_loss(z_t1_pred, z_t1_true)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(n_batches, 1)


# ============================================================================
# Main Experiment
# ============================================================================


def run_experiment(
    data_path: str = "data/trajectories",
    epochs: int = 6,
    batch_size: int = 32,
    z_dim: int = 32,
    lr: float = 1e-3,
    k: int = 4,
    output_dir: str = "logs",
):
    """
    Run baseline vs retrieval comparison experiment.

    Args:
        data_path: Path to trajectory dataset
        epochs: Number of training epochs
        batch_size: Training batch size
        z_dim: Latent dimension
        lr: Learning rate
        k: Number of retrieved neighbors
        output_dir: Directory for results
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running experiment on: {device}")

    # Check for dataset
    if not os.path.exists(os.path.join(data_path, "index.json")):
        print(f"Dataset not found at {data_path}")
        print("Generating synthetic data...")

        # Import and run simulator
        from scripts.simulate_env import generate_dataset

        generate_dataset(data_path, n=1200)

    # Load dataset
    dataset = TrajectoryDataset(data_path)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_trajectory_batch,
        drop_last=True,
    )
    print(f"Dataset size: {len(dataset)} samples")

    # Initialize models - Baseline
    encoder_baseline = TinyEncoder(z_dim=z_dim).to(device)
    transition_baseline = BaselineTransition(z_dim=z_dim).to(device)
    opt_baseline = optim.Adam(
        list(encoder_baseline.parameters()) + list(transition_baseline.parameters()),
        lr=lr,
    )

    # Initialize models - Retrieval
    encoder_retrieval = TinyEncoder(z_dim=z_dim).to(device)
    transition_retrieval = RetrievalTransition(z_dim=z_dim, k=k).to(device)
    opt_retrieval = optim.Adam(
        list(encoder_retrieval.parameters()) + list(transition_retrieval.parameters()),
        lr=lr,
    )

    # Memory for retrieval
    memory = FaissMemory(z_dim=z_dim)

    # Seed memory with initial encodings
    print("Seeding memory...")
    encoder_retrieval.eval()
    with torch.no_grad():
        for batch in tqdm(loader, desc="Seeding"):
            obs = batch["obs_t"].to(device)
            z = encoder_retrieval(obs)
            memory.add(z.cpu().numpy())

    # Output setup
    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, "experiment_results.csv")

    # Write CSV header
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "baseline_mse", "retrieval_mse", "improvement"])

    # Training loop
    baseline_losses = []
    retrieval_losses = []

    print("\nTraining...")
    for epoch in range(epochs):
        # Train baseline
        bl_loss = train_baseline_epoch(
            loader, encoder_baseline, transition_baseline, opt_baseline, device
        )
        baseline_losses.append(bl_loss)

        # Train retrieval
        rl_loss = train_retrieval_epoch(
            loader,
            encoder_retrieval,
            transition_retrieval,
            opt_retrieval,
            memory,
            device,
            k=k,
        )
        retrieval_losses.append(rl_loss)

        improvement = bl_loss - rl_loss

        # Log
        print(
            f"Epoch {epoch}: baseline={bl_loss:.6f} retrieval={rl_loss:.6f} improvement={improvement:.6f}"
        )

        # Save to CSV
        with open(csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([epoch, bl_loss, rl_loss, improvement])

    # Summary
    print("\n" + "=" * 60)
    print("EXPERIMENT SUMMARY")
    print("=" * 60)
    print(f"Final baseline MSE:   {baseline_losses[-1]:.6f}")
    print(f"Final retrieval MSE:  {retrieval_losses[-1]:.6f}")
    print(f"Final improvement:    {baseline_losses[-1] - retrieval_losses[-1]:.6f}")
    print(f"\nResults saved to: {csv_path}")

    return {
        "baseline_losses": baseline_losses,
        "retrieval_losses": retrieval_losses,
        "csv_path": csv_path,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Baseline vs Retrieval Experiment")
    parser.add_argument("--data", type=str, default="data/trajectories")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--z-dim", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--output", type=str, default="logs")

    args = parser.parse_args()

    run_experiment(
        data_path=args.data,
        epochs=args.epochs,
        batch_size=args.batch_size,
        z_dim=args.z_dim,
        lr=args.lr,
        k=args.k,
        output_dir=args.output,
    )
