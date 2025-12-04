"""
Training Loop for Spatial-RAG World Model

Memory-augmented training with reconstruction and latent prediction losses.
Supports both baseline and retrieval-conditioned models.
"""

import os
from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.datasets.trajectory_dataset import TrajectoryDataset, collate_trajectory_batch
from src.models.decoder import SimpleDecoder, TinyDecoder
from src.models.encoder import CNNEncoder, TinyEncoder
from src.models.retrieval import TorchRetriever
from src.models.transition import BaselineTransition, TransitionModel
from src.utils.metrics import MetricsTracker


@dataclass
class TrainingConfig:
    """Configuration for world model training."""

    # Model
    z_dim: int = 512
    action_dim: int = 2

    # Training
    lr: float = 1e-4
    batch_size: int = 32
    epochs: int = 100
    weight_decay: float = 1e-5

    # Losses
    lambda_recon: float = 1.0
    lambda_latent: float = 0.5

    # Retrieval
    use_retrieval: bool = True
    topk: int = 8
    memory_size: int = 10000

    # Data
    data_path: str = "data/trajectories"
    num_workers: int = 4

    # Checkpointing
    ckpt_dir: str = "checkpoints"
    save_every: int = 10

    # Device
    device: str = "cpu"


def train(cfg: TrainingConfig):
    """
    Main training loop for world model.

    Args:
        cfg: Training configuration
    """
    device = torch.device(cfg.device)
    print(f"Training on device: {device}")

    # Create models
    encoder = CNNEncoder(z_dim=cfg.z_dim).to(device)
    transition = TransitionModel(z_dim=cfg.z_dim, action_dim=cfg.action_dim).to(device)
    decoder = SimpleDecoder(z_dim=cfg.z_dim).to(device)

    # Optimizer
    params = (
        list(encoder.parameters())
        + list(transition.parameters())
        + list(decoder.parameters())
    )
    optimizer = optim.Adam(params, lr=cfg.lr, weight_decay=cfg.weight_decay)

    # Memory store for retrieval
    if cfg.use_retrieval:
        memory = TorchRetriever(
            z_dim=cfg.z_dim, max_size=cfg.memory_size, device=cfg.device
        )
    else:
        memory = None

    # Dataset
    dataset = TrajectoryDataset(cfg.data_path)
    loader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        collate_fn=collate_trajectory_batch,
        drop_last=True,
    )

    # Create checkpoint directory
    os.makedirs(cfg.ckpt_dir, exist_ok=True)

    # Training loop
    for epoch in range(cfg.epochs):
        encoder.train()
        transition.train()
        decoder.train()

        metrics = MetricsTracker()
        pbar = tqdm(loader, desc=f"Epoch {epoch}")

        for batch in pbar:
            # Move to device
            obs_t = batch["obs_t"].to(device)
            obs_t1 = batch["obs_t1"].to(device)
            actions = batch["action_t"].to(device)
            poses = batch["pose_t"].cpu().numpy()
            ids = batch["id"]

            # Encode observations
            z_t, _ = encoder(obs_t)

            with torch.no_grad():
                z_t1_true, _ = encoder(obs_t1)

            # Update memory with current batch
            if memory is not None:
                positions = [{"x": float(p[0]), "y": float(p[1])} for p in poses]
                memory.add_batch(ids=ids, z_batch=z_t.detach(), positions=positions)

            # Retrieval
            if memory is not None and memory.count > cfg.topk:
                positions = [{"x": float(p[0]), "y": float(p[1])} for p in poses]
                retrieved_z, _ = memory.retrieve_batch(
                    z_t.detach(), k=cfg.topk, positions=positions, spatial_radius=50.0
                )
            else:
                retrieved_z = None

            # Predict next latent
            z_t1_pred, _ = transition(z_t, actions, retrieved_z)

            # Decode to reconstruction
            recon = decoder(z_t1_pred)

            # Resize target for reconstruction loss if needed
            if recon.shape[-2:] != obs_t1.shape[-2:]:
                obs_t1_resized = F.interpolate(
                    obs_t1, size=recon.shape[-2:], mode="bilinear", align_corners=False
                )
            else:
                obs_t1_resized = obs_t1

            # Losses
            loss_recon = F.mse_loss(recon, obs_t1_resized)
            loss_latent = F.mse_loss(z_t1_pred, z_t1_true)

            total_loss = cfg.lambda_recon * loss_recon + cfg.lambda_latent * loss_latent

            # Backward
            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()

            # Track metrics
            metrics.update("loss", total_loss.item())
            metrics.update("loss_recon", loss_recon.item())
            metrics.update("loss_latent", loss_latent.item())

            pbar.set_postfix(
                {
                    "loss": f"{total_loss.item():.4f}",
                    "recon": f"{loss_recon.item():.4f}",
                    "latent": f"{loss_latent.item():.4f}",
                }
            )

        # Log epoch summary
        print(f"Epoch {epoch}: {metrics.log_string()}")

        # Save checkpoint
        if (epoch + 1) % cfg.save_every == 0:
            checkpoint = {
                "epoch": epoch,
                "encoder": encoder.state_dict(),
                "transition": transition.state_dict(),
                "decoder": decoder.state_dict(),
                "optimizer": optimizer.state_dict(),
                "config": cfg.__dict__,
            }
            ckpt_path = os.path.join(cfg.ckpt_dir, f"model_epoch_{epoch}.pt")
            torch.save(checkpoint, ckpt_path)
            print(f"Saved checkpoint: {ckpt_path}")

    # Final checkpoint
    checkpoint = {
        "epoch": cfg.epochs - 1,
        "encoder": encoder.state_dict(),
        "transition": transition.state_dict(),
        "decoder": decoder.state_dict(),
        "optimizer": optimizer.state_dict(),
        "config": cfg.__dict__,
    }
    torch.save(checkpoint, os.path.join(cfg.ckpt_dir, "model_final.pt"))
    print("Training complete!")


def train_tiny(
    data_path: str = "data/trajectories",
    epochs: int = 10,
    batch_size: int = 32,
    z_dim: int = 32,
    lr: float = 1e-3,
    use_retrieval: bool = True,
    device: str = "cpu",
) -> Dict[str, Any]:
    """
    Train a tiny model for quick experiments.

    Args:
        data_path: Path to trajectory data
        epochs: Number of training epochs
        batch_size: Batch size
        z_dim: Latent dimension
        lr: Learning rate
        use_retrieval: Whether to use retrieval
        device: Compute device

    Returns:
        results: Training results dict
    """
    device = torch.device(device)

    # Tiny models
    encoder = TinyEncoder(z_dim=z_dim).to(device)
    transition = BaselineTransition(z_dim=z_dim, action_dim=2).to(device)
    decoder = TinyDecoder(z_dim=z_dim).to(device)

    params = (
        list(encoder.parameters())
        + list(transition.parameters())
        + list(decoder.parameters())
    )
    optimizer = optim.Adam(params, lr=lr)

    # Dataset
    dataset = TrajectoryDataset(data_path)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_trajectory_batch,
        drop_last=True,
    )

    # Memory
    memory = (
        TorchRetriever(z_dim=z_dim, max_size=5000, device=device)
        if use_retrieval
        else None
    )

    losses = []

    for epoch in range(epochs):
        encoder.train()
        transition.train()

        epoch_loss = 0.0
        n_batches = 0

        for batch in loader:
            obs_t = batch["obs_t"].to(device)
            obs_t1 = batch["obs_t1"].to(device)
            actions = batch["action_t"].to(device)
            ids = batch["id"]
            poses = batch["pose_t"].cpu().numpy()

            # Encode
            z_t, _ = encoder(obs_t)
            with torch.no_grad():
                z_t1_true, _ = encoder(obs_t1)

            # Memory update
            if memory is not None:
                positions = [{"x": float(p[0]), "y": float(p[1])} for p in poses]
                memory.add_batch(ids, z_t.detach(), positions)

            # Predict
            z_t1_pred, _ = transition(z_t, actions)

            # Loss
            loss = F.mse_loss(z_t1_pred, z_t1_true)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        avg_loss = epoch_loss / max(n_batches, 1)
        losses.append(avg_loss)
        print(f"Epoch {epoch}: loss={avg_loss:.6f}")

    return {
        "losses": losses,
        "final_loss": losses[-1] if losses else None,
        "encoder": encoder,
        "transition": transition,
        "decoder": decoder,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train Spatial-RAG World Model")
    parser.add_argument("--data", type=str, default="data/trajectories")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--z-dim", type=int, default=512)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints")
    parser.add_argument("--retrieval", action="store_true", default=True)
    parser.add_argument("--no-retrieval", dest="retrieval", action="store_false")

    args = parser.parse_args()

    cfg = TrainingConfig(
        data_path=args.data,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        z_dim=args.z_dim,
        device=args.device,
        ckpt_dir=args.ckpt_dir,
        use_retrieval=args.retrieval,
    )

    train(cfg)
