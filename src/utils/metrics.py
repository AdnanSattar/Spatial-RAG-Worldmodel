"""
Metrics for Spatial-RAG World Model

Evaluation metrics for reconstruction, prediction, and retrieval quality.
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F


def reconstruction_mse(
    recon: torch.Tensor, target: torch.Tensor, reduction: str = "mean"
) -> torch.Tensor:
    """
    Compute MSE between reconstruction and target.

    Args:
        recon: Reconstructed tensor
        target: Ground truth tensor
        reduction: "mean", "sum", or "none"

    Returns:
        mse: MSE loss value
    """
    return F.mse_loss(recon, target, reduction=reduction)


def latent_mse(
    z_pred: torch.Tensor, z_true: torch.Tensor, reduction: str = "mean"
) -> torch.Tensor:
    """
    Compute MSE in latent space.

    Args:
        z_pred: Predicted latent vectors
        z_true: Ground truth latent vectors
        reduction: "mean", "sum", or "none"

    Returns:
        mse: Latent MSE
    """
    return F.mse_loss(z_pred, z_true, reduction=reduction)


def cosine_similarity(
    z1: torch.Tensor, z2: torch.Tensor, dim: int = -1
) -> torch.Tensor:
    """
    Compute cosine similarity between latent vectors.

    Args:
        z1: First latent vectors [*, z_dim]
        z2: Second latent vectors [*, z_dim]
        dim: Dimension to compute similarity over

    Returns:
        similarity: Cosine similarity values [*]
    """
    return F.cosine_similarity(z1, z2, dim=dim)


def psnr(
    recon: torch.Tensor, target: torch.Tensor, max_val: float = 1.0
) -> torch.Tensor:
    """
    Compute Peak Signal-to-Noise Ratio.

    Args:
        recon: Reconstructed image [B, C, H, W]
        target: Ground truth image [B, C, H, W]
        max_val: Maximum pixel value

    Returns:
        psnr: PSNR in dB
    """
    mse = F.mse_loss(recon, target, reduction="mean")
    if mse == 0:
        return torch.tensor(float("inf"))
    return 10 * torch.log10(max_val**2 / mse)


def ssim(
    recon: torch.Tensor,
    target: torch.Tensor,
    window_size: int = 11,
    sigma: float = 1.5,
    data_range: float = 1.0,
) -> torch.Tensor:
    """
    Compute Structural Similarity Index (SSIM).

    Simplified implementation for evaluation purposes.

    Args:
        recon: Reconstructed image [B, C, H, W]
        target: Ground truth image [B, C, H, W]
        window_size: Gaussian window size
        sigma: Gaussian sigma
        data_range: Data range (max - min)

    Returns:
        ssim: SSIM value
    """
    C1 = (0.01 * data_range) ** 2
    C2 = (0.03 * data_range) ** 2

    # Simple mean-based SSIM approximation
    mu_x = recon.mean(dim=[2, 3], keepdim=True)
    mu_y = target.mean(dim=[2, 3], keepdim=True)

    sigma_x = ((recon - mu_x) ** 2).mean(dim=[2, 3], keepdim=True)
    sigma_y = ((target - mu_y) ** 2).mean(dim=[2, 3], keepdim=True)
    sigma_xy = ((recon - mu_x) * (target - mu_y)).mean(dim=[2, 3], keepdim=True)

    ssim_map = ((2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2)) / (
        (mu_x**2 + mu_y**2 + C1) * (sigma_x + sigma_y + C2)
    )

    return ssim_map.mean()


def retrieval_precision(
    retrieved_positions: List[Dict[str, float]],
    query_position: Dict[str, float],
    radius: float,
) -> float:
    """
    Compute precision of retrieval based on spatial relevance.

    Args:
        retrieved_positions: List of retrieved item positions
        query_position: Query position
        radius: Relevance radius

    Returns:
        precision: Fraction of retrieved items within radius
    """
    if not retrieved_positions:
        return 0.0

    from src.utils.geom import spatial_distance

    relevant = 0
    for pos in retrieved_positions:
        dist = spatial_distance(query_position, pos)
        if dist <= radius:
            relevant += 1

    return relevant / len(retrieved_positions)


def retrieval_recall(retrieved_ids: List[str], relevant_ids: List[str]) -> float:
    """
    Compute recall of retrieval.

    Args:
        retrieved_ids: List of retrieved item IDs
        relevant_ids: List of ground truth relevant IDs

    Returns:
        recall: Fraction of relevant items retrieved
    """
    if not relevant_ids:
        return 1.0

    retrieved_set = set(retrieved_ids)
    relevant_set = set(relevant_ids)

    intersection = retrieved_set & relevant_set

    return len(intersection) / len(relevant_set)


def mean_reciprocal_rank(retrieved_ids: List[str], relevant_id: str) -> float:
    """
    Compute Mean Reciprocal Rank for a single query.

    Args:
        retrieved_ids: Ordered list of retrieved IDs
        relevant_id: Target relevant ID

    Returns:
        mrr: Reciprocal rank (0 if not found)
    """
    for i, rid in enumerate(retrieved_ids):
        if rid == relevant_id:
            return 1.0 / (i + 1)
    return 0.0


def trajectory_mse(
    pred_trajectory: torch.Tensor, true_trajectory: torch.Tensor
) -> torch.Tensor:
    """
    Compute MSE over predicted trajectory.

    Args:
        pred_trajectory: Predicted latents [T, B, z_dim]
        true_trajectory: Ground truth latents [T, B, z_dim]

    Returns:
        mse: Average MSE over trajectory
    """
    return F.mse_loss(pred_trajectory, true_trajectory)


def final_displacement_error(
    pred_poses: torch.Tensor, true_poses: torch.Tensor
) -> torch.Tensor:
    """
    Compute Final Displacement Error (FDE).

    Common metric for trajectory prediction.

    Args:
        pred_poses: Predicted poses [B, T, 2] (x, y)
        true_poses: Ground truth poses [B, T, 2]

    Returns:
        fde: L2 distance at final timestep
    """
    # Get final positions
    pred_final = pred_poses[:, -1, :]  # [B, 2]
    true_final = true_poses[:, -1, :]  # [B, 2]

    # Compute L2 distance
    fde = torch.norm(pred_final - true_final, dim=-1).mean()
    return fde


def average_displacement_error(
    pred_poses: torch.Tensor, true_poses: torch.Tensor
) -> torch.Tensor:
    """
    Compute Average Displacement Error (ADE).

    Args:
        pred_poses: Predicted poses [B, T, 2]
        true_poses: Ground truth poses [B, T, 2]

    Returns:
        ade: Average L2 distance across all timesteps
    """
    # Compute L2 distance at each timestep
    distances = torch.norm(pred_poses - true_poses, dim=-1)  # [B, T]
    ade = distances.mean()
    return ade


class MetricsTracker:
    """
    Utility class for tracking metrics during training.

    Accumulates values and computes running averages.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        """Reset all tracked metrics."""
        self.values: Dict[str, List[float]] = {}
        self.counts: Dict[str, int] = {}

    def update(self, name: str, value: float, count: int = 1):
        """
        Update a metric.

        Args:
            name: Metric name
            value: Metric value
            count: Number of samples
        """
        if name not in self.values:
            self.values[name] = []
            self.counts[name] = 0

        self.values[name].append(value)
        self.counts[name] += count

    def get_average(self, name: str) -> Optional[float]:
        """
        Get average value for a metric.

        Args:
            name: Metric name

        Returns:
            average: Average value or None
        """
        if name not in self.values or not self.values[name]:
            return None
        return sum(self.values[name]) / len(self.values[name])

    def get_all_averages(self) -> Dict[str, float]:
        """Get averages for all tracked metrics."""
        return {
            name: self.get_average(name)
            for name in self.values
            if self.get_average(name) is not None
        }

    def log_string(self) -> str:
        """Get formatted string of all metrics."""
        parts = []
        for name, avg in self.get_all_averages().items():
            parts.append(f"{name}={avg:.4f}")
        return " | ".join(parts)
