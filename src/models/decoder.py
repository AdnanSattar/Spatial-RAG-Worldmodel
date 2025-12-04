"""
Decoder for Spatial-RAG World Model

Reconstructs observations from latent representations.
Supports RGB, depth, and auxiliary prediction heads.

Architecture: ConvTranspose-based upsampling from latent vector
"""

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleDecoder(nn.Module):
    """
    Decode latent vector into RGB reconstruction.

    Uses transposed convolutions for upsampling.

    Args:
        z_dim: Dimension of input latent vector
        out_channels: Number of output channels (3 for RGB)
        fmap_dim: Internal feature map dimension
        output_size: Target output image size (H=W)
    """

    def __init__(
        self,
        z_dim: int = 512,
        out_channels: int = 3,
        fmap_dim: int = 512,
        output_size: int = 64,
    ):
        super().__init__()
        self.z_dim = z_dim
        self.fmap_dim = fmap_dim
        self.output_size = output_size

        # Calculate initial feature map size based on output size
        # After 3 upsamplings (x2 each), 8x8 -> 64x64
        self.init_size = output_size // 8

        # Project latent to feature map
        self.fc = nn.Sequential(
            nn.Linear(z_dim, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, fmap_dim * self.init_size * self.init_size),
            nn.ReLU(inplace=True),
        )

        # Transposed convolution upsampling
        self.deconv = nn.Sequential(
            # 8x8 -> 16x16
            nn.ConvTranspose2d(fmap_dim, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            # 16x16 -> 32x32
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            # 32x32 -> 64x64
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            # Final conv to output channels
            nn.Conv2d(64, out_channels, kernel_size=3, padding=1),
            nn.Sigmoid(),  # Output in [0, 1]
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Decode latent to image.

        Args:
            z: Latent vector [B, z_dim]

        Returns:
            recon: Reconstructed image [B, C, H, W]
        """
        batch_size = z.size(0)

        # Project to spatial feature map
        x = self.fc(z)
        x = x.view(batch_size, self.fmap_dim, self.init_size, self.init_size)

        # Upsample to target resolution
        recon = self.deconv(x)

        return recon


class MultiHeadDecoder(nn.Module):
    """
    Multi-head decoder for multiple output modalities.

    Reconstructs RGB, depth, and predicts auxiliary targets
    like semantic segmentation or reward.

    Args:
        z_dim: Dimension of input latent vector
        output_size: Target output image size
        rgb_channels: Number of RGB channels (default 3)
        depth_channels: Number of depth channels (default 1)
        num_classes: Number of semantic classes (0 to disable)
        predict_reward: Whether to predict scalar reward
    """

    def __init__(
        self,
        z_dim: int = 512,
        output_size: int = 64,
        rgb_channels: int = 3,
        depth_channels: int = 1,
        num_classes: int = 0,
        predict_reward: bool = False,
    ):
        super().__init__()
        self.z_dim = z_dim
        self.output_size = output_size
        self.num_classes = num_classes
        self.predict_reward = predict_reward

        # Shared backbone
        self.init_size = output_size // 8
        fmap_dim = 512

        self.fc = nn.Sequential(
            nn.Linear(z_dim, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, fmap_dim * self.init_size * self.init_size),
            nn.ReLU(inplace=True),
        )

        # Shared upsampling layers
        self.shared_deconv = nn.Sequential(
            nn.ConvTranspose2d(fmap_dim, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )

        # RGB head
        self.rgb_head = nn.Sequential(
            nn.Conv2d(64, rgb_channels, kernel_size=3, padding=1), nn.Sigmoid()
        )

        # Depth head
        if depth_channels > 0:
            self.depth_head = nn.Sequential(
                nn.Conv2d(64, depth_channels, kernel_size=3, padding=1),
                nn.Sigmoid(),  # Normalized depth
            )
            self.has_depth = True
        else:
            self.has_depth = False

        # Semantic head
        if num_classes > 0:
            self.semantic_head = nn.Conv2d(64, num_classes, kernel_size=3, padding=1)
            self.has_semantic = True
        else:
            self.has_semantic = False

        # Reward head
        if predict_reward:
            self.reward_head = nn.Sequential(
                nn.Linear(z_dim, 256), nn.ReLU(inplace=True), nn.Linear(256, 1)
            )

    def forward(self, z: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Decode latent to multiple modalities.

        Args:
            z: Latent vector [B, z_dim]

        Returns:
            outputs: Dictionary with keys:
                - 'rgb': RGB reconstruction [B, 3, H, W]
                - 'depth': Depth reconstruction [B, 1, H, W] (optional)
                - 'semantic': Semantic logits [B, C, H, W] (optional)
                - 'reward': Predicted reward [B, 1] (optional)
        """
        batch_size = z.size(0)
        outputs = {}

        # Shared backbone
        x = self.fc(z)
        x = x.view(batch_size, -1, self.init_size, self.init_size)
        features = self.shared_deconv(x)

        # RGB
        outputs["rgb"] = self.rgb_head(features)

        # Depth
        if self.has_depth:
            outputs["depth"] = self.depth_head(features)

        # Semantic
        if self.has_semantic:
            outputs["semantic"] = self.semantic_head(features)

        # Reward
        if self.predict_reward:
            outputs["reward"] = self.reward_head(z)

        return outputs


class TinyDecoder(nn.Module):
    """
    Lightweight decoder for quick experiments.

    Matches TinyEncoder for fast iteration on small images.

    Args:
        z_dim: Dimension of input latent vector
        out_channels: Number of output channels
        output_size: Target output image size
    """

    def __init__(self, z_dim: int = 32, out_channels: int = 3, output_size: int = 64):
        super().__init__()
        self.z_dim = z_dim
        self.output_size = output_size

        # Calculate initial size
        self.init_size = output_size // 8

        self.fc = nn.Sequential(
            nn.Linear(z_dim, 128 * self.init_size * self.init_size),
            nn.ReLU(inplace=True),
        )

        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, out_channels, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Decode latent to image.

        Args:
            z: Latent vector [B, z_dim]

        Returns:
            recon: Reconstructed image [B, C, H, W]
        """
        batch_size = z.size(0)
        x = self.fc(z)
        x = x.view(batch_size, 128, self.init_size, self.init_size)
        return self.deconv(x)


def reconstruction_loss(
    recon: torch.Tensor, target: torch.Tensor, loss_type: str = "mse"
) -> torch.Tensor:
    """
    Compute reconstruction loss.

    Args:
        recon: Reconstructed tensor
        target: Target tensor
        loss_type: Type of loss ("mse", "l1", "bce")

    Returns:
        loss: Scalar loss value
    """
    if loss_type == "mse":
        return F.mse_loss(recon, target)
    elif loss_type == "l1":
        return F.l1_loss(recon, target)
    elif loss_type == "bce":
        return F.binary_cross_entropy(recon, target)
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")
