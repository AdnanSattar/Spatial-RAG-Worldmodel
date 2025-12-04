"""
CNN Encoder for Spatial-RAG World Model

Encodes RGB (and optionally depth) observations into latent vectors z
and spatial feature maps for downstream processing.

Architecture: ResNet18 backbone with projection head
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torchvision.models as tv


class CNNEncoder(nn.Module):
    """
    Image encoder that outputs a latent vector z and optional spatial feature map.

    Designed for RGB input. Depth/LiDAR can be fused by concatenation on channel dim.

    Args:
        z_dim: Dimension of output latent vector
        pretrained: Whether to use pretrained ResNet weights
        input_channels: Number of input channels (3 for RGB, 4 for RGB-D)
    """

    def __init__(
        self, z_dim: int = 512, pretrained: bool = True, input_channels: int = 3
    ):
        super().__init__()
        self.z_dim = z_dim
        self.input_channels = input_channels

        # Use ResNet18 backbone
        weights = tv.ResNet18_Weights.DEFAULT if pretrained else None
        backbone = tv.resnet18(weights=weights)

        # Modify first conv if input channels differ from 3
        if input_channels != 3:
            self.input_conv = nn.Conv2d(
                input_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
            )
            # Initialize with pretrained weights for RGB channels if possible
            if pretrained and input_channels > 3:
                with torch.no_grad():
                    self.input_conv.weight[:, :3] = backbone.conv1.weight
                    nn.init.kaiming_normal_(
                        self.input_conv.weight[:, 3:],
                        mode="fan_out",
                        nonlinearity="relu",
                    )
        else:
            self.input_conv = backbone.conv1

        # Extract backbone layers (remove fc)
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4

        # ResNet18 final feature dimension
        self.feat_dim = 512

        # Global pooling and projection to latent space
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.project = nn.Sequential(
            nn.Linear(self.feat_dim, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(1024, z_dim),
        )

        # Optional: Layer norm for stable latent distribution
        self.latent_norm = nn.LayerNorm(z_dim)

    def forward(
        self, x: torch.Tensor, return_fmap: bool = True
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass through encoder.

        Args:
            x: Input tensor [B, C, H, W]
            return_fmap: Whether to return feature map

        Returns:
            z: Latent vector [B, z_dim]
            fmap: Feature map [B, feat_dim, Hf, Wf] (optional)
        """
        # Backbone forward
        x = self.input_conv(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        fmap = self.layer4(x)  # [B, 512, H/32, W/32]

        # Global pooling and projection
        pooled = self.pool(fmap).flatten(1)  # [B, 512]
        z = self.project(pooled)  # [B, z_dim]
        z = self.latent_norm(z)

        if return_fmap:
            return z, fmap
        return z, None


class TinyEncoder(nn.Module):
    """
    Lightweight encoder for quick experiments.

    Suitable for small images (64x64 or 128x128) and fast iteration.

    Args:
        z_dim: Dimension of output latent vector
        input_channels: Number of input channels
    """

    def __init__(self, z_dim: int = 32, input_channels: int = 3):
        super().__init__()
        self.z_dim = z_dim

        self.conv = nn.Sequential(
            nn.Conv2d(input_channels, 32, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )

        self.fc = nn.Linear(128, z_dim)

    def forward(
        self, x: torch.Tensor, return_fmap: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass.

        Args:
            x: Input tensor [B, C, H, W]
            return_fmap: Ignored for TinyEncoder

        Returns:
            z: Latent vector [B, z_dim]
            fmap: None (not supported)
        """
        h = self.conv(x)
        h = h.view(h.size(0), -1)
        z = self.fc(h)
        return z, None


class MultiModalEncoder(nn.Module):
    """
    Multi-modal encoder for RGB + Depth + Proprioception.

    Fuses multiple input modalities into a single latent representation.

    Args:
        z_dim: Dimension of output latent vector
        rgb_channels: Number of RGB channels (default 3)
        depth_channels: Number of depth channels (default 1)
        proprio_dim: Dimension of proprioception vector (default 0, disabled)
    """

    def __init__(
        self,
        z_dim: int = 512,
        rgb_channels: int = 3,
        depth_channels: int = 1,
        proprio_dim: int = 0,
    ):
        super().__init__()
        self.z_dim = z_dim
        self.proprio_dim = proprio_dim

        # RGB encoder
        self.rgb_encoder = CNNEncoder(
            z_dim=z_dim // 2 if depth_channels > 0 else z_dim,
            input_channels=rgb_channels,
        )

        # Depth encoder (lighter weight)
        if depth_channels > 0:
            self.depth_encoder = nn.Sequential(
                nn.Conv2d(depth_channels, 32, 3, stride=2, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(32, 64, 3, stride=2, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(64, 128, 3, stride=2, padding=1),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Flatten(),
                nn.Linear(128, z_dim // 2),
            )
            self.has_depth = True
        else:
            self.has_depth = False

        # Proprioception encoder
        if proprio_dim > 0:
            self.proprio_encoder = nn.Sequential(
                nn.Linear(proprio_dim, 128),
                nn.ReLU(inplace=True),
                nn.Linear(128, z_dim // 4),
            )
            fusion_dim = z_dim + z_dim // 4
        else:
            fusion_dim = z_dim

        # Fusion layer
        self.fusion = nn.Sequential(nn.Linear(fusion_dim, z_dim), nn.LayerNorm(z_dim))

    def forward(
        self,
        rgb: torch.Tensor,
        depth: Optional[torch.Tensor] = None,
        proprio: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass with multi-modal fusion.

        Args:
            rgb: RGB input [B, 3, H, W]
            depth: Depth input [B, 1, H, W] (optional)
            proprio: Proprioception [B, proprio_dim] (optional)

        Returns:
            z: Fused latent vector [B, z_dim]
            fmap: RGB feature map (optional)
        """
        # Encode RGB
        z_rgb, fmap = self.rgb_encoder(rgb, return_fmap=True)

        features = [z_rgb]

        # Encode depth if provided
        if self.has_depth and depth is not None:
            z_depth = self.depth_encoder(depth)
            features.append(z_depth)

        # Encode proprioception if provided
        if self.proprio_dim > 0 and proprio is not None:
            z_proprio = self.proprio_encoder(proprio)
            features.append(z_proprio)

        # Fuse all features
        z_concat = torch.cat(features, dim=-1)
        z = self.fusion(z_concat)

        return z, fmap
