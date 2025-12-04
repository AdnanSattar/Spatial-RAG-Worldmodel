"""
Transition Model for Spatial-RAG World Model

Action-conditioned latent dynamics model with retrieval augmentation.
Predicts next latent state z_{t+1} from current state z_t, action a_t,
and retrieved memory context.

Architecture: GRU core with cross-attention over retrieved latents
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class TransitionModel(nn.Module):
    """
    Action-conditioned transition model with retrieved latent conditioning.

    Predicts next latent z_{t+1} from z_t, a_t, and retrieved context R (K x z_dim).
    Uses transformer-style cross-attention to fuse retrieved latents.

    Args:
        z_dim: Dimension of latent space
        action_dim: Dimension of action vector
        hidden_dim: Hidden layer dimension
        n_layers: Number of GRU layers
        n_heads: Number of attention heads
        dropout: Dropout probability
    """

    def __init__(
        self,
        z_dim: int = 512,
        action_dim: int = 32,
        hidden_dim: int = 1024,
        n_layers: int = 2,
        n_heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.z_dim = z_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim

        # Action embedding projection
        self.action_proj = nn.Sequential(
            nn.Linear(action_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, z_dim),
        )

        # Core GRU for dynamics modeling
        self.gru = nn.GRU(
            input_size=z_dim * 2,
            hidden_size=z_dim,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0,
        )

        # Cross-attention to fuse retrieved latents
        self.attn = nn.MultiheadAttention(
            embed_dim=z_dim, num_heads=n_heads, dropout=dropout, batch_first=True
        )

        # Gating mechanism to control retrieval influence
        self.retrieval_gate = nn.Sequential(nn.Linear(z_dim * 2, z_dim), nn.Sigmoid())

        # Output MLP
        self.post_mlp = nn.Sequential(
            nn.Linear(z_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, z_dim),
        )

        # Layer normalization for stability
        self.layer_norm = nn.LayerNorm(z_dim)

    def forward(
        self,
        z_t: torch.Tensor,
        a_t: torch.Tensor,
        retrieved_z: Optional[torch.Tensor] = None,
        return_attention: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Predict next latent state.

        Args:
            z_t: Current latent state [B, z_dim]
            a_t: Current action [B, action_dim]
            retrieved_z: Retrieved latent memories [B, K, z_dim] or None
            return_attention: Whether to return attention weights

        Returns:
            z_t1: Predicted next latent [B, z_dim]
            attn_weights: Attention weights [B, 1, K] (optional)
        """
        batch_size = z_t.size(0)

        # Project action to latent space
        a_emb = self.action_proj(a_t)  # [B, z_dim]

        # Prepare GRU input: concat z_t and action embedding
        gru_input = torch.cat([z_t, a_emb], dim=-1).unsqueeze(1)  # [B, 1, z_dim*2]

        # GRU forward pass
        _, h = self.gru(gru_input)  # h: [n_layers, B, z_dim]
        h = h[-1]  # Take last layer: [B, z_dim]

        attn_weights = None

        if retrieved_z is not None and retrieved_z.size(1) > 0:
            # Cross-attention: query=h, key/value=retrieved_z
            attn_out, attn_weights = self.attn(
                query=h.unsqueeze(1),  # [B, 1, z_dim]
                key=retrieved_z,  # [B, K, z_dim]
                value=retrieved_z,  # [B, K, z_dim]
            )
            attn_out = attn_out.squeeze(1)  # [B, z_dim]

            # Gated fusion of dynamics prediction and retrieval
            gate = self.retrieval_gate(torch.cat([h, attn_out], dim=-1))
            fused = gate * attn_out + (1 - gate) * h
        else:
            fused = h

        # Apply output MLP with residual connection
        z_t1 = self.post_mlp(fused) + z_t
        z_t1 = self.layer_norm(z_t1)

        if return_attention:
            return z_t1, attn_weights
        return z_t1, None


class BaselineTransition(nn.Module):
    """
    Simple baseline transition model without retrieval.

    For ablation studies comparing against retrieval-augmented version.

    Args:
        z_dim: Dimension of latent space
        action_dim: Dimension of action vector
        hidden_dim: Hidden layer dimension
    """

    def __init__(self, z_dim: int = 512, action_dim: int = 32, hidden_dim: int = 1024):
        super().__init__()
        self.z_dim = z_dim

        self.fc = nn.Sequential(
            nn.Linear(z_dim + action_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, z_dim),
        )

        self.layer_norm = nn.LayerNorm(z_dim)

    def forward(
        self,
        z_t: torch.Tensor,
        a_t: torch.Tensor,
        retrieved_z: Optional[torch.Tensor] = None,  # Ignored
    ) -> Tuple[torch.Tensor, None]:
        """
        Predict next latent (no retrieval).

        Args:
            z_t: Current latent [B, z_dim]
            a_t: Current action [B, action_dim]
            retrieved_z: Ignored

        Returns:
            z_t1: Predicted next latent [B, z_dim]
        """
        x = torch.cat([z_t, a_t], dim=-1)
        z_t1 = self.fc(x) + z_t  # Residual
        z_t1 = self.layer_norm(z_t1)
        return z_t1, None


class StochasticTransition(nn.Module):
    """
    Stochastic transition model predicting a distribution over next latents.

    Useful for environments with inherent uncertainty.
    Outputs mean and log-variance for a Gaussian distribution.

    Args:
        z_dim: Dimension of latent space
        action_dim: Dimension of action vector
        hidden_dim: Hidden layer dimension
        n_heads: Number of attention heads
    """

    def __init__(
        self,
        z_dim: int = 512,
        action_dim: int = 32,
        hidden_dim: int = 1024,
        n_heads: int = 8,
    ):
        super().__init__()
        self.z_dim = z_dim

        # Shared encoder
        self.encoder = nn.Sequential(
            nn.Linear(z_dim + action_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
        )

        # Attention for retrieved context
        self.attn = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=n_heads, batch_first=True
        )
        self.retrieved_proj = nn.Linear(z_dim, hidden_dim)

        # Mean and log-variance heads
        self.mean_head = nn.Linear(hidden_dim, z_dim)
        self.logvar_head = nn.Linear(hidden_dim, z_dim)

        # Clamp log-variance for numerical stability
        self.min_logvar = -10
        self.max_logvar = 2

    def forward(
        self,
        z_t: torch.Tensor,
        a_t: torch.Tensor,
        retrieved_z: Optional[torch.Tensor] = None,
        sample: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Predict distribution over next latent.

        Args:
            z_t: Current latent [B, z_dim]
            a_t: Current action [B, action_dim]
            retrieved_z: Retrieved latents [B, K, z_dim] (optional)
            sample: Whether to sample or return mean

        Returns:
            z_t1: Sampled/mean next latent [B, z_dim]
            mean: Predicted mean [B, z_dim]
            logvar: Predicted log-variance [B, z_dim]
        """
        # Encode current state and action
        x = torch.cat([z_t, a_t], dim=-1)
        h = self.encoder(x)  # [B, hidden_dim]

        if retrieved_z is not None and retrieved_z.size(1) > 0:
            # Project retrieved latents
            r_proj = self.retrieved_proj(retrieved_z)  # [B, K, hidden_dim]

            # Cross-attention
            attn_out, _ = self.attn(query=h.unsqueeze(1), key=r_proj, value=r_proj)
            h = h + attn_out.squeeze(1)  # Residual

        # Predict distribution parameters
        mean = self.mean_head(h) + z_t  # Residual connection
        logvar = self.logvar_head(h)
        logvar = torch.clamp(logvar, self.min_logvar, self.max_logvar)

        if sample and self.training:
            # Reparameterization trick
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            z_t1 = mean + eps * std
        else:
            z_t1 = mean

        return z_t1, mean, logvar

    def kl_divergence(self, mean: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """
        Compute KL divergence from standard normal.

        Args:
            mean: Predicted mean [B, z_dim]
            logvar: Predicted log-variance [B, z_dim]

        Returns:
            kl: KL divergence [B]
        """
        kl = -0.5 * torch.sum(1 + logvar - mean.pow(2) - logvar.exp(), dim=-1)
        return kl
