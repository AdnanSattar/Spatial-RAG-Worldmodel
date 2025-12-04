#!/usr/bin/env python3
"""
Policy Network for Autonomous Robot Control

Maps latent states (z, z_next) to motor commands.
This is the brain that makes the robot autonomous.

Architecture:
    [z_current (32)] + [z_predicted (32)] → MLP → [action (2)]

Actions:
    - action[0]: Linear velocity (-1 to 1) → backward/forward
    - action[1]: Angular velocity (-1 to 1) → turn left/right
"""

from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class PolicyNetwork(nn.Module):
    """
    Neural network policy that maps latent states to motor commands.

    Input: Current latent (z) and predicted next latent (z_next)
    Output: Action vector [linear_vel, angular_vel]
    """

    def __init__(
        self,
        latent_dim: int = 32,
        action_dim: int = 2,
        hidden_dim: int = 128,
        use_prediction: bool = True,
    ):
        super().__init__()

        self.latent_dim = latent_dim
        self.action_dim = action_dim
        self.use_prediction = use_prediction

        # Input dimension: z + z_next (if using prediction)
        input_dim = latent_dim * 2 if use_prediction else latent_dim

        # Policy network (Actor)
        self.policy = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, action_dim),
            nn.Tanh(),  # Actions in [-1, 1]
        )

        # Value network (Critic) - for reinforcement learning
        self.value = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Initialize network weights for stable training."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
                nn.init.constant_(module.bias, 0.0)

    def forward(
        self,
        z_current: torch.Tensor,
        z_next: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass to get action.

        Args:
            z_current: Current latent state [batch, latent_dim]
            z_next: Predicted next latent [batch, latent_dim] (optional)

        Returns:
            action: Motor commands [batch, action_dim]
        """
        if self.use_prediction and z_next is not None:
            x = torch.cat([z_current, z_next], dim=-1)
        else:
            x = z_current

        return self.policy(x)

    def get_value(
        self,
        z_current: torch.Tensor,
        z_next: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Get state value estimate (for RL training)."""
        if self.use_prediction and z_next is not None:
            x = torch.cat([z_current, z_next], dim=-1)
        else:
            x = z_current

        return self.value(x)

    def get_action_and_value(
        self,
        z_current: torch.Tensor,
        z_next: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get both action and value (for PPO training)."""
        if self.use_prediction and z_next is not None:
            x = torch.cat([z_current, z_next], dim=-1)
        else:
            x = z_current

        action = self.policy(x)
        value = self.value(x)
        return action, value


class ReactivePolicy:
    """
    Simple rule-based reactive policy for testing.
    No learning required - just heuristics.
    """

    def __init__(self, latent_dim: int = 32):
        self.latent_dim = latent_dim

        # Learned thresholds (tune these based on your robot)
        self.obstacle_threshold = 0.3
        self.turn_threshold = 0.1

    def __call__(
        self,
        z_current: np.ndarray,
        z_next: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Simple reactive policy based on latent features.

        Heuristics (tune for your robot):
        - High values in certain dims → obstacle detected → turn
        - Low variance → open space → go forward
        """
        # Simple heuristic: use first few dims as "obstacle detector"
        obstacle_score = np.mean(np.abs(z_current[:8]))

        # Use prediction difference as "danger signal"
        if z_next is not None:
            change = np.mean(np.abs(z_next - z_current))
        else:
            change = 0.0

        # Decision logic
        if obstacle_score > self.obstacle_threshold or change > 0.5:
            # Turn to avoid obstacle
            linear_vel = 0.1
            angular_vel = 0.5 if z_current[0] > 0 else -0.5
        else:
            # Go forward
            linear_vel = 0.5
            angular_vel = 0.0

        return np.array([linear_vel, angular_vel], dtype=np.float32)


class GoalConditionedPolicy(nn.Module):
    """
    Policy that navigates toward a goal latent state.

    Input: Current z, predicted z_next, goal z_goal
    Output: Action to move toward goal
    """

    def __init__(
        self,
        latent_dim: int = 32,
        action_dim: int = 2,
        hidden_dim: int = 256,
    ):
        super().__init__()

        self.latent_dim = latent_dim

        # Input: z_current + z_next + z_goal
        input_dim = latent_dim * 3

        self.policy = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
            nn.Tanh(),
        )

    def forward(
        self,
        z_current: torch.Tensor,
        z_next: torch.Tensor,
        z_goal: torch.Tensor,
    ) -> torch.Tensor:
        """Navigate toward goal state."""
        x = torch.cat([z_current, z_next, z_goal], dim=-1)
        return self.policy(x)

    def compute_progress(
        self,
        z_current: torch.Tensor,
        z_goal: torch.Tensor,
    ) -> torch.Tensor:
        """Compute distance to goal (for reward shaping)."""
        return torch.norm(z_goal - z_current, dim=-1)


# ============================================================================
# Training Utilities
# ============================================================================


def collect_demonstration(
    policy: PolicyNetwork,
    z_current: torch.Tensor,
    z_next: torch.Tensor,
    expert_action: torch.Tensor,
) -> dict:
    """
    Collect a single demonstration for imitation learning.

    Returns dict with:
        - state: (z_current, z_next)
        - action: expert_action
        - policy_action: what policy would have done
    """
    with torch.no_grad():
        policy_action = policy(z_current, z_next)

    return {
        "z_current": z_current.cpu().numpy(),
        "z_next": z_next.cpu().numpy(),
        "expert_action": expert_action.cpu().numpy(),
        "policy_action": policy_action.cpu().numpy(),
    }


def imitation_loss(
    policy: PolicyNetwork,
    z_current: torch.Tensor,
    z_next: torch.Tensor,
    expert_action: torch.Tensor,
) -> torch.Tensor:
    """
    Behavior cloning loss: minimize difference from expert.

    L = MSE(policy(z), expert_action)
    """
    predicted_action = policy(z_current, z_next)
    return F.mse_loss(predicted_action, expert_action)


# ============================================================================
# Example Usage
# ============================================================================

if __name__ == "__main__":
    # Create policy
    policy = PolicyNetwork(latent_dim=32, action_dim=2)
    print(f"Policy parameters: {sum(p.numel() for p in policy.parameters()):,}")

    # Test forward pass
    batch_size = 4
    z_current = torch.randn(batch_size, 32)
    z_next = torch.randn(batch_size, 32)

    action = policy(z_current, z_next)
    print(f"Input shape: z_current={z_current.shape}, z_next={z_next.shape}")
    print(f"Output shape: action={action.shape}")
    print(f"Action range: [{action.min():.3f}, {action.max():.3f}]")

    # Test reactive policy
    reactive = ReactivePolicy()
    z_np = z_current[0].numpy()
    z_next_np = z_next[0].numpy()
    reactive_action = reactive(z_np, z_next_np)
    print(f"Reactive action: {reactive_action}")

    # Test goal-conditioned policy
    goal_policy = GoalConditionedPolicy()
    z_goal = torch.randn(batch_size, 32)
    goal_action = goal_policy(z_current, z_next, z_goal)
    print(f"Goal-conditioned action shape: {goal_action.shape}")
