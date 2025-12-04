#!/usr/bin/env python3
"""
ROS2 Policy Node for Autonomous Robot Control

Subscribes to:
    - /latent: Current latent state (32-dim)
    - /latent_next: Predicted next state (32-dim)

Publishes to:
    - /actions: Motor commands [linear_vel, angular_vel]
    - /cmd_vel: Twist messages for standard ROS2 robots

Usage:
    ros2 run spatial_rag_ros policy_node --ros-args -p mode:=reactive
    ros2 run spatial_rag_ros policy_node --ros-args -p mode:=learned -p model_path:=/path/to/policy.pt
"""

from typing import Optional

import numpy as np
import rclpy
import torch
from geometry_msgs.msg import Twist
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray

# Import policy networks
try:
    from .policy_network import GoalConditionedPolicy, PolicyNetwork, ReactivePolicy
except ImportError:
    from policy_network import GoalConditionedPolicy, PolicyNetwork, ReactivePolicy


class PolicyNode(Node):
    """ROS2 node that runs the policy network for autonomous control."""

    def __init__(self):
        super().__init__("policy_node")

        # Parameters
        self.declare_parameter("mode", "reactive")  # 'reactive', 'learned', 'goal'
        self.declare_parameter("model_path", "")
        self.declare_parameter("latent_dim", 32)
        self.declare_parameter("action_dim", 2)
        self.declare_parameter("max_linear_vel", 0.5)  # m/s
        self.declare_parameter("max_angular_vel", 1.0)  # rad/s
        self.declare_parameter("control_rate", 10.0)  # Hz
        self.declare_parameter("device", "cpu")
        self.declare_parameter("enabled", True)

        # Get parameters
        self.mode = self.get_parameter("mode").value
        self.model_path = self.get_parameter("model_path").value
        self.latent_dim = self.get_parameter("latent_dim").value
        self.action_dim = self.get_parameter("action_dim").value
        self.max_linear_vel = self.get_parameter("max_linear_vel").value
        self.max_angular_vel = self.get_parameter("max_angular_vel").value
        self.control_rate = self.get_parameter("control_rate").value
        self.device = self.get_parameter("device").value
        self.enabled = self.get_parameter("enabled").value

        # State
        self.z_current: Optional[np.ndarray] = None
        self.z_next: Optional[np.ndarray] = None
        self.z_goal: Optional[np.ndarray] = None

        # Load policy
        self._load_policy()

        # Subscribers
        self.latent_sub = self.create_subscription(
            Float32MultiArray, "/latent", self._latent_callback, 10
        )
        self.latent_next_sub = self.create_subscription(
            Float32MultiArray, "/latent_next", self._latent_next_callback, 10
        )
        self.goal_sub = self.create_subscription(
            Float32MultiArray, "/goal_latent", self._goal_callback, 10
        )

        # Publishers
        self.action_pub = self.create_publisher(Float32MultiArray, "/actions", 10)
        self.cmd_vel_pub = self.create_publisher(Twist, "/cmd_vel", 10)

        # Control loop timer
        self.control_timer = self.create_timer(
            1.0 / self.control_rate, self._control_loop
        )

        self.get_logger().info(f"Policy Node initialized in {self.mode} mode")
        self.get_logger().info(f"  Max linear vel: {self.max_linear_vel} m/s")
        self.get_logger().info(f"  Max angular vel: {self.max_angular_vel} rad/s")
        self.get_logger().info(f"  Control rate: {self.control_rate} Hz")

    def _load_policy(self):
        """Load the appropriate policy based on mode."""
        if self.mode == "reactive":
            self.policy = ReactivePolicy(latent_dim=self.latent_dim)
            self.get_logger().info("Using reactive (rule-based) policy")

        elif self.mode == "learned":
            self.policy = PolicyNetwork(
                latent_dim=self.latent_dim,
                action_dim=self.action_dim,
            )
            if self.model_path:
                try:
                    state_dict = torch.load(self.model_path, map_location=self.device)
                    self.policy.load_state_dict(state_dict)
                    self.get_logger().info(f"Loaded policy from {self.model_path}")
                except Exception as e:
                    self.get_logger().error(f"Failed to load policy: {e}")
            self.policy.eval()
            self.get_logger().info("Using learned neural network policy")

        elif self.mode == "goal":
            self.policy = GoalConditionedPolicy(
                latent_dim=self.latent_dim,
                action_dim=self.action_dim,
            )
            if self.model_path:
                try:
                    state_dict = torch.load(self.model_path, map_location=self.device)
                    self.policy.load_state_dict(state_dict)
                except Exception as e:
                    self.get_logger().error(f"Failed to load policy: {e}")
            self.policy.eval()
            self.get_logger().info("Using goal-conditioned policy")

        else:
            self.get_logger().error(f"Unknown mode: {self.mode}")
            self.policy = ReactivePolicy()

    def _latent_callback(self, msg: Float32MultiArray):
        """Receive current latent state."""
        self.z_current = np.array(msg.data, dtype=np.float32)

    def _latent_next_callback(self, msg: Float32MultiArray):
        """Receive predicted next latent state."""
        self.z_next = np.array(msg.data, dtype=np.float32)

    def _goal_callback(self, msg: Float32MultiArray):
        """Receive goal latent state (for goal-conditioned policy)."""
        self.z_goal = np.array(msg.data, dtype=np.float32)
        self.get_logger().info("Received new goal")

    def _control_loop(self):
        """Main control loop - runs at control_rate Hz."""
        if not self.enabled:
            return

        if self.z_current is None:
            return

        # Get action from policy
        action = self._get_action()

        if action is None:
            return

        # Scale action to velocity limits
        linear_vel = float(action[0]) * self.max_linear_vel
        angular_vel = float(action[1]) * self.max_angular_vel

        # Publish to /actions (Float32MultiArray)
        action_msg = Float32MultiArray()
        action_msg.data = [linear_vel, angular_vel]
        self.action_pub.publish(action_msg)

        # Publish to /cmd_vel (Twist) for standard ROS2 robots
        twist_msg = Twist()
        twist_msg.linear.x = linear_vel
        twist_msg.angular.z = angular_vel
        self.cmd_vel_pub.publish(twist_msg)

    def _get_action(self) -> Optional[np.ndarray]:
        """Get action from the policy."""
        try:
            if self.mode == "reactive":
                return self.policy(self.z_current, self.z_next)

            elif self.mode == "learned":
                with torch.no_grad():
                    z_t = torch.from_numpy(self.z_current).unsqueeze(0)
                    z_next_t = None
                    if self.z_next is not None:
                        z_next_t = torch.from_numpy(self.z_next).unsqueeze(0)
                    action = self.policy(z_t, z_next_t)
                    return action.squeeze(0).numpy()

            elif self.mode == "goal":
                if self.z_goal is None:
                    # No goal set, stop
                    return np.array([0.0, 0.0], dtype=np.float32)
                with torch.no_grad():
                    z_t = torch.from_numpy(self.z_current).unsqueeze(0)
                    z_next_t = (
                        torch.from_numpy(self.z_next).unsqueeze(0)
                        if self.z_next is not None
                        else z_t
                    )
                    z_goal_t = torch.from_numpy(self.z_goal).unsqueeze(0)
                    action = self.policy(z_t, z_next_t, z_goal_t)
                    return action.squeeze(0).numpy()

        except Exception as e:
            self.get_logger().error(f"Policy error: {e}")
            return None

    def enable(self):
        """Enable autonomous control."""
        self.enabled = True
        self.get_logger().info("Autonomous control ENABLED")

    def disable(self):
        """Disable autonomous control (emergency stop)."""
        self.enabled = False
        # Send stop command
        stop_msg = Twist()
        self.cmd_vel_pub.publish(stop_msg)
        self.get_logger().warn("Autonomous control DISABLED - Emergency stop")

    def set_goal(self, z_goal: np.ndarray):
        """Set navigation goal (for goal-conditioned policy)."""
        self.z_goal = z_goal
        self.get_logger().info(f"Goal set: mean={z_goal.mean():.3f}")


def main(args=None):
    rclpy.init(args=args)
    node = PolicyNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.disable()  # Emergency stop on Ctrl+C
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
