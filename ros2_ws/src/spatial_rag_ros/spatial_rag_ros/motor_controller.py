#!/usr/bin/env python3
"""
Simple Motor Controller Node for Raspberry Pi

Controls DC motors via L298N motor driver using GPIO.
Subscribes to /cmd_vel for movement commands.

Hardware Setup (L298N to Raspberry Pi GPIO):
    ENA → GPIO 12 (PWM)
    IN1 → GPIO 17
    IN2 → GPIO 27
    ENB → GPIO 13 (PWM)
    IN3 → GPIO 22
    IN4 → GPIO 23
    GND → GND
    +5V → 5V (logic)
    +12V → Battery (motor power)

Usage:
    ros2 run spatial_rag_ros motor_controller
"""

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray

# Try importing GPIO (only works on Raspberry Pi)
try:
    import RPi.GPIO as GPIO

    GPIO_AVAILABLE = True
except ImportError:
    GPIO_AVAILABLE = False
    print("[WARN] RPi.GPIO not available. Running in simulation mode.")


class MotorController(Node):
    """
    ROS2 node for controlling DC motors via L298N driver.

    Subscribes:
        /cmd_vel (geometry_msgs/Twist): Linear and angular velocity commands

    Parameters:
        max_speed: Maximum PWM duty cycle (0-100)
        wheel_base: Distance between wheels in meters
    """

    # GPIO Pin Configuration (BCM numbering)
    ENA = 12  # Left motor PWM
    IN1 = 17  # Left motor direction 1
    IN2 = 27  # Left motor direction 2
    ENB = 13  # Right motor PWM
    IN3 = 22  # Right motor direction 1
    IN4 = 23  # Right motor direction 2

    def __init__(self):
        super().__init__("motor_controller")

        # Declare parameters
        self.declare_parameter("max_speed", 100.0)
        self.declare_parameter("wheel_base", 0.2)  # meters
        self.declare_parameter("simulation_mode", not GPIO_AVAILABLE)

        self.max_speed = self.get_parameter("max_speed").value
        self.wheel_base = self.get_parameter("wheel_base").value
        self.simulation_mode = self.get_parameter("simulation_mode").value

        self.get_logger().info(f"Motor Controller initializing...")
        self.get_logger().info(f"  max_speed: {self.max_speed}")
        self.get_logger().info(f"  wheel_base: {self.wheel_base}m")
        self.get_logger().info(f"  simulation_mode: {self.simulation_mode}")

        # Initialize GPIO
        if not self.simulation_mode:
            self._setup_gpio()
        else:
            self.get_logger().warn("Running in simulation mode (no GPIO)")

        # Subscribers
        self.cmd_vel_sub = self.create_subscription(
            Twist, "/cmd_vel", self.cmd_vel_callback, 10
        )

        # Also accept simple [linear, angular] commands
        self.action_sub = self.create_subscription(
            Float32MultiArray, "/actions", self.action_callback, 10
        )

        self.get_logger().info("Motor Controller ready!")

    def _setup_gpio(self):
        """Initialize GPIO pins for motor control."""
        GPIO.setmode(GPIO.BCM)
        GPIO.setwarnings(False)

        # Setup motor pins
        GPIO.setup(self.ENA, GPIO.OUT)
        GPIO.setup(self.IN1, GPIO.OUT)
        GPIO.setup(self.IN2, GPIO.OUT)
        GPIO.setup(self.ENB, GPIO.OUT)
        GPIO.setup(self.IN3, GPIO.OUT)
        GPIO.setup(self.IN4, GPIO.OUT)

        # Setup PWM
        self.pwm_left = GPIO.PWM(self.ENA, 1000)  # 1kHz
        self.pwm_right = GPIO.PWM(self.ENB, 1000)
        self.pwm_left.start(0)
        self.pwm_right.start(0)

    def cmd_vel_callback(self, msg: Twist):
        """Handle Twist velocity commands."""
        linear = msg.linear.x  # Forward/backward
        angular = msg.angular.z  # Left/right rotation

        self._set_motor_speeds(linear, angular)

    def action_callback(self, msg: Float32MultiArray):
        """Handle [linear, angular] action commands."""
        if len(msg.data) >= 2:
            linear = msg.data[0]
            angular = msg.data[1]
            self._set_motor_speeds(linear, angular)

    def _set_motor_speeds(self, linear: float, angular: float):
        """
        Convert linear/angular velocity to left/right motor speeds.

        Differential drive kinematics:
            v_left = linear - (angular * wheel_base / 2)
            v_right = linear + (angular * wheel_base / 2)
        """
        # Compute wheel velocities
        v_left = linear - (angular * self.wheel_base / 2)
        v_right = linear + (angular * self.wheel_base / 2)

        # Normalize to -1.0 to 1.0
        max_vel = max(abs(v_left), abs(v_right), 1.0)
        v_left /= max_vel
        v_right /= max_vel

        # Convert to PWM (0-100)
        speed_left = abs(v_left) * self.max_speed
        speed_right = abs(v_right) * self.max_speed

        # Determine direction
        dir_left = 1 if v_left >= 0 else -1
        dir_right = 1 if v_right >= 0 else -1

        if self.simulation_mode:
            self.get_logger().info(
                f"[SIM] Left: {speed_left:.1f}% {'FWD' if dir_left > 0 else 'REV'}, "
                f"Right: {speed_right:.1f}% {'FWD' if dir_right > 0 else 'REV'}"
            )
        else:
            self._drive_motors(speed_left, dir_left, speed_right, dir_right)

    def _drive_motors(
        self, speed_left: float, dir_left: int, speed_right: float, dir_right: int
    ):
        """Set motor speeds and directions via GPIO."""
        # Left motor
        if dir_left > 0:
            GPIO.output(self.IN1, GPIO.HIGH)
            GPIO.output(self.IN2, GPIO.LOW)
        else:
            GPIO.output(self.IN1, GPIO.LOW)
            GPIO.output(self.IN2, GPIO.HIGH)
        self.pwm_left.ChangeDutyCycle(speed_left)

        # Right motor
        if dir_right > 0:
            GPIO.output(self.IN3, GPIO.HIGH)
            GPIO.output(self.IN4, GPIO.LOW)
        else:
            GPIO.output(self.IN3, GPIO.LOW)
            GPIO.output(self.IN4, GPIO.HIGH)
        self.pwm_right.ChangeDutyCycle(speed_right)

    def stop(self):
        """Stop all motors."""
        if not self.simulation_mode:
            self.pwm_left.ChangeDutyCycle(0)
            self.pwm_right.ChangeDutyCycle(0)
            GPIO.output(self.IN1, GPIO.LOW)
            GPIO.output(self.IN2, GPIO.LOW)
            GPIO.output(self.IN3, GPIO.LOW)
            GPIO.output(self.IN4, GPIO.LOW)

    def cleanup(self):
        """Clean up GPIO resources."""
        if not self.simulation_mode:
            self.stop()
            self.pwm_left.stop()
            self.pwm_right.stop()
            GPIO.cleanup()


def main(args=None):
    """Main entry point."""
    rclpy.init(args=args)

    node = MotorController()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.cleanup()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
