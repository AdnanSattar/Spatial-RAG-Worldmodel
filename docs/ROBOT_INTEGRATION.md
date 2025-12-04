# Robot Integration Guide

Complete end-to-end guide for connecting a real robot to the Spatial-RAG World Model system.

## Table of Contents

1. [Overview](#overview)
2. [Will It Work as an Autonomous Robot?](#will-it-work-as-an-autonomous-robot)
3. [Hardware Requirements](#hardware-requirements)
4. [Building a Robot (Budget Options)](#building-a-robot-budget-options)
5. [Software Setup](#software-setup)
6. [ROS2 Integration](#ros2-integration)
7. [End-to-End Workflow](#end-to-end-workflow)
8. [Troubleshooting](#troubleshooting)

---

## Overview

### What You Need

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    ROBOT INTEGRATION STACK                              │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│  HARDWARE                        SOFTWARE                               │
│  ┌──────────────────┐           ┌──────────────────┐                   │
│  │ 1. Robot Base    │           │ 1. Ubuntu 22.04  │                   │
│  │    - Motors      │           │ 2. ROS2 Humble   │                   │
│  │    - Wheels      │           │ 3. Python 3.10+  │                   │
│  │    - Battery     │           │ 4. PyTorch       │                   │
│  └──────────────────┘           └──────────────────┘                   │
│  ┌──────────────────┐           ┌──────────────────┐                   │
│  │ 2. Computer      │           │ 5. Spatial-RAG   │                   │
│  │    - RPi4/Jetson │           │    - ROS2 Node   │                   │
│  │    - 4GB+ RAM    │           │    - API Server  │                   │
│  └──────────────────┘           └──────────────────┘                   │
│  ┌──────────────────┐                                                   │
│  │ 3. Camera        │                                                   │
│  │    - USB/CSI     │                                                   │
│  │    - 640x480+    │                                                   │
│  └──────────────────┘                                                   │
│                                                                          │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## Will It Work as an Autonomous Robot?

**YES!** When connected to a real robot, the Spatial-RAG system can enable autonomous operation.

### What Makes It Autonomous?

```
┌─────────────────────────────────────────────────────────────────────────────────────┐
│                    AUTONOMOUS OPERATION LOOP                                         │
├─────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                      │
│  1. PERCEIVE         2. REMEMBER           3. PREDICT           4. ACT             │
│  ──────────────      ─────────────        ─────────────        ─────────           │
│  Camera image   →    Encode to z     →    Retrieve past   →   Predict next   →    │
│                      (latent state)       experiences          state               │
│                                                                                      │
│       │                   │                    │                   │                │
│       ▼                   ▼                    ▼                   ▼                │
│  [/camera/image]     [/latent]           [Qdrant DB]        [/latent_next]         │
│                                                                   │                │
│                                                                   ▼                │
│                                              5. EXECUTE ◄──── Policy/Planner       │
│                                              ───────────                           │
│                                              Motor commands                        │
│                                              [/actions]                            │
│                                                                                      │
│  Loop repeats at 10-25 Hz for real-time control                                    │
│                                                                                      │
└─────────────────────────────────────────────────────────────────────────────────────┘
```

### Autonomy Levels

| Level | Description | What You Need |
|-------|-------------|---------------|
| **1. Teleoperation** | Human controls robot, system learns | Webcam + API + ROS2 |
| **2. Semi-Autonomous** | System suggests, human approves | + Policy network |
| **3. Fully Autonomous** | Robot acts independently | + Trained world model |

### Current System Capabilities

✅ **Already Working:**
- Real-time latent encoding from camera (~25Hz)
- Next-state prediction (`/latent_next`)
- Memory retrieval from past experiences
- Action command interface (`/actions`)

⚠️ **Needs Training:**
- Policy network (maps latent → actions)
- World model fine-tuned on your robot's data

### Making It Autonomous (Steps)

1. **Collect Data** (Teleoperation mode)
   ```bash
   # Drive robot manually while collecting
   python scripts/webcam_bridge.py --mode api --camera 0 --fps 5 --ros2-bridge http://localhost:8082
   ```

2. **Train World Model**
   ```bash
   docker compose run --rm train
   ```

3. **Add Policy Network** (Subscribe to `/latent`, publish to `/actions`)
   ```python
   # Simple reactive policy example
   def policy(latent_vector):
       # Your decision logic here
       if obstacle_detected(latent_vector):
           return [0.0, 0.5]  # Turn
       return [1.0, 0.0]  # Forward
   ```

4. **Enable Autonomous Mode**
   ```bash
   # Run policy node alongside latent publisher
   ros2 run spatial_rag_ros policy_node
   ```

### Autonomous Navigation Example

```python
#!/usr/bin/env python3
"""Simple autonomous navigation using Spatial-RAG predictions."""

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray

class SimpleAutonomousNav(Node):
    def __init__(self):
        super().__init__('autonomous_nav')
        
        # Subscribe to latent state
        self.latent_sub = self.create_subscription(
            Float32MultiArray, '/latent', self.latent_callback, 10)
        self.latent_next_sub = self.create_subscription(
            Float32MultiArray, '/latent_next', self.latent_next_callback, 10)
        
        # Publish actions
        self.action_pub = self.create_publisher(Float32MultiArray, '/actions', 10)
        
        self.current_latent = None
        self.predicted_latent = None
        
    def latent_callback(self, msg):
        self.current_latent = msg.data
        self.decide_action()
        
    def latent_next_callback(self, msg):
        self.predicted_latent = msg.data
        
    def decide_action(self):
        if self.current_latent is None:
            return
            
        # Simple heuristic: use latent features to decide
        # In practice, use a trained policy network
        action = Float32MultiArray()
        
        # Example: if first latent dim > 0, go forward; else turn
        if self.current_latent[0] > 0:
            action.data = [0.5, 0.0]  # Forward
        else:
            action.data = [0.0, 0.3]  # Turn
            
        self.action_pub.publish(action)
```

### 🚀 Future Enhancements for Full Autonomy

The current system provides the foundation. For **fully autonomous operation**, you'll need:

| Enhancement | Description | Status |
|-------------|-------------|--------|
| 📦 **Policy Network** | Neural network that maps latent vectors → motor commands | 🔜 Planned |
| 🎓 **Robot-Specific Training Data** | Trajectories collected from YOUR robot in YOUR environment | 🔜 Planned |
| 🧭 **Path Planning** | A* or RRT integration for goal-directed navigation | 🔜 Planned |
| 🛡️ **Safety Layer** | Emergency stop, collision avoidance | 🔜 Planned |

#### 📦 Policy Network (Coming Soon)

The policy network will:
- Subscribe to `/latent` (current state) and `/latent_next` (predicted state)
- Output motor commands to `/actions`
- Be trainable via imitation learning or reinforcement learning

```python
# Future policy_node.py structure
class PolicyNetwork(nn.Module):
    def __init__(self, latent_dim=32, action_dim=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim * 2, 128),  # current + predicted
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim),
            nn.Tanh()  # Actions in [-1, 1]
        )
    
    def forward(self, z_current, z_next):
        x = torch.cat([z_current, z_next], dim=-1)
        return self.net(x)
```

#### 🎓 Collecting Training Data

```bash
# 1. Teleoperate your robot while recording
python scripts/webcam_bridge.py --mode api --camera 0 --fps 10 --ros2-bridge http://localhost:8082

# 2. Record actions you take (via joystick/keyboard)
ros2 bag record /latent /latent_next /actions -o robot_training_data

# 3. Train policy network on collected data
python scripts/train_policy.py --data robot_training_data/
```

---

## Hardware Requirements

### 🎯 Recommended: Raspberry Pi 4 or Pi 5

For Spatial-RAG autonomous robots, we recommend **Pi 4 (4GB)** or **Pi 5** for best results.

| Component | Minimum (Pi 4) | Recommended (Pi 5) | Best (Jetson) |
|-----------|----------------|-------------------|---------------|
| **Compute** | Raspberry Pi 4 (4GB) | Raspberry Pi 5 (8GB) | Jetson Orin Nano |
| **Camera** | USB webcam | RPi Camera v3 | Intel RealSense D435 |
| **Storage** | 32GB SD | 64GB+ SD/NVMe | 256GB NVMe |
| **Motors** | DC motors + L298N | DC with encoders | Brushless + encoders |
| **Power** | 5V 3A | 5V 5A (Pi 5) | LiPo 3S/4S |

### 🔄 Pi 4 vs Pi 5 vs Jetson Comparison

| Feature | Pi 4 (4GB) | Pi 5 (8GB) | Jetson Orin Nano |
|---------|------------|------------|------------------|
| **Price (PKR)** | Rs 15,000-20,000 | Rs 25,000-30,000 | Rs 60,000+ |
| **RAM** | 4GB | 8GB | 8GB |
| **CPU** | Quad 1.8GHz | Quad 2.4GHz | 6-core ARM |
| **GPU** | VideoCore VI | VideoCore VII | 1024 CUDA cores |
| **Inference** | ~50ms | ~30ms | ~5-10ms |
| **Power** | 5V 3A | 5V 5A | 15W |
| **Availability** | ✅ Easy | ✅ Easy | ⚠️ Expensive |

### 💡 Our Recommendation

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    RECOMMENDED SETUP                                     │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│  🥇 BEST VALUE: Raspberry Pi 4 (4GB) - Rs 18,000                        │
│     • Good balance of cost and performance                              │
│     • ~50ms inference (20 FPS possible)                                 │
│     • Large community, easy troubleshooting                             │
│     • Available in Pakistan                                              │
│                                                                          │
│  🚀 FASTER: Raspberry Pi 5 (8GB) - Rs 28,000                            │
│     • 2x faster than Pi 4                                               │
│     • ~30ms inference (30+ FPS)                                         │
│     • Better for real-time autonomy                                     │
│     • NVMe SSD support                                                  │
│                                                                          │
│  ⚡ PROFESSIONAL: Jetson Orin Nano - Rs 60,000+                         │
│     • GPU acceleration (1024 CUDA cores)                                │
│     • ~5-10ms inference (100+ FPS)                                      │
│     • Best for production robots                                        │
│                                                                          │
│  ❌ NOT RECOMMENDED: Raspberry Pi Zero                                   │
│     • Too slow for real-time inference (~200ms)                         │
│     • Limited RAM (512MB)                                                │
│     • Only useful as sensor relay (needs server)                        │
│                                                                          │
└─────────────────────────────────────────────────────────────────────────┘
```

### Budget Breakdown (PKR Estimates - Lahore)

| Component | Budget (Pi 4) | Mid-Range (Pi 5) | Pro (Jetson) | Source |
|-----------|---------------|------------------|--------------|--------|
| **Compute** | Rs 18,000 (Pi 4 4GB) | Rs 28,000 (Pi 5 8GB) | Rs 60,000 (Orin) | Daraz, OLX, Hall Road |
| Camera | Rs 2,500 | Rs 5,000 (v3) | Rs 15,000 (RealSense) | Hall Road, Hafeez Centre |
| Motor Driver | Rs 600 (L298N) | Rs 2,000 (Cytron) | Rs 4,000 (ODrive) | Hall Road |
| DC Motors (4x) | Rs 1,600 | Rs 4,000 (encoder) | Rs 8,000 (brushless) | Hall Road |
| Chassis | Rs 3,000 | Rs 8,000 (aluminum) | Rs 15,000 (custom) | Hall Road, Daraz |
| Battery | Rs 3,500 | Rs 6,000 (5000mAh) | Rs 10,000 (high-C) | Hafeez Centre |
| Wires, misc | Rs 700 | Rs 2,000 | Rs 3,000 | Hall Road |
| **TOTAL** | **~Rs 30,000** | **~Rs 55,000** | **~Rs 115,000** | |

### 🛒 Where to Buy in Lahore

| Shop | Location | Best For |
|------|----------|----------|
| **Hall Road** | Near Railway Station | Motors, drivers, chassis, wires |
| **Hafeez Centre** | Gulberg | Cameras, batteries, Pi boards |
| **Daraz** | Online | Pi 4/5, complete kits |
| **OLX** | Online | Used Pi boards (check carefully) |
| **AliExpress** | Online | Bulk orders, specialty parts |

---

## 🔧 Extra Hardware for Full Autonomy

Beyond the basic robot, full autonomous operation may require additional sensors and safety equipment.

### Required vs Optional Hardware

| Component | Purpose | Required? | Price (PKR) |
|-----------|---------|-----------|-------------|
| **Bumper Sensors** | Collision detection | ⚠️ Recommended | Rs 500-1,000 |
| **Ultrasonic (HC-SR04)** | Distance sensing | ⚠️ Recommended | Rs 200-400 |
| **IMU (MPU6050)** | Orientation/tilt | ✅ Required | Rs 300-500 |
| **Wheel Encoders** | Odometry | ⚠️ Recommended | Rs 800-1,500 |
| **Emergency Stop Button** | Safety | ✅ Required | Rs 100-200 |
| **Status LEDs** | Visual feedback | ⚠️ Recommended | Rs 100 |
| **Buzzer/Speaker** | Audio alerts | Optional | Rs 50-100 |
| **WiFi Antenna** | Better range | Optional | Rs 200-500 |
| **GPS Module** | Outdoor navigation | Optional | Rs 1,500-3,000 |
| **LiDAR (RPLidar)** | 360° mapping | Optional | Rs 15,000-25,000 |

### Autonomy Levels & Hardware

```
┌─────────────────────────────────────────────────────────────────────────────────────┐
│                    HARDWARE BY AUTONOMY LEVEL                                        │
├─────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                      │
│  LEVEL 1: BASIC AUTONOMY (Rs 30,000-35,000)                                         │
│  ─────────────────────────────────────────                                          │
│  ✅ Pi 4 + Camera + Motors + L298N                                                  │
│  ✅ IMU (orientation)                                                               │
│  ✅ Emergency stop button                                                           │
│  • Can: Follow simple paths, avoid large obstacles                                  │
│                                                                                      │
│  LEVEL 2: SAFE AUTONOMY (Rs 40,000-50,000)                                          │
│  ─────────────────────────────────────────                                          │
│  Everything in Level 1, plus:                                                       │
│  ✅ Ultrasonic sensors (3-4 units)                                                  │
│  ✅ Bumper/touch sensors                                                            │
│  ✅ Wheel encoders                                                                  │
│  • Can: Navigate safely, accurate positioning                                       │
│                                                                                      │
│  LEVEL 3: ADVANCED AUTONOMY (Rs 70,000-100,000)                                     │
│  ─────────────────────────────────────────────                                      │
│  Everything in Level 2, plus:                                                       │
│  ✅ Pi 5 (8GB) or Jetson                                                            │
│  ✅ Better camera (depth/stereo)                                                    │
│  ✅ LiDAR for mapping                                                               │
│  • Can: SLAM, dynamic obstacle avoidance, outdoor operation                         │
│                                                                                      │
└─────────────────────────────────────────────────────────────────────────────────────┘
```

### Recommended Starter Kit for Safe Autonomy

| Item | Qty | Unit Price | Total |
|------|-----|------------|-------|
| Raspberry Pi 4 (4GB) | 1 | Rs 18,000 | Rs 18,000 |
| USB Camera (720p) | 1 | Rs 2,500 | Rs 2,500 |
| L298N Motor Driver | 1 | Rs 600 | Rs 600 |
| DC Geared Motors | 4 | Rs 400 | Rs 1,600 |
| 4WD Chassis Kit | 1 | Rs 3,000 | Rs 3,000 |
| MPU6050 IMU | 1 | Rs 400 | Rs 400 |
| HC-SR04 Ultrasonic | 3 | Rs 250 | Rs 750 |
| Bumper Switches | 2 | Rs 100 | Rs 200 |
| Emergency Stop Button | 1 | Rs 150 | Rs 150 |
| LiPo Battery 3S | 1 | Rs 3,500 | Rs 3,500 |
| 5V Step-Down | 1 | Rs 300 | Rs 300 |
| Wires/Connectors | - | Rs 500 | Rs 500 |
| **TOTAL** | | | **Rs 31,500** |

### Safety Hardware (REQUIRED for Autonomy)

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    SAFETY CHECKLIST                                      │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│  ⚠️ MANDATORY FOR AUTONOMOUS OPERATION:                                 │
│                                                                          │
│  ✅ Emergency Stop Button (Big Red Button)                              │
│     • Physically cuts power to motors                                   │
│     • Must be easily accessible                                         │
│     • Wired directly to motor power (not software!)                     │
│                                                                          │
│  ✅ Software Watchdog                                                   │
│     • Auto-stop if no commands for 500ms                                │
│     • Built into motor_controller.py                                    │
│                                                                          │
│  ✅ Bumper/Contact Sensors                                              │
│     • Front and rear                                                    │
│     • Immediate stop on contact                                         │
│                                                                          │
│  ✅ Low Battery Cutoff                                                  │
│     • Prevents motor brownout                                           │
│     • Use BMS with cutoff                                               │
│                                                                          │
│  ⚠️ NEVER run autonomous without emergency stop!                        │
│                                                                          │
└─────────────────────────────────────────────────────────────────────────┘
```

### Wiring Diagram: Emergency Stop

```
                    ┌─────────────────────────┐
                    │    BATTERY (LiPo)       │
                    └───────────┬─────────────┘
                                │
                    ┌───────────▼─────────────┐
                    │   🔴 EMERGENCY STOP     │
                    │   (Normally Closed)     │
                    └───────────┬─────────────┘
                                │
                    ┌───────────▼─────────────┐
                    │   5V Step-Down          │
                    │   (Powers Pi)           │
                    └───────────┬─────────────┘
                                │
            ┌───────────────────┴───────────────────┐
            │                                       │
    ┌───────▼───────┐                     ┌─────────▼─────────┐
    │  Raspberry Pi │                     │   L298N Motor     │
    │  (Control)    │◄────GPIO────────────│   Driver          │
    └───────────────┘                     └───────────────────┘
                                                   │
                                          ┌───────┴───────┐
                                          │   MOTORS      │
                                          └───────────────┘
    
    When E-Stop is pressed:
    - Power cut to ALL components
    - Motors immediately stop
    - Robot is safe
```

---

## Building a Robot (Budget Options)

### Option 1: DIY 4-Wheel Robot (Rs 25,000-35,000)

**Best for learning, customizable**

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    DIY 4-WHEEL ROBOT                                     │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│       ┌────────────────────────────┐                                    │
│       │    Raspberry Pi 4          │                                    │
│       │    + Camera Module         │                                    │
│       └────────────┬───────────────┘                                    │
│                    │ USB/GPIO                                           │
│       ┌────────────┴───────────────┐                                    │
│       │    L298N Motor Driver      │                                    │
│       └─────┬──────────────┬───────┘                                    │
│             │              │                                             │
│       ┌─────┴─────┐  ┌─────┴─────┐                                      │
│       │  Motor 1  │  │  Motor 2  │  (Front)                             │
│       └───────────┘  └───────────┘                                      │
│       ┌───────────┐  ┌───────────┐                                      │
│       │  Motor 3  │  │  Motor 4  │  (Rear)                              │
│       └───────────┘  └───────────┘                                      │
│                                                                          │
│  Shopping List (Lahore):                                                │
│  1. Hall Road: Motors, L298N, wires, chassis kit                       │
│  2. Daraz/OLX: Raspberry Pi 4 (check for used)                         │
│  3. Hafeez Centre: LiPo battery, USB camera                            │
│                                                                          │
└─────────────────────────────────────────────────────────────────────────┘
```

**Parts List:**
```
1x Raspberry Pi 4 (4GB) - Rs 18,000
1x 32GB SD Card - Rs 800
1x USB Camera (720p) - Rs 2,500
1x L298N Motor Driver - Rs 600
4x DC Geared Motors (12V) - Rs 1,600
1x 4WD Chassis Kit - Rs 3,000
1x LiPo 3S 2200mAh - Rs 3,500
1x Step-down converter (12V→5V) - Rs 300
   Wires, connectors - Rs 700
   ────────────────────────────────
   TOTAL: ~Rs 31,000
```

### Option 2: TurtleBot3 Clone (Rs 60,000-80,000)

**Better for ROS2, more professional**

```
Search on:
- Daraz.pk: "Robot kit ROS"
- AliExpress: "TurtleBot3 Burger" (shipping to Pakistan)
- Local makers: NUST, LUMS robotics clubs often sell kits
```

### Option 3: RC Car Conversion (Rs 15,000-25,000)

**Cheapest, fastest to build**

```
1. Buy any RC car with good motors (Rs 5,000-10,000)
2. Replace controller with Raspberry Pi
3. Add camera mount
4. Connect motors to L298N
```

---

## Software Setup

### Step 1: Raspberry Pi Setup

```bash
# Flash Ubuntu 22.04 Server (64-bit) to SD card
# Use Raspberry Pi Imager

# After boot, connect via SSH
ssh ubuntu@<raspberry-pi-ip>

# Update system
sudo apt update && sudo apt upgrade -y

# Install ROS2 Humble
sudo apt install software-properties-common
sudo add-apt-repository universe
sudo curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key -o /usr/share/keyrings/ros-archive-keyring.gpg
echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu $(. /etc/os-release && echo $UBUNTU_CODENAME) main" | sudo tee /etc/apt/sources.list.d/ros2.list > /dev/null
sudo apt update
sudo apt install ros-humble-ros-base python3-colcon-common-extensions
```

### Step 2: Camera Setup

```bash
# Install camera packages
sudo apt install ros-humble-usb-cam ros-humble-image-transport

# Test camera
ros2 run usb_cam usb_cam_node_exe

# Check image topic
ros2 topic echo /image_raw --once
```

### Step 3: Motor Control Setup

```bash
# Install GPIO libraries
pip3 install RPi.GPIO gpiozero

# Create motor control node (example)
# See ros2_ws/src/spatial_rag_ros/motor_controller.py
```

---

## ROS2 Integration

### Quick Test Commands (✅ Tested Working!)

```bash
# 1. Start all ROS2 services
docker compose --profile ros2 up -d

# 2. Stream webcam with predictions to ROS2 (on Windows/laptop)
python scripts/webcam_bridge.py --mode api --camera 0 --fps 5 --display --ros2-bridge http://localhost:8082

# 3. Send action commands
docker compose exec ros2-bridge bash -c "source /opt/ros/humble/setup.bash && ros2 topic pub /actions std_msgs/Float32MultiArray '{data: [1.0, 0.5]}' --rate 5"

# 4. Monitor latent vectors (~25Hz)
docker compose exec ros2-bridge bash -c "source /opt/ros/humble/setup.bash && ros2 topic echo /latent --once"
docker compose exec ros2-bridge bash -c "source /opt/ros/humble/setup.bash && ros2 topic echo /latent_next --once"

# 5. Check topic rates
docker compose exec ros2-bridge bash -c "source /opt/ros/humble/setup.bash && ros2 topic hz /latent"
docker compose exec ros2-bridge bash -c "source /opt/ros/humble/setup.bash && ros2 topic hz /latent_next"
```

### ROS2 Topic Reference

| Topic | Type | Direction | Rate | Description |
|-------|------|-----------|------|-------------|
| `/latent` | Float32MultiArray | Publish | ~25Hz | Current 32-dim latent state |
| `/latent_next` | Float32MultiArray | Publish | ~25Hz | Predicted next latent |
| `/actions` | Float32MultiArray | Subscribe | 5Hz+ | Action commands [x, y] |
| `/camera/image_raw` | Image | Subscribe | - | Raw camera images |
| `/pose` | PoseStamped | Subscribe | - | Robot pose (optional) |

---

### Step 1: Clone Spatial-RAG on Robot

```bash
# On Raspberry Pi
cd ~
git clone <repo-url> Spatial-RAG-Worldmodel
cd Spatial-RAG-Worldmodel

# Install dependencies
pip3 install torch torchvision numpy pillow
```

### Step 2: Build ROS2 Package

```bash
cd ~/Spatial-RAG-Worldmodel/ros2_ws
colcon build
source install/setup.bash
```

### Step 3: Configure Topics

Edit `ros2_ws/src/spatial_rag_ros/config/params.yaml`:

```yaml
latent_publisher:
  ros__parameters:
    # Camera topic from your robot
    camera_topic: "/usb_cam/image_raw"  # or your camera topic
    
    # Model settings
    model_path: "/home/ubuntu/models/encoder_transition.pt"
    z_dim: 32
    action_dim: 2
    publish_rate: 20.0
    device: "cpu"  # or "cuda" for Jetson
```

### Step 4: Launch

```bash
# Terminal 1: Start camera
ros2 run usb_cam usb_cam_node_exe

# Terminal 2: Start latent publisher
ros2 launch spatial_rag_ros latent_publisher.launch.py

# Terminal 3: Verify
ros2 topic list
ros2 topic echo /latent
```

---

## End-to-End Workflow

### Phase 1: Data Collection (On Robot)

```bash
# SSH into robot
ssh ubuntu@robot-ip

# Collect data while driving robot
python3 scripts/collect_robot_data.py \
    --mode ros2 \
    --topic /usb_cam/image_raw \
    --output ~/robot_data \
    --episodes 50 \
    --steps 100
```

### Phase 2: Training (On PC/Server)

```bash
# Copy data from robot to PC
scp -r ubuntu@robot-ip:~/robot_data ./data/

# Convert and train
python scripts/convert_robot_data.py --input data/robot_data --output data/trajectories
docker compose run --rm train python scripts/train_synthetic.py \
    --data-path data/trajectories \
    --epochs 50 \
    --z-dim 32
```

### Phase 3: Deploy (Back to Robot)

```bash
# Export model
python scripts/export_torchscript.py --out artifacts/encoder_transition.pt

# Copy to robot
scp artifacts/encoder_transition.pt ubuntu@robot-ip:~/models/

# On robot, restart node
ros2 launch spatial_rag_ros latent_publisher.launch.py \
    model_path:=/home/ubuntu/models/encoder_transition.pt
```

### Phase 4: Autonomous Navigation

```python
# navigation_node.py (example)
import rclpy
from std_msgs.msg import Float32MultiArray

class NavigationNode:
    def __init__(self):
        self.latent_sub = self.create_subscription(
            Float32MultiArray, '/latent', self.latent_callback, 10)
        self.action_pub = self.create_publisher(
            Float32MultiArray, '/cmd_vel', 10)
    
    def latent_callback(self, msg):
        latent = msg.data  # 32-dim vector
        
        # Use latent for navigation decisions
        # Example: Simple reactive control
        action = self.compute_action(latent)
        
        # Publish motor commands
        self.publish_action(action)
```

---

## Where to Buy in Lahore

### Electronics Markets

| Location | Best For | Address |
|----------|----------|---------|
| **Hall Road** | Motors, drivers, Arduino, basic components | Hall Road, near Anarkali |
| **Hafeez Centre** | Cameras, batteries, cables | Main Boulevard, Gulberg |
| **Daraz.pk** | Raspberry Pi, sensors, complete kits | Online |
| **AliExpress** | Specialized parts, cheaper bulk | Online (2-4 weeks shipping) |

### Tips for Pakistan

1. **Raspberry Pi availability**: Often out of stock. Check OLX for used ones.
2. **Shipping**: AliExpress delivers to Pakistan (free shipping often available).
3. **Local makers**: Contact NUST, LUMS, UET robotics clubs for parts/advice.
4. **Voltage**: Pakistan uses 220V. Get proper adapters for LiPo chargers.

### Recommended Sellers (Hall Road)

```
1. Pak Elektron - Good for motors and drivers
2. Sigma Electronics - Arduino, sensors
3. Various shops on ground floor - Negotiate prices!

Tip: Go in person, prices on Daraz are often 2x higher
```

---

## Complete Integration Diagram

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    COMPLETE ROBOT SYSTEM                                 │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│  ┌──────────────────────────────────────────────────────────────────┐  │
│  │                         ROBOT (Raspberry Pi)                      │  │
│  │                                                                    │  │
│  │   ┌─────────┐    ┌─────────────┐    ┌─────────────┐             │  │
│  │   │ Camera  │───►│ usb_cam     │───►│ /image_raw  │             │  │
│  │   └─────────┘    │ node        │    └──────┬──────┘             │  │
│  │                  └─────────────┘           │                     │  │
│  │                                            ▼                     │  │
│  │   ┌─────────────────────────────────────────────────────┐       │  │
│  │   │              latent_publisher node                   │       │  │
│  │   │                                                      │       │  │
│  │   │   /image_raw → Encoder → /latent (32-dim)           │       │  │
│  │   │   /actions → Transition → /latent_next               │       │  │
│  │   │                                                      │       │  │
│  │   └───────────────────────────┬─────────────────────────┘       │  │
│  │                               │                                   │  │
│  │                               ▼                                   │  │
│  │   ┌─────────────────────────────────────────────────────┐       │  │
│  │   │              navigation node                         │       │  │
│  │   │                                                      │       │  │
│  │   │   /latent → Decision Making → /cmd_vel               │       │  │
│  │   │                                                      │       │  │
│  │   └───────────────────────────┬─────────────────────────┘       │  │
│  │                               │                                   │  │
│  │                               ▼                                   │  │
│  │   ┌─────────────┐    ┌─────────────┐    ┌─────────────┐         │  │
│  │   │ Motor       │◄───│ /cmd_vel    │    │  Motors     │         │  │
│  │   │ Driver Node │    │ topic       │───►│  (L298N)    │         │  │
│  │   └─────────────┘    └─────────────┘    └─────────────┘         │  │
│  │                                                                    │  │
│  └──────────────────────────────────────────────────────────────────┘  │
│                                                                          │
│  ┌──────────────────────────────────────────────────────────────────┐  │
│  │                    TRAINING SERVER (Optional)                     │  │
│  │                                                                    │  │
│  │   1. Collect data on robot                                        │  │
│  │   2. Transfer to server                                           │  │
│  │   3. Train with GPU                                               │  │
│  │   4. Deploy model back to robot                                   │  │
│  │                                                                    │  │
│  └──────────────────────────────────────────────────────────────────┘  │
│                                                                          │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## Troubleshooting

### Image Conversion Failed (Buffer Too Small)

```
[ERROR] Image conversion failed: buffer is too small for requested array
```

**Cause**: Camera sending incomplete frames or wrong encoding.

**Fix**:
```bash
# Check camera output
ros2 topic echo /image_raw --once

# Verify encoding matches
# Should be: encoding='rgb8' or 'bgr8'
# If mono8, update latent_node.py
```

### Model Not Found

```
[WARN] Model not found at /ros2_ws/artifacts/encoder_transition.pt
```

**Fix**: Export and copy model:
```bash
# On PC
python scripts/export_torchscript.py --out artifacts/encoder_transition.pt

# Copy to robot
scp artifacts/encoder_transition.pt ubuntu@robot-ip:/home/ubuntu/models/
```

### Low FPS

```bash
# Check Pi temperature (throttling?)
vcgencmd measure_temp

# Use smaller image size
ros2 param set /latent_publisher image_size 32

# Use quantized model (future feature)
```

---

## Next Steps

1. **Build your robot** using the parts list above
2. **Flash Ubuntu 22.04** on Raspberry Pi
3. **Install ROS2 Humble** following the guide
4. **Clone Spatial-RAG** and build ROS2 package
5. **Collect data** by driving robot around
6. **Train model** on PC with collected data
7. **Deploy and test** autonomous navigation

## Resources

- [ROS2 Humble Installation](https://docs.ros.org/en/humble/Installation.html)
- [Raspberry Pi Setup](https://www.raspberrypi.com/documentation/)
- [Pakistan Robotics Community](https://www.facebook.com/groups/pakistanrobotics/)
- Local: NUST Robotics Lab, LUMS EE Department

## Support

Need help? Check:
- [README.md](../README.md) - Quick start
- [PRACTICAL_GUIDE.md](PRACTICAL_GUIDE.md) - Use cases
- [DEPLOYMENT.md](../DEPLOYMENT.md) - Docker setup

