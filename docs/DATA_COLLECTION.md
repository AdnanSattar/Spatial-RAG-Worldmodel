# Robot Data Collection Guide

Comprehensive guide for collecting robot data for training the Spatial-RAG World Model.

## Overview

The data collection system supports three modes:
1. **Files Mode** - From existing images (works everywhere)
2. **Camera Mode** - From webcam/USB camera
3. **ROS2 Mode** - From ROS2 topics (for robots)

## Quick Start

### Files Mode (Recommended for Windows/Docker)

```bash
# Start collection service
docker compose --profile collect up -d

# Collect from existing images
docker compose exec collect python scripts/collect_robot_data.py \
    --mode files \
    --image-dir data/trajectories/images \
    --output data/robot_trajectories
```

### Camera Mode

```bash
docker compose exec collect python scripts/collect_robot_data.py \
    --mode camera \
    --camera-id 0 \
    --output data/robot_trajectories \
    --episodes 10 \
    --steps 20
```

### ROS2 Mode

```bash
# Start ROS2 container
docker compose --profile ros2 up -d

# Collect from topics
docker compose exec ros2 python scripts/collect_robot_data.py \
    --mode ros2 \
    --topic /camera/image_raw \
    --output data/robot_trajectories \
    --episodes 10 \
    --steps 50
```

## Output Format

```
data/robot_trajectories/
├── episode_0001/
│   ├── step_0000.png
│   ├── step_0001.png
│   ├── step_0002.png
│   └── metadata.json
├── episode_0002/
│   └── ...
└── collection_info.json
```

### metadata.json Structure

```json
{
  "episode_id": "0001",
  "steps": [
    {
      "step": 0,
      "timestamp": 1733315000.123,
      "image_file": "step_0000.png",
      "action": [0.0, 0.0],
      "pose": {"x": 0.0, "y": 0.0, "z": 0.0}
    }
  ]
}
```

## Convert for Training

After collection, convert to training format:

```bash
python scripts/convert_robot_data.py \
    --input data/robot_trajectories \
    --output data/trajectories
```

Then train:

```bash
docker compose run --rm train python scripts/train_synthetic.py \
    --data-path data/trajectories \
    --epochs 50
```

## Command Reference

| Argument | Default | Description |
|----------|---------|-------------|
| `--mode` | required | files, camera, or ros2 |
| `--output` | data/robot_trajectories | Output directory |
| `--episodes` | 10 | Number of episodes |
| `--steps` | 20 | Steps per episode |
| `--image-dir` | - | Image directory (files mode) |
| `--camera-id` | 0 | Camera ID (camera mode) |
| `--topic` | /camera/image_raw | ROS2 topic |
| `--image-size` | 64 | Resize images |

## Windows/Docker/WSL Notes

### No Camera Access?

Use files mode with:
- Phone photos
- Internet images
- Generated synthetic data

```bash
# Generate synthetic images first
docker compose run --rm generate-data python scripts/simulate_env.py --out data/trajectories --n 500

# Then collect using files mode
docker compose exec collect python scripts/collect_robot_data.py \
    --mode files \
    --image-dir data/trajectories/images \
    --output data/robot_trajectories
```

### Camera in Docker (Linux Only)

```yaml
# docker-compose.yml
collect:
  devices:
    - /dev/video0:/dev/video0
```

## Troubleshooting

**Camera not found:**
- Try different `--camera-id` values (0, 1, 2)
- Use files mode instead

**ROS2 topic not publishing:**
```bash
docker compose exec ros2 bash -c "source /opt/ros/humble/setup.bash && ros2 topic list"
```

**Permission denied:**
```bash
# Linux only
sudo chmod 666 /dev/video0
```
