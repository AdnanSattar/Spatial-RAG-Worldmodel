# Spatial-RAG World Model - Deployment Guide

Complete guide for deploying the Spatial-RAG World Model system.

## Table of Contents

1. [Quick Start](#quick-start)
2. [Docker Setup](#docker-setup)
3. [Training Pipeline](#training-pipeline)
4. [Production Deployment](#production-deployment)
5. [ROS2 Integration](#ros2-integration)
6. [Troubleshooting](#troubleshooting)

## Quick Start

### 1. Build Base Image

All Python services share a single optimized image:

```bash
docker compose build base
```

### 2. Start Core Services

```bash
# Start Qdrant + API
docker compose --profile core up -d

# Start UI
docker compose --profile ui up -d
```

### 3. Verify Deployment

```bash
# Check API health
curl http://localhost:8080/health

# Check containers
docker compose ps
```

**Access Points:**
- **API**: http://localhost:8080
- **API Docs**: http://localhost:8080/docs
- **UI Dashboard**: http://localhost:3000
- **Qdrant**: http://localhost:6333

## Docker Setup

### Image Architecture

Services share images for efficiency (~25GB total vs ~117GB):

| Image | Size | Used By |
|-------|------|---------|
| `spatial-rag-base` | 13.2 GB | generate-data, train, experiment, reports, collect |
| `spatial-rag-worldmodel-api` | 12.1 GB | api |
| `spatial-rag-ros2` | 13.5 GB | ros2 |
| `node:20-alpine` | ~200 MB | ui |
| `qdrant/qdrant` | ~200 MB | qdrant |

### Build Commands

```bash
# Build base image (required for training services)
docker compose build base

# Build API
docker compose build api

# Build ROS2
docker compose build ros2
```

### Service Profiles

```bash
# Core (Qdrant + API)
docker compose --profile core up -d

# UI Dashboard
docker compose --profile ui up -d

# ROS2 Robotics
docker compose --profile ros2 up -d

# Data Collection
docker compose --profile collect up -d
```

### Common Operations

```bash
# View logs
docker compose logs -f api
docker compose logs ros2 --tail 50

# Restart service
docker compose restart api

# Stop all
docker compose down

# Clean up unused images
docker image prune -f
```

## Training Pipeline

### 1. Generate Synthetic Data

```bash
docker compose run --rm generate-data python scripts/simulate_env.py \
    --out data/trajectories \
    --n 500
```

### 2. Train Models

```bash
# Default training
docker compose run --rm train

# Custom parameters
docker compose run --rm train python scripts/train_synthetic.py \
    --data-path data/trajectories \
    --epochs 20 \
    --batch-size 32 \
    --z-dim 32 \
    --device cpu
```

### 3. Export for Inference

```bash
python scripts/export_torchscript.py \
    --out artifacts/encoder_transition.pt \
    --z-dim 32 \
    --action-dim 2 \
    --benchmark
```

### 4. Load Trained Model

```bash
# Restart API to load new checkpoint
docker compose restart api

# Verify
curl http://localhost:8080/health
```

## Production Deployment

### Environment Variables

**API Service:**

| Variable | Default | Description |
|----------|---------|-------------|
| `QDRANT_HOST` | qdrant | Qdrant hostname |
| `QDRANT_PORT` | 6333 | Qdrant port |
| `Z_DIM` | 32 | Latent dimension |
| `ACTION_DIM` | 2 | Action dimension |
| `TOPK` | 8 | Retrieved memories |
| `IMAGE_SIZE` | 64 | Input image size |
| `USE_TINY_MODELS` | true | Use lightweight models |
| `WM_CHECKPOINT_PATH` | /app/checkpoints/model.pt | Checkpoint path |

### Health Checks

```bash
# API health
curl http://localhost:8080/health

# Qdrant health  
curl http://localhost:6333/health

# Memory stats
curl http://localhost:8080/memory/stats
```

### Scaling

**Horizontal API Scaling:**

```yaml
api:
  deploy:
    replicas: 3
```

## ROS2 Integration

### Start ROS2 Node

```bash
# Start container
docker compose --profile ros2 up -d

# Check logs
docker compose logs ros2

# Verify topics
docker compose exec ros2 bash -c "source /opt/ros/humble/setup.bash && ros2 topic list"
```

### Verify Topics

Expected output:
```
/actions
/camera/image_raw
/latent
/latent_next
/parameter_events
/pose
/rosout
```

### Echo Latent Vectors

```bash
docker compose exec ros2 bash -c "source /opt/ros/humble/setup.bash && ros2 topic echo /latent --once"
```

Output:
```yaml
layout:
  dim:
  - label: z
    size: 32
    stride: 32
data: [0.021, -0.132, -0.055, ...]  # 32-dim vector
```

### ROS2 Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `model_path` | /ros2_ws/artifacts/encoder_transition.pt | Model file |
| `z_dim` | 32 | Latent dimension |
| `action_dim` | 2 | Action dimension |
| `publish_rate` | 20.0 | Hz |
| `camera_topic` | /camera/image_raw | Input topic |

## Data Collection

### File-Based (Windows/Docker)

```bash
# Start service
docker compose --profile collect up -d

# Collect from images
docker compose exec collect python scripts/collect_robot_data.py \
    --mode files \
    --image-dir data/trajectories/images \
    --output data/robot_trajectories
```

### Camera

```bash
docker compose exec collect python scripts/collect_robot_data.py \
    --mode camera \
    --camera-id 0 \
    --output data/robot_trajectories \
    --episodes 10
```

### Convert for Training

```bash
python scripts/convert_robot_data.py \
    --input data/robot_trajectories \
    --output data/trajectories
```

## Troubleshooting

### API Issues

**Can't connect to Qdrant:**
```bash
# Check Qdrant is running
docker compose ps qdrant

# Check logs
docker compose logs qdrant

# Restart
docker compose restart qdrant api
```

**Models not loading:**
```bash
# Check checkpoint exists
ls -lh checkpoints/model.pt

# Check API logs
docker compose logs api | grep -i error
```

### ROS2 Issues

**Topics not appearing:**
```bash
# Ensure ROS2 is running
docker compose logs ros2

# Check inside container
docker compose exec ros2 bash -c "source /opt/ros/humble/setup.bash && ros2 node list"
```

### UI Issues

**Shows "Disconnected":**
```bash
# Check API health
curl http://localhost:8080/health

# Check CORS
docker compose logs api | grep CORS
```

### Performance

**Slow inference:**
```bash
# Check device
curl http://localhost:8080/health | jq .device

# Use GPU if available
# Set in docker-compose.yml: device: cuda
```

## Quick Reference

| Task | Command |
|------|---------|
| Start all | `docker compose --profile core --profile ui up -d` |
| Generate data | `docker compose run --rm generate-data python scripts/simulate_env.py --out data/trajectories --n 500` |
| Train | `docker compose run --rm train` |
| Start ROS2 | `docker compose --profile ros2 up -d` |
| View logs | `docker compose logs -f api` |
| Check health | `curl http://localhost:8080/health` |
| Stop all | `docker compose down` |

## Production Checklist

- [ ] Base image built: `docker compose build base`
- [ ] Data generated: `data/trajectories/`
- [ ] Model trained: `checkpoints/model.pt`
- [ ] API healthy: `curl localhost:8080/health`
- [ ] Qdrant healthy: `curl localhost:6333/health`
- [ ] UI accessible: http://localhost:3000
- [ ] ROS2 publishing (if needed)
