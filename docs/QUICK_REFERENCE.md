# Spatial-RAG Quick Reference

Quick commands and lookup tables for common operations.

## Webcam Streaming (Windows)

```powershell
# Install (on Windows, NOT Docker)
pip install opencv-python requests pillow

# List cameras
python scripts/webcam_bridge.py --mode list

# Stream to API with preview
python scripts/webcam_bridge.py --mode api --camera 0 --display

# Save frames for training
python scripts/webcam_bridge.py --mode save --frames 100 --output data/webcam_frames
```

## 🤖 ROS2 Integration with Webcam (Complete Pipeline)

```powershell
# 1. Start all ROS2 services (includes latent bridge)
docker compose --profile ros2 up -d

# 2. Stream webcam with predictions to ROS2 topics
python scripts/webcam_bridge.py --mode api --camera 0 --fps 5 --display --ros2-bridge http://localhost:8082

# 3. Send action commands (in another terminal)
docker compose exec ros2-bridge bash -c "source /opt/ros/humble/setup.bash && ros2 topic pub /actions std_msgs/Float32MultiArray '{data: [1.0, 0.5]}' --rate 5"

# 4. Monitor latent vectors
docker compose exec ros2-bridge bash -c "source /opt/ros/humble/setup.bash && ros2 topic echo /latent --once"
docker compose exec ros2-bridge bash -c "source /opt/ros/humble/setup.bash && ros2 topic echo /latent_next --once"

# 5. Check topic rates
docker compose exec ros2-bridge bash -c "source /opt/ros/humble/setup.bash && ros2 topic hz /latent"
docker compose exec ros2-bridge bash -c "source /opt/ros/humble/setup.bash && ros2 topic hz /latent_next"
```

## Docker Commands

### Build

```bash
# Build base image (required once)
docker compose build base

# Build specific service
docker compose build api
docker compose build ros2
```

### Start Services

```bash
# Core (Qdrant + API)
docker compose --profile core up -d

# UI Dashboard
docker compose --profile ui up -d

# ROS2 Robotics
docker compose --profile ros2 up -d

# All main services
docker compose --profile core --profile ui up -d
```

### Run Tasks

```bash
# Generate data
docker compose run --rm generate-data python scripts/simulate_env.py --out data/trajectories --n 500

# Train model
docker compose run --rm train

# Run experiment
docker compose run --rm experiment

# Generate reports
docker compose run --rm reports
```

### Manage

```bash
# View logs
docker compose logs -f api
docker compose logs ros2 --tail 50

# Restart
docker compose restart api

# Stop all
docker compose down

# Clean up
docker compose down --remove-orphans
docker image prune -f
```

## Service Lookup

| Service | Port | URL |
|---------|------|-----|
| API | 8080 | http://localhost:8080 |
| API Docs | 8080 | http://localhost:8080/docs |
| UI | 3000 | http://localhost:3000 |
| Qdrant | 6333 | http://localhost:6333 |
| Qdrant gRPC | 6334 | - |
| ROS2 Bridge | 8082 | http://localhost:8082 |

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check |
| `/encode` | POST | Image → latent |
| `/retrieve` | POST | KNN search |
| `/predict` | POST | One-step prediction |
| `/rollout` | POST | Multi-step rollout |
| `/stream-rollout` | GET | SSE streaming |
| `/upload-trajectory` | POST | Seed memory |
| `/memory/stats` | GET | Memory stats |

## ROS2 Topics

| Topic | Type | Direction | Rate |
|-------|------|-----------|------|
| `/latent` | Float32MultiArray | Published | ~25Hz |
| `/latent_next` | Float32MultiArray | Published | ~25Hz |
| `/camera/image_raw` | Image | Subscribed | - |
| `/actions` | Float32MultiArray | Subscribed | 5Hz+ |
| `/pose` | PoseStamped | Subscribed | - |

## Quick Health Checks

```bash
# API
curl http://localhost:8080/health

# Qdrant
curl http://localhost:6333/health

# ROS2 topics
docker compose exec ros2 bash -c "source /opt/ros/humble/setup.bash && ros2 topic list"

# Echo latent
docker compose exec ros2 bash -c "source /opt/ros/humble/setup.bash && ros2 topic echo /latent --once"
```

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `Z_DIM` | 32 | Latent dimension |
| `ACTION_DIM` | 2 | Action dimension |
| `TOPK` | 8 | Retrieved memories |
| `IMAGE_SIZE` | 64 | Image size |
| `QDRANT_HOST` | localhost | Qdrant host |
| `QDRANT_PORT` | 6333 | Qdrant port |

## File Locations

| Path | Purpose |
|------|---------|
| `checkpoints/model.pt` | Trained model |
| `artifacts/` | Exported TorchScript |
| `data/trajectories/` | Training data |
| `logs/` | Experiment logs |
| `reports/` | Generated reports |

## Training Quick Start

```bash
# 1. Generate data
docker compose run --rm generate-data python scripts/simulate_env.py --out data/trajectories --n 500

# 2. Train
docker compose run --rm train

# 3. Restart API with trained model
docker compose restart api

# 4. Verify
curl http://localhost:8080/health
```
