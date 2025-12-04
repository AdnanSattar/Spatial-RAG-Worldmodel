# Webcam Streaming Guide

Stream your Windows laptop webcam to the Spatial-RAG API for real-time latent encoding.

## Overview

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    WEBCAM STREAMING ARCHITECTURE                         │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│  WINDOWS 11 HOST                           DOCKER CONTAINERS            │
│  ════════════════                          ══════════════════           │
│                                                                          │
│  ┌──────────────────┐                     ┌──────────────────┐         │
│  │ 📷 Laptop Camera │                     │ FastAPI :8080    │         │
│  │    (640x480)     │                     │ /webcam/encode   │         │
│  └────────┬─────────┘                     └────────▲─────────┘         │
│           │ OpenCV                                 │                    │
│           ▼                                        │ HTTP POST          │
│  ┌──────────────────┐                             │                    │
│  │ webcam_bridge.py │ ────────────────────────────┘                    │
│  │                  │     Base64 PNG image                             │
│  │ - Captures frame │                                                   │
│  │ - Resizes to 64  │     ┌──────────────────┐                         │
│  │ - Sends to API   │     │ Response:        │                         │
│  │ - Shows preview  │◄────│ - latent z[32]   │                         │
│  └──────────────────┘     │ - z_next (opt)   │                         │
│                           └──────────────────┘                         │
│                                                                          │
└─────────────────────────────────────────────────────────────────────────┘
```

## Quick Start

### 1. Start Docker Services

```bash
# Start API server
docker compose --profile core up -d

# Verify API is healthy
curl http://localhost:8080/health
```

### 2. Install Dependencies (Windows Host)

```powershell
# Run in Windows PowerShell (NOT Docker)
pip install opencv-python requests pillow
```

### 3. List Available Cameras

```powershell
python scripts/webcam_bridge.py --mode list
```

Output:
```
Checking available cameras...
  Camera 0: 640x480
```

### 4. Start Streaming

```powershell
# Stream with preview window
python scripts/webcam_bridge.py --mode api --camera 0 --display

# Stream at specific FPS
python scripts/webcam_bridge.py --mode api --camera 0 --fps 10 --display

# Stream without preview (headless)
python scripts/webcam_bridge.py --mode api --camera 0 --fps 5
```

### 5. View Results

You'll see output like:
```
Opening camera 0...
Streaming to http://localhost:8080 at 5 FPS
Press Ctrl+C to stop
Frame 100: latent mean=-0.0575, FPS=4.8
```

Press `q` in the preview window or `Ctrl+C` to stop.

## Command Reference

```bash
python scripts/webcam_bridge.py [options]
```

| Option | Default | Description |
|--------|---------|-------------|
| `--mode` | api | `api`, `ros2`, `save`, or `list` |
| `--camera` | 0 | Camera ID (0, 1, 2...) |
| `--api-url` | http://localhost:8080 | FastAPI server URL |
| `--fps` | 10 | Target frames per second |
| `--size` | 64 | Image size for encoding |
| `--display` | False | Show preview window |
| `--output` | data/webcam_frames | Output dir for save mode |
| `--frames` | 100 | Number of frames to save |

## API Endpoints

### POST /webcam/encode

Encode a single webcam frame.

**Request:**
```json
{
  "image_b64": "base64-encoded-png-or-jpeg",
  "action": [0.5, -0.3],
  "predict_next": true
}
```

**Response:**
```json
{
  "z": [0.12, -0.34, 0.56, ...],
  "z_next": [0.15, -0.31, 0.52, ...],
  "timestamp": 1733315000.123
}
```

### Python Example

```python
import base64
import requests
from PIL import Image
import io

# Load image
img = Image.open("frame.png")
buffer = io.BytesIO()
img.save(buffer, format="PNG")
img_b64 = base64.b64encode(buffer.getvalue()).decode()

# Send to API
response = requests.post("http://localhost:8080/webcam/encode", json={
    "image_b64": img_b64,
    "predict_next": True,
    "action": [0.5, 0.0]
})

result = response.json()
print(f"Latent: {result['z'][:5]}...")  # First 5 dimensions
print(f"Next latent: {result['z_next'][:5]}...")
```

## Modes

### API Mode (Default)

Streams frames to FastAPI server and displays latent stats:

```powershell
python scripts/webcam_bridge.py --mode api --camera 0 --display
```

### Save Mode

Saves frames to disk for later testing:

```powershell
python scripts/webcam_bridge.py --mode save --camera 0 --frames 100 --output data/webcam_frames
```

Then use saved frames:
```powershell
docker compose exec collect python scripts/collect_robot_data.py \
    --mode files \
    --image-dir data/webcam_frames \
    --output data/robot_trajectories
```

### List Mode

Shows available cameras:

```powershell
python scripts/webcam_bridge.py --mode list
```

## Performance

| Setting | Typical FPS | Notes |
|---------|-------------|-------|
| Default (64x64) | 5-10 FPS | Good for testing |
| 32x32 | 10-15 FPS | Faster, lower quality |
| Display off | +2 FPS | Skip preview overhead |
| Faster network | +3 FPS | Docker Desktop overhead |

## Troubleshooting

### Camera Not Found

```
ERROR: Could not open camera 0
```

**Fix:**
1. Check camera permissions in Windows Settings
2. Close other apps using camera (Zoom, Teams, etc.)
3. Try different camera ID: `--camera 1`

### Connection Refused

```
Connection error: Connection refused
```

**Fix:**
1. Ensure Docker is running: `docker compose ps`
2. Start API: `docker compose --profile core up -d`
3. Check API health: `curl http://localhost:8080/health`

### Slow FPS

**Fixes:**
- Lower FPS target: `--fps 3`
- Disable display: Remove `--display`
- Use smaller size: `--size 32`

### Preview Window Black

**Fix:**
- Install OpenCV with GUI: `pip install opencv-python` (not headless)
- Run in regular PowerShell, not remote SSH

## Integration with ROS2 (Full Pipeline)

Stream webcam frames directly to ROS2 topics with predictions:

```
┌─────────────────────────────────────────────────────────────────────────────────────┐
│                    WEBCAM → ROS2 PIPELINE (✅ Tested Working!)                       │
├─────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                      │
│  Windows Webcam → webcam_bridge.py → FastAPI → ROS2 Bridge → ROS2 Topics           │
│       │                  │              │           │              │                │
│    Camera 0         Captures       Encodes      Forwards       /latent             │
│                      frames       to z[32]     via HTTP      /latent_next          │
│                                  + z_next                    /actions              │
│                                                                                      │
└─────────────────────────────────────────────────────────────────────────────────────┘
```

### Complete Setup

```powershell
# 1. Start all ROS2 services (includes HTTP-to-ROS2 bridge)
docker compose --profile ros2 up -d

# 2. Start webcam streaming with ROS2 forwarding
python scripts/webcam_bridge.py --mode api --camera 0 --fps 5 --display --ros2-bridge http://localhost:8082
```

Output shows `+pred` when predictions are active:
```
Streaming to http://localhost:8080 at 5 FPS
Forwarding latent vectors to ROS2: http://localhost:8082
Frame 100: z=-0.0575, FPS=4.8 → ROS2 +pred
```

### Send Action Commands

```powershell
# Publish action commands (e.g., forward motion)
docker compose exec ros2-bridge bash -c "source /opt/ros/humble/setup.bash && ros2 topic pub /actions std_msgs/Float32MultiArray '{data: [1.0, 0.5]}' --rate 5"
```

### Monitor ROS2 Topics

```powershell
# Check latent vector (32-dim)
docker compose exec ros2-bridge bash -c "source /opt/ros/humble/setup.bash && ros2 topic echo /latent --once"

# Check predicted next state
docker compose exec ros2-bridge bash -c "source /opt/ros/humble/setup.bash && ros2 topic echo /latent_next --once"

# Monitor topic rates (~25Hz)
docker compose exec ros2-bridge bash -c "source /opt/ros/humble/setup.bash && ros2 topic hz /latent"
docker compose exec ros2-bridge bash -c "source /opt/ros/humble/setup.bash && ros2 topic hz /latent_next"
```

### ROS2 Topics Published

| Topic | Type | Rate | Description |
|-------|------|------|-------------|
| `/latent` | Float32MultiArray | ~25Hz | Current 32-dim latent state |
| `/latent_next` | Float32MultiArray | ~25Hz | Predicted next latent |
| `/actions` | Float32MultiArray | 5Hz+ | Action commands [x, y] |

## Next Steps

1. **Train with webcam data**: Save frames and use for training
2. **Real-time visualization**: Connect to UI dashboard
3. **Robot integration**: Deploy to real robot with camera

See also:
- [README.md](../README.md) - Quick start
- [ROBOT_INTEGRATION.md](ROBOT_INTEGRATION.md) - Real robot setup
- [PRACTICAL_GUIDE.md](PRACTICAL_GUIDE.md) - Use cases

