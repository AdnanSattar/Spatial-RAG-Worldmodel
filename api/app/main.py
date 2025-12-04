"""
Spatial-RAG World Model API

FastAPI server providing inference endpoints for the world model system.
Supports encoding, retrieval, prediction, and multi-step rollouts.
"""

import asyncio
import base64
import io
import json
import os
import sys
import time
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from PIL import Image
from pydantic import BaseModel, Field

# Add src to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.memory.qdrant_store import QdrantConfig, QdrantMemoryStore
from src.models.decoder import SimpleDecoder, TinyDecoder
from src.models.encoder import CNNEncoder, TinyEncoder
from src.models.retrieval import SimpleHybridRetriever
from src.models.transition import TransitionModel

# =============================================================================
# Configuration
# =============================================================================

# Model dimensions - can be overridden via environment
Z_DIM = int(os.getenv("Z_DIM", "32"))
ACTION_DIM = int(os.getenv("ACTION_DIM", "2"))
TOPK = int(os.getenv("TOPK", "8"))
IMAGE_SIZE = int(os.getenv("IMAGE_SIZE", "64"))

# Use tiny models by default for fast prototyping
USE_TINY_MODELS = os.getenv("USE_TINY_MODELS", "true").lower() == "true"

# Device selection
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Qdrant connection
QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))

# Checkpoint path (optional)
CHECKPOINT_PATH = os.getenv("WM_CHECKPOINT_PATH", "")


# =============================================================================
# Global Model Instances
# =============================================================================

encoder: Optional[torch.nn.Module] = None
transition: Optional[torch.nn.Module] = None
decoder: Optional[torch.nn.Module] = None
memory_store: Optional[QdrantMemoryStore] = None
retriever: Optional[SimpleHybridRetriever] = None


def load_models():
    """Load and initialize all model components."""
    global encoder, transition, decoder, memory_store, retriever

    print(f"[API] Loading models on device: {DEVICE}")
    print(f"[API] Z_DIM={Z_DIM}, ACTION_DIM={ACTION_DIM}, USE_TINY={USE_TINY_MODELS}")

    # Initialize encoder
    if USE_TINY_MODELS:
        encoder = TinyEncoder(z_dim=Z_DIM).to(DEVICE).eval()
        decoder = TinyDecoder(z_dim=Z_DIM, output_size=IMAGE_SIZE).to(DEVICE).eval()
    else:
        encoder = CNNEncoder(z_dim=Z_DIM, pretrained=False).to(DEVICE).eval()
        decoder = SimpleDecoder(z_dim=Z_DIM, output_size=IMAGE_SIZE).to(DEVICE).eval()

    # Initialize transition model
    transition = (
        TransitionModel(
            z_dim=Z_DIM, action_dim=ACTION_DIM, hidden_dim=256, n_layers=1, n_heads=4
        )
        .to(DEVICE)
        .eval()
    )

    # Load checkpoint if provided
    if CHECKPOINT_PATH and os.path.exists(CHECKPOINT_PATH):
        print(f"[API] Loading checkpoint from {CHECKPOINT_PATH}")
        try:
            ckpt = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
            if "encoder" in ckpt:
                encoder.load_state_dict(ckpt["encoder"], strict=False)
            if "transition" in ckpt:
                transition.load_state_dict(ckpt["transition"], strict=False)
            if "decoder" in ckpt:
                decoder.load_state_dict(ckpt["decoder"], strict=False)
            print("[API] Checkpoint loaded successfully")
        except Exception as e:
            print(f"[API] Warning: Could not load checkpoint: {e}")

    # Initialize memory store (with fallback if Qdrant not available)
    try:
        config = QdrantConfig(
            host=QDRANT_HOST,
            port=QDRANT_PORT,
            collection_name="spatial_rag_api",
            vector_size=Z_DIM,
        )
        memory_store = QdrantMemoryStore(config, create_if_missing=True)
        retriever = SimpleHybridRetriever(
            memory_store=memory_store, topk=TOPK, use_spatial_filter=False
        )
        print(f"[API] Connected to Qdrant at {QDRANT_HOST}:{QDRANT_PORT}")
    except Exception as e:
        print(f"[API] Warning: Qdrant not available ({e}). Retrieval disabled.")
        memory_store = None
        retriever = None

    print("[API] Models loaded successfully")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup/shutdown."""
    load_models()
    yield
    # Cleanup
    if memory_store:
        memory_store.close()


# =============================================================================
# FastAPI Application
# =============================================================================

app = FastAPI(
    title="Spatial-RAG World Model API",
    description="Inference API for the Spatial-RAG latent world model system",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS middleware for browser access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =============================================================================
# Pydantic Schemas
# =============================================================================


class HealthResponse(BaseModel):
    status: str
    device: str
    models_loaded: bool
    qdrant_connected: bool


class EncodeResponse(BaseModel):
    z: List[float]
    z_dim: int
    inference_ms: float


class RetrieveRequest(BaseModel):
    z: List[float]
    position: Optional[Dict[str, float]] = None
    k: Optional[int] = 8


class RetrieveResponse(BaseModel):
    ids: List[str]
    vectors: List[List[float]]
    metadata: List[Dict[str, Any]]
    count: int


class PredictRequest(BaseModel):
    z: List[float]
    action: List[float]
    retrieved: Optional[List[List[float]]] = None


class PredictResponse(BaseModel):
    z_next: List[float]
    inference_ms: float


class RolloutRequest(BaseModel):
    z: List[float]
    actions: Optional[List[List[float]]] = None
    horizon: int = Field(default=10, ge=1, le=100)
    decode_frames: bool = True
    use_retrieval: bool = True


class RolloutStep(BaseModel):
    step: int
    z: List[float]
    frame_b64: Optional[str] = None


class RolloutResponse(BaseModel):
    steps: List[RolloutStep]
    total_ms: float


class UploadTrajectoryRequest(BaseModel):
    id: str
    z: List[float]
    position: Optional[Dict[str, float]] = None
    metadata: Optional[Dict[str, Any]] = None


class UploadTrajectoryResponse(BaseModel):
    success: bool
    id: str
    memory_count: int


# =============================================================================
# Utility Functions
# =============================================================================


def image_to_tensor(img_bytes: bytes) -> torch.Tensor:
    """Convert image bytes to normalized tensor."""
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    img = img.resize((IMAGE_SIZE, IMAGE_SIZE))
    arr = np.array(img).astype(np.float32) / 255.0
    # [H, W, C] -> [C, H, W]
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    return tensor.to(DEVICE)


def tensor_to_png_b64(tensor: torch.Tensor) -> str:
    """Convert tensor to base64-encoded PNG."""
    # [C, H, W] -> [H, W, C]
    arr = tensor.squeeze(0).cpu().numpy()
    arr = np.clip(arr, 0, 1)
    arr = (arr * 255).astype(np.uint8)
    if arr.shape[0] == 3:  # CHW format
        arr = arr.transpose(1, 2, 0)
    img = Image.fromarray(arr)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def retrieve_context(z: torch.Tensor) -> Optional[torch.Tensor]:
    """Retrieve context from memory store."""
    if retriever is None:
        return None
    try:
        z_np = z.squeeze(0).cpu().numpy()
        vecs, _ = retriever.retrieve(z_np, position=None, k=TOPK)
        if len(vecs) > 0:
            return torch.tensor(vecs, dtype=torch.float32, device=DEVICE).unsqueeze(0)
    except Exception as e:
        print(f"[API] Retrieval error: {e}")
    return None


# =============================================================================
# API Endpoints
# =============================================================================


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        device=str(DEVICE),
        models_loaded=encoder is not None,
        qdrant_connected=memory_store is not None,
    )


@app.post("/encode", response_model=EncodeResponse)
async def encode_image(file: UploadFile = File(...)):
    """
    Encode an uploaded image to latent vector z.

    - **file**: Image file (PNG, JPEG, etc.)

    Returns the latent vector and encoding time.
    """
    if encoder is None:
        raise HTTPException(status_code=503, detail="Encoder not loaded")

    content = await file.read()
    try:
        x = image_to_tensor(content)
        t0 = time.perf_counter()
        with torch.no_grad():
            z, _ = encoder(x)
        t1 = time.perf_counter()
        z_list = z.squeeze(0).cpu().numpy().tolist()
        return EncodeResponse(
            z=z_list,
            z_dim=len(z_list),
            inference_ms=(t1 - t0) * 1000,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Encoding failed: {e}")


@app.post("/retrieve", response_model=RetrieveResponse)
async def retrieve_memories(req: RetrieveRequest):
    """
    Retrieve K nearest latent memories from the memory store.

    - **z**: Query latent vector
    - **position**: Optional spatial position for filtering
    - **k**: Number of results (default 8)
    """
    if retriever is None:
        raise HTTPException(status_code=503, detail="Memory store not connected")

    try:
        z_np = np.array(req.z, dtype=np.float32)
        vecs, metas = retriever.retrieve(z_np, position=req.position, k=req.k)

        # Extract IDs from metadata
        ids = [m.get("original_id", f"mem_{i}") for i, m in enumerate(metas)]
        vecs_list = [v.tolist() for v in vecs]

        return RetrieveResponse(
            ids=ids,
            vectors=vecs_list,
            metadata=metas,
            count=len(ids),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Retrieval failed: {e}")


@app.post("/predict", response_model=PredictResponse)
async def predict_next(req: PredictRequest):
    """
    Predict the next latent state given current state and action.

    - **z**: Current latent vector
    - **action**: Action vector
    - **retrieved**: Optional pre-retrieved context vectors [K, z_dim]
    """
    if transition is None:
        raise HTTPException(status_code=503, detail="Transition model not loaded")

    try:
        z = torch.tensor(req.z, dtype=torch.float32, device=DEVICE).unsqueeze(0)
        a = torch.tensor(req.action, dtype=torch.float32, device=DEVICE).unsqueeze(0)

        # Use provided retrieved or fetch from memory
        retrieved_t = None
        if req.retrieved:
            retrieved_t = torch.tensor(
                req.retrieved, dtype=torch.float32, device=DEVICE
            ).unsqueeze(0)
        else:
            retrieved_t = retrieve_context(z)

        t0 = time.perf_counter()
        with torch.no_grad():
            z_next, _ = transition(z, a, retrieved_z=retrieved_t)
        t1 = time.perf_counter()

        return PredictResponse(
            z_next=z_next.squeeze(0).cpu().numpy().tolist(),
            inference_ms=(t1 - t0) * 1000,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")


@app.post("/rollout", response_model=RolloutResponse)
async def rollout(req: RolloutRequest):
    """
    Perform multi-step rollout from initial latent state.

    - **z**: Initial latent vector
    - **actions**: Optional list of action vectors (defaults to zeros)
    - **horizon**: Number of steps to roll out
    - **decode_frames**: Whether to decode and return frames as base64 PNG
    - **use_retrieval**: Whether to use memory retrieval for context
    """
    if transition is None or decoder is None:
        raise HTTPException(status_code=503, detail="Models not loaded")

    try:
        z = torch.tensor(req.z, dtype=torch.float32, device=DEVICE).unsqueeze(0)

        # Default actions to zeros
        actions = req.actions or [[0.0] * ACTION_DIM for _ in range(req.horizon)]

        steps = []
        t0 = time.perf_counter()

        with torch.no_grad():
            for i in range(min(req.horizon, len(actions))):
                a = torch.tensor(
                    actions[i], dtype=torch.float32, device=DEVICE
                ).unsqueeze(0)

                # Retrieve context if enabled
                retrieved_t = None
                if req.use_retrieval:
                    retrieved_t = retrieve_context(z)

                # Transition
                z, _ = transition(z, a, retrieved_z=retrieved_t)

                # Decode frame if requested
                frame_b64 = None
                if req.decode_frames:
                    frame = decoder(z)
                    frame_b64 = tensor_to_png_b64(frame)

                steps.append(
                    RolloutStep(
                        step=i,
                        z=z.squeeze(0).cpu().numpy().tolist(),
                        frame_b64=frame_b64,
                    )
                )

        t1 = time.perf_counter()

        return RolloutResponse(steps=steps, total_ms=(t1 - t0) * 1000)

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Rollout failed: {e}")


@app.get("/stream-rollout")
async def stream_rollout(
    z: str,
    horizon: int = 10,
    decode_frames: bool = True,
    use_retrieval: bool = True,
):
    """
    Streaming rollout endpoint using Server-Sent Events (SSE).

    Connect via EventSource to receive real-time rollout predictions.

    - **z**: JSON-encoded initial latent vector
    - **horizon**: Number of steps
    - **decode_frames**: Whether to include decoded frames
    - **use_retrieval**: Whether to use memory retrieval
    """
    if transition is None or decoder is None:
        raise HTTPException(status_code=503, detail="Models not loaded")

    try:
        z_list = json.loads(z)
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="Invalid JSON for z parameter")

    async def event_generator():
        z_t = torch.tensor(z_list, dtype=torch.float32, device=DEVICE).unsqueeze(0)

        try:
            with torch.no_grad():
                for step in range(horizon):
                    # Zero action by default
                    a = torch.zeros((1, ACTION_DIM), device=DEVICE)

                    # Retrieve context
                    retrieved_t = None
                    if use_retrieval:
                        retrieved_t = retrieve_context(z_t)

                    # Transition
                    z_t, _ = transition(z_t, a, retrieved_z=retrieved_t)

                    # Build payload
                    payload = {
                        "step": step,
                        "z": z_t.squeeze(0).cpu().numpy().tolist(),
                    }

                    # Decode frame if requested
                    if decode_frames:
                        frame = decoder(z_t)
                        payload["png_b64"] = tensor_to_png_b64(frame)

                    yield f"event: chunk\ndata: {json.dumps(payload)}\n\n"

                    # Small delay to allow streaming
                    await asyncio.sleep(0.05)

            yield f'event: done\ndata: {{"status": "complete", "steps": {horizon}}}\n\n'

        except Exception as e:
            yield f'event: error\ndata: {{"error": "{str(e)}"}}\n\n'

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/upload-trajectory", response_model=UploadTrajectoryResponse)
async def upload_trajectory(req: UploadTrajectoryRequest):
    """
    Upload a latent vector to the memory store.

    Used for seeding memory with pre-computed trajectories.

    - **id**: Unique identifier for this memory
    - **z**: Latent vector to store
    - **position**: Optional spatial position
    - **metadata**: Optional additional metadata
    """
    if memory_store is None:
        raise HTTPException(status_code=503, detail="Memory store not connected")

    try:
        z_np = np.array(req.z, dtype=np.float32)
        meta = req.metadata or {}
        if req.position:
            meta["position"] = req.position

        memory_store.add(req.id, z_np, meta)

        return UploadTrajectoryResponse(
            success=True,
            id=req.id,
            memory_count=memory_store.count(),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Upload failed: {e}")


class WebcamFrameRequest(BaseModel):
    """Request for webcam frame encoding."""

    image_b64: str = Field(..., description="Base64-encoded image")
    action: Optional[List[float]] = Field(None, description="Action vector")
    predict_next: bool = Field(False, description="Also predict next latent")


class WebcamFrameResponse(BaseModel):
    """Response for webcam frame encoding."""

    z: List[float] = Field(..., description="Latent vector")
    z_next: Optional[List[float]] = Field(None, description="Predicted next latent")
    frame_b64: Optional[str] = Field(None, description="Decoded frame preview")
    timestamp: float = Field(..., description="Processing timestamp")


@app.post("/webcam/encode", response_model=WebcamFrameResponse)
async def webcam_encode(req: WebcamFrameRequest):
    """
    Encode a webcam frame from base64 image.

    Use this endpoint for real-time webcam streaming from Windows/browser.

    - **image_b64**: Base64-encoded PNG/JPEG image
    - **action**: Optional action vector for prediction
    - **predict_next**: If True, also predict next latent state
    """
    if encoder is None:
        raise HTTPException(status_code=503, detail="Models not loaded")

    try:
        # Decode base64 image
        image_data = base64.b64decode(req.image_b64)
        img = Image.open(io.BytesIO(image_data)).convert("RGB")
        img = img.resize((IMAGE_SIZE, IMAGE_SIZE))

        # Convert to tensor
        img_np = np.array(img).astype(np.float32) / 255.0
        img_t = torch.from_numpy(img_np).permute(2, 0, 1).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            # Encode
            z, _ = encoder(img_t)
            z_list = z.squeeze(0).cpu().numpy().tolist()

            response = WebcamFrameResponse(
                z=z_list,
                timestamp=time.time(),
            )

            # Predict next if requested
            if req.predict_next and transition is not None:
                action = req.action or [0.0] * ACTION_DIM
                a_t = torch.tensor([action], dtype=torch.float32, device=DEVICE)
                retrieved_t = retrieve_context(z)
                z_next, _ = transition(z, a_t, retrieved_z=retrieved_t)
                response.z_next = z_next.squeeze(0).cpu().numpy().tolist()

        return response

    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Encoding failed: {e}")


@app.get("/webcam/stream")
async def webcam_stream():
    """
    Server-Sent Events stream for webcam latent visualization.

    Connect via EventSource and send frames to /webcam/encode.
    This endpoint streams back encoded latents.
    """

    async def event_generator():
        yield f'event: connected\ndata: {{"status": "ready", "z_dim": {Z_DIM}}}\n\n'

        # Keep connection alive
        while True:
            await asyncio.sleep(1)
            yield f'event: heartbeat\ndata: {{"time": {time.time()}}}\n\n'

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        },
    )


# Global list to store recent latents for visualization
recent_latents = []
MAX_RECENT_LATENTS = 100


@app.post("/webcam/stream-encode")
async def webcam_stream_encode(req: WebcamFrameRequest):
    """
    Encode webcam frame and store for ROS2-like streaming.

    Returns latent and stores it for /webcam/latest endpoint.
    """
    global recent_latents

    result = await webcam_encode(req)

    # Store recent latent
    recent_latents.append(
        {
            "z": result.z,
            "timestamp": result.timestamp,
        }
    )
    if len(recent_latents) > MAX_RECENT_LATENTS:
        recent_latents.pop(0)

    return result


@app.get("/webcam/latest")
async def webcam_latest(n: int = 10):
    """
    Get latest N encoded latents (like subscribing to /latent topic).

    Use this to visualize latent stream from webcam.
    """
    return {
        "latents": recent_latents[-n:],
        "total_frames": len(recent_latents),
    }


@app.get("/webcam/stream-latents")
async def webcam_stream_latents():
    """
    SSE stream of latest latents (ROS2-like topic stream).

    Connect via EventSource to receive latents as they're encoded.
    """

    async def event_generator():
        last_count = 0
        yield f'event: connected\ndata: {{"status": "streaming", "z_dim": {Z_DIM}}}\n\n'

        while True:
            current_count = len(recent_latents)
            if current_count > last_count:
                # Send new latents
                for item in recent_latents[last_count:]:
                    payload = json.dumps(item)
                    yield f"event: latent\ndata: {payload}\n\n"
                last_count = current_count

            await asyncio.sleep(0.05)  # 20Hz check

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )


@app.get("/memory/stats")
async def memory_stats():
    """Get memory store statistics."""
    if memory_store is None:
        return {"connected": False, "count": 0}

    try:
        return {
            "connected": True,
            "count": memory_store.count(),
            "collection": memory_store.collection,
            "vector_size": memory_store.vector_size,
        }
    except Exception as e:
        return {"connected": False, "error": str(e)}


@app.delete("/memory/clear")
async def clear_memory():
    """Clear all memories from the store."""
    if memory_store is None:
        raise HTTPException(status_code=503, detail="Memory store not connected")

    try:
        memory_store.clear()
        return {"success": True, "message": "Memory cleared"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Clear failed: {e}")


# =============================================================================
# Run with uvicorn (for development)
# =============================================================================

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=int(os.getenv("PORT", "8080")),
        reload=True,
    )
