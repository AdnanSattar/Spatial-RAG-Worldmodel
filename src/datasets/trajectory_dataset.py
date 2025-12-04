"""
Trajectory Dataset for Spatial-RAG World Model

PyTorch Dataset for loading observation pairs with poses and actions.
Supports both pre-generated datasets and on-the-fly generation.
"""

import json
import os
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class TrajectoryDataset(Dataset):
    """
    Dataset for world model training on trajectory data.

    Each sample contains:
        - id: Unique identifier
        - obs_t: Current observation (image)
        - obs_t1: Next observation (image)
        - action_t: Action taken at time t
        - pose_t: Agent pose at time t
        - pose_t1: Agent pose at time t+1

    Expects data directory structure:
        data_dir/
        ├── index.json
        └── images/
            ├── {id}_t.png
            └── {id}_t1.png

    Args:
        data_dir: Path to data directory
        transform: Optional transform to apply to samples
        image_size: Target image size (H, W) or single int for square
        normalize: Whether to normalize images to [0, 1]
    """

    def __init__(
        self,
        data_dir: str,
        transform: Optional[Callable] = None,
        image_size: Optional[Tuple[int, int]] = None,
        normalize: bool = True,
    ):
        self.data_dir = data_dir
        self.transform = transform
        self.normalize = normalize

        if image_size is not None:
            if isinstance(image_size, int):
                self.image_size = (image_size, image_size)
            else:
                self.image_size = image_size
        else:
            self.image_size = None

        # Load index
        idx_file = os.path.join(data_dir, "index.json")
        if not os.path.exists(idx_file):
            raise FileNotFoundError(
                f"Missing index.json in {data_dir}. "
                "Run scripts/simulate_env.py to generate data."
            )

        with open(idx_file, "r") as f:
            self.index = json.load(f)

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        meta = self.index[idx]

        # Load images
        obs_t_path = os.path.join(self.data_dir, meta["obs_t"])
        obs_t1_path = os.path.join(self.data_dir, meta["obs_t1"])

        obs_t = Image.open(obs_t_path).convert("RGB")
        obs_t1 = Image.open(obs_t1_path).convert("RGB")

        # Resize if needed
        if self.image_size is not None:
            obs_t = obs_t.resize(self.image_size, Image.BILINEAR)
            obs_t1 = obs_t1.resize(self.image_size, Image.BILINEAR)

        # Convert to numpy
        obs_t = np.array(obs_t).astype(np.float32)
        obs_t1 = np.array(obs_t1).astype(np.float32)

        # Normalize to [0, 1]
        if self.normalize:
            obs_t = obs_t / 255.0
            obs_t1 = obs_t1 / 255.0

        sample = {
            "id": meta["id"],
            "obs_t": obs_t,
            "obs_t1": obs_t1,
            "action_t": np.array(meta["action_t"], dtype=np.float32),
            "pose_t": np.array(meta["pose_t"], dtype=np.float32),
            "pose_t1": np.array(meta["pose_t1"], dtype=np.float32),
        }

        if self.transform is not None:
            sample = self.transform(sample)

        return sample


def collate_trajectory_batch(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Custom collate function for trajectory batches.

    Converts numpy arrays to PyTorch tensors and handles
    image format conversion (HWC -> CHW).

    Args:
        batch: List of sample dicts from dataset

    Returns:
        Batched dict with tensors
    """
    # Stack observations and convert to CHW format
    obs_t = torch.stack([torch.from_numpy(b["obs_t"]).permute(2, 0, 1) for b in batch])
    obs_t1 = torch.stack(
        [torch.from_numpy(b["obs_t1"]).permute(2, 0, 1) for b in batch]
    )

    actions = torch.stack([torch.from_numpy(b["action_t"]) for b in batch])

    poses_t = torch.stack([torch.from_numpy(b["pose_t"]) for b in batch])

    poses_t1 = torch.stack([torch.from_numpy(b["pose_t1"]) for b in batch])

    ids = [b["id"] for b in batch]

    return {
        "id": ids,
        "obs_t": obs_t,
        "obs_t1": obs_t1,
        "action_t": actions,
        "pose_t": poses_t,
        "pose_t1": poses_t1,
    }


class SequenceDataset(Dataset):
    """
    Dataset for variable-length trajectory sequences.

    Returns full sequences for RNN/Transformer training.

    Args:
        data_dir: Path to data directory
        sequence_length: Number of timesteps per sequence
        stride: Stride between sequence starts
        transform: Optional transform
    """

    def __init__(
        self,
        data_dir: str,
        sequence_length: int = 16,
        stride: int = 8,
        transform: Optional[Callable] = None,
    ):
        self.data_dir = data_dir
        self.sequence_length = sequence_length
        self.stride = stride
        self.transform = transform

        # Load index
        idx_file = os.path.join(data_dir, "index.json")
        with open(idx_file, "r") as f:
            self.index = json.load(f)

        # Group by episode/scene
        self.episodes: Dict[str, List[int]] = {}
        for i, meta in enumerate(self.index):
            scene_id = meta.get("scene_id", "default")
            if scene_id not in self.episodes:
                self.episodes[scene_id] = []
            self.episodes[scene_id].append(i)

        # Build sequence index
        self.sequences: List[Tuple[str, int]] = []
        for scene_id, indices in self.episodes.items():
            # Sort by timestamp if available
            indices = sorted(indices, key=lambda i: self.index[i].get("timestamp", i))

            # Create sequences
            for start in range(0, len(indices) - sequence_length + 1, stride):
                self.sequences.append((scene_id, start))

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        scene_id, start = self.sequences[idx]
        indices = self.episodes[scene_id][start : start + self.sequence_length]

        observations = []
        actions = []
        poses = []

        for i in indices:
            meta = self.index[i]

            # Load observation
            obs_path = os.path.join(self.data_dir, meta["obs_t"])
            obs = (
                np.array(Image.open(obs_path).convert("RGB")).astype(np.float32) / 255.0
            )
            observations.append(obs)

            actions.append(np.array(meta["action_t"], dtype=np.float32))
            poses.append(np.array(meta["pose_t"], dtype=np.float32))

        sample = {
            "scene_id": scene_id,
            "observations": np.stack(observations),  # [T, H, W, C]
            "actions": np.stack(actions),  # [T, action_dim]
            "poses": np.stack(poses),  # [T, pose_dim]
        }

        if self.transform is not None:
            sample = self.transform(sample)

        return sample


class OnlineDataset(Dataset):
    """
    Dataset wrapper for online/streaming data.

    Wraps a data generator or environment for online training.

    Args:
        generator: Callable that returns (obs_t, action_t, obs_t1, pose_t)
        size: Virtual dataset size (for DataLoader compatibility)
    """

    def __init__(
        self,
        generator: Callable[[], Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
        size: int = 10000,
    ):
        self.generator = generator
        self.size = size

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        obs_t, action_t, obs_t1, pose_t = self.generator()

        return {
            "id": f"online_{idx}",
            "obs_t": obs_t.astype(np.float32) / 255.0,
            "obs_t1": obs_t1.astype(np.float32) / 255.0,
            "action_t": action_t.astype(np.float32),
            "pose_t": pose_t.astype(np.float32),
            "pose_t1": pose_t.astype(np.float32),  # Not available in online mode
        }
