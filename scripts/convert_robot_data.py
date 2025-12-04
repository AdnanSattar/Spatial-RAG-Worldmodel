#!/usr/bin/env python3
"""
Convert Robot Data to Training Format

Converts collected robot data (from collect_robot_data.py) into the format
expected by the training pipeline.

Usage:
    python scripts/convert_robot_data.py --input data/robot_trajectories --output data/trajectories
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))


def convert_episode(episode_dir: Path, output_dir: Path):
    """Convert a single episode to training format."""
    metadata_path = episode_dir / "metadata.json"

    if not metadata_path.exists():
        print(f"⚠️  No metadata.json in {episode_dir}, skipping")
        return 0

    with open(metadata_path, "r") as f:
        metadata = json.load(f)

    steps = metadata["steps"]
    if len(steps) < 2:
        return 0

    converted_count = 0

    # Create pairs: (obs_t, obs_t1, action_t, pose_t)
    for i in range(len(steps) - 1):
        step_t = steps[i]
        step_t1 = steps[i + 1]

        # Load images
        img_t_path = episode_dir / step_t["image_path"]
        img_t1_path = episode_dir / step_t1["image_path"]

        if not img_t_path.exists() or not img_t1_path.exists():
            continue

        img_t = Image.open(img_t_path)
        img_t1 = Image.open(img_t1_path)

        # Resize to standard size (64x64 for tiny models)
        img_t = img_t.resize((64, 64), Image.Resampling.LANCZOS)
        img_t1 = img_t1.resize((64, 64), Image.Resampling.LANCZOS)

        # Convert to numpy
        obs_t = np.array(img_t, dtype=np.float32) / 255.0
        obs_t1 = np.array(img_t1, dtype=np.float32) / 255.0

        # Get action and pose
        action = np.array(step_t["action"], dtype=np.float32)
        pose = step_t["pose"]
        pose_array = np.array(
            [pose["x"], pose["y"], pose.get("z", 0.0)], dtype=np.float32
        )

        # Create unique ID
        sample_id = f"{metadata['episode_id']}_{i}"

        # Save as numpy files
        sample_dir = output_dir / sample_id
        sample_dir.mkdir(exist_ok=True)

        np.save(sample_dir / "obs_t.npy", obs_t)
        np.save(sample_dir / "obs_t1.npy", obs_t1)
        np.save(sample_dir / "action_t.npy", action)
        np.save(sample_dir / "pose_t.npy", pose_array)

        # Save metadata
        sample_metadata = {
            "id": sample_id,
            "episode_id": metadata["episode_id"],
            "step": i,
            "action": step_t["action"],
            "pose": step_t["pose"],
        }
        with open(sample_dir / "metadata.json", "w") as f:
            json.dump(sample_metadata, f)

        converted_count += 1

    return converted_count


def main():
    parser = argparse.ArgumentParser(
        description="Convert robot data to training format"
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Input directory with robot episodes",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/trajectories",
        help="Output directory for training data",
    )

    args = parser.parse_args()

    input_dir = Path(args.input)
    output_dir = Path(args.output)

    if not input_dir.exists():
        print(f"❌ Input directory not found: {input_dir}")
        sys.exit(1)

    output_dir.mkdir(parents=True, exist_ok=True)

    # Find all episodes
    episode_dirs = sorted(
        [d for d in input_dir.iterdir() if d.is_dir() and d.name.startswith("episode_")]
    )

    if len(episode_dirs) == 0:
        print(f"❌ No episodes found in {input_dir}")
        sys.exit(1)

    print(f"📦 Converting {len(episode_dirs)} episodes...")

    total_samples = 0
    for episode_dir in tqdm(episode_dirs):
        count = convert_episode(episode_dir, output_dir)
        total_samples += count

    print("\n" + "=" * 60)
    print("✅ CONVERSION COMPLETE")
    print("=" * 60)
    print(f"Episodes processed: {len(episode_dirs)}")
    print(f"Training samples:  {total_samples}")
    print(f"Output directory:  {output_dir}")
    print("\n💡 Next step:")
    print(f"   python scripts/train_synthetic.py --data-path {output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
