#!/usr/bin/env python3
"""
Synthetic 2D Environment Simulator for Spatial-RAG World Model

Generates trajectory datasets for training and evaluation.
Creates a simple 2D world with agent navigation and obstacles.

Usage:
    python scripts/simulate_env.py --out data/trajectories --n 1200
"""

import argparse
import json
import math
import os
import random
import uuid
from typing import Dict, List, Tuple

from PIL import Image, ImageDraw
from tqdm import trange


def render_scene(
    img_size: int,
    agent_pos: Tuple[float, float],
    obstacles: List[Tuple[float, float, float]],
    agent_color: Tuple[int, int, int] = (30, 120, 220),
    obstacle_color: Tuple[int, int, int] = (200, 40, 40),
    background_color: Tuple[int, int, int] = (230, 230, 230),
) -> Image.Image:
    """
    Render a 2D scene with agent and obstacles.

    Args:
        img_size: Output image size (square)
        agent_pos: Agent (x, y) position
        obstacles: List of (x, y, radius) tuples
        agent_color: RGB color for agent
        obstacle_color: RGB color for obstacles
        background_color: RGB background color

    Returns:
        img: Rendered PIL Image
    """
    img = Image.new("RGB", (img_size, img_size), background_color)
    draw = ImageDraw.Draw(img)

    # Draw obstacles as circles
    for x, y, r in obstacles:
        bbox = [x - r, y - r, x + r, y + r]
        draw.ellipse(bbox, fill=obstacle_color)

    # Draw agent as circle
    ax, ay = agent_pos
    agent_r = 6
    draw.ellipse(
        [ax - agent_r, ay - agent_r, ax + agent_r, ay + agent_r], fill=agent_color
    )

    # Draw agent direction indicator
    draw.ellipse([ax + 2, ay - 2, ax + 4, ay], fill=(255, 255, 255))

    return img


def random_scene(
    img_size: int = 128,
    n_obstacles_range: Tuple[int, int] = (2, 6),
    obstacle_size_range: Tuple[int, int] = (6, 18),
    margin: int = 10,
) -> Tuple[Tuple[float, float], List[Tuple[float, float, float]]]:
    """
    Generate random scene with obstacles and agent.

    Args:
        img_size: Scene size
        n_obstacles_range: (min, max) number of obstacles
        obstacle_size_range: (min, max) obstacle radius
        margin: Boundary margin

    Returns:
        agent_pos: Agent (x, y) position
        obstacles: List of (x, y, radius) tuples
    """
    n_obs = random.randint(*n_obstacles_range)
    obstacles = []

    for _ in range(n_obs):
        x = random.randint(margin, img_size - margin)
        y = random.randint(margin, img_size - margin)
        r = random.randint(*obstacle_size_range)
        obstacles.append((x, y, r))

    # Place agent avoiding obstacles
    for _ in range(100):  # Max attempts
        ax = random.randint(margin, img_size - margin)
        ay = random.randint(margin, img_size - margin)

        # Check collision with obstacles
        collision = False
        for ox, oy, r in obstacles:
            dist = math.sqrt((ax - ox) ** 2 + (ay - oy) ** 2)
            if dist < r + 10:  # Agent radius + margin
                collision = True
                break

        if not collision:
            break

    return (ax, ay), obstacles


def step_agent(
    pos: Tuple[float, float],
    action: Tuple[float, float],
    img_size: int,
    margin: int = 6,
) -> Tuple[float, float]:
    """
    Apply action to agent position.

    Args:
        pos: Current (x, y) position
        action: (dx, dy) movement
        img_size: Scene boundary
        margin: Boundary margin

    Returns:
        new_pos: New (x, y) position
    """
    x = max(margin, min(img_size - margin, pos[0] + action[0]))
    y = max(margin, min(img_size - margin, pos[1] + action[1]))
    return (x, y)


def generate_trajectory(
    img_size: int = 128,
    steps: int = 10,
    action_magnitude_range: Tuple[float, float] = (0.5, 6.0),
) -> List[Dict]:
    """
    Generate a single trajectory.

    Args:
        img_size: Scene size
        steps: Number of steps in trajectory
        action_magnitude_range: (min, max) action magnitude

    Returns:
        trajectory: List of step dicts
    """
    (ax, ay), obstacles = random_scene(img_size)
    trajectory = []
    scene_id = str(uuid.uuid4())

    for t in range(steps):
        # Current observation
        obs_t = render_scene(img_size, (ax, ay), obstacles)

        # Sample action
        angle = random.random() * 2 * math.pi
        mag = random.uniform(*action_magnitude_range)
        dx = math.cos(angle) * mag
        dy = math.sin(angle) * mag
        action = (dx, dy)

        # Step agent
        new_pos = step_agent((ax, ay), action, img_size)

        # Next observation
        obs_t1 = render_scene(img_size, new_pos, obstacles)

        step_data = {
            "obs_t": obs_t,
            "obs_t1": obs_t1,
            "action": action,
            "pose_t": (ax, ay),
            "pose_t1": new_pos,
            "scene_id": scene_id,
            "timestep": t,
        }
        trajectory.append(step_data)

        ax, ay = new_pos

    return trajectory


def generate_dataset(
    out_dir: str,
    n: int = 1200,
    img_size: int = 128,
    trajectory_length: int = 1,
    seed: int = 42,
):
    """
    Generate full trajectory dataset.

    Args:
        out_dir: Output directory
        n: Number of samples
        img_size: Image size
        trajectory_length: Steps per trajectory (1 = single transitions)
        seed: Random seed
    """
    random.seed(seed)

    os.makedirs(out_dir, exist_ok=True)
    images_dir = os.path.join(out_dir, "images")
    os.makedirs(images_dir, exist_ok=True)

    index = []
    sample_count = 0

    pbar = trange(n, desc="Generating samples")

    while sample_count < n:
        # Generate trajectory
        trajectory = generate_trajectory(img_size=img_size, steps=trajectory_length)

        for step in trajectory:
            if sample_count >= n:
                break

            id_ = str(uuid.uuid4())

            # Save images
            fname_t = f"{id_}_t.png"
            fname_t1 = f"{id_}_t1.png"

            step["obs_t"].save(os.path.join(images_dir, fname_t))
            step["obs_t1"].save(os.path.join(images_dir, fname_t1))

            # Create metadata entry
            meta = {
                "id": id_,
                "obs_t": f"images/{fname_t}",
                "obs_t1": f"images/{fname_t1}",
                "action_t": list(step["action"]),
                "pose_t": list(step["pose_t"]),
                "pose_t1": list(step["pose_t1"]),
                "scene_id": step["scene_id"],
                "timestamp": sample_count,
            }
            index.append(meta)

            sample_count += 1
            pbar.update(1)

    pbar.close()

    # Save index
    with open(os.path.join(out_dir, "index.json"), "w") as f:
        json.dump(index, f, indent=2)

    print(f"Generated {n} samples in {out_dir}")
    print(f"  - Images: {images_dir}")
    print(f"  - Index: {os.path.join(out_dir, 'index.json')}")


def generate_complex_dataset(
    out_dir: str,
    n_episodes: int = 100,
    steps_per_episode: int = 20,
    img_size: int = 128,
    seed: int = 42,
):
    """
    Generate dataset with longer trajectories for sequence modeling.

    Args:
        out_dir: Output directory
        n_episodes: Number of episodes
        steps_per_episode: Steps per episode
        img_size: Image size
        seed: Random seed
    """
    random.seed(seed)

    os.makedirs(out_dir, exist_ok=True)
    images_dir = os.path.join(out_dir, "images")
    os.makedirs(images_dir, exist_ok=True)

    index = []

    for ep in trange(n_episodes, desc="Generating episodes"):
        trajectory = generate_trajectory(img_size=img_size, steps=steps_per_episode)

        for step in trajectory:
            id_ = str(uuid.uuid4())

            fname_t = f"{id_}_t.png"
            fname_t1 = f"{id_}_t1.png"

            step["obs_t"].save(os.path.join(images_dir, fname_t))
            step["obs_t1"].save(os.path.join(images_dir, fname_t1))

            meta = {
                "id": id_,
                "obs_t": f"images/{fname_t}",
                "obs_t1": f"images/{fname_t1}",
                "action_t": list(step["action"]),
                "pose_t": list(step["pose_t"]),
                "pose_t1": list(step["pose_t1"]),
                "scene_id": step["scene_id"],
                "timestamp": step["timestep"],
            }
            index.append(meta)

    with open(os.path.join(out_dir, "index.json"), "w") as f:
        json.dump(index, f, indent=2)

    total = n_episodes * steps_per_episode
    print(f"Generated {total} samples ({n_episodes} episodes) in {out_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Generate synthetic trajectory dataset"
    )
    parser.add_argument(
        "--out", type=str, default="data/trajectories", help="Output directory"
    )
    parser.add_argument("--n", type=int, default=1200, help="Number of samples")
    parser.add_argument("--img-size", type=int, default=128, help="Image size")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--mode",
        type=str,
        default="simple",
        choices=["simple", "episodes"],
        help="Generation mode",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=100,
        help="Number of episodes (for episodes mode)",
    )
    parser.add_argument(
        "--steps", type=int, default=20, help="Steps per episode (for episodes mode)"
    )

    args = parser.parse_args()

    if args.mode == "simple":
        generate_dataset(
            out_dir=args.out, n=args.n, img_size=args.img_size, seed=args.seed
        )
    else:
        generate_complex_dataset(
            out_dir=args.out,
            n_episodes=args.episodes,
            steps_per_episode=args.steps,
            img_size=args.img_size,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
