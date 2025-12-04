"""
Geometry Utilities for Spatial-RAG World Model

Spatial indexing, coordinate transforms, and geometric operations.
"""

import math
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

# Try to import h3 for geospatial cells
try:
    import h3

    H3_AVAILABLE = True
except ImportError:
    H3_AVAILABLE = False


def compute_h3_cell(lat: float, lon: float, resolution: int = 9) -> str:
    """
    Compute H3 geospatial cell ID for coordinates.

    H3 is a hierarchical hexagonal grid system that provides
    efficient spatial indexing and neighbor lookups.

    Args:
        lat: Latitude in degrees
        lon: Longitude in degrees
        resolution: H3 resolution (0-15, higher = finer)

    Returns:
        h3_cell: H3 cell ID string

    Note:
        Resolution 9 gives ~174m edge length (good for indoor/outdoor nav)
        Resolution 10 gives ~66m edge length
        Resolution 11 gives ~25m edge length
    """
    if not H3_AVAILABLE:
        raise ImportError("h3 not installed. Install with: pip install h3")

    return h3.latlng_to_cell(lat, lon, resolution)


def get_h3_neighbors(h3_cell: str, k: int = 1) -> List[str]:
    """
    Get neighboring H3 cells within k rings.

    Args:
        h3_cell: Center cell ID
        k: Number of rings (1 = immediate neighbors)

    Returns:
        neighbors: List of neighbor cell IDs (including center)
    """
    if not H3_AVAILABLE:
        raise ImportError("h3 not installed")

    return list(h3.grid_disk(h3_cell, k))


def h3_to_latlon(h3_cell: str) -> Tuple[float, float]:
    """
    Get center coordinates of H3 cell.

    Args:
        h3_cell: H3 cell ID

    Returns:
        (lat, lon): Center coordinates
    """
    if not H3_AVAILABLE:
        raise ImportError("h3 not installed")

    return h3.cell_to_latlng(h3_cell)


def spatial_distance(
    pos1: Dict[str, float], pos2: Dict[str, float], metric: str = "euclidean"
) -> float:
    """
    Compute distance between two positions.

    Args:
        pos1: First position dict with x, y (and optionally z)
        pos2: Second position dict with x, y (and optionally z)
        metric: Distance metric ("euclidean", "manhattan", "haversine")

    Returns:
        distance: Distance between positions
    """
    x1, y1 = pos1.get("x", 0), pos1.get("y", 0)
    x2, y2 = pos2.get("x", 0), pos2.get("y", 0)
    z1, z2 = pos1.get("z", 0), pos2.get("z", 0)

    if metric == "euclidean":
        return math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2 + (z2 - z1) ** 2)

    elif metric == "manhattan":
        return abs(x2 - x1) + abs(y2 - y1) + abs(z2 - z1)

    elif metric == "haversine":
        # Haversine distance for lat/lon coordinates
        # pos1, pos2 should have 'lat', 'lon' keys
        lat1, lon1 = pos1.get("lat", pos1.get("y", 0)), pos1.get(
            "lon", pos1.get("x", 0)
        )
        lat2, lon2 = pos2.get("lat", pos2.get("y", 0)), pos2.get(
            "lon", pos2.get("x", 0)
        )

        R = 6371000  # Earth radius in meters

        phi1, phi2 = math.radians(lat1), math.radians(lat2)
        dphi = math.radians(lat2 - lat1)
        dlambda = math.radians(lon2 - lon1)

        a = (
            math.sin(dphi / 2) ** 2
            + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
        )
        c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))

        return R * c

    else:
        raise ValueError(f"Unknown metric: {metric}")


def bbox_contains(
    bbox: Tuple[float, float, float, float], point: Tuple[float, float]
) -> bool:
    """
    Check if point is inside bounding box.

    Args:
        bbox: (min_x, min_y, max_x, max_y)
        point: (x, y)

    Returns:
        contained: Whether point is inside bbox
    """
    min_x, min_y, max_x, max_y = bbox
    x, y = point
    return min_x <= x <= max_x and min_y <= y <= max_y


def bbox_intersection(
    bbox1: Tuple[float, float, float, float], bbox2: Tuple[float, float, float, float]
) -> Optional[Tuple[float, float, float, float]]:
    """
    Compute intersection of two bounding boxes.

    Args:
        bbox1: First bbox (min_x, min_y, max_x, max_y)
        bbox2: Second bbox

    Returns:
        intersection: Intersection bbox or None if no overlap
    """
    min_x = max(bbox1[0], bbox2[0])
    min_y = max(bbox1[1], bbox2[1])
    max_x = min(bbox1[2], bbox2[2])
    max_y = min(bbox1[3], bbox2[3])

    if min_x <= max_x and min_y <= max_y:
        return (min_x, min_y, max_x, max_y)
    return None


def pose_to_transform(
    position: Tuple[float, float, float], orientation: Tuple[float, float, float, float]
) -> np.ndarray:
    """
    Convert pose (position + quaternion) to 4x4 transform matrix.

    Args:
        position: (x, y, z) translation
        orientation: (qw, qx, qy, qz) quaternion

    Returns:
        transform: 4x4 homogeneous transformation matrix
    """
    x, y, z = position
    qw, qx, qy, qz = orientation

    # Rotation matrix from quaternion
    R = np.array(
        [
            [1 - 2 * (qy**2 + qz**2), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
            [2 * (qx * qy + qz * qw), 1 - 2 * (qx**2 + qz**2), 2 * (qy * qz - qx * qw)],
            [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx**2 + qy**2)],
        ]
    )

    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = [x, y, z]

    return T


def transform_to_pose(
    T: np.ndarray,
) -> Tuple[Tuple[float, float, float], Tuple[float, float, float, float]]:
    """
    Extract pose from 4x4 transform matrix.

    Args:
        T: 4x4 homogeneous transformation matrix

    Returns:
        position: (x, y, z)
        orientation: (qw, qx, qy, qz) quaternion
    """
    position = tuple(T[:3, 3].tolist())
    R = T[:3, :3]

    # Quaternion from rotation matrix
    trace = np.trace(R)

    if trace > 0:
        s = 0.5 / math.sqrt(trace + 1.0)
        qw = 0.25 / s
        qx = (R[2, 1] - R[1, 2]) * s
        qy = (R[0, 2] - R[2, 0]) * s
        qz = (R[1, 0] - R[0, 1]) * s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        qw = (R[2, 1] - R[1, 2]) / s
        qx = 0.25 * s
        qy = (R[0, 1] + R[1, 0]) / s
        qz = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        qw = (R[0, 2] - R[2, 0]) / s
        qx = (R[0, 1] + R[1, 0]) / s
        qy = 0.25 * s
        qz = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        qw = (R[1, 0] - R[0, 1]) / s
        qx = (R[0, 2] + R[2, 0]) / s
        qy = (R[1, 2] + R[2, 1]) / s
        qz = 0.25 * s

    orientation = (qw, qx, qy, qz)

    return position, orientation


def normalize_angle(angle: float) -> float:
    """
    Normalize angle to [-pi, pi].

    Args:
        angle: Angle in radians

    Returns:
        normalized: Angle in [-pi, pi]
    """
    while angle > math.pi:
        angle -= 2 * math.pi
    while angle < -math.pi:
        angle += 2 * math.pi
    return angle


def interpolate_poses(
    pose1: Dict[str, float], pose2: Dict[str, float], t: float
) -> Dict[str, float]:
    """
    Linear interpolation between two poses.

    Args:
        pose1: Start pose dict with x, y, (z, yaw)
        pose2: End pose dict
        t: Interpolation factor [0, 1]

    Returns:
        interpolated: Interpolated pose
    """
    result = {}

    for key in pose1:
        v1 = pose1[key]
        v2 = pose2.get(key, v1)

        if key == "yaw":
            # Handle angle wraparound
            diff = normalize_angle(v2 - v1)
            result[key] = normalize_angle(v1 + t * diff)
        else:
            result[key] = v1 + t * (v2 - v1)

    return result
