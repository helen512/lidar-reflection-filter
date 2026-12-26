from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree


def transform_to_world(points_xyz: np.ndarray, pose: np.ndarray) -> np.ndarray:
    """Transform LiDAR-frame points to world coordinates using T_world_lidar.

    world = R @ p + t
    """
    points = np.asarray(points_xyz, dtype=np.float64)
    rot = pose[:3, :3]
    trans = pose[:3, 3]
    return points @ rot.T + trans


def voxel_downsample(points_world: np.ndarray, voxel_size: float) -> np.ndarray:
    """Downsample world points with an Open3D voxel grid. Returns [M, 3] float64."""
    if voxel_size <= 0.0 or points_world.shape[0] == 0:
        return points_world
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points_world)
    pcd = pcd.voxel_down_sample(voxel_size)
    return np.asarray(pcd.points, dtype=np.float64)


@dataclass
class ReferenceCloud:
    points_world: np.ndarray  # [M, 3] float64 (after optional downsample)
    tree: cKDTree
    num_before_downsample: int
    num_after_downsample: int


def build_reference_kdtree(
    reference_points_world: list[np.ndarray],
    voxel_size_m: float,
) -> ReferenceCloud:
    """Concatenate world-frame reference points, optionally voxel downsample, build a KD-tree."""
    if reference_points_world:
        merged = np.concatenate(reference_points_world, axis=0)
    else:
        merged = np.empty((0, 3), dtype=np.float64)
    num_before = int(merged.shape[0])

    downsampled = voxel_downsample(merged, voxel_size_m)
    num_after = int(downsampled.shape[0])

    tree = cKDTree(downsampled) if num_after > 0 else cKDTree(np.zeros((1, 3)))
    return ReferenceCloud(
        points_world=downsampled,
        tree=tree,
        num_before_downsample=num_before,
        num_after_downsample=num_after,
    )


def count_support(
    tree: cKDTree,
    candidate_points_world: np.ndarray,
    support_radius_m: float,
) -> np.ndarray:
    """For each candidate point, count reference points within support_radius_m.

    Returns int array [num_candidates].
    """
    if candidate_points_world.shape[0] == 0:
        return np.zeros((0,), dtype=np.int64)
    counts = tree.query_ball_point(
        candidate_points_world, r=support_radius_m, return_length=True
    )
    return np.asarray(counts, dtype=np.int64)
