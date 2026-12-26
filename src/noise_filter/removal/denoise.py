from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from noise_filter.data.load_frame import PointCloudFrame
from noise_filter.removal.kdtree_support import (
    ReferenceCloud,
    build_reference_kdtree,
    count_support,
    transform_to_world,
)


@dataclass
class DenoiseResult:
    candidate_indices: np.ndarray       # [C] indices into target points
    support_counts: np.ndarray          # [C] support count per candidate
    noise_indices: np.ndarray           # subset of candidates classified as noise
    normal_candidate_indices: np.ndarray  # subset of candidates kept
    denoised_points: np.ndarray         # [N - len(noise), 3] target points minus noise
    reference: ReferenceCloud


def classify_candidates(
    target_frame: PointCloudFrame,
    candidate_indices: np.ndarray,
    reference_frames: list[PointCloudFrame],
    voxel_size_reference_m: float,
    support_radius_m: float,
    min_support_points: int,
) -> DenoiseResult:
    """Verify candidate points against multi-frame support.

    A candidate is reflection noise if it has too little support among nearby
    reference frames (support_count <= min_support_points).
    """
    candidate_indices = np.asarray(candidate_indices, dtype=np.int64).reshape(-1)

    # Build reference KD-tree in world coordinates.
    ref_points_world = [
        transform_to_world(f.points_xyz, f.pose) for f in reference_frames
    ]
    reference = build_reference_kdtree(ref_points_world, voxel_size_reference_m)

    # Transform candidate points to world coordinates and count support.
    candidate_points_lidar = target_frame.points_xyz[candidate_indices]
    candidate_points_world = transform_to_world(candidate_points_lidar, target_frame.pose)
    support_counts = count_support(reference.tree, candidate_points_world, support_radius_m)

    is_noise = support_counts <= min_support_points
    noise_indices = candidate_indices[is_noise]
    normal_candidate_indices = candidate_indices[~is_noise]

    keep_mask = np.ones(target_frame.points_xyz.shape[0], dtype=bool)
    keep_mask[noise_indices] = False
    denoised_points = target_frame.points_xyz[keep_mask]

    return DenoiseResult(
        candidate_indices=candidate_indices,
        support_counts=support_counts,
        noise_indices=noise_indices,
        normal_candidate_indices=normal_candidate_indices,
        denoised_points=denoised_points,
        reference=reference,
    )
