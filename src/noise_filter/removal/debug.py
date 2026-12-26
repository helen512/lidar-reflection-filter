from __future__ import annotations

from pathlib import Path

import numpy as np
import open3d as o3d

# Color convention (RGB, 0..1).
GRAY = (0.5, 0.5, 0.5)    # normal original points
YELLOW = (1.0, 1.0, 0.0)  # candidate points
RED = (1.0, 0.0, 0.0)     # confirmed reflection noise
GREEN = (0.0, 1.0, 0.0)   # kept candidate points


def _write_ply(path: Path, points: np.ndarray, colors: np.ndarray | None = None) -> None:
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.asarray(points, dtype=np.float64))
    if colors is not None:
        pcd.colors = o3d.utility.Vector3dVector(np.asarray(colors, dtype=np.float64))
    o3d.io.write_point_cloud(str(path), pcd)


def _solid_color(n: int, rgb: tuple[float, float, float]) -> np.ndarray:
    return np.tile(np.array(rgb, dtype=np.float64), (n, 1))


def save_debug_clouds(
    output_dir: str | Path,
    points_xyz: np.ndarray,
    candidate_indices: np.ndarray,
    noise_indices: np.ndarray,
    normal_candidate_indices: np.ndarray,
    denoised_points: np.ndarray,
    save_noise_points: bool = True,
    save_denoised_cloud: bool = True,
    save_debug_cloud: bool = True,
) -> None:
    """Export visualization point clouds (target LiDAR coordinates) for CloudCompare."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    points_xyz = np.asarray(points_xyz)
    n = points_xyz.shape[0]

    # original.ply + candidate_points.ply are always useful context.
    _write_ply(output_dir / "original.ply", points_xyz, _solid_color(n, GRAY))
    _write_ply(
        output_dir / "candidate_points.ply",
        points_xyz[candidate_indices],
        _solid_color(len(candidate_indices), YELLOW),
    )

    if save_noise_points:
        _write_ply(
            output_dir / "noise_points.ply",
            points_xyz[noise_indices],
            _solid_color(len(noise_indices), RED),
        )

    if save_denoised_cloud:
        _write_ply(
            output_dir / "denoised.ply",
            denoised_points,
            _solid_color(len(denoised_points), GRAY),
        )

    if save_debug_cloud:
        # All points colored by category: gray base, green kept candidates, red noise.
        colors = _solid_color(n, GRAY)
        if len(normal_candidate_indices) > 0:
            colors[normal_candidate_indices] = GREEN
        if len(noise_indices) > 0:
            colors[noise_indices] = RED
        _write_ply(output_dir / "debug_colored.ply", points_xyz, colors)
