from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from scipy.spatial.transform import Rotation

DEFAULT_DATA_ROOT = Path.home() / "pointcloud_data"


@dataclass
class PointCloudFrame:
    sensor: str
    frame_id: int
    timestamp: str
    points_xyz: np.ndarray  # [N, 3] float32
    intensity: np.ndarray   # [N]    float32
    return_id: np.ndarray   # [N]    int32
    ring: np.ndarray        # [N]    int32, native beam/row index (0..H-1)
    label: np.ndarray       # [N]    int32, per-point GT class (see data.labels.LABEL_NAMES)
    pose: np.ndarray        # [4, 4] float64, T_world_lidar

    def __repr__(self) -> str:
        return (
            "PointCloudFrame(\n"
            f"  sensor={self.sensor},\n"
            f"  frame_id={self.frame_id:06d},\n"
            f"  num_points={self.points_xyz.shape[0]},\n"
            f"  points_xyz_dtype={self.points_xyz.dtype},\n"
            f"  intensity_dtype={self.intensity.dtype},\n"
            f"  intensity_min={float(self.intensity.min())},\n"
            f"  intensity_max={float(self.intensity.max())}\n"
            ")"
        )


@lru_cache(maxsize=8)
def _list_frame_files(sensor_dir: Path) -> tuple[Path, ...]:
    files = sorted(sensor_dir.glob("*.ply"), key=lambda p: float(p.stem))
    if not files:
        raise FileNotFoundError(f"No .ply files in {sensor_dir}")
    return tuple(files)


@lru_cache(maxsize=8)
def _load_pose_table(pose_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return (timestamps[K] str, poses[K, 4, 4] float64)."""
    with pose_path.open() as f:
        rows = [line.split() for line in f if line.strip()]
    timestamps = np.array([r[0] for r in rows])
    vals = np.array([[float(x) for x in r[1:]] for r in rows], dtype=np.float64)
    if vals.shape[1] != 7:
        raise ValueError(f"Expected 7 pose columns (tx ty tz qx qy qz qw), got {vals.shape[1]}")
    tx, ty, tz = vals[:, 0], vals[:, 1], vals[:, 2]
    quat_xyzw = vals[:, 3:7]
    rot = Rotation.from_quat(quat_xyzw).as_matrix()  # [K, 3, 3]
    poses = np.tile(np.eye(4, dtype=np.float64), (len(rows), 1, 1))
    poses[:, :3, :3] = rot
    poses[:, 0, 3] = tx
    poses[:, 1, 3] = ty
    poses[:, 2, 3] = tz
    return timestamps, poses


def _lookup_pose(pose_path: Path, timestamp: str) -> np.ndarray:
    timestamps, poses = _load_pose_table(pose_path)
    matches = np.flatnonzero(timestamps == timestamp)
    if matches.size == 0:
        ts_float = float(timestamp)
        ts_all = np.array([float(t) for t in timestamps])
        idx = int(np.argmin(np.abs(ts_all - ts_float)))
        if abs(ts_all[idx] - ts_float) > 1e-3:
            raise KeyError(f"No pose within 1ms for timestamp {timestamp}")
        return poses[idx]
    return poses[matches[0]]


def _read_ply(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    import open3d as o3d
    pcd = o3d.t.io.read_point_cloud(str(path))
    attrs = pcd.point
    points_xyz = attrs["positions"].numpy().astype(np.float32, copy=False)
    if "intensity" not in attrs:
        raise KeyError(f"intensity field missing in {path}")
    intensity = attrs["intensity"].numpy().reshape(-1).astype(np.float32, copy=False)
    return_key = "return" if "return" in attrs else ("return_id" if "return_id" in attrs else None)
    if return_key is None:
        raise KeyError(f"return field missing in {path}")
    return_id = attrs[return_key].numpy().reshape(-1).astype(np.int32, copy=False)
    if "ring" not in attrs:
        raise KeyError(f"ring field missing in {path}")
    ring = attrs["ring"].numpy().reshape(-1).astype(np.int32, copy=False)
    # Per-point GT label; absent on unlabeled clouds, store -1 so downstream eval
    # can detect "no labels available".
    if "label" in attrs:
        label = attrs["label"].numpy().reshape(-1).astype(np.int32, copy=False)
    else:
        label = np.full(points_xyz.shape[0], -1, dtype=np.int32)
    return points_xyz, intensity, return_id, ring, label


def load_frame(
    sensor: str,
    frame_id: int,
    data_root: Path | str = DEFAULT_DATA_ROOT,
    multi_return: bool | None = None,
) -> PointCloudFrame:
    """Load one frame.

    ``multi_return`` controls whether non-first returns are kept. ``None``
    defers to the global ``pipeline.yaml`` switch. When disabled, only
    ``return_id == 1`` points are returned (in original order), so every
    downstream phase sees a first-return-only cloud.
    """
    data_root = Path(data_root).expanduser()
    sensor_dir = data_root / sensor
    pose_path = data_root / f"{sensor}_pose.txt"

    files = _list_frame_files(sensor_dir)
    if not 0 <= frame_id < len(files):
        raise IndexError(f"frame_id {frame_id} out of range [0, {len(files)})")
    ply_path = files[frame_id]
    timestamp = ply_path.stem

    points_xyz, intensity, return_id, ring, label = _read_ply(ply_path)
    pose = _lookup_pose(pose_path, timestamp)

    if multi_return is None:
        from noise_filter.config import multi_return_enabled
        multi_return = multi_return_enabled()
    if not multi_return:
        keep = return_id == 1
        points_xyz = points_xyz[keep]
        intensity = intensity[keep]
        return_id = return_id[keep]
        ring = ring[keep]
        label = label[keep]

    return PointCloudFrame(
        sensor=sensor,
        frame_id=frame_id,
        timestamp=timestamp,
        points_xyz=points_xyz,
        intensity=intensity,
        return_id=return_id,
        ring=ring,
        label=label,
        pose=pose,
    )


if __name__ == "__main__":
    frame = load_frame("hesai", 1)
    print(frame)
