from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from noise_filter.data.load_frame import (
    DEFAULT_DATA_ROOT,
    _list_frame_files,
    _lookup_pose,
)


@dataclass
class ReferenceSelection:
    target_frame_id: int
    reference_frame_ids: list[int]
    reference_distances_m: list[float]


def load_all_translations(
    sensor: str,
    data_root: Path | str = DEFAULT_DATA_ROOT,
) -> tuple[list[int], np.ndarray]:
    """Return (frame_ids, translations[N, 3]) for every frame of a sensor.

    Translation is the world-frame origin of the LiDAR (pose[:3, 3]).
    Poses are looked up from the cached pose table; .ply files are not read.
    """
    data_root = Path(data_root).expanduser()
    sensor_dir = data_root / sensor
    pose_path = data_root / f"{sensor}_pose.txt"

    files = _list_frame_files(sensor_dir)
    frame_ids = list(range(len(files)))
    translations = np.empty((len(files), 3), dtype=np.float64)
    for i, ply_path in enumerate(files):
        pose = _lookup_pose(pose_path, ply_path.stem)
        translations[i] = pose[:3, 3]
    return frame_ids, translations


def select_reference_frames(
    sensor: str,
    target_frame_id: int,
    skip_nearest_frames: int,
    num_reference_frames: int,
    max_reference_distance_m: float,
    min_reference_distance_m: float = 0.0,
    data_root: Path | str = DEFAULT_DATA_ROOT,
) -> ReferenceSelection:
    """Pick reference frames close enough to see the same scene but not so close
    that they share the same reflection artifact.

    Logic:
      1. Load all frame translations.
      2. Compute distance from target to every other frame.
      3. Sort by distance, drop the target itself.
      4. Skip the closest ``skip_nearest_frames`` frames.
      5. Keep frames within [``min_reference_distance_m``, ``max_reference_distance_m``].
      6. Take the next ``num_reference_frames`` nearest.
    """
    frame_ids, translations = load_all_translations(sensor, data_root)
    if not 0 <= target_frame_id < len(frame_ids):
        raise IndexError(f"target_frame_id {target_frame_id} out of range [0, {len(frame_ids)})")

    target_t = translations[target_frame_id]
    distances = np.linalg.norm(translations - target_t, axis=1)

    order = np.argsort(distances)
    order = order[order != target_frame_id]  # drop self
    order = order[skip_nearest_frames:]      # skip closest N

    selected_ids: list[int] = []
    selected_dist: list[float] = []
    for idx in order:
        d = float(distances[idx])
        if d > max_reference_distance_m:
            break  # order is ascending, nothing further qualifies
        if d < min_reference_distance_m:
            continue  # too close: likely shares the same reflection artifact
        selected_ids.append(int(idx))
        selected_dist.append(d)
        if len(selected_ids) >= num_reference_frames:
            break

    return ReferenceSelection(
        target_frame_id=target_frame_id,
        reference_frame_ids=selected_ids,
        reference_distances_m=selected_dist,
    )
