"""Generate a colored .ply for one frame, coloring each point by its GT label.

Colors come from ``color_label.yaml`` (human-readable name -> color name); the
label-name -> label-id mapping comes from ``labels.py``. Run:

    python -m noise_filter.data.color_ply --sensor hesai --frame 1 \
        --out output/colored/hesai_000001_labels.ply
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import open3d as o3d
import yaml

from noise_filter.data.labels import LABEL_NAMES
from noise_filter.data.load_frame import DEFAULT_DATA_ROOT, load_frame

_HERE = Path(__file__).parent
COLOR_LABEL_YAML = _HERE / "color_label.yaml"

# Color name -> RGB float [0, 1].
COLOR_RGB: dict[str, tuple[float, float, float]] = {
    "gray": (0.5, 0.5, 0.5),
    "green": (0.0, 1.0, 0.0),
    "dark blue": (0.0, 0.0, 0.5),
    "light blue": (0.4, 0.7, 1.0),
    "red": (1.0, 0.0, 0.0),
    "yellow": (1.0, 1.0, 0.0),
    "black": (0.0, 0.0, 0.0),
}

# color_label.yaml uses descriptive phrases; map them to canonical label names.
YAML_KEY_TO_LABEL_NAME: dict[str, str] = {
    "normal points": "normal",
    "glass": "glass",
    "mirror": "mirror",
    "other reflective": "other_reflective",
    "reflection point": "reflection_point",
    "obstacle behind glass": "obstacle_behind_glass",
}

DEFAULT_RGB = COLOR_RGB["black"]  # unlabeled / unknown id

REPO_ROOT = _HERE.resolve().parents[2]
CANDIDATE_RGB = COLOR_RGB["red"]
NONCANDIDATE_RGB = COLOR_RGB["gray"]


def build_label_color_table() -> dict[int, tuple[float, float, float]]:
    """Return label-id -> RGB, derived from the yaml + labels.py mappings."""
    raw = yaml.safe_load(COLOR_LABEL_YAML.read_text())
    name_to_id = {name: lid for lid, name in LABEL_NAMES.items()}

    table: dict[int, tuple[float, float, float]] = {0: DEFAULT_RGB}
    for yaml_key, color_name in raw.items():
        label_name = YAML_KEY_TO_LABEL_NAME.get(yaml_key.strip())
        if label_name is None:
            raise KeyError(f"yaml key {yaml_key!r} not mapped to a label name")
        if label_name not in name_to_id:
            raise KeyError(f"label name {label_name!r} not in labels.LABEL_NAMES")
        color_name = color_name.strip()
        if color_name not in COLOR_RGB:
            raise KeyError(f"color {color_name!r} not in COLOR_RGB")
        table[name_to_id[label_name]] = COLOR_RGB[color_name]
    return table


def colorize(labels: np.ndarray, table: dict[int, tuple[float, float, float]]) -> np.ndarray:
    """Map per-point labels [N] -> RGB colors [N, 3] float64 in [0, 1]."""
    colors = np.tile(np.asarray(DEFAULT_RGB, dtype=np.float64), (labels.shape[0], 1))
    for lid, rgb in table.items():
        colors[labels == lid] = rgb
    return colors


def write_colored_ply(
    sensor: str,
    frame_id: int,
    out_path: Path,
    data_root: Path | str = DEFAULT_DATA_ROOT,
) -> Path:
    frame = load_frame(sensor, frame_id, data_root=data_root)
    if not (frame.label >= 0).any():
        raise ValueError(f"frame {sensor}/{frame_id} has no GT labels")

    table = build_label_color_table()
    colors = colorize(frame.label, table)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(frame.points_xyz.astype(np.float64))
    pcd.colors = o3d.utility.Vector3dVector(colors)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_point_cloud(str(out_path), pcd)
    return out_path


def write_candidate_ply(
    sensor: str,
    frame_id: int,
    candidate_indices: np.ndarray,
    out_path: Path,
    data_root: Path | str = DEFAULT_DATA_ROOT,
) -> Path:
    """Color phase-3 candidates red, all other points gray, write a .ply.

    ``candidate_indices`` index the same point space the frame is loaded in,
    so load the frame with the active multi_return setting (matching phase 3).
    """
    frame = load_frame(sensor, frame_id, data_root=data_root)
    n = frame.points_xyz.shape[0]

    is_cand = np.zeros(n, dtype=bool)
    idx = np.asarray(candidate_indices, dtype=np.int64).reshape(-1)
    if idx.size and (idx.max() >= n or idx.min() < 0):
        raise IndexError(
            f"candidate index out of range for {n}-point frame "
            f"(min={idx.min()}, max={idx.max()}); multi_return mismatch?"
        )
    is_cand[idx] = True

    colors = np.tile(np.asarray(NONCANDIDATE_RGB, dtype=np.float64), (n, 1))
    colors[is_cand] = CANDIDATE_RGB

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(frame.points_xyz.astype(np.float64))
    pcd.colors = o3d.utility.Vector3dVector(colors)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_point_cloud(str(out_path), pcd)
    print(f"wrote {out_path}")
    print(f"  candidates (red): {int(is_cand.sum())}")
    print(f"  others (gray): {int((~is_cand).sum())}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sensor", default="hesai")
    parser.add_argument("--frame", type=int, default=1)
    parser.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    parser.add_argument(
        "--candidates",
        default=None,
        help="phase-3 candidate_indices.npy; color candidates red, rest gray "
        "(default: output/candidates/<sensor>_<frame>/candidate_indices.npy)",
    )
    parser.add_argument(
        "--candidate-mode",
        action="store_true",
        help="use candidate coloring with the default candidate_indices path",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="output .ply path",
    )
    args = parser.parse_args()
    frame_name = f"{args.sensor}_{args.frame:06d}"

    if args.candidates or args.candidate_mode:
        cand_path = (
            Path(args.candidates)
            if args.candidates
            else REPO_ROOT / "output" / "candidates" / frame_name / "candidate_indices.npy"
        )
        candidate_indices = np.load(cand_path)
        out = (
            Path(args.out)
            if args.out
            else Path("output/colored") / f"{frame_name}_candidates.ply"
        )
        write_candidate_ply(
            args.sensor, args.frame, candidate_indices, out, data_root=args.data_root
        )
        return

    out = (
        Path(args.out)
        if args.out
        else Path("output/colored") / f"{frame_name}_labels.ply"
    )
    path = write_colored_ply(args.sensor, args.frame, out, data_root=args.data_root)

    # Report counts per label so the result is easy to sanity-check.
    frame_labels = load_frame(args.sensor, args.frame, data_root=args.data_root).label
    print(f"wrote {path}")
    for lid, name in LABEL_NAMES.items():
        n = int((frame_labels == lid).sum())
        if n:
            print(f"  {lid} {name}: {n}")


if __name__ == "__main__":
    main()
