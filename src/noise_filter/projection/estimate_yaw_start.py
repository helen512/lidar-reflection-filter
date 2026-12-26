from __future__ import annotations

from pathlib import Path

import numpy as np
import typer
import yaml

from noise_filter.data.load_frame import load_frame
from noise_filter.projection.project_frame import DEFAULT_CONFIG, _load_sensor_config
from noise_filter.projection.spherical_projection import spherical_project

# Reference seam used while estimating: column 0 == yaw -180 deg, so a gap-center
# column maps back to an absolute yaw via `col / W * 360 - 180`.
REFERENCE_YAW_START_DEG = -180.0

app = typer.Typer(add_completion=False)


def largest_circular_empty_gap(
    valid_mask: np.ndarray,
    min_valid_per_col: int = 2,
) -> tuple[int, int]:
    """Find the widest run of (near-)empty columns, treating the image as a cylinder.

    A column counts as empty when it has <= ``min_valid_per_col`` valid pixels.
    Returns (gap_center_col, gap_width).
    """
    _, W = valid_mask.shape

    col_count = valid_mask.sum(axis=0)
    empty = col_count <= min_valid_per_col

    # Duplicate the column mask so a gap wrapping across the seam is contiguous.
    doubled = np.concatenate([empty, empty])

    best_start = 0
    best_len = 0
    cur_start = 0
    cur_len = 0

    for i, is_empty in enumerate(doubled):
        if is_empty:
            if cur_len == 0:
                cur_start = i
            cur_len += 1
            if cur_len > best_len and cur_len <= W:
                best_len = cur_len
                best_start = cur_start
        else:
            cur_len = 0

    gap_center_col = (best_start + best_len // 2) % W
    return gap_center_col, best_len


def estimate_yaw_start_deg(
    valid_mask: np.ndarray,
    min_valid_per_col: int = 2,
) -> tuple[float, int, int]:
    """Suggest a yaw_start_deg that places the seam at the center of the largest gap.

    ``valid_mask`` must come from a projection using REFERENCE_YAW_START_DEG.
    Returns (yaw_start_deg, gap_center_col, gap_width).
    """
    _, W = valid_mask.shape
    gap_center_col, gap_width = largest_circular_empty_gap(valid_mask, min_valid_per_col)
    yaw_start_deg = gap_center_col / W * 360.0 + REFERENCE_YAW_START_DEG
    return yaw_start_deg, gap_center_col, gap_width


@app.command()
def main(
    sensor: str = typer.Option("hesai", "--sensor", "-s", help="Sensor name (yaml key)."),
    num_frames: int = typer.Option(10, "--num-frames", "-n", help="Frames to sample."),
    start_frame: int = typer.Option(0, "--start-frame", help="First frame index."),
    min_valid_per_col: int = typer.Option(2, "--min-valid-per-col", help="Empty-column threshold."),
    config: Path = typer.Option(DEFAULT_CONFIG, "--config", "-c", help="Path to projection.yaml."),
    data_root: Path | None = typer.Option(None, "--data-root", help="Override dataset root."),
) -> None:
    sensor_cfg = _load_sensor_config(config, sensor)
    H = int(sensor_cfg["H"])
    W = int(sensor_cfg["W"])
    fov_up_deg = float(sensor_cfg["fov_up_deg"])
    fov_down_deg = float(sensor_cfg["fov_down_deg"])

    suggestions: list[float] = []
    for frame_id in range(start_frame, start_frame + num_frames):
        try:
            if data_root is None:
                frame = load_frame(sensor=sensor, frame_id=frame_id)
            else:
                frame = load_frame(sensor=sensor, frame_id=frame_id, data_root=data_root)
        except IndexError:
            typer.echo(f"Frame {frame_id} out of range; stopping.")
            break

        range_image, _ = spherical_project(
            points_xyz=frame.points_xyz,
            intensity=frame.intensity,
            H=H,
            W=W,
            fov_up_deg=fov_up_deg,
            fov_down_deg=fov_down_deg,
            yaw_start_deg=REFERENCE_YAW_START_DEG,
        )
        yaw_start_deg, seam_col, gap_width = estimate_yaw_start_deg(
            range_image.valid_mask, min_valid_per_col
        )
        suggestions.append(yaw_start_deg)
        typer.echo(
            f"frame {frame_id:>4}: yaw_start_deg={yaw_start_deg:8.3f}  "
            f"seam_col={seam_col:>4}  gap_width={gap_width:>4}"
        )

    if not suggestions:
        raise typer.Exit(code=1)

    median = float(np.median(suggestions))
    typer.echo("")
    typer.echo(f"Frames used: {len(suggestions)}")
    typer.echo(f"Median suggested yaw_start_deg: {median:.3f}")
    typer.echo(f"Set this in {config} under '{sensor}: yaw_start_deg'.")


if __name__ == "__main__":
    app()
