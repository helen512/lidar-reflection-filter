from __future__ import annotations

from pathlib import Path

import numpy as np
import typer
import yaml

from noise_filter.data.load_frame import load_frame
from noise_filter.projection.debug import save_range_debug_images
from noise_filter.projection.spherical_projection import spherical_project

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = Path(__file__).with_name("projection.yaml")
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "output" / "range_image"

app = typer.Typer(add_completion=False)


def _load_sensor_config(config_path: Path, sensor: str) -> dict:
    with config_path.open() as f:
        cfg = yaml.safe_load(f)
    if sensor not in cfg:
        raise KeyError(f"Sensor '{sensor}' not found in {config_path}. Keys: {list(cfg)}")
    sensor_cfg = cfg[sensor]
    proj_type = sensor_cfg.get("type", "spherical")
    if proj_type != "spherical":
        raise NotImplementedError(f"Projection type '{proj_type}' not implemented")
    return sensor_cfg


def _save_arrays(out_dir: Path, ri) -> None:
    np.save(out_dir / "depth.npy", ri.depth)
    np.save(out_dir / "intensity.npy", ri.intensity)
    np.save(out_dir / "index.npy", ri.index)
    np.save(out_dir / "valid_mask.npy", ri.valid_mask)
    np.save(out_dir / "xyz_lidar.npy", ri.xyz_lidar)


@app.command()
def main(
    sensor: str = typer.Option("hesai", "--sensor", "-s", help="Sensor name (yaml key)."),
    frame_id: int = typer.Option(0, "--frame-id", "-f", help="Frame index (sorted)."),
    config: Path = typer.Option(DEFAULT_CONFIG, "--config", "-c", help="Path to projection.yaml."),
    output_root: Path = typer.Option(DEFAULT_OUTPUT_ROOT, "--output-root", "-o", help="Root output dir."),
    data_root: Path | None = typer.Option(None, "--data-root", help="Override dataset root."),
) -> None:
    sensor_cfg = _load_sensor_config(config, sensor)

    if data_root is None:
        frame = load_frame(sensor=sensor, frame_id=frame_id)
    else:
        frame = load_frame(sensor=sensor, frame_id=frame_id, data_root=data_root)

    H = int(sensor_cfg["H"])
    W = int(sensor_cfg["W"])
    fov_up_deg = float(sensor_cfg["fov_up_deg"])
    fov_down_deg = float(sensor_cfg["fov_down_deg"])
    yaw_start_deg = float(sensor_cfg.get("yaw_start_deg", -180.0))
    fill_value = float(sensor_cfg.get("fill_value", 0.0))
    native_rows = bool(sensor_cfg.get("native_rows", False))

    rows = frame.ring if native_rows else None
    if native_rows and frame.ring.max() >= H:
        raise ValueError(
            f"ring index {int(frame.ring.max())} >= H={H}; set H to the sensor's beam count"
        )

    range_image, num_in_fov = spherical_project(
        points_xyz=frame.points_xyz,
        intensity=frame.intensity,
        H=H,
        W=W,
        fov_up_deg=fov_up_deg,
        fov_down_deg=fov_down_deg,
        yaw_start_deg=yaw_start_deg,
        fill_value=fill_value,
        rows=rows,
    )

    out_dir = Path(output_root) / f"{sensor}_{frame_id:06d}"
    out_dir.mkdir(parents=True, exist_ok=True)

    _save_arrays(out_dir, range_image)
    save_range_debug_images(
        depth=range_image.depth,
        intensity=range_image.intensity,
        valid_mask=range_image.valid_mask,
        output_dir=out_dir,
    )

    num_valid = range_image.num_valid_pixels()
    valid_ratio = range_image.valid_ratio()
    num_collisions = num_in_fov - num_valid

    valid_mask = range_image.valid_mask
    if num_valid > 0:
        depth_min = float(range_image.depth[valid_mask].min())
        depth_max = float(range_image.depth[valid_mask].max())
        intensity_min = float(range_image.intensity[valid_mask].min())
        intensity_max = float(range_image.intensity[valid_mask].max())
    else:
        depth_min = depth_max = intensity_min = intensity_max = float("nan")

    typer.echo(f"Projected frame: {sensor}_{frame_id:06d}")
    typer.echo(f"Input points: {frame.points_xyz.shape[0]}")
    typer.echo(f"Range image: {H} x {W}")
    typer.echo(f"Valid pixels: {num_valid}")
    typer.echo(f"Valid ratio: {valid_ratio:.4f}")
    typer.echo(f"Depth min/max: {depth_min:.4f} / {depth_max:.4f}")
    typer.echo(f"Intensity min/max: {intensity_min:.4f} / {intensity_max:.4f}")
    typer.echo(f"Points in FOV: {num_in_fov}")
    typer.echo(f"Collisions (dropped): {num_collisions}")
    typer.echo(f"Saved to: {out_dir}")


if __name__ == "__main__":
    app()
