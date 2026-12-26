from __future__ import annotations

from pathlib import Path

import numpy as np
import typer
import yaml

from noise_filter.data.load_frame import load_frame
from noise_filter.removal.debug import save_debug_clouds
from noise_filter.removal.denoise import classify_candidates
from noise_filter.removal.frame_selection import select_reference_frames
from noise_filter.removal.region_smooth import smooth_by_region
from noise_filter.removal.visibility import classify_candidates_visibility

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = Path(__file__).with_name("removal.yaml")
PROJECTION_CONFIG = REPO_ROOT / "src" / "noise_filter" / "projection" / "projection.yaml"
DEFAULT_CANDIDATE_ROOT = REPO_ROOT / "output" / "candidates"
DEFAULT_RANGE_ROOT = REPO_ROOT / "output" / "range_image"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "output" / "denoised"

app = typer.Typer(add_completion=False)


def _load_config(config_path: Path) -> dict:
    with config_path.open() as f:
        return yaml.safe_load(f)


@app.command()
def main(
    frame_id: int = typer.Option(..., "--frame-id", "-f", help="Target frame index (sorted)."),
    sensor: str = typer.Option("hesai", "--sensor", "-s", help="Sensor name."),
    candidate_dir: Path | None = typer.Option(
        None, "--candidate-dir", help="Phase 3 candidate dir. Defaults to output/candidates/<frame>."
    ),
    output_dir: Path | None = typer.Option(
        None, "--output-dir", "-o", help="Output dir. Defaults to output/denoised/<frame>."
    ),
    config: Path = typer.Option(DEFAULT_CONFIG, "--config", "-c", help="Path to removal.yaml."),
    data_root: Path | None = typer.Option(None, "--data-root", help="Override dataset root."),
    smooth: bool = typer.Option(
        False, "--smooth/--no-smooth", help="Apply region-level majority vote on top of point verdicts."
    ),
    range_dir: Path | None = typer.Option(
        None, "--range-dir", help="Phase 2 range image dir (for --smooth). Defaults to output/range_image/<frame>."
    ),
) -> None:
    cfg = _load_config(config)
    fs = cfg["frame_selection"]
    sc = cfg["support_check"]
    out_cfg = cfg["output"]

    frame_name = f"{sensor}_{frame_id:06d}"
    candidate_dir = candidate_dir or (DEFAULT_CANDIDATE_ROOT / frame_name)
    output_dir = output_dir or (DEFAULT_OUTPUT_ROOT / frame_name)
    output_dir.mkdir(parents=True, exist_ok=True)

    load_kwargs = {} if data_root is None else {"data_root": data_root}

    # 1-3. Load target frame + candidate indices.
    target = load_frame(sensor=sensor, frame_id=frame_id, **load_kwargs)
    candidate_indices = np.load(candidate_dir / "candidate_indices.npy").astype(np.int64).reshape(-1)

    # 4. Select reference frames.
    selection = select_reference_frames(
        sensor=sensor,
        target_frame_id=frame_id,
        skip_nearest_frames=int(fs["skip_nearest_frames"]),
        num_reference_frames=int(fs["num_reference_frames"]),
        max_reference_distance_m=float(fs["max_reference_distance_m"]),
        min_reference_distance_m=float(fs.get("min_reference_distance_m", 0.0)),
        **load_kwargs,
    )

    # 5. Load reference point clouds and poses.
    reference_frames = [
        load_frame(sensor=sensor, frame_id=rid, **load_kwargs)
        for rid in selection.reference_frame_ids
    ]

    # Record which reference scans were used for this frame.
    with (output_dir / "reference_frames.txt").open("w") as f:
        f.write("# reference scans used by phase 4\n")
        f.write(f"# target: {frame_name} (timestamp {target.timestamp})\n")
        f.write("# frame_id\ttimestamp\tdistance_m\n")
        for ref, dist in zip(reference_frames, selection.reference_distances_m):
            f.write(f"{ref.frame_id}\t{ref.timestamp}\t{dist:.3f}\n")

    # 6-9. Classify candidates with the configured method.
    method = str(cfg.get("method", "support"))
    if method == "visibility":
        vc = cfg["visibility_check"]
        proj = _load_config(PROJECTION_CONFIG)[sensor]
        vis = classify_candidates_visibility(
            target_frame=target,
            candidate_indices=candidate_indices,
            reference_frames=reference_frames,
            H=int(proj["H"]),
            W=int(proj["W"]),
            yaw_start_deg=float(proj["yaw_start_deg"]),
            fov_up_deg=float(proj["fov_up_deg"]),
            fov_down_deg=float(proj["fov_down_deg"]),
            margin_m=float(vc["margin_m"]),
            blocked_ratio_threshold=float(vc["blocked_ratio_threshold"]),
            min_observed_frames=int(vc["min_observed_frames"]),
            pixel_window=int(vc["pixel_window"]),
        )
        is_noise = vis.is_noise.copy()
        np.save(output_dir / "support_votes.npy", vis.support_votes)
        np.save(output_dir / "through_votes.npy", vis.through_votes)
        np.save(output_dir / "blocked_votes.npy", vis.blocked_votes)
        # Per-reference-frame votes for phase 5 debug (rows align with
        # reference_frame_ids.npy, columns with candidate_indices.npy).
        np.save(output_dir / "vote_matrix.npy", vis.vote_matrix)
        np.save(
            output_dir / "reference_frame_ids.npy",
            np.asarray(selection.reference_frame_ids, dtype=np.int64),
        )
        np.save(output_dir / "candidate_indices.npy", candidate_indices)
    else:
        result = classify_candidates(
            target_frame=target,
            candidate_indices=candidate_indices,
            reference_frames=reference_frames,
            voxel_size_reference_m=float(sc["voxel_size_reference_m"]),
            support_radius_m=float(sc["support_radius_m"]),
            min_support_points=int(sc["min_support_points"]),
        )
        is_noise = result.support_counts <= int(sc["min_support_points"])
        np.save(output_dir / "support_counts.npy", result.support_counts)

    # Raw classifier verdict, before optional smoothing (phase 5 attributes
    # voter errors vs smoothing flips by diffing this against noise_indices).
    np.save(output_dir / "is_noise_raw.npy", is_noise)

    # 6b. Optional region-level smoothing (accuracy plan option 4).
    smooth_result = None
    if smooth:
        rs = cfg["region_smooth"]
        range_dir = range_dir or (DEFAULT_RANGE_ROOT / frame_name)
        candidate_mask = np.load(candidate_dir / "candidate_mask.npy")
        index_image = np.load(range_dir / "index.npy")
        depth_image = np.load(range_dir / "depth.npy")
        smooth_result = smooth_by_region(
            candidate_indices=candidate_indices,
            is_noise=is_noise,
            candidate_mask=candidate_mask,
            index_image=index_image,
            depth=depth_image,
            t_low=float(rs["t_low"]),
            t_high=float(rs["t_high"]),
            depth_delta_m=float(rs["depth_delta_m"]),
        )
        is_noise = smooth_result.is_noise
        np.save(output_dir / "component_ids.npy", smooth_result.component_ids)

    noise_indices = candidate_indices[is_noise]
    normal_candidate_indices = candidate_indices[~is_noise]
    keep_mask = np.ones(target.points_xyz.shape[0], dtype=bool)
    keep_mask[noise_indices] = False
    denoised_points = target.points_xyz[keep_mask]

    # 10-11. Save arrays.
    np.save(output_dir / "noise_indices.npy", noise_indices)
    np.save(output_dir / "normal_candidate_indices.npy", normal_candidate_indices)
    np.save(output_dir / "denoised_points.npy", denoised_points)

    # 12. Save debug point clouds.
    save_debug_clouds(
        output_dir=output_dir,
        points_xyz=target.points_xyz,
        candidate_indices=candidate_indices,
        noise_indices=noise_indices,
        normal_candidate_indices=normal_candidate_indices,
        denoised_points=denoised_points,
        save_noise_points=bool(out_cfg["save_noise_points"]),
        save_denoised_cloud=bool(out_cfg["save_denoised_cloud"]),
        save_debug_cloud=bool(out_cfg["save_debug_cloud"]),
    )

    # 13. Diagnostics.
    num_target = target.points_xyz.shape[0]
    num_candidates = int(candidate_indices.shape[0])
    num_noise = int(noise_indices.shape[0])
    num_kept = int(normal_candidate_indices.shape[0])
    noise_ratio_cand = (num_noise / num_candidates) if num_candidates else 0.0
    noise_ratio_all = (num_noise / num_target) if num_target else 0.0

    typer.echo("Phase 4 multi-frame noise verification")
    typer.echo(f"frame: {frame_name}")
    typer.echo("")
    typer.echo(f"target points: {num_target}")
    typer.echo(f"candidate points: {num_candidates}")
    typer.echo("")
    typer.echo("frame selection:")
    typer.echo(f"skip nearest frames: {fs['skip_nearest_frames']}")
    typer.echo(f"reference frames: {len(selection.reference_frame_ids)}")
    typer.echo(f"min reference distance: {fs.get('min_reference_distance_m', 0.0)} m")
    typer.echo(f"max reference distance: {fs['max_reference_distance_m']} m")
    typer.echo(f"reference frame ids: {selection.reference_frame_ids}")
    typer.echo("")
    typer.echo(f"method: {method}")
    if method == "visibility":
        vc = cfg["visibility_check"]
        typer.echo(f"margin: {vc['margin_m']} m")
        typer.echo(f"blocked ratio threshold: {vc['blocked_ratio_threshold']}")
        typer.echo(f"min observed frames: {vc['min_observed_frames']}")
        typer.echo(f"pixel window: {vc['pixel_window']}")
    else:
        typer.echo(f"support radius: {sc['support_radius_m']} m")
        typer.echo(f"min support points: {sc['min_support_points']}")
        typer.echo(f"reference points before downsample: {result.reference.num_before_downsample}")
        typer.echo(f"reference points after downsample: {result.reference.num_after_downsample}")
    typer.echo("")
    if smooth_result is not None:
        rs = cfg["region_smooth"]
        typer.echo("region smoothing:")
        typer.echo(f"t_low / t_high: {rs['t_low']} / {rs['t_high']}")
        typer.echo(f"depth delta: {rs['depth_delta_m']} m")
        typer.echo(f"components: {smooth_result.num_components}")
        typer.echo(
            f"forced noise / keep components: "
            f"{smooth_result.num_forced_noise} / {smooth_result.num_forced_keep}"
        )
        typer.echo(
            f"points flipped to noise / keep: "
            f"{smooth_result.num_flipped_to_noise} / {smooth_result.num_flipped_to_keep}"
        )
        typer.echo("")
    typer.echo("candidate verification:")
    typer.echo(f"kept candidates: {num_kept}")
    typer.echo(f"noise candidates: {num_noise}")
    typer.echo(f"noise ratio among candidates: {100.0 * noise_ratio_cand:.2f}%")
    typer.echo(f"noise ratio among all points: {100.0 * noise_ratio_all:.2f}%")
    typer.echo("")
    typer.echo("saved:")
    for name in (
        "noise_indices.npy",
        "normal_candidate_indices.npy",
        "denoised_points.npy",
        "reference_frames.txt",
        "noise_points.ply",
        "denoised.ply",
        "debug_colored.ply",
    ):
        typer.echo(str(output_dir / name))


if __name__ == "__main__":
    app()
