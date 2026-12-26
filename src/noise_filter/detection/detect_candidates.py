from __future__ import annotations

from pathlib import Path

import numpy as np
import typer
import yaml

from noise_filter.config import multi_return_enabled
from noise_filter.data.labels import REFLECTION_NOISE_LABEL
from noise_filter.data.load_frame import load_frame
from noise_filter.detection.debug import evaluate_candidates_vs_labels, save_candidate_debug_images
from noise_filter.detection.postprocess import clean_candidate_mask, recompute_candidate_indices
from noise_filter.detection.variance_detector import detect_candidates_by_variance

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = Path(__file__).with_name("window_param.yaml")
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "output" / "candidates"

app = typer.Typer(add_completion=False)


def _validate_channel(name: str, ch: dict) -> None:
    mode = ch.get("mode", "percentile")
    if mode == "percentile":
        if "percentile" not in ch:
            raise ValueError(f"threshold.{name} mode 'percentile' needs a 'percentile' value")
    elif mode == "absolute":
        if "variance" not in ch:
            raise ValueError(f"threshold.{name} mode 'absolute' needs a 'variance' value")
    else:
        raise NotImplementedError(f"threshold.{name} mode '{mode}' not implemented")


def _load_config(config_path: Path) -> dict:
    with config_path.open() as f:
        cfg = yaml.safe_load(f)
    thr = cfg["threshold"]
    for name in ("depth", "intensity"):
        if name not in thr:
            raise ValueError(f"threshold.{name} section missing in {config_path}")
        _validate_channel(name, thr[name])
    return cfg


def _load_range_image(range_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    depth = np.load(range_dir / "depth.npy")
    intensity = np.load(range_dir / "intensity.npy")
    index = np.load(range_dir / "index.npy")
    valid_mask = np.load(range_dir / "valid_mask.npy")
    return depth, intensity, index, valid_mask


@app.command()
def main(
    range_dir: Path = typer.Option(..., "--range-dir", "-r", help="Phase 2 range image dir."),
    config: Path = typer.Option(DEFAULT_CONFIG, "--config", "-c", help="Path to window_param.yaml."),
    output_root: Path = typer.Option(DEFAULT_OUTPUT_ROOT, "--output-root", "-o", help="Root output dir."),
    data_root: Path | None = typer.Option(None, "--data-root", help="Override dataset root (for 2nd-return lookup)."),
) -> None:
    cfg = _load_config(config)
    win = cfg["window"]
    thr = cfg["threshold"]
    post = cfg["postprocess"]

    depth, intensity, index, valid_mask = _load_range_image(range_dir)
    H, W = depth.shape
    frame_name = range_dir.name

    depth_thr = thr["depth"]
    intensity_thr = thr["intensity"]
    depth_mode = depth_thr.get("mode", "percentile")
    intensity_mode = intensity_thr.get("mode", "percentile")
    detection = detect_candidates_by_variance(
        depth=depth,
        intensity=intensity,
        index=index,
        valid_mask=valid_mask,
        window_h=int(win["height"]),
        window_w=int(win["width"]),
        stride_h=int(win["stride_h"]),
        stride_w=int(win["stride_w"]),
        min_valid_pixels=int(win["min_valid_pixels"]),
        depth_mode=depth_mode,
        intensity_mode=intensity_mode,
        depth_percentile=float(depth_thr.get("percentile", 95.0)),
        intensity_percentile=float(intensity_thr.get("percentile", 95.0)),
        depth_variance_threshold=depth_thr.get("variance"),
        intensity_variance_threshold=intensity_thr.get("variance"),
    )

    cleaned_mask = clean_candidate_mask(
        candidate_mask=detection.candidate_mask,
        valid_mask=valid_mask,
        restrict_to_valid=bool(post["restrict_to_valid"]),
        morph_close=bool(post["morph_close"]),
        morph_kernel_size=int(post["morph_kernel_size"]),
        min_component_pixels=int(post["min_component_pixels"]),
    )
    detection.candidate_mask = cleaned_mask
    detection.candidate_indices = recompute_candidate_indices(cleaned_mask, index)

    # Load the source frame (GT labels for scoring, plus 2nd-return union below).
    # Use the active multi_return setting so frame point indices line up with the
    # candidate index space.
    sensor, frame_id_str = frame_name.rsplit("_", 1)
    load_kwargs = {} if data_root is None else {"data_root": data_root}
    frame = load_frame(sensor=sensor, frame_id=int(frame_id_str), **load_kwargs)

    # Multi-return (global pipeline switch): add all non-first returns. Reflection
    # noise is collinear with the real 1st return, so it never survives the
    # single-channel range image. These point indices are absent from the pixel
    # mask; union them into the candidate indices directly (mask/debug images stay
    # range-image-only). When the switch is off, load_frame yields first-return
    # only, so the candidate index space matches the rest of the pipeline.
    num_second_return = 0
    if multi_return_enabled():
        second_return_idx = np.flatnonzero(frame.return_id > 1).astype(np.int64)
        num_second_return = int(second_return_idx.size)
        detection.candidate_indices = np.union1d(detection.candidate_indices, second_return_idx)

    out_dir = Path(output_root) / frame_name
    out_dir.mkdir(parents=True, exist_ok=True)

    np.save(out_dir / "candidate_mask.npy", detection.candidate_mask)
    np.save(out_dir / "candidate_indices.npy", detection.candidate_indices)
    np.save(out_dir / "depth_variance.npy", detection.depth_variance)
    np.save(out_dir / "intensity_variance.npy", detection.intensity_variance)

    save_candidate_debug_images(
        depth=depth,
        valid_mask=valid_mask,
        candidate_mask=detection.candidate_mask,
        depth_variance=detection.depth_variance,
        intensity_variance=detection.intensity_variance,
        output_dir=out_dir,
    )

    diag = detection.diagnostics
    num_candidate_pixels = detection.num_candidate_pixels()
    num_candidate_points = detection.num_candidate_points()
    num_valid_points = int((index >= 0).sum())
    candidate_point_ratio = num_candidate_points / num_valid_points if num_valid_points else 0.0

    typer.echo("Phase 3 candidate detection")
    typer.echo(f"frame: {frame_name}")
    typer.echo(f"range image: {H} x {W}")
    typer.echo("")
    typer.echo(f"window: {detection.window_h} x {detection.window_w}")
    typer.echo(f"stride: {detection.stride_h} x {detection.stride_w}")
    typer.echo(f"min_valid_pixels: {win['min_valid_pixels']}")
    typer.echo("")
    typer.echo(f"valid pixels: {diag['num_valid_pixels']}")
    typer.echo(f"valid ratio: {diag['valid_ratio']:.4f}")
    typer.echo("")
    typer.echo(f"valid windows: {diag['num_valid_windows']}")
    depth_label = f"p{depth_thr['percentile']}" if depth_mode == "percentile" else "absolute"
    intensity_label = f"p{intensity_thr['percentile']}" if intensity_mode == "percentile" else "absolute"
    typer.echo(f"depth variance threshold ({depth_label}): {detection.depth_threshold:.4f}")
    typer.echo(f"intensity variance threshold ({intensity_label}): {detection.intensity_threshold:.4f}")
    typer.echo("")
    typer.echo(f"candidate pixels: {num_candidate_pixels}")
    typer.echo(f"second-return points added: {num_second_return}")
    typer.echo(f"candidate point indices: {num_candidate_points}")
    typer.echo(f"candidate point ratio: {100.0 * candidate_point_ratio:.2f}%")
    typer.echo("")

    # GT-label scoring of the candidate set (recall gate view).
    lm = evaluate_candidates_vs_labels(
        candidate_indices=detection.candidate_indices,
        labels=frame.label,
        noise_labels=(REFLECTION_NOISE_LABEL,),
    )
    typer.echo(f"--- candidate vs GT labels (noise={lm['noise_labels']}) ---")
    if not lm["labels_available"]:
        typer.echo("no per-point labels in this frame; skipping label metrics")
    else:
        typer.echo(
            f"candidate composition: noise={lm['candidate_noise']} "
            f"({100.0 * lm['pct_candidate_noise']:.2f}%)  "
            f"normal/other={lm['candidate_normal']} "
            f"({100.0 * lm['pct_candidate_normal']:.2f}%)"
        )
        typer.echo(f"  by label: {lm['candidate_composition']}")
        typer.echo(
            f"recall (noise caught): {lm['candidate_noise']}/{lm['total_noise']} "
            f"= {100.0 * lm['recall']:.2f}%"
        )
        typer.echo(f"missed noise (should be noise, not candidate): {lm['missed_noise']}")
        typer.echo(f"  by label: {lm['missed_composition']}")
    typer.echo("")
    typer.echo("saved:")
    for name in (
        "candidate_mask.npy",
        "candidate_indices.npy",
        "depth_variance.npy",
        "intensity_variance.npy",
        "candidate_mask.png",
        "candidate_overlay.png",
        "depth_variance.png",
        "intensity_variance.png",
    ):
        typer.echo(str(out_dir / name))


if __name__ == "__main__":
    app()
