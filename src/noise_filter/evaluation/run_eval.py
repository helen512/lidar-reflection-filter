"""Evaluate Phase 4 denoising against raycast ground-truth labels (Phase 5).

Compares predicted-noise point indices for a single frame against the
SemanticKITTI labels produced by ``raycast.py`` + ``pcd2kitti.py``, reporting
precision / recall / F1 and the false-positive rate on normal points.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import typer
import yaml

from noise_filter.config import multi_return_enabled
from noise_filter.data.load_frame import load_frame

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = Path(__file__).with_name("eval.yaml")
DEFAULT_PREDICTION_ROOT = REPO_ROOT / "output" / "denoised"

app = typer.Typer(add_completion=False)


def _load_config(config_path: Path) -> dict:
    with config_path.open() as f:
        return yaml.safe_load(f)


def _read_frame_map(seq_dir: Path) -> dict[str, int]:
    """Map source ply filename -> SemanticKITTI frame index."""
    fmap_path = seq_dir / "frame_map.txt"
    if not fmap_path.exists():
        raise FileNotFoundError(
            f"frame_map.txt not found in {seq_dir}; rerun pcd2kitti.py to generate it."
        )
    mapping: dict[str, int] = {}
    for line in fmap_path.read_text().splitlines():
        if not line.strip():
            continue
        idx_str, filename = line.split()
        mapping[filename] = int(idx_str)
    return mapping


def _load_gt_labels(
    seq_dir: Path,
    timestamp: str,
    frame_labels: np.ndarray,
    full_points: int,
) -> tuple[np.ndarray, str]:
    """Load per-point GT labels for one frame.

    Prefer SemanticKITTI ``.label`` files when ``frame_map.txt`` lists this
    frame. Otherwise fall back to labels embedded in the source PLY (same
    source phase 3 uses for candidate scoring).
    """
    filename = f"{timestamp}.ply"
    mapping: dict[str, int] | None = None
    fmap_path = seq_dir / "frame_map.txt"
    if fmap_path.exists():
        mapping = _read_frame_map(seq_dir)

    if mapping and filename in mapping:
        kitti_index = mapping[filename]
        label_path = seq_dir / "labels" / f"{kitti_index:06d}.label"
        gt_labels = np.fromfile(label_path, dtype=np.uint32)
        if gt_labels.shape[0] != full_points:
            raise ValueError(
                f"Label/point mismatch for {filename}: "
                f"{gt_labels.shape[0]} labels vs {full_points} points. "
                "Point ordering is not aligned between raycast and load_frame."
            )
        return gt_labels, str(label_path)

    if not (frame_labels >= 0).any():
        available = sorted(mapping)[:5] if mapping else []
        suffix = " ..." if mapping and len(mapping) > 5 else ""
        raise KeyError(
            f"Frame {filename} not in frame_map.txt "
            f"(available: {available}{suffix}) and the source PLY has no labels. "
            "Run raycast.py + pcd2kitti.py for this frame, or use labeled PLYs."
        )

    gt_labels = frame_labels.astype(np.uint32, copy=False)
    if gt_labels.shape[0] != full_points:
        raise ValueError(
            f"Embedded label/point mismatch for {filename}: "
            f"{gt_labels.shape[0]} labels vs {full_points} points."
        )
    return gt_labels, f"ply:{filename}"


def _vote_table(
    vote_matrix: np.ndarray,
    ref_ids: np.ndarray,
    fp_mask: np.ndarray,
    fn_mask: np.ndarray,
) -> list[str]:
    """Markdown table: per-reference-frame vote breakdown on FP / FN candidates."""

    def _dist(votes: np.ndarray, mask: np.ndarray) -> str:
        v = votes[mask]
        return "/".join(str(int(np.count_nonzero(v == code))) for code in (1, 2, 3, 0))

    lines = [
        "| frame_id | sup | sup->FP% | nonsup | nonsup->FN% | blk(FP)% | sup(FN)% | FP s/t/b/a | FN s/t/b/a |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r, ref_id in enumerate(ref_ids):
        votes = vote_matrix[r]
        sup = votes == 1
        nonsup = (votes == 2) | (votes == 3)
        n_sup = int(np.count_nonzero(sup))
        n_nonsup = int(np.count_nonzero(nonsup))
        sup_fp = 100.0 * np.count_nonzero(sup & fp_mask) / n_sup if n_sup else 0.0
        nonsup_fn = 100.0 * np.count_nonzero(nonsup & fn_mask) / n_nonsup if n_nonsup else 0.0

        fp_obs = int(np.count_nonzero(fp_mask & (votes != 0)))
        fn_obs = int(np.count_nonzero(fn_mask & (votes != 0)))
        blk_fp = 100.0 * np.count_nonzero(fp_mask & (votes == 3)) / fp_obs if fp_obs else 0.0
        sup_fn = 100.0 * np.count_nonzero(fn_mask & sup) / fn_obs if fn_obs else 0.0

        lines.append(
            f"| {ref_id} | {n_sup} | {sup_fp:.2f} | {n_nonsup} | {nonsup_fn:.2f} "
            f"| {blk_fp:.2f} | {sup_fn:.2f} "
            f"| {_dist(votes, fp_mask)} | {_dist(votes, fn_mask)} |"
        )
    return lines


def _write_vote_debug(
    prediction_dir: Path,
    output_dir: Path,
    pred_noise: np.ndarray,
    gt_noise: np.ndarray,
) -> Path | None:
    """Per-reference-frame vote breakdown on FP / FN candidates (phase 5 debug).

    Votes explain the raw visibility classifier, so the vote table is built on
    the *raw* (pre-smoothing) verdict when ``is_noise_raw.npy`` is available;
    final errors are then split into voter errors vs smoothing flips.
    """
    vote_path = prediction_dir / "vote_matrix.npy"
    cand_path = prediction_dir / "candidate_indices.npy"
    ref_path = prediction_dir / "reference_frame_ids.npy"
    if not (vote_path.exists() and cand_path.exists() and ref_path.exists()):
        return None

    vote_matrix = np.load(vote_path)  # [R, C] 0 abstain, 1 support, 2 through, 3 blocked
    cand = np.load(cand_path).astype(np.int64).reshape(-1)
    ref_ids = np.load(ref_path).astype(np.int64).reshape(-1)

    cand_pred = pred_noise[cand]          # final verdict (after optional smoothing)
    cand_gt = gt_noise[cand]
    fp_final = cand_pred & ~cand_gt
    fn_final = ~cand_pred & cand_gt
    fn_outside = int(np.count_nonzero(gt_noise & ~pred_noise)) - int(np.count_nonzero(fn_final))

    raw_path = prediction_dir / "is_noise_raw.npy"
    raw_pred = np.load(raw_path).astype(bool).reshape(-1) if raw_path.exists() else None
    smoothed = raw_pred is not None and bool(np.any(raw_pred != cand_pred))

    fp_raw = (raw_pred & ~cand_gt) if raw_pred is not None else fp_final
    fn_raw = (~raw_pred & cand_gt) if raw_pred is not None else fn_final

    lines = [
        "# Per-reference-frame vote debug (phase 5)",
        "",
        f"- candidates: {cand.size}",
        f"- final FP: {int(np.count_nonzero(fp_final))}, "
        f"final FN in candidates: {int(np.count_nonzero(fn_final))}, "
        f"FN outside candidates (phase 3 miss, no votes): {fn_outside}",
    ]

    if smoothed:
        fp_created = int(np.count_nonzero(fp_final & ~fp_raw))   # smoothing flipped keep -> noise on a real point
        fp_fixed = int(np.count_nonzero(fp_raw & ~fp_final))     # smoothing rescued a voter FP
        fn_created = int(np.count_nonzero(fn_final & ~fn_raw))   # smoothing flipped noise -> keep on a noise point
        fn_fixed = int(np.count_nonzero(fn_raw & ~fn_final))     # smoothing removed a voter FN
        lines += [
            "",
            "## Smoothing vs raw voter verdict",
            "",
            f"- voter (pre-smooth) FP: {int(np.count_nonzero(fp_raw))}, FN: {int(np.count_nonzero(fn_raw))}",
            f"- FP created by smoothing: {fp_created}, FP fixed by smoothing: {fp_fixed}",
            f"- FN created by smoothing: {fn_created}, FN fixed by smoothing: {fn_fixed}",
            "",
            "Vote table below uses *voter* FP/FN (pre-smoothing), so every error is",
            "fully explained by the votes shown; smoothing flips are excluded.",
        ]
    elif raw_pred is None:
        lines += [
            "",
            "_is_noise_raw.npy not found (older phase 4 output); table uses final verdict._",
        ]

    lines += [
        "",
        "## Metric definitions",
        "",
        "- `sup->FP%`: of this frame's support votes, fraction on FP points",
        "- `nonsup->FN%`: of this frame's through+blocked votes, fraction on FN points",
        "- `blk(FP)%`: of FP points this frame observed, fraction it voted blocked (blame for FP)",
        "- `sup(FN)%`: of FN points this frame observed, fraction it voted support (blame for FN)",
        "- `s/t/b/a`: support/through/blocked/abstain vote counts on FP resp. FN points",
        "",
        "## Votes per reference frame (voter errors)",
        "",
        *_vote_table(vote_matrix, ref_ids, fp_raw, fn_raw),
    ]

    out_path = output_dir / "vote_debug.md"
    out_path.write_text("\n".join(lines) + "\n")
    return out_path


@app.command()
def main(
    frame_id: int = typer.Option(..., "--frame-id", "-f", help="Target frame index (sorted)."),
    sensor: str = typer.Option("hesai", "--sensor", "-s", help="Sensor name."),
    prediction_dir: Path | None = typer.Option(
        None, "--prediction-dir", help="Phase 4 output dir. Defaults to output/denoised/<frame>."
    ),
    config: Path = typer.Option(DEFAULT_CONFIG, "--config", "-c", help="Path to eval.yaml."),
    output_dir: Path | None = typer.Option(
        None, "--output-dir", "-o", help="Where to write metrics.json. Defaults to prediction dir."
    ),
    data_root: Path | None = typer.Option(None, "--data-root", help="Override dataset root."),
) -> None:
    cfg = _load_config(config)
    gt_cfg = cfg["gt"]
    pred_cfg = cfg["prediction"]

    noise_labels = set(int(x) for x in gt_cfg["noise_labels"])
    normal_label = int(gt_cfg["normal_label"])

    frame_name = f"{sensor}_{frame_id:06d}"
    prediction_dir = prediction_dir or (DEFAULT_PREDICTION_ROOT / frame_name)
    output_dir = output_dir or prediction_dir

    load_kwargs = {} if data_root is None else {"data_root": data_root}
    multi_return = multi_return_enabled()

    # 1. Load the FULL frame (all returns) for timestamp + return alignment.
    #    The .label file is keyed to the full cloud produced by raycast.
    frame = load_frame(sensor=sensor, frame_id=frame_id, multi_return=True, **load_kwargs)
    full_points = frame.points_xyz.shape[0]

    # 2. Load ground-truth labels (SemanticKITTI .label or embedded PLY labels).
    kitti_root = Path(gt_cfg["kitti_root"]).expanduser()
    seq_dir = kitti_root / "sequences" / str(gt_cfg["sequence"])
    gt_labels, label_source = _load_gt_labels(
        seq_dir, frame.timestamp, frame.label, full_points
    )

    # When multi_return is off the pipeline operates on first-return points only,
    # so subset GT labels to return==1 (original order). Predictions index into
    # that same first-return space.
    if multi_return:
        gt_labels = gt_labels
        num_points = full_points
    else:
        first_mask = frame.return_id == 1
        gt_labels = gt_labels[first_mask]
        num_points = int(first_mask.sum())

    # 3. Load the prediction (indices of points classified as noise).
    pred_indices = np.load(prediction_dir / pred_cfg["noise_indices_file"]).astype(np.int64).reshape(-1)
    if pred_indices.size and (pred_indices.min() < 0 or pred_indices.max() >= num_points):
        raise ValueError(
            f"Predicted index out of range [0, {num_points}) for frame {frame_id}."
        )

    # 4. Build boolean masks over all points.
    gt_noise = np.isin(gt_labels, list(noise_labels))
    pred_noise = np.zeros(num_points, dtype=bool)
    pred_noise[pred_indices] = True

    tp = int(np.count_nonzero(pred_noise & gt_noise))
    fp = int(np.count_nonzero(pred_noise & ~gt_noise))
    fn = int(np.count_nonzero(~pred_noise & gt_noise))

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    # False-positive rate: normal points wrongly removed / total normal points.
    normal_mask = gt_labels == normal_label
    normal_total = int(np.count_nonzero(normal_mask))
    normal_removed = int(np.count_nonzero(pred_noise & normal_mask))
    fp_rate = normal_removed / normal_total if normal_total else 0.0

    metrics = {
        "frame_id": frame_id,
        "sensor": sensor,
        "timestamp": frame.timestamp,
        "multi_return": multi_return,
        "num_points": num_points,
        "full_points": full_points,
        "noise_labels": sorted(noise_labels),
        "gt_noise": int(np.count_nonzero(gt_noise)),
        "predicted_noise": int(pred_indices.size),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fp_rate_on_normal": fp_rate,
        "normal_points": normal_total,
        "normal_removed": normal_removed,
        "label_source": label_source,
        "prediction_dir": str(prediction_dir),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "metrics.json"
    out_path.write_text(json.dumps(metrics, indent=2))

    debug_path = _write_vote_debug(prediction_dir, output_dir, pred_noise, gt_noise)

    mode = "all-returns" if multi_return else "first-return-only"
    typer.echo(f"Frame {frame_name} (ts={frame.timestamp}, N={num_points}, mode={mode})")
    typer.echo(f"  GT source: {label_source}")
    typer.echo(f"  GT noise={metrics['gt_noise']}  predicted={metrics['predicted_noise']}")
    typer.echo(f"  TP={tp}  FP={fp}  FN={fn}")
    typer.echo(f"  precision={precision:.4f}  recall={recall:.4f}  f1={f1:.4f}")
    typer.echo(f"  FP rate on normal points={fp_rate:.4f} ({normal_removed}/{normal_total})")
    typer.echo(f"  metrics -> {out_path}")
    if debug_path is not None:
        typer.echo(f"  per-frame vote debug -> {debug_path}")
        typer.echo(debug_path.read_text())
    else:
        typer.echo(
            "  per-frame vote debug skipped (vote_matrix.npy not found; "
            "rerun phase 4 with method=visibility)"
        )


if __name__ == "__main__":
    app()
