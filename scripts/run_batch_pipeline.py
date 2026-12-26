"""Batch-run phases 2-5 over a frame range and write per-frame evaluation CSVs.

For every frame the driver runs:

    phase 2 (project)  ->  phase 3 (detect)  ->  phase 4 (verify/remove)  ->  phase 5 (eval)

Phase 4 is run twice per frame, once without and once with ``--smooth`` (the
region-level majority vote), so both variants are evaluated against the same
candidates and the same ground truth. Ground-truth labels come from phase 5's
own loader: the SemanticKITTI ``.label`` file when the frame is listed in
``frame_map.txt``, otherwise the ``label`` property embedded in the source PLY.

Intermediate artifacts (range images, candidate masks, denoised clouds) are
written to a per-frame scratch directory that is deleted once the frame's
metrics have been collected, unless ``--keep-artifacts`` is passed.

Outputs
-------
<out-dir>/per_frame_metrics.csv   one row per (frame, variant)
<out-dir>/summary.csv             mean / std / micro-average per variant
<out-dir>/summary.md              same, human readable, plus timing

Example
-------
    pixi run python scripts/run_batch_pipeline.py \
        --start 200 --end 3531 --workers 16
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import multiprocessing as mp
import os
import shutil
import statistics
import sys
import time
import traceback
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

# Metric columns carried from metrics.json into the CSV, in order.
METRIC_FIELDS = [
    "num_points",
    "num_candidates",
    "gt_noise",
    "predicted_noise",
    "tp",
    "fp",
    "fn",
    "tn",
    "precision",
    "recall",
    "f1",
    "fp_rate_on_normal",
    "normal_points",
    "normal_removed",
]
TIMING_FIELDS = ["t_phase2_s", "t_phase3_s", "t_phase4_s", "t_eval_s", "t_frame_s"]
CSV_FIELDS = (
    ["frame_id", "variant", "timestamp", "status"]
    + METRIC_FIELDS
    + TIMING_FIELDS
    + ["error"]
)

# Columns aggregated as mean/std in the summary.
SUMMARY_FIELDS = [
    "precision",
    "recall",
    "f1",
    "fp_rate_on_normal",
    "tp",
    "fp",
    "fn",
    "tn",
    "gt_noise",
    "predicted_noise",
    "num_candidates",
    "num_points",
    "t_frame_s",
]

VARIANTS = ("nosmooth", "smooth")

# Per-worker globals, initialised once in _init_worker.
_CFG: dict = {}


# --------------------------------------------------------------------------
# worker
# --------------------------------------------------------------------------


def _init_worker(cfg: dict) -> None:
    """Import the pipeline once per worker and silence debug image writers."""
    global _CFG
    _CFG = cfg

    # Keep each worker single-threaded; parallelism comes from the process pool.
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "1")

    import noise_filter.detection.detect_candidates as p3
    import noise_filter.projection.project_frame as p2

    if not cfg["keep_artifacts"]:
        # PNG debug images are pure visualisation; skipping them saves ~1 MB and
        # a meaningful slice of the per-frame wall time over thousands of frames.
        p2.save_range_debug_images = lambda **_kwargs: None
        p3.save_candidate_debug_images = lambda **_kwargs: None


def _run_frame(frame_id: int) -> list[dict]:
    """Run phases 2-5 for one frame and return one result row per variant."""
    cfg = _CFG
    sensor = cfg["sensor"]
    frame_name = f"{sensor}_{frame_id:06d}"
    scratch = Path(cfg["scratch_root"]) / frame_name
    keep = cfg["keep_artifacts"]

    range_dir = scratch / "range_image" / frame_name
    candidate_dir = scratch / "candidates" / frame_name
    denoise_dirs = {v: scratch / f"denoised_{v}" / frame_name for v in VARIANTS}

    timings = {k: float("nan") for k in TIMING_FIELDS}
    rows: dict[str, dict] = {
        v: {
            "frame_id": frame_id,
            "variant": v,
            "timestamp": "",
            "status": "ok",
            "error": "",
            **{k: "" for k in METRIC_FIELDS},
            **timings,
        }
        for v in VARIANTS
    }

    frame_t0 = time.perf_counter()
    sink = io.StringIO()
    try:
        import numpy as np

        import noise_filter.detection.detect_candidates as p3
        import noise_filter.evaluation.run_eval as p5
        import noise_filter.projection.project_frame as p2
        import noise_filter.removal.run_filter_frame as p4

        data_root = Path(cfg["data_root"]).expanduser() if cfg["data_root"] else None

        # Phase mains are typer commands; called directly every parameter must
        # be passed explicitly, otherwise typer's OptionInfo defaults leak in.
        with redirect_stdout(sink), redirect_stderr(sink):
            t = time.perf_counter()
            p2.main(
                sensor=sensor,
                frame_id=frame_id,
                config=Path(cfg["projection_config"]),
                output_root=range_dir.parent,
                data_root=data_root,
            )
            timings["t_phase2_s"] = time.perf_counter() - t

            t = time.perf_counter()
            p3.main(
                range_dir=range_dir,
                config=Path(cfg["detection_config"]),
                output_root=candidate_dir.parent,
                data_root=data_root,
            )
            timings["t_phase3_s"] = time.perf_counter() - t

            num_candidates = int(
                np.load(candidate_dir / "candidate_indices.npy").reshape(-1).size
            )

            t = time.perf_counter()
            for variant in VARIANTS:
                p4.main(
                    frame_id=frame_id,
                    sensor=sensor,
                    candidate_dir=candidate_dir,
                    output_dir=denoise_dirs[variant],
                    config=Path(cfg["removal_config"]),
                    data_root=data_root,
                    smooth=(variant == "smooth"),
                    range_dir=range_dir,
                )
            timings["t_phase4_s"] = time.perf_counter() - t

            t = time.perf_counter()
            for variant in VARIANTS:
                p5.main(
                    frame_id=frame_id,
                    sensor=sensor,
                    prediction_dir=denoise_dirs[variant],
                    config=Path(cfg["eval_config"]),
                    output_dir=denoise_dirs[variant],
                    data_root=data_root,
                )
            timings["t_eval_s"] = time.perf_counter() - t

        for variant in VARIANTS:
            m = json.loads((denoise_dirs[variant] / "metrics.json").read_text())
            row = rows[variant]
            row["timestamp"] = m["timestamp"]
            row["num_candidates"] = num_candidates
            for key in METRIC_FIELDS:
                if key in m:
                    row[key] = m[key]
            # metrics.json has no true-negative count; everything not predicted
            # and not GT noise is a TN over the frame's point set.
            row["tn"] = m["num_points"] - m["tp"] - m["fp"] - m["fn"]

    except Exception as exc:  # noqa: BLE001 - one bad frame must not kill the run
        detail = f"{type(exc).__name__}: {exc}"
        tb = traceback.format_exc(limit=3).replace("\n", " | ")
        for row in rows.values():
            row["status"] = "failed"
            row["error"] = f"{detail} || {tb}"[:2000]
    finally:
        if not keep:
            shutil.rmtree(scratch, ignore_errors=True)

    frame_time = time.perf_counter() - frame_t0
    for variant in VARIANTS:
        rows[variant].update(timings)
        rows[variant]["t_frame_s"] = frame_time
    return [rows[v] for v in VARIANTS]


# --------------------------------------------------------------------------
# config staging
# --------------------------------------------------------------------------


def _stage_removal_config(scratch_root: Path, source: Path, keep_artifacts: bool) -> Path:
    """Copy removal.yaml, disabling PLY writes unless artifacts are kept."""
    import yaml

    cfg = yaml.safe_load(source.read_text())
    if not keep_artifacts:
        cfg.setdefault("output", {})
        cfg["output"]["save_noise_points"] = False
        cfg["output"]["save_denoised_cloud"] = False
        cfg["output"]["save_debug_cloud"] = False
    staged = scratch_root / "removal_batch.yaml"
    staged.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return staged


# --------------------------------------------------------------------------
# summary
# --------------------------------------------------------------------------


def _mean_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return float("nan"), float("nan")
    mean = statistics.fmean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return mean, std


def _summarise(rows: list[dict], wall_s: float, args: argparse.Namespace) -> tuple[list[dict], str]:
    """Build per-variant mean/std records plus a markdown report."""
    summary_rows: list[dict] = []
    md: list[str] = [
        "# Batch pipeline evaluation",
        "",
        f"- frames requested: {args.start}..{args.end} "
        f"({args.end - args.start + 1} frames)",
        f"- sensor: {args.sensor}",
        f"- workers: {args.workers}",
        f"- total wall time: {wall_s:.1f} s ({wall_s / 3600:.2f} h)",
        "",
    ]

    for variant in VARIANTS:
        vrows = [r for r in rows if r["variant"] == variant]
        ok = [r for r in vrows if r["status"] == "ok"]
        failed = len(vrows) - len(ok)

        rec: dict = {
            "variant": variant,
            "frames_total": len(vrows),
            "frames_ok": len(ok),
            "frames_failed": failed,
        }

        for field in SUMMARY_FIELDS:
            vals = [float(r[field]) for r in ok if r[field] != ""]
            vals = [v for v in vals if not math.isnan(v)]
            mean, std = _mean_std(vals)
            rec[f"{field}_mean"] = mean
            rec[f"{field}_std"] = std

        # Micro average: pool the confusion matrix across frames, so large
        # frames weigh more than the per-frame macro average above.
        tp = sum(int(r["tp"]) for r in ok)
        fp = sum(int(r["fp"]) for r in ok)
        fn = sum(int(r["fn"]) for r in ok)
        micro_p = tp / (tp + fp) if (tp + fp) else 0.0
        micro_r = tp / (tp + fn) if (tp + fn) else 0.0
        micro_f1 = (
            2 * micro_p * micro_r / (micro_p + micro_r) if (micro_p + micro_r) else 0.0
        )
        rec.update(
            {
                "tp_total": tp,
                "fp_total": fp,
                "fn_total": fn,
                "micro_precision": micro_p,
                "micro_recall": micro_r,
                "micro_f1": micro_f1,
            }
        )
        summary_rows.append(rec)

        md += [
            f"## variant: {variant}",
            "",
            f"frames ok: {len(ok)} / {len(vrows)} (failed: {failed})",
            "",
            "| metric | mean | std |",
            "|---|---:|---:|",
        ]
        for field in SUMMARY_FIELDS:
            md.append(
                f"| {field} | {rec[f'{field}_mean']:.4f} | {rec[f'{field}_std']:.4f} |"
            )
        md += [
            "",
            f"micro-average (pooled TP={tp}, FP={fp}, FN={fn}): "
            f"precision={micro_p:.4f}, recall={micro_r:.4f}, f1={micro_f1:.4f}",
            "",
        ]

    return summary_rows, "\n".join(md) + "\n"


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------


def _count_frames(sensor: str, data_root: Path | None) -> int:
    root = (data_root or Path("~/pointcloud_data")).expanduser() / sensor
    return len(list(root.glob("*.ply")))


def main() -> int:
    src = REPO_ROOT / "src" / "noise_filter"
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sensor", default="hesai")
    ap.add_argument("--start", type=int, default=None, help="First frame id (inclusive).")
    ap.add_argument("--end", type=int, default=None, help="Last frame id (inclusive).")
    ap.add_argument("--skip-head", type=int, default=200, help="Frames skipped at the start.")
    ap.add_argument("--skip-tail", type=int, default=200, help="Frames skipped at the end.")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 4))
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "output" / "batch_eval")
    ap.add_argument("--scratch-root", type=Path, default=None)
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--keep-artifacts", action="store_true")
    ap.add_argument("--projection-config", type=Path, default=src / "projection" / "projection.yaml")
    ap.add_argument("--detection-config", type=Path, default=src / "detection" / "window_param.yaml")
    ap.add_argument("--removal-config", type=Path, default=src / "removal" / "removal.yaml")
    ap.add_argument("--eval-config", type=Path, default=src / "evaluation" / "eval.yaml")
    args = ap.parse_args()

    total_frames = _count_frames(args.sensor, args.data_root)
    if args.start is None:
        args.start = args.skip_head
    if args.end is None:
        args.end = total_frames - args.skip_tail - 1
    frame_ids = list(range(args.start, args.end + 1))
    if not frame_ids:
        print("empty frame range", file=sys.stderr)
        return 1

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    scratch_root = args.scratch_root or (out_dir / "_scratch")
    scratch_root.mkdir(parents=True, exist_ok=True)

    removal_config = _stage_removal_config(
        scratch_root, args.removal_config, args.keep_artifacts
    )

    worker_cfg = {
        "sensor": args.sensor,
        "scratch_root": str(scratch_root),
        "keep_artifacts": args.keep_artifacts,
        "data_root": str(args.data_root) if args.data_root else "",
        "projection_config": str(args.projection_config),
        "detection_config": str(args.detection_config),
        "removal_config": str(removal_config),
        "eval_config": str(args.eval_config),
    }

    print(
        f"frames {args.start}..{args.end} ({len(frame_ids)} of {total_frames} total), "
        f"variants={VARIANTS}, workers={args.workers}",
        flush=True,
    )

    per_frame_csv = out_dir / "per_frame_metrics.csv"
    rows: list[dict] = []
    wall_t0 = time.perf_counter()
    done = 0

    with per_frame_csv.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        writer.writeheader()

        ctx = mp.get_context("spawn")
        with ctx.Pool(
            processes=args.workers, initializer=_init_worker, initargs=(worker_cfg,)
        ) as pool:
            for frame_rows in pool.imap_unordered(_run_frame, frame_ids, chunksize=1):
                for row in frame_rows:
                    writer.writerow(row)
                    rows.append(row)
                fh.flush()
                done += 1
                if done % 25 == 0 or done == len(frame_ids):
                    elapsed = time.perf_counter() - wall_t0
                    rate = done / elapsed
                    eta = (len(frame_ids) - done) / rate if rate else float("nan")
                    nfail = sum(
                        1 for r in rows if r["variant"] == "nosmooth" and r["status"] != "ok"
                    )
                    print(
                        f"[{done}/{len(frame_ids)}] {elapsed:.0f}s elapsed, "
                        f"{rate:.2f} frame/s, ETA {eta / 60:.1f} min, failed={nfail}",
                        flush=True,
                    )

    wall_s = time.perf_counter() - wall_t0
    rows.sort(key=lambda r: (r["frame_id"], r["variant"]))

    # Rewrite sorted so the CSV is frame-ordered rather than completion-ordered.
    with per_frame_csv.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    summary_rows, md = _summarise(rows, wall_s, args)
    summary_csv = out_dir / "summary.csv"
    with summary_csv.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    (out_dir / "summary.md").write_text(md)

    if not args.keep_artifacts:
        shutil.rmtree(scratch_root, ignore_errors=True)

    print(md)
    print(f"per-frame CSV -> {per_frame_csv}")
    print(f"summary       -> {summary_csv} / {out_dir / 'summary.md'}")
    print(f"total wall time: {wall_s:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
