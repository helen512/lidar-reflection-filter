"""Plot per-frame precision / recall / fp_rate_on_normal from batch eval CSV.

Example
-------
    pixi run python scripts/plot_per_frame_metrics.py
    pixi run python scripts/plot_per_frame_metrics.py --csv output/batch_eval/per_frame_metrics.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

# Flip this to "smooth" (or pass --variant) to plot the other batch variant.
VARIANT = "nosmooth"

METRICS = ("precision", "recall", "fp_rate_on_normal")
DEFAULT_CSV = Path("output/batch_eval/per_frame_metrics.csv")


def plot_metrics(csv_path: Path, variant: str, out_path: Path | None, show: bool) -> Path:
    df = pd.read_csv(csv_path)
    subset = df[df["variant"] == variant].sort_values("frame_id")
    if subset.empty:
        available = sorted(df["variant"].dropna().unique().tolist())
        raise SystemExit(
            f"No rows for variant={variant!r} in {csv_path}. Available: {available}"
        )

    fig, ax = plt.subplots(figsize=(12, 5))
    for metric in METRICS:
        ax.plot(subset["frame_id"], subset[metric], label=metric, linewidth=1.2)

    ax.set_xlabel("frame_id")
    ax.set_ylabel("metric value")
    ax.set_title(f"Per-frame metrics ({variant})")
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()

    if out_path is None:
        out_path = csv_path.with_name(f"per_frame_metrics_{variant}.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    print(f"Wrote {out_path} ({len(subset)} frames, variant={variant})")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv",
        type=Path,
        default=DEFAULT_CSV,
        help=f"Path to per_frame_metrics.csv (default: {DEFAULT_CSV})",
    )
    parser.add_argument(
        "--variant",
        default=VARIANT,
        help=f"Which CSV variant column to plot (default: {VARIANT!r})",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output PNG path (default: sibling of CSV named per_frame_metrics_<variant>.png)",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Also open an interactive window",
    )
    args = parser.parse_args()
    plot_metrics(args.csv, args.variant, args.out, args.show)


if __name__ == "__main__":
    main()
