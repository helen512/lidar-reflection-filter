from collections.abc import Iterable
from pathlib import Path

import cv2
import numpy as np

from noise_filter.data.labels import LABEL_NAMES, REFLECTION_NOISE_LABEL
from noise_filter.projection.debug import normalize_to_uint8


def evaluate_candidates_vs_labels(
    candidate_indices: np.ndarray,
    labels: np.ndarray,
    noise_labels: Iterable[int] = (REFLECTION_NOISE_LABEL,),
) -> dict:
    """Score candidate point set against per-point GT labels.

    Treats candidate detection as a recall gate: every point in
    ``candidate_indices`` is a proposed-noise point, judged against ``labels``
    (per-point GT, aligned to the same point-index space as the candidates).

    Returns a dict with:
      - ``num_candidates`` / ``total_noise`` / ``total_points``
      - ``candidate_noise`` / ``candidate_normal`` and their percentages
        (purity = candidate_noise / num_candidates)
      - ``recall`` = candidate_noise / total_noise (the headline candidate KPI)
      - ``missed_noise`` = noise points NOT in candidates (false negatives)
      - ``candidate_composition`` / ``missed_composition``: per-label-name counts
        of the candidate set and of the missed-noise set
    """
    labels = np.asarray(labels).astype(np.int64).reshape(-1)
    n = labels.shape[0]
    noise_labels = list(noise_labels)

    cand = np.zeros(n, dtype=bool)
    cand[np.asarray(candidate_indices, dtype=np.int64)] = True
    is_noise = np.isin(labels, noise_labels)

    num_cand = int(cand.sum())
    total_noise = int(is_noise.sum())
    cand_noise = int((cand & is_noise).sum())
    cand_normal = num_cand - cand_noise
    missed = int((~cand & is_noise).sum())

    def _composition(mask: np.ndarray) -> dict[str, int]:
        sel = labels[mask]
        comp = {name: int((sel == lid).sum()) for lid, name in LABEL_NAMES.items()}
        unknown = int(sel.shape[0] - sum(comp.values()))
        if unknown:
            comp["unknown"] = unknown
        return comp

    return {
        "labels_available": bool((labels >= 0).any()),
        "noise_labels": noise_labels,
        "total_points": n,
        "total_noise": total_noise,
        "num_candidates": num_cand,
        "candidate_noise": cand_noise,
        "candidate_normal": cand_normal,
        "pct_candidate_noise": (cand_noise / num_cand) if num_cand else 0.0,
        "pct_candidate_normal": (cand_normal / num_cand) if num_cand else 0.0,
        "recall": (cand_noise / total_noise) if total_noise else 0.0,
        "missed_noise": missed,
        "candidate_composition": _composition(cand),
        "missed_composition": _composition(~cand & is_noise),
    }


def save_variance_image(
    variance: np.ndarray,
    valid_mask: np.ndarray,
    path: Path,
) -> None:
    var_u8 = normalize_to_uint8(variance, valid_mask)
    var_color = cv2.applyColorMap(var_u8, cv2.COLORMAP_TURBO)
    var_color[~valid_mask] = 0
    cv2.imwrite(str(path), var_color)


def save_candidate_debug_images(
    depth: np.ndarray,
    valid_mask: np.ndarray,
    candidate_mask: np.ndarray,
    depth_variance: np.ndarray,
    intensity_variance: np.ndarray,
    output_dir: str | Path,
    overlay_alpha: float = 0.5,
) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    save_variance_image(depth_variance, valid_mask, output_dir / "depth_variance.png")
    save_variance_image(intensity_variance, valid_mask, output_dir / "intensity_variance.png")

    cv2.imwrite(
        str(output_dir / "candidate_mask.png"),
        candidate_mask.astype(np.uint8) * 255,
    )

    depth_u8 = normalize_to_uint8(depth, valid_mask)
    overlay = cv2.cvtColor(depth_u8, cv2.COLOR_GRAY2BGR)
    green = np.zeros_like(overlay)
    green[:, :, 1] = 255
    blended = cv2.addWeighted(overlay, 1.0 - overlay_alpha, green, overlay_alpha, 0.0)
    overlay[candidate_mask] = blended[candidate_mask]
    cv2.imwrite(str(output_dir / "candidate_overlay.png"), overlay)
