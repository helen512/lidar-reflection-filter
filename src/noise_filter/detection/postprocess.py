import cv2
import numpy as np


def clean_candidate_mask(
    candidate_mask: np.ndarray,
    valid_mask: np.ndarray,
    restrict_to_valid: bool = True,
    morph_close: bool = True,
    morph_kernel_size: int = 3,
    min_component_pixels: int = 20,
) -> np.ndarray:
    mask = candidate_mask.astype(np.uint8)

    if morph_close and morph_kernel_size > 1:
        kernel = np.ones((morph_kernel_size, morph_kernel_size), dtype=np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)

    cleaned = np.zeros_like(mask, dtype=bool)

    for label_id in range(1, num_labels):
        area = stats[label_id, cv2.CC_STAT_AREA]
        if area >= min_component_pixels:
            cleaned[labels == label_id] = True

    if restrict_to_valid:
        cleaned &= valid_mask

    return cleaned


def recompute_candidate_indices(
    candidate_mask: np.ndarray,
    index: np.ndarray,
) -> np.ndarray:
    indices = index[candidate_mask]
    indices = indices[indices >= 0]
    return np.unique(indices).astype(np.int64)
