import numpy as np
from .candidate import CandidateDetection


def compute_window_variances(
    depth: np.ndarray,
    intensity: np.ndarray,
    valid_mask: np.ndarray,
    window_h: int,
    window_w: int,
    stride_h: int,
    stride_w: int,
    min_valid_pixels: int,
):
    H, W = depth.shape

    depth_variance = np.zeros((H, W), dtype=np.float32)
    intensity_variance = np.zeros((H, W), dtype=np.float32)

    window_records = []

    for r in range(0, H - window_h + 1, stride_h):
        for c in range(0, W - window_w + 1, stride_w):
            valid = valid_mask[r:r + window_h, c:c + window_w]

            if int(valid.sum()) < min_valid_pixels:
                continue

            d_vals = depth[r:r + window_h, c:c + window_w][valid]
            i_vals = intensity[r:r + window_h, c:c + window_w][valid]

            d_var = float(np.var(d_vals, ddof=1)) if d_vals.size > 1 else 0.0
            i_var = float(np.var(i_vals, ddof=1)) if i_vals.size > 1 else 0.0

            depth_variance[r:r + window_h, c:c + window_w] = np.maximum(
                depth_variance[r:r + window_h, c:c + window_w],
                d_var,
            )
            intensity_variance[r:r + window_h, c:c + window_w] = np.maximum(
                intensity_variance[r:r + window_h, c:c + window_w],
                i_var,
            )

            window_records.append((r, c, d_var, i_var, int(valid.sum())))

    return depth_variance, intensity_variance, window_records


def detect_candidates_by_variance(
    depth: np.ndarray,
    intensity: np.ndarray,
    index: np.ndarray,
    valid_mask: np.ndarray,
    window_h: int,
    window_w: int,
    stride_h: int,
    stride_w: int,
    min_valid_pixels: int,
    depth_mode: str = "percentile",
    intensity_mode: str = "percentile",
    depth_percentile: float = 95.0,
    intensity_percentile: float = 95.0,
    depth_variance_threshold: float | None = None,
    intensity_variance_threshold: float | None = None,
) -> CandidateDetection:
    """Detect high-variance candidate windows.

    The depth and intensity channels each pick their variance threshold
    independently via ``depth_mode`` / ``intensity_mode``:

    - ``"percentile"``: the threshold is the given percentile of *this* frame's
      per-window variance distribution. Always flags a fixed fraction of
      windows regardless of how many real artifacts the frame contains.
    - ``"absolute"``: the threshold is a fixed variance value shared across
      frames. A clean scan whose windows all fall below it yields few/no
      candidates on that channel; a scan full of reflection artifacts yields
      many, so the candidate count scales with each scan's artifact content.
    """
    depth_variance, intensity_variance, records = compute_window_variances(
        depth=depth,
        intensity=intensity,
        valid_mask=valid_mask,
        window_h=window_h,
        window_w=window_w,
        stride_h=stride_h,
        stride_w=stride_w,
        min_valid_pixels=min_valid_pixels,
    )

    if not records:
        raise ValueError("No valid windows found. Check projection or min_valid_pixels.")

    depth_vars = np.array([x[2] for x in records], dtype=np.float32)
    intensity_vars = np.array([x[3] for x in records], dtype=np.float32)

    def _resolve(channel, mode, vars_, percentile, absolute):
        if mode == "percentile":
            return float(np.percentile(vars_, percentile))
        if mode == "absolute":
            if absolute is None:
                raise ValueError(f"{channel} mode='absolute' requires a variance threshold.")
            return float(absolute)
        raise ValueError(f"Unknown {channel} threshold mode '{mode}'")

    depth_threshold = _resolve(
        "depth", depth_mode, depth_vars, depth_percentile, depth_variance_threshold
    )
    intensity_threshold = _resolve(
        "intensity", intensity_mode, intensity_vars, intensity_percentile,
        intensity_variance_threshold,
    )

    candidate_mask = np.zeros_like(valid_mask, dtype=bool)

    for r, c, d_var, i_var, valid_count in records:
        if d_var > depth_threshold or i_var > intensity_threshold:
            candidate_mask[r:r + window_h, c:c + window_w] = True

    candidate_mask &= valid_mask

    candidate_indices = index[candidate_mask]
    candidate_indices = candidate_indices[candidate_indices >= 0]
    candidate_indices = np.unique(candidate_indices).astype(np.int64)

    diagnostics = {
        "num_valid_pixels": int(valid_mask.sum()),
        "valid_ratio": float(valid_mask.mean()),
        "num_valid_windows": len(records),
        "depth_mode": depth_mode,
        "intensity_mode": intensity_mode,
        "depth_threshold": depth_threshold,
        "intensity_threshold": intensity_threshold,
    }

    return CandidateDetection(
        candidate_mask=candidate_mask,
        candidate_indices=candidate_indices,
        depth_variance=depth_variance,
        intensity_variance=intensity_variance,
        depth_threshold=depth_threshold,
        intensity_threshold=intensity_threshold,
        window_h=window_h,
        window_w=window_w,
        stride_h=stride_h,
        stride_w=stride_w,
        diagnostics=diagnostics,
    )