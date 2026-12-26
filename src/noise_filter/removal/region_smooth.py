"""Region-level smoothing of phase 4 point verdicts (accuracy plan option 4).

Reflection noise is spatially coherent on the range image, while point-level
verdicts are near-random inside a coherent region. Connected-component label
the phase 3 candidate mask, aggregate the point verdicts per component, and
flip minorities to the majority side:

  fraction_noise >= t_high  -> remove ALL points of the component
  fraction_noise <= t_low   -> keep ALL points of the component
  otherwise                 -> keep point-level verdicts

Components are optionally split across depth discontinuities so a real glass
frame does not merge with the artifact blob behind it. Candidate points that
have no range-image pixel (e.g. non-first returns added by the multi-return
union) keep their point-level verdict.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

# Half of the 8-neighborhood; the graph is symmetric so each edge is added once.
_NEIGHBOR_OFFSETS = ((-1, -1), (-1, 0), (-1, 1), (0, -1))


@dataclass
class RegionSmoothResult:
    is_noise: np.ndarray            # [C] smoothed verdict per candidate
    component_ids: np.ndarray       # [C] component id per candidate, -1 = no pixel
    num_components: int
    num_forced_noise: int           # components with fraction >= t_high
    num_forced_keep: int            # components with fraction <= t_low
    num_flipped_to_noise: int       # candidate points flipped keep -> noise
    num_flipped_to_keep: int        # candidate points flipped noise -> keep


def _label_candidate_pixels(
    candidate_mask: np.ndarray,
    depth: np.ndarray,
    depth_delta_m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Connected components of the candidate mask (8-connectivity).

    When depth_delta_m > 0, neighboring pixels connect only if their depth
    difference is within the delta, splitting components across depth jumps.
    Returns (ys, xs, component_id_per_pixel, num_components).
    """
    H, W = candidate_mask.shape
    ys, xs = np.nonzero(candidate_mask)
    n = ys.size
    if n == 0:
        return ys, xs, np.empty(0, dtype=np.int64), 0

    pixel_id = -np.ones((H, W), dtype=np.int64)
    pixel_id[ys, xs] = np.arange(n)

    edges_a: list[np.ndarray] = []
    edges_b: list[np.ndarray] = []
    for dy, dx in _NEIGHBOR_OFFSETS:
        y2 = ys + dy
        x2 = xs + dx
        inside = (y2 >= 0) & (y2 < H) & (x2 >= 0) & (x2 < W)
        a = np.arange(n)[inside]
        b = pixel_id[y2[inside], x2[inside]]
        connected = b >= 0
        a, b = a[connected], b[connected]
        if depth_delta_m > 0:
            close = np.abs(depth[ys[a], xs[a]] - depth[ys[b], xs[b]]) <= depth_delta_m
            a, b = a[close], b[close]
        edges_a.append(a)
        edges_b.append(b)

    row = np.concatenate(edges_a)
    col = np.concatenate(edges_b)
    graph = coo_matrix((np.ones(row.size, dtype=np.int8), (row, col)), shape=(n, n))
    num_components, labels = connected_components(graph, directed=False)
    return ys, xs, labels.astype(np.int64), num_components


def smooth_by_region(
    candidate_indices: np.ndarray,
    is_noise: np.ndarray,
    candidate_mask: np.ndarray,
    index_image: np.ndarray,
    depth: np.ndarray,
    t_low: float,
    t_high: float,
    depth_delta_m: float,
) -> RegionSmoothResult:
    """Apply region-level majority vote on top of point-level verdicts.

    candidate_indices: [C] point indices of phase 3 candidates.
    is_noise: [C] point-level verdict from the phase 4 method.
    candidate_mask / index_image / depth: [H, W] phase 3 mask and phase 2 images.
    """
    candidate_indices = np.asarray(candidate_indices, dtype=np.int64).reshape(-1)
    is_noise = np.asarray(is_noise, dtype=bool).reshape(-1)
    if candidate_indices.shape != is_noise.shape:
        raise ValueError("candidate_indices and is_noise must have the same length")

    ys, xs, pixel_component, num_components = _label_candidate_pixels(
        candidate_mask, depth, depth_delta_m
    )

    # Map candidate points to their component via the range-image index.
    num_points = int(index_image.max()) + 1 if index_image.size else 0
    num_points = max(num_points, int(candidate_indices.max()) + 1 if candidate_indices.size else 0)
    point_component = -np.ones(num_points, dtype=np.int64)
    pixel_points = index_image[ys, xs]
    on_image = pixel_points >= 0
    point_component[pixel_points[on_image]] = pixel_component[on_image]
    component_ids = point_component[candidate_indices]

    smoothed = is_noise.copy()
    num_forced_noise = 0
    num_forced_keep = 0
    if num_components > 0:
        has_component = component_ids >= 0
        comp = component_ids[has_component]
        sizes = np.bincount(comp, minlength=num_components)
        flagged = np.bincount(comp, weights=is_noise[has_component], minlength=num_components)
        with np.errstate(invalid="ignore"):
            fraction = np.where(sizes > 0, flagged / np.maximum(sizes, 1), 0.0)

        force_noise = (fraction >= t_high) & (sizes > 0)
        force_keep = (fraction <= t_low) & (sizes > 0)
        num_forced_noise = int(force_noise.sum())
        num_forced_keep = int(force_keep.sum())

        smoothed[has_component] = np.where(
            force_noise[comp], True, np.where(force_keep[comp], False, is_noise[has_component])
        )

    return RegionSmoothResult(
        is_noise=smoothed,
        component_ids=component_ids,
        num_components=num_components,
        num_forced_noise=num_forced_noise,
        num_forced_keep=num_forced_keep,
        num_flipped_to_noise=int((smoothed & ~is_noise).sum()),
        num_flipped_to_keep=int((~smoothed & is_noise).sum()),
    )
