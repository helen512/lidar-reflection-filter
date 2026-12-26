from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from noise_filter.data.load_frame import PointCloudFrame
from noise_filter.projection.spherical_projection import spherical_project


@dataclass
class VisibilityResult:
    candidate_indices: np.ndarray   # [C] indices into target points
    support_votes: np.ndarray       # [C] frames seeing a surface at the candidate range
    through_votes: np.ndarray       # [C] frames whose laser passed through the candidate
    blocked_votes: np.ndarray       # [C] frames seeing a nearer surface along the ray
    observed_frames: np.ndarray     # [C] support + through + blocked
    is_noise: np.ndarray            # [C] bool
    vote_matrix: np.ndarray         # [R, C] int8: 0 abstain, 1 support, 2 through, 3 blocked


def _beam_pitch_table(frame: PointCloudFrame, H: int) -> np.ndarray:
    """Mean pitch (rad) per native ring, NaN for rings absent in this frame."""
    pts = frame.points_xyz.astype(np.float64)
    depth = np.linalg.norm(pts, axis=1)
    ok = depth > 0
    pitch = np.arcsin(np.clip(pts[ok, 2] / depth[ok], -1.0, 1.0))
    ring = frame.ring[ok].astype(np.int64)

    table = np.full(H, np.nan)
    counts = np.bincount(ring, minlength=H).astype(np.float64)
    sums = np.bincount(ring, weights=pitch, minlength=H)
    valid = counts > 0
    table[valid] = sums[valid] / counts[valid]
    return table


def _pitch_to_row(pitch: np.ndarray, beam_pitch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Map candidate pitch to the nearest native beam row.

    Returns (row, ok) where ok is False when the pitch falls farther from every
    beam than the local beam spacing allows (outside the scan pattern).
    """
    known = np.flatnonzero(~np.isnan(beam_pitch))
    pitches = beam_pitch[known]
    order = np.argsort(pitches)
    sorted_pitch = pitches[order]
    sorted_rows = known[order]

    pos = np.searchsorted(sorted_pitch, pitch)
    lo = np.clip(pos - 1, 0, len(sorted_pitch) - 1)
    hi = np.clip(pos, 0, len(sorted_pitch) - 1)
    d_lo = np.abs(pitch - sorted_pitch[lo])
    d_hi = np.abs(pitch - sorted_pitch[hi])
    nearest = np.where(d_lo <= d_hi, lo, hi)
    dist = np.minimum(d_lo, d_hi)

    # Tolerance: 0.75x the local gap between adjacent beams (min 0.2 deg).
    gaps = np.diff(sorted_pitch)
    gap_lo = gaps[np.clip(nearest - 1, 0, len(gaps) - 1)]
    gap_hi = gaps[np.clip(nearest, 0, len(gaps) - 1)]
    tol = np.maximum(0.75 * np.maximum(gap_lo, gap_hi), np.deg2rad(0.2))
    ok = dist <= tol
    return sorted_rows[nearest], ok


def classify_candidates_visibility(
    target_frame: PointCloudFrame,
    candidate_indices: np.ndarray,
    reference_frames: list[PointCloudFrame],
    H: int,
    W: int,
    yaw_start_deg: float,
    fov_up_deg: float,
    fov_down_deg: float,
    margin_m: float,
    blocked_ratio_threshold: float,
    min_observed_frames: int,
    pixel_window: int = 0,
) -> VisibilityResult:
    """Free-space raycast check: use each reference frame as a depth sensor.

    Each reference frame casts one vote per candidate by comparing the
    candidate's range (as seen from the reference) against the reference's own
    range image at that direction:
      support -- a nearby pixel holds a return within ``margin_m`` of the
                 candidate range (surface observed there),
      through -- all nearby returns are farther by more than ``margin_m``
                 (the laser passed through the candidate position),
      blocked -- all nearby returns are nearer by more than ``margin_m``
                 (a solid surface stands in front of the candidate position),
      abstain -- no usable pixel (empty / outside the scan pattern).

    Specular virtual points are stationary in world coordinates, so nearby
    frames reproduce the same artifact and *support* it — absolute support
    counts cannot separate noise from real surfaces. What does separate them
    (measured on hesai_000001) is the blocked fraction: artifacts sit behind
    the reflecting surface, so references looking from other positions hit
    that surface first. A candidate is noise when

        blocked / (support + through + blocked) >= blocked_ratio_threshold
        and (support + through + blocked) >= min_observed_frames.
    """
    candidate_indices = np.asarray(candidate_indices, dtype=np.int64).reshape(-1)
    C = candidate_indices.shape[0]
    cand_lidar = target_frame.points_xyz[candidate_indices].astype(np.float64)
    rot_t = target_frame.pose[:3, :3]
    cand_world = cand_lidar @ rot_t.T + target_frame.pose[:3, 3]

    support = np.zeros(C, dtype=np.int32)
    through = np.zeros(C, dtype=np.int32)
    blocked = np.zeros(C, dtype=np.int32)
    vote_rows: list[np.ndarray] = []
    offsets = range(-pixel_window, pixel_window + 1)

    for ref in reference_frames:
        img, _ = spherical_project(
            points_xyz=ref.points_xyz,
            intensity=ref.intensity,
            H=H,
            W=W,
            fov_up_deg=fov_up_deg,
            fov_down_deg=fov_down_deg,
            yaw_start_deg=yaw_start_deg,
            rows=ref.ring,
        )
        beam_pitch = _beam_pitch_table(ref, H)

        # Candidates in the reference sensor frame.
        rot_r = ref.pose[:3, :3]
        p = (cand_world - ref.pose[:3, 3]) @ rot_r
        r_cand = np.linalg.norm(p, axis=1)
        in_range = r_cand > 1e-6
        safe_r = np.where(in_range, r_cand, 1.0)

        yaw = np.arctan2(p[:, 1], p[:, 0])
        pitch = np.arcsin(np.clip(p[:, 2] / safe_r, -1.0, 1.0))
        col = np.floor(
            ((yaw - np.deg2rad(yaw_start_deg)) % (2.0 * np.pi)) / (2.0 * np.pi) * W
        ).astype(np.int64)
        row, row_ok = _pitch_to_row(pitch, beam_pitch)
        usable = in_range & row_ok

        has_support = np.zeros(C, dtype=bool)
        has_through = np.zeros(C, dtype=bool)
        has_blocked = np.zeros(C, dtype=bool)
        for dr in offsets:
            r_idx = row + dr
            r_valid = usable & (r_idx >= 0) & (r_idx < H)
            r_safe = np.clip(r_idx, 0, H - 1)
            for dc in offsets:
                c_idx = (col + dc) % W  # cylinder wraps
                pix_valid = r_valid & img.valid_mask[r_safe, c_idx]
                r_ref = img.depth[r_safe, c_idx].astype(np.float64)
                has_support |= pix_valid & (np.abs(r_ref - r_cand) <= margin_m)
                has_through |= pix_valid & (r_ref > r_cand + margin_m)
                has_blocked |= pix_valid & (r_ref < r_cand - margin_m)

        frame_votes = np.zeros(C, dtype=np.int8)
        frame_votes[has_support] = 1
        frame_votes[~has_support & has_through] = 2
        frame_votes[~has_support & ~has_through & has_blocked] = 3
        vote_rows.append(frame_votes)

        support += has_support
        through += (~has_support & has_through)
        blocked += (~has_support & ~has_through & has_blocked)

    observed = support + through + blocked
    ratio = blocked / np.maximum(observed, 1)
    is_noise = (ratio >= blocked_ratio_threshold) & (observed >= min_observed_frames)

    return VisibilityResult(
        candidate_indices=candidate_indices,
        support_votes=support,
        through_votes=through,
        blocked_votes=blocked,
        observed_frames=observed,
        is_noise=is_noise,
        vote_matrix=(
            np.stack(vote_rows) if vote_rows else np.zeros((0, C), dtype=np.int8)
        ),
    )
