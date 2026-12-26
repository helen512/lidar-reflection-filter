from dataclasses import dataclass, field
import numpy as np


@dataclass
class CandidateDetection:
    candidate_mask: np.ndarray          # [H, W], bool
    candidate_indices: np.ndarray       # [K], int64 original point indices

    depth_variance: np.ndarray          # [H, W], float32
    intensity_variance: np.ndarray      # [H, W], float32

    depth_threshold: float
    intensity_threshold: float

    window_h: int
    window_w: int
    stride_h: int
    stride_w: int

    diagnostics: dict = field(default_factory=dict)

    def num_candidate_pixels(self) -> int:
        return int(self.candidate_mask.sum())

    def num_candidate_points(self) -> int:
        return int(self.candidate_indices.shape[0])