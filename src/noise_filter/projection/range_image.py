from dataclasses import dataclass
import numpy as np


@dataclass
class RangeImage:
    depth: np.ndarray          # [H, W], float32
    intensity: np.ndarray      # [H, W], float32
    index: np.ndarray          # [H, W], int64, -1 means empty
    valid_mask: np.ndarray     # [H, W], bool
    xyz_lidar: np.ndarray      # [H, W, 3], float32

    H: int
    W: int

    def valid_indices(self) -> np.ndarray:
        # returns the original point-cloud indices for all valid pixels
        return self.index[self.valid_mask]

    def num_valid_pixels(self) -> int:
        # counts how many pixels contain a real point
        return int(self.valid_mask.sum())

    def valid_ratio(self) -> float:
        #returns the fraction of pixels that contain real points
        return float(self.valid_mask.mean())