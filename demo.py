"""Exercise the visibility classifier on two synthetic laser rings."""
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "src"))
from noise_filter.data.load_frame import PointCloudFrame
from noise_filter.removal.visibility import classify_candidates_visibility


def scan(i, ranges):
    yaw = np.deg2rad(np.arange(-39.5, 40, 1))
    points = np.column_stack([ranges * np.cos(yaw), ranges * np.sin(yaw), np.zeros(80)])
    upper = points.copy()
    upper[:, 2] = 0.25
    return PointCloudFrame("synthetic", i, str(i), np.vstack([points, upper]),
                           np.ones(160), np.zeros(160, int), np.repeat([0, 1], 80),
                           np.zeros(160, int), np.eye(4))


def example():
    target = np.full(80, 5.)
    ghosts = np.arange(23, 36)
    target[ghosts] = 8.
    target[58] = 7.  # real object hidden by a nearer surface in the references
    frame = scan(0, target)
    refs = [scan(i, np.full(80, 5. + i * .01)) for i in range(1, 5)]
    votes = classify_candidates_visibility(frame, np.arange(80), refs, 2, 360,
                                            -180., 10., -10., .3, .2, 4)
    return frame.points_xyz[:80, :2], ghosts, np.flatnonzero(votes.is_noise)


if __name__ == "__main__":
    points, ghosts, removed = example()
    np.testing.assert_array_equal(removed, np.append(ghosts, 58))
    hits = np.intersect1d(removed, ghosts).size
    print(f"Removed {hits}/{len(ghosts)} reflections | false positives {len(removed)-hits}")
    print(f"Precision {hits/len(removed):.1%} | recall {hits/len(ghosts):.1%}")
