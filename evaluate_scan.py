"""Evaluate one labeled Hesai frame from the ASCII PLY release of 3DRef."""
import argparse
from pathlib import Path
import sys

import numpy as np
import yaml

SRC = Path(__file__).resolve().parent / "src"
sys.path.insert(0, str(SRC))
from noise_filter.data.load_frame import PointCloudFrame, _lookup_pose
from noise_filter.projection.spherical_projection import spherical_project
from noise_filter.detection.variance_detector import detect_candidates_by_variance
from noise_filter.detection.postprocess import clean_candidate_mask, recompute_candidate_indices
from noise_filter.removal.visibility import classify_candidates_visibility
from noise_filter.removal.region_smooth import smooth_by_region


def config(name):
    return yaml.safe_load((SRC / "noise_filter" / name).read_text(encoding="utf8"))


def evaluate(root, number):
    files = sorted((root / "raycast/hesai").glob("*.ply"), key=lambda f: float(f.stem))
    poses = [_lookup_pose(root / "hesai_pose.txt", f.stem) for f in files]

    def load(i):
        with files[i].open("rb") as f:
            props = []
            for line in f:
                if line.strip() == b"end_header":
                    break
                if line.startswith(b"property "):
                    props.append(line.split()[-1].decode())
            data = np.loadtxt(f, dtype=np.float32)
        data = data[data[:, props.index("return")] == 1]
        def column(key):
            return data[:, props.index(key)].astype(np.int32)
        return PointCloudFrame("hesai", i, files[i].stem, data[:, :3],
                               data[:, props.index("intensity")], column("return"),
                               column("ring"), column("label"), poses[i])

    target = load(number)
    proj = config("projection/projection.yaml")["hesai"]
    geometry = {k: proj[k] for k in ("H", "W", "yaw_start_deg", "fov_up_deg", "fov_down_deg")}
    img, _ = spherical_project(target.points_xyz, target.intensity, rows=target.ring, **geometry)
    cfg = config("detection/window_param.yaml")
    w = cfg["window"]
    depth, intensity = (cfg["threshold"][key] for key in ("depth", "intensity"))
    detected = detect_candidates_by_variance(
        depth=img.depth, intensity=img.intensity, index=img.index, valid_mask=img.valid_mask,
        window_h=w["height"], window_w=w["width"], stride_h=w["stride_h"], stride_w=w["stride_w"],
        min_valid_pixels=w["min_valid_pixels"], depth_mode=depth["mode"], intensity_mode=intensity["mode"],
        depth_percentile=depth["percentile"], intensity_percentile=intensity["percentile"],
        depth_variance_threshold=depth["variance"], intensity_variance_threshold=intensity["variance"])
    mask = clean_candidate_mask(detected.candidate_mask, img.valid_mask, **cfg["postprocess"])
    ids = recompute_candidate_indices(mask, img.index)
    removal = config("removal/removal.yaml")
    fs = removal["frame_selection"]
    distance = np.linalg.norm(np.array(poses)[:, :3, 3] - target.pose[:3, 3], axis=1)
    order = np.argsort(distance)
    order = order[order != number][fs["skip_nearest_frames"]:]
    refs = [i for i in order if fs["min_reference_distance_m"] <= distance[i]
            <= fs["max_reference_distance_m"]][:fs["num_reference_frames"]]
    votes = classify_candidates_visibility(target, ids, [load(i) for i in refs],
                                            **geometry, **removal["visibility_check"])
    smooth = smooth_by_region(ids, votes.is_noise.copy(), mask, img.index, img.depth,
                              **removal["region_smooth"])
    truth = target.label == 5
    print("Points", len(truth), "reflections", truth.sum(), "references", len(refs))
    for name, flags in [("point", votes.is_noise), ("region", smooth.is_noise)]:
        removed = np.zeros_like(truth)
        removed[ids[flags]] = True
        tp = (truth & removed).sum()
        print(name, "TP", tp, "FP", removed.sum()-tp, "FN", truth.sum()-tp,
              f"precision {tp/removed.sum():.2%} recall {tp/truth.sum():.2%}")
    return target.points_xyz, truth, removed


def plot_scan(points, truth, removed, output):
    """Render the same top-down crop before and after filtering."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(10, 7.4), sharex=True, sharey=True)
    navy, red = "#143956", "#d94927"
    x, y = points[:, 1], points[:, 0]
    fp = np.flatnonzero(removed & ~truth)
    mark = fp[np.argmin((x[fp]-1)**2 + (y[fp]-1.8)**2)]
    for i, ax in enumerate(axes):
        show = ~removed if i else np.ones_like(removed)
        for sel, color, size in [(show & ~truth, navy, .75), (show & truth, red, 2)]:
            ax.scatter(x[sel], y[sel], s=size, color=color, linewidths=0, alpha=.75)
        ax.set(xlim=(-7.5, 5.5), ylim=(-1.15, 4.1), ylabel="x (m)")
        ax.set_title(["Before    /    2,746 reflection points", "After    /    595 reflections remain"][i],
                     loc="left", fontweight="bold", color=navy)
        ax.spines[["top", "right"]].set_visible(False)
        ax.scatter(x[mark], y[mark], s=120, facecolors="none", edgecolors="#008071", linewidths=2)
        ax.annotate(["Non-reflection point", "False positive"][i], (x[mark], y[mark]), (2.4, 3.55),
                    color="#006559", weight="bold", arrowprops=dict(arrowstyle="->", color="#006559"),
                    bbox=dict(facecolor="white", edgecolor="none", alpha=.9))
    axes[-1].set_xlabel("y (m)")
    fig.tight_layout(pad=1.2)
    fig.savefig(output, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--frame", type=int, default=485)
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    result = evaluate(args.root, args.frame)
    if args.plot:
        plot_scan(*result, args.plot)
