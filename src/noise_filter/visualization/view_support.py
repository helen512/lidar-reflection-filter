"""Interactive viewer: one target frame + the reference frames phase 4 checks it against.

All clouds are put in one coordinate system (the target LiDAR frame by default,
or world), and target points are colored by how much support the reference
frames give them.

Color modes (``--color-by``):
  frames  number of reference frames with at least one point within
          ``support_radius_m`` of the target point (0..num_refs). Default.
  points  number of (voxel-downsampled) reference points within
          ``support_radius_m`` -- the same count the phase 4 "support" method uses.
  votes   phase 4 visibility ``support_votes`` read from output/denoised/<frame>
          (candidates only; other points stay gray). Run phase 4 first.

Colormap is turbo: dark blue = little/no support, red = most support.

Keys in the viewer window:
  T  toggle target cloud        R  toggle reference clouds
  S  toggle sensor markers      B  toggle dark/light background
  +/-  point size (Open3D built-in), H  Open3D help

Examples
--------
    pixi run python -m noise_filter.visualization.view_support -f 1
    pixi run python -m noise_filter.visualization.view_support -f 1 --color-by votes --candidates-only
    pixi run python -m noise_filter.visualization.view_support -f 1 --save-dir output/visualization --no-show
"""

from __future__ import annotations

from enum import Enum
from pathlib import Path

import matplotlib
import numpy as np
import open3d as o3d
import typer
import yaml
from scipy.spatial import cKDTree

from noise_filter.data.load_frame import PointCloudFrame, load_frame
from noise_filter.removal.frame_selection import select_reference_frames
from noise_filter.removal.kdtree_support import (
    build_reference_kdtree,
    count_support,
    transform_to_world,
    voxel_downsample,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
REMOVAL_CONFIG = REPO_ROOT / "src" / "noise_filter" / "removal" / "removal.yaml"
DEFAULT_CANDIDATE_ROOT = REPO_ROOT / "output" / "candidates"
DEFAULT_DENOISED_ROOT = REPO_ROOT / "output" / "denoised"

UNCOLORED = np.array([0.55, 0.55, 0.55])  # target points without a support value
REF_GRAY = np.array([0.35, 0.35, 0.35])
DARK_BG = np.array([0.05, 0.05, 0.05])
LIGHT_BG = np.array([1.0, 1.0, 1.0])

app = typer.Typer(add_completion=False)


class ColorBy(str, Enum):
    frames = "frames"
    points = "points"
    votes = "votes"


class CoordFrame(str, Enum):
    target = "target"
    world = "world"


class RefColor(str, Enum):
    gray = "gray"
    per_frame = "per-frame"


# ---------------------------------------------------------------------------
# Support computation (all inputs in world coordinates)
# ---------------------------------------------------------------------------


def frame_support(
    target_world: np.ndarray,
    refs_world: list[np.ndarray],
    radius_m: float,
    voxel_size_m: float,
) -> np.ndarray:
    """Per target point: how many reference frames have a point within radius_m."""
    counts = np.zeros(target_world.shape[0], dtype=np.int32)
    for ref in refs_world:
        ref = voxel_downsample(ref, voxel_size_m)
        if ref.shape[0] == 0:
            continue
        hits = cKDTree(ref).query_ball_point(target_world, r=radius_m, return_length=True)
        counts += np.asarray(hits) > 0
    return counts


def point_support(
    target_world: np.ndarray,
    refs_world: list[np.ndarray],
    radius_m: float,
    voxel_size_m: float,
) -> np.ndarray:
    """Per target point: reference points within radius_m (phase 4 "support" count)."""
    reference = build_reference_kdtree(refs_world, voxel_size_m)
    return count_support(reference.tree, target_world, radius_m)


def load_phase4_votes(denoised_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return (candidate_indices, support_votes) saved by phase 4 visibility."""
    votes_path = denoised_dir / "support_votes.npy"
    cand_path = denoised_dir / "candidate_indices.npy"
    if not votes_path.exists() or not cand_path.exists():
        raise typer.BadParameter(
            f"{votes_path} or {cand_path} missing. Run phase 4 with method: visibility first."
        )
    cand = np.load(cand_path).astype(np.int64).reshape(-1)
    votes = np.load(votes_path).reshape(-1)
    if cand.shape != votes.shape:
        raise typer.BadParameter(
            f"support_votes ({votes.shape[0]}) does not match candidate_indices "
            f"({cand.shape[0]}) in {denoised_dir}; re-run phase 4."
        )
    return cand, votes


# ---------------------------------------------------------------------------
# Coloring
# ---------------------------------------------------------------------------


def colorize(values: np.ndarray, vmax: float) -> np.ndarray:
    """Map values in [0, vmax] to turbo RGB (clipped)."""
    cmap = matplotlib.colormaps["turbo"]
    norm = np.clip(values.astype(np.float64) / max(vmax, 1e-9), 0.0, 1.0)
    return cmap(norm)[:, :3]


def reference_colors(sizes: list[int], mode: RefColor) -> np.ndarray:
    if mode == RefColor.gray:
        return np.tile(REF_GRAY, (sum(sizes), 1))
    palette = matplotlib.colormaps["tab20"]
    blocks = [
        np.tile(np.asarray(palette(i % 20)[:3]) * 0.8, (n, 1)) for i, n in enumerate(sizes)
    ]
    return np.concatenate(blocks) if blocks else np.zeros((0, 3))


def print_legend(label: str, values: np.ndarray, vmax: float) -> None:
    stops = [0.0, 0.25, 0.5, 0.75, 1.0]
    names = ["dark blue", "cyan", "green/yellow", "orange", "red"]
    typer.echo(f"color = {label} (turbo, clipped at {vmax:g})")
    for s, n in zip(stops, names):
        typer.echo(f"  {n:<13} {s * vmax:8.1f}")
    if values.size:
        q = np.percentile(values, [0, 25, 50, 75, 100])
        typer.echo(
            "  value stats: min {:.0f} / p25 {:.0f} / median {:.0f} / p75 {:.0f} / max {:.0f}".format(*q)
        )
        typer.echo(f"  zero support: {int((values == 0).sum())} / {values.size} points")


def save_colorbar(path: Path, label: str, vmax: float) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 0.8))
    norm = matplotlib.colors.Normalize(vmin=0, vmax=vmax)
    fig.colorbar(
        matplotlib.cm.ScalarMappable(norm=norm, cmap="turbo"),
        cax=ax,
        orientation="horizontal",
        label=label,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------


def make_cloud(points: np.ndarray, colors: np.ndarray) -> o3d.geometry.PointCloud:
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.asarray(points, dtype=np.float64))
    pcd.colors = o3d.utility.Vector3dVector(np.asarray(colors, dtype=np.float64))
    return pcd


def sensor_markers(
    target_pose: np.ndarray, ref_poses: list[np.ndarray], to_view: np.ndarray
) -> list[o3d.geometry.Geometry]:
    """Axis triad at the target sensor, small spheres at each reference sensor."""
    markers: list[o3d.geometry.Geometry] = []
    axes = o3d.geometry.TriangleMesh.create_coordinate_frame(size=1.0)
    axes.transform(to_view @ target_pose)
    markers.append(axes)
    for pose in ref_poses:
        s = o3d.geometry.TriangleMesh.create_sphere(radius=0.12)
        s.paint_uniform_color([1.0, 0.0, 1.0])
        s.compute_vertex_normals()
        s.transform(to_view @ pose)
        markers.append(s)
    return markers


def apply(points_world: np.ndarray, transform: np.ndarray) -> np.ndarray:
    return points_world @ transform[:3, :3].T + transform[:3, 3]


def resolve_reference_ids(
    sensor: str,
    frame_id: int,
    denoised_dir: Path,
    ref_ids: str | None,
    reselect: bool,
    cfg: dict,
    load_kwargs: dict,
) -> tuple[list[int], str]:
    if ref_ids:
        return [int(x) for x in ref_ids.split(",") if x.strip()], "--ref-ids"
    saved = denoised_dir / "reference_frame_ids.npy"
    if saved.exists() and not reselect:
        return np.load(saved).astype(np.int64).tolist(), str(saved)
    fs = cfg["frame_selection"]
    selection = select_reference_frames(
        sensor=sensor,
        target_frame_id=frame_id,
        skip_nearest_frames=int(fs["skip_nearest_frames"]),
        num_reference_frames=int(fs["num_reference_frames"]),
        max_reference_distance_m=float(fs["max_reference_distance_m"]),
        min_reference_distance_m=float(fs.get("min_reference_distance_m", 0.0)),
        **load_kwargs,
    )
    return selection.reference_frame_ids, "frame_selection (removal.yaml)"


# ---------------------------------------------------------------------------
# Viewer
# ---------------------------------------------------------------------------


def run_viewer(
    title: str,
    target_pcd: o3d.geometry.PointCloud,
    ref_pcd: o3d.geometry.PointCloud,
    markers: list[o3d.geometry.Geometry],
    point_size: float,
) -> None:
    vis = o3d.visualization.VisualizerWithKeyCallback()
    vis.create_window(window_name=title, width=1600, height=1000)
    for g in (ref_pcd, target_pcd, *markers):
        vis.add_geometry(g)

    opt = vis.get_render_option()
    opt.point_size = point_size
    opt.background_color = DARK_BG

    shown = {"target": True, "refs": True, "markers": True, "dark": True}

    def toggle(key: str, geoms: list[o3d.geometry.Geometry]):
        def _cb(v):
            shown[key] = not shown[key]
            for g in geoms:
                if shown[key]:
                    v.add_geometry(g, reset_bounding_box=False)
                else:
                    v.remove_geometry(g, reset_bounding_box=False)
            return True

        return _cb

    def toggle_bg(v):
        shown["dark"] = not shown["dark"]
        v.get_render_option().background_color = DARK_BG if shown["dark"] else LIGHT_BG
        return True

    vis.register_key_callback(ord("T"), toggle("target", [target_pcd]))
    vis.register_key_callback(ord("R"), toggle("refs", [ref_pcd]))
    vis.register_key_callback(ord("S"), toggle("markers", markers))
    vis.register_key_callback(ord("B"), toggle_bg)

    typer.echo("")
    typer.echo("keys: T target | R references | S sensor markers | B background | +/- point size")
    vis.run()
    vis.destroy_window()


@app.command()
def main(
    frame_id: int = typer.Option(..., "--frame-id", "-f", help="Target frame index (sorted)."),
    sensor: str = typer.Option("hesai", "--sensor", "-s", help="Sensor name."),
    color_by: ColorBy = typer.Option(ColorBy.frames, "--color-by", help="Support measure used for color."),
    coord: CoordFrame = typer.Option(
        CoordFrame.target, "--coord", help="Common coordinate frame: target LiDAR or world."
    ),
    candidates_only: bool = typer.Option(
        False, "--candidates-only", help="Color only phase 3 candidates; other target points gray."
    ),
    radius: float | None = typer.Option(
        None, "--radius", help="Support radius (m). Default: removal.yaml support_check.support_radius_m."
    ),
    vmax: float | None = typer.Option(
        None, "--vmax", help="Value mapped to red. Default: num refs (frames/votes), p99 (points)."
    ),
    ref_ids: str | None = typer.Option(
        None, "--ref-ids", help="Comma-separated reference frame ids (overrides saved/selected)."
    ),
    reselect: bool = typer.Option(
        False, "--reselect", help="Ignore saved reference_frame_ids.npy and re-run frame selection."
    ),
    ref_color: RefColor = typer.Option(RefColor.gray, "--ref-color", help="Reference cloud coloring."),
    ref_voxel: float = typer.Option(
        0.05, "--ref-voxel", help="Voxel size (m) for displaying references; 0 = no downsample."
    ),
    max_range: float = typer.Option(
        0.0, "--max-range", help="Crop all clouds to this distance (m) from the target sensor; 0 = off."
    ),
    point_size: float = typer.Option(2.0, "--point-size", help="Initial render point size."),
    denoised_dir: Path | None = typer.Option(
        None, "--denoised-dir", help="Phase 4 output dir. Defaults to output/denoised/<frame>."
    ),
    candidate_dir: Path | None = typer.Option(
        None, "--candidate-dir", help="Phase 3 output dir. Defaults to output/candidates/<frame>."
    ),
    save_dir: Path | None = typer.Option(
        None, "--save-dir", help="Also write PLYs + colorbar to <save-dir>/<frame>/ (for CloudCompare)."
    ),
    show: bool = typer.Option(True, "--show/--no-show", help="Open the interactive viewer."),
    data_root: Path | None = typer.Option(None, "--data-root", help="Override dataset root."),
) -> None:
    with REMOVAL_CONFIG.open() as f:
        cfg = yaml.safe_load(f)
    sc = cfg["support_check"]
    radius_m = float(radius if radius is not None else sc["support_radius_m"])
    voxel_m = float(sc["voxel_size_reference_m"])

    frame_name = f"{sensor}_{frame_id:06d}"
    denoised_dir = denoised_dir or (DEFAULT_DENOISED_ROOT / frame_name)
    candidate_dir = candidate_dir or (DEFAULT_CANDIDATE_ROOT / frame_name)
    load_kwargs = {} if data_root is None else {"data_root": data_root}

    # 1. Target + reference frames.
    target = load_frame(sensor=sensor, frame_id=frame_id, **load_kwargs)
    ids, ids_source = resolve_reference_ids(
        sensor, frame_id, denoised_dir, ref_ids, reselect, cfg, load_kwargs
    )
    if not ids:
        raise typer.BadParameter("No reference frames found for this target.")
    refs: list[PointCloudFrame] = [load_frame(sensor=sensor, frame_id=i, **load_kwargs) for i in ids]

    # 2. Everything to world, then to the chosen common frame.
    target_world = transform_to_world(target.points_xyz, target.pose)
    refs_world = [transform_to_world(r.points_xyz, r.pose) for r in refs]
    to_view = np.linalg.inv(target.pose) if coord == CoordFrame.target else np.eye(4)

    # 3. Support values for the target points.
    if color_by == ColorBy.votes:
        cand, votes = load_phase4_votes(denoised_dir)
        if cand.size and cand.max() >= target.points_xyz.shape[0]:
            raise typer.BadParameter(
                "Phase 4 candidate indices exceed target size; was phase 4 run with a "
                "different multi_return setting?"
            )
        values = np.full(target.points_xyz.shape[0], -1, dtype=np.int64)
        values[cand] = votes
        label = "phase 4 support votes (reference frames)"
        default_vmax = float(len(ids))
    elif color_by == ColorBy.frames:
        values = frame_support(target_world, refs_world, radius_m, voxel_m).astype(np.int64)
        label = f"reference frames with a point within {radius_m:g} m"
        default_vmax = float(len(ids))
    else:
        values = point_support(target_world, refs_world, radius_m, voxel_m).astype(np.int64)
        label = f"reference points within {radius_m:g} m (voxel {voxel_m:g} m)"
        default_vmax = float(max(np.percentile(values, 99), 1.0))
    vmax_used = float(vmax if vmax is not None else default_vmax)

    # Which target points get a color.
    has_value = values >= 0
    if candidates_only:
        cand_path = candidate_dir / "candidate_indices.npy"
        if color_by != ColorBy.votes:
            if not cand_path.exists():
                raise typer.BadParameter(f"{cand_path} missing; run phase 3 first.")
            cand_mask = np.zeros_like(has_value)
            cand_mask[np.load(cand_path).astype(np.int64).reshape(-1)] = True
            has_value &= cand_mask

    target_colors = np.tile(UNCOLORED, (target.points_xyz.shape[0], 1))
    target_colors[has_value] = colorize(values[has_value], vmax_used)

    # 4. Display geometry in the common frame.
    target_view = apply(target_world, to_view)
    ref_view_list = [apply(voxel_downsample(r, ref_voxel), to_view) for r in refs_world]
    ref_sizes = [p.shape[0] for p in ref_view_list]
    ref_view = np.concatenate(ref_view_list) if ref_view_list else np.zeros((0, 3))
    ref_cols = reference_colors(ref_sizes, ref_color)

    if max_range > 0:
        center = apply(target.pose[:3, 3][None, :], to_view)[0]
        t_keep = np.linalg.norm(target_view - center, axis=1) <= max_range
        r_keep = np.linalg.norm(ref_view - center, axis=1) <= max_range
        target_view, target_colors = target_view[t_keep], target_colors[t_keep]
        ref_view, ref_cols = ref_view[r_keep], ref_cols[r_keep]

    target_pcd = make_cloud(target_view, target_colors)
    ref_pcd = make_cloud(ref_view, ref_cols)
    markers = sensor_markers(target.pose, [r.pose for r in refs], to_view)

    # 5. Report.
    typer.echo(f"target: {frame_name} ({target.points_xyz.shape[0]} points)")
    typer.echo(f"references ({len(ids)}, from {ids_source}): {ids}")
    dists = [float(np.linalg.norm(r.pose[:3, 3] - target.pose[:3, 3])) for r in refs]
    typer.echo(f"reference sensor distance: {min(dists):.2f} - {max(dists):.2f} m")
    typer.echo(f"coordinate frame: {coord.value}")
    typer.echo(f"reference points shown: {ref_view.shape[0]} (voxel {ref_voxel:g} m)")
    print_legend(label, values[has_value], vmax_used)
    typer.echo("  gray: no support value (non-candidate / not scored)")
    typer.echo("  magenta spheres: reference sensor positions; axes: target sensor")

    if save_dir is not None:
        out = save_dir / frame_name
        out.mkdir(parents=True, exist_ok=True)
        stem = f"support_{color_by.value}"
        o3d.io.write_point_cloud(str(out / f"{stem}_target.ply"), target_pcd)
        o3d.io.write_point_cloud(str(out / f"references_{coord.value}.ply"), ref_pcd)
        np.save(out / f"{stem}_values.npy", values)
        save_colorbar(out / f"{stem}_colorbar.png", label, vmax_used)
        typer.echo(f"saved: {out}")

    if show:
        title = f"{frame_name} support ({color_by.value}) + {len(ids)} refs [{coord.value}]"
        run_viewer(title, target_pcd, ref_pcd, markers, point_size)


if __name__ == "__main__":
    app()
