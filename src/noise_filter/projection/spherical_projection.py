from __future__ import annotations

import numpy as np

from .range_image import RangeImage


def spherical_project(
    points_xyz: np.ndarray,
    intensity: np.ndarray,
    H: int,
    W: int,
    fov_up_deg: float,
    fov_down_deg: float,
    yaw_start_deg: float = -180.0,
    fill_value: float = 0.0,
    rows: np.ndarray | None = None,
) -> tuple[RangeImage, int]:
    """Project an [N, 3] point cloud into an HxW range image (nearest collision policy).

    ``yaw_start_deg`` is the yaw angle (degrees) mapped to column 0. The range
    image is an unwrapped cylinder, so the left/right borders are physically
    adjacent; placing the seam (column 0) inside the blind sector avoids a large
    black gap in the middle of the image. Yaw is wrapped with modulo, never
    clipped, so no artificial empty columns are created.

    ``rows`` is an optional [N] per-point native row index (the sensor's ``ring``
    field). When provided it sets the image row directly, matching the scanner's
    native topology so there are no empty inter-beam rows and almost no pixel
    collisions. When ``None`` the row is derived from pitch via ``fov_up/down``
    (uniform-pitch fallback), which oversamples whenever ``H`` exceeds the real
    beam count.

    Returns the RangeImage and the number of input points that landed inside the
    image FOV (i.e. with valid (row, col) and positive depth). The collision count
    can be derived as `in_fov - range_image.num_valid_pixels()`.
    """
    if points_xyz.ndim != 2 or points_xyz.shape[1] != 3:
        raise ValueError(f"points_xyz must be [N, 3], got {points_xyz.shape}")
    if intensity.shape[0] != points_xyz.shape[0]:
        raise ValueError("intensity length must match points_xyz")

    points = points_xyz.astype(np.float32, copy=False)
    intensity = intensity.astype(np.float32, copy=False)

    fov_up = np.deg2rad(fov_up_deg)
    fov_down = np.deg2rad(fov_down_deg)
    fov = fov_up - fov_down
    if fov <= 0:
        raise ValueError("fov_up_deg must be greater than fov_down_deg")

    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    depth = np.sqrt(x * x + y * y + z * z)

    in_fov_base = depth > 0
    safe_depth = np.where(in_fov_base, depth, 1.0)

    yaw = np.arctan2(y, x)
    pitch = np.arcsin(np.clip(z / safe_depth, -1.0, 1.0))

    # Column 0 starts at this yaw; wrap into [0, 2pi) (never clip).
    yaw_start = np.deg2rad(yaw_start_deg)
    yaw_wrapped = (yaw - yaw_start) % (2.0 * np.pi)

    col_f = yaw_wrapped / (2.0 * np.pi) * W
    col = np.floor(col_f).astype(np.int64)

    if rows is None:
        row_f = (fov_up - pitch) / fov * H
        row = np.floor(row_f).astype(np.int64)
    else:
        if rows.shape[0] != points.shape[0]:
            raise ValueError("rows length must match points_xyz")
        row = rows.astype(np.int64, copy=False)

    in_fov = (
        in_fov_base
        & (row >= 0) & (row < H)
        & (col >= 0) & (col < W)
    )
    num_in_fov = int(in_fov.sum())

    depth_img = np.full((H, W), fill_value, dtype=np.float32)
    intensity_img = np.full((H, W), fill_value, dtype=np.float32)
    index_img = np.full((H, W), -1, dtype=np.int64)
    valid_mask = np.zeros((H, W), dtype=bool)
    xyz_img = np.zeros((H, W, 3), dtype=np.float32)

    if num_in_fov > 0:
        # nearest-collision policy: sort by descending depth so nearer points
        # overwrite farther ones during scatter.
        idx = np.flatnonzero(in_fov)
        order = np.argsort(-depth[idx], kind="stable")
        idx = idx[order]

        r = row[idx]
        c = col[idx]
        depth_img[r, c] = depth[idx]
        intensity_img[r, c] = intensity[idx]
        index_img[r, c] = idx
        xyz_img[r, c] = points[idx]
        valid_mask[r, c] = True

    range_image = RangeImage(
        depth=depth_img,
        intensity=intensity_img,
        index=index_img,
        valid_mask=valid_mask,
        xyz_lidar=xyz_img,
        H=H,
        W=W,
    )
    return range_image, num_in_fov
