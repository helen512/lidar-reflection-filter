from pathlib import Path
import cv2
import numpy as np


def normalize_to_uint8(image: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    out = np.zeros_like(image, dtype=np.uint8)

    valid_values = image[valid_mask]
    if valid_values.size == 0:
        return out

    lo = np.percentile(valid_values, 1)
    hi = np.percentile(valid_values, 99)

    if hi <= lo:
        return out

    normalized = (image - lo) / (hi - lo)
    normalized = np.clip(normalized, 0.0, 1.0)

    out = (normalized * 255).astype(np.uint8)
    out[~valid_mask] = 0
    return out


def save_range_debug_images(
    depth: np.ndarray,
    intensity: np.ndarray,
    valid_mask: np.ndarray,
    output_dir: str | Path,
) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    depth_u8 = normalize_to_uint8(depth, valid_mask)
    intensity_u8 = normalize_to_uint8(intensity, valid_mask)

    depth_color = cv2.applyColorMap(depth_u8, cv2.COLORMAP_TURBO)
    intensity_color = cv2.applyColorMap(intensity_u8, cv2.COLORMAP_TURBO)

    depth_color[~valid_mask] = 0
    intensity_color[~valid_mask] = 0

    cv2.imwrite(str(output_dir / "depth.png"), depth_color)
    cv2.imwrite(str(output_dir / "intensity.png"), intensity_color)
    cv2.imwrite(str(output_dir / "valid.png"), (valid_mask.astype(np.uint8) * 255))
