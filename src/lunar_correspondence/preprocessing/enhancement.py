"""Contrast enhancement and local illumination preprocessing.

Note: Local contrast enhancement (such as CLAHE) boosts visual contrast in deep shadows,
but does NOT solve solar illumination invariance (shadow reversal). Illumination invariance
requires phase-congruency feature extraction (e.g. RIFT).
"""

import cv2
import numpy as np

from lunar_correspondence.preprocessing.normalization import to_grayscale


def apply_clahe(
    array: np.ndarray, clip_limit: float = 2.0, tile_grid_size: tuple = (8, 8)
) -> np.ndarray:
    """Apply Contrast Limited Adaptive Histogram Equalization (CLAHE).

    Preserves the input dimensionality/channel count: a 2-D image returns 2-D,
    and an (H, W, C) image returns (H, W, C) with each channel enhanced in
    its normalized 8-bit representation.

    Args:
        array: Input image array (H, W, C) or (H, W).
        clip_limit: Threshold for contrast limiting.
        tile_grid_size: Size of grid for histogram equalization.

    Returns:
        Enhanced image array of same dimensions.
    """
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)

    if array.ndim == 2:
        gray = to_grayscale(array)
        return clahe.apply(gray)

    if array.ndim == 3:
        channels = []
        for c in range(array.shape[2]):
            gray = to_grayscale(array[:, :, c])
            channels.append(clahe.apply(gray))
        return np.stack(channels, axis=-1)

    raise ValueError(f"Unsupported array dimensions: {array.ndim}")
