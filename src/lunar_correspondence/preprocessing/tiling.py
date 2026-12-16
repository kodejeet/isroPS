"""Image grid tiling utilities for handling ultra-large satellite rasters."""

import numpy as np


def generate_tiles(
    array: np.ndarray, tile_size: tuple[int, int] = (512, 512), overlap: int = 64
) -> list[tuple[tuple[int, int, int, int], np.ndarray]]:
    """Generate sub-image tiles with spatial overlap for processing high-resolution scenes (e.g. OHRC).

    Args:
        array: Input image array (H, W, C).
        tile_size: (tile_height, tile_width).
        overlap: Border overlap in pixels between adjacent tiles.

    Returns:
        List of tuples: ((min_y, min_x, max_y, max_x), tile_array).
    """
    h, w = array.shape[:2]
    th, tw = int(tile_size[0]), int(tile_size[1])
    if th <= 0 or tw <= 0:
        raise ValueError(f"tile_size must be positive, got {tile_size}")
    if overlap < 0 or overlap >= th or overlap >= tw:
        raise ValueError(
            f"overlap must satisfy 0 <= overlap < min(tile_size); got overlap={overlap}, tile_size={tile_size}"
        )
    tiles = []

    y_step = th - overlap
    x_step = tw - overlap

    for y in range(0, h, y_step):
        for x in range(0, w, x_step):
            y_end = min(y + th, h)
            x_end = min(x + tw, w)
            tile_crop = array[y:y_end, x:x_end]
            tiles.append(((y, x, y_end, x_end), tile_crop))
            if x_end == w:
                break
        if y_end == h:
            break

    return tiles


def deduplicate_features(
    keypoints: np.ndarray,
    descriptors: np.ndarray | None = None,
    scores: np.ndarray | None = None,
    radius: float = 2.0,
    max_keypoints: int | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Deduplicate overlapping-tile keypoints within ``radius`` pixels.

    Higher-score detections are preferred when scores are available; otherwise
    input order is preserved. Uses a spatial hash for near-linear complexity.
    """
    kps = np.asarray(keypoints, dtype=np.float32)
    n = len(kps)
    if n == 0:
        return (
            np.zeros((0, 2), dtype=np.float32),
            np.zeros((0, descriptors.shape[1]), dtype=descriptors.dtype) if descriptors is not None and descriptors.ndim == 2 else descriptors,
            np.zeros((0,), dtype=scores.dtype) if scores is not None else scores,
        )
    if descriptors is not None and len(descriptors) != n:
        raise ValueError("descriptors length must match keypoints")
    if scores is not None and len(scores) != n:
        raise ValueError("scores length must match keypoints")

    order = np.arange(n)
    if scores is not None:
        order = order[np.argsort(-np.asarray(scores, dtype=np.float64), kind="stable")]

    cell = max(1e-6, float(radius))
    buckets: dict[tuple[int, int], list[tuple[float, float]]] = {}
    kept: list[int] = []
    r2 = float(radius) * float(radius)

    for idx in order:
        x, y = float(kps[idx, 0]), float(kps[idx, 1])
        if not (np.isfinite(x) and np.isfinite(y)):
            continue
        cx = int(np.floor(x / cell))
        cy = int(np.floor(y / cell))
        duplicate = False
        for gx in (cx - 1, cx, cx + 1):
            for gy in (cy - 1, cy, cy + 1):
                for px, py in buckets.get((gx, gy), ()):
                    if (px - x) ** 2 + (py - y) ** 2 < r2:
                        duplicate = True
                        break
                if duplicate:
                    break
            if duplicate:
                break
        if duplicate:
            continue
        buckets.setdefault((cx, cy), []).append((x, y))
        kept.append(int(idx))

    if max_keypoints is not None:
        kept = kept[: max(0, int(max_keypoints))]
    if not kept:
        return (
            np.zeros((0, 2), dtype=np.float32),
            np.zeros((0, descriptors.shape[1]), dtype=descriptors.dtype) if descriptors is not None and descriptors.ndim == 2 else descriptors,
            np.zeros((0,), dtype=scores.dtype) if scores is not None else scores,
        )
    kept_arr = np.asarray(kept, dtype=np.int64)
    out_kps = kps[kept_arr].astype(np.float32)
    out_desc = descriptors[kept_arr] if descriptors is not None else None
    out_scores = scores[kept_arr] if scores is not None else None
    return out_kps, out_desc, out_scores
