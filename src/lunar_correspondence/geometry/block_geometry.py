"""Along-track block-based geometric estimation module for pushbroom sensors.

Partitions elongated along-track point correspondences into overlapping sub-blocks,
fits robust local models (affine or homography) per block, verifies inter-block
geometric continuity, and provides smooth blended coordinate projection.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from lunar_correspondence.geometry.homography import compute_reprojection_errors
from lunar_correspondence.geometry.ransac import estimate_geometric_model
from lunar_correspondence.io.metadata import GeometricModel, MatchSet


@dataclass
class BlockTransform:
    """Transformation model and metadata for a single along-track block."""

    block_index: int
    y_start: float
    y_end: float
    transform_matrix: np.ndarray  # 3x3 homogeneous matrix
    model_type: str
    inlier_count: int
    inlier_mask: np.ndarray
    rmse_pixels: float | None
    is_valid: bool = True


@dataclass
class BlockGeometryModel:
    """Composite along-track piecewise geometric model."""

    blocks: list[BlockTransform]
    block_length: int
    block_overlap: int
    is_continuous: bool
    total_inliers: int
    inlier_mask: np.ndarray
    reprojection_errors: np.ndarray
    continuity_warnings: list[str] = field(default_factory=list)


def _project_array(points_xy: np.ndarray, H: np.ndarray) -> np.ndarray:
    """Project (N, 2) points through a 3x3 transform with safe perspective division."""
    pts = np.asarray(points_xy, dtype=np.float64)
    if len(pts) == 0:
        return np.zeros((0, 2), dtype=np.float64)
    H_arr = np.asarray(H, dtype=np.float64)
    if H_arr.shape == (2, 3):
        H_arr = np.vstack([H_arr, [0.0, 0.0, 1.0]])
    pts_h = np.column_stack([pts, np.ones(len(pts), dtype=np.float64)])
    proj_h = pts_h @ H_arr.T
    denom = proj_h[:, 2]
    safe = np.abs(denom) > 1e-12
    out = np.full((len(pts), 2), np.nan, dtype=np.float64)
    out[safe] = proj_h[safe, :2] / denom[safe, None]
    return out


def estimate_block_geometry(
    match_set: MatchSet,
    block_length: int = 1500,
    block_overlap: int = 300,
    local_model: str = "affine",
    reproj_threshold: float = 3.5,
    max_iters: int = 2000,
    max_translation_jump: float = 25.0,
    max_scale_diff: float = 0.25,
    random_seed: int = 42,
    domain_size: tuple[int, int] | None = None,
    ref_size: tuple[int, int] | None = None,
    estimator: str = "ransac",
    confidence: float = 0.99,
) -> BlockGeometryModel:
    """Fit piecewise along-track models with continuity verification across overlapping blocks.

    Args:
        match_set: MatchSet containing source_points (N, 2) and reference_points (N, 2).
        block_length: Scan-line length (y-axis) per along-track block in pixels.
        block_overlap: Along-track overlap between adjacent blocks in pixels.
        local_model: Model type for each block ("affine" or "homography").
        reproj_threshold: RANSAC inlier threshold in pixels.
        max_iters: Maximum RANSAC iterations per block.
        max_translation_jump: Maximum permissible translation jump (pixels) between neighbors.
        max_scale_diff: Maximum permissible determinant scale difference between neighbors.
        random_seed: Base RNG seed (each block uses deterministic seed + block index).
        domain_size: Optional source canvas ``(width, height)`` for transform validation.
        ref_size: Optional reference canvas ``(width, height)`` for transform validation.
        estimator: Local robust estimator name: ``"ransac"`` (default) or
            ``"magsac"`` (OpenCV USAC_MAGSAC++).
        confidence: Desired robust-estimator confidence level.

    Returns:
        BlockGeometryModel containing per-block transforms and composite metrics.
    """
    if block_length <= 0:
        raise ValueError("block_length must be positive")
    if block_overlap < 0 or block_overlap >= block_length:
        raise ValueError("block_overlap must satisfy 0 <= block_overlap < block_length")

    src_pts = np.asarray(match_set.source_points, dtype=np.float32)
    dst_pts = np.asarray(match_set.reference_points, dtype=np.float32)
    n_pts = len(src_pts)

    if n_pts == 0:
        return BlockGeometryModel(
            blocks=[],
            block_length=block_length,
            block_overlap=block_overlap,
            is_continuous=False,
            total_inliers=0,
            inlier_mask=np.zeros(0, dtype=bool),
            reprojection_errors=np.zeros(0, dtype=np.float32),
            continuity_warnings=["NO_POINTS_AVAILABLE"],
        )

    finite_src = np.all(np.isfinite(src_pts), axis=1)
    finite_dst = np.all(np.isfinite(dst_pts), axis=1)
    finite_mask = finite_src & finite_dst
    finite_y = src_pts[finite_mask, 1]
    max_y = float(np.max(finite_y)) if len(finite_y) > 0 else 0.0
    min_y = float(np.min(finite_y)) if len(finite_y) > 0 else 0.0
    start_y = max(0, int(np.floor(min_y)))
    step = max(1, block_length - block_overlap)
    y_starts = list(range(start_y, max(start_y + 1, int(np.ceil(max_y)) + 1), step)) if max_y > 0 else [0]

    blocks: list[BlockTransform] = []
    global_inlier_mask = np.zeros(n_pts, dtype=bool)
    global_errors = np.full(n_pts, np.nan, dtype=np.float32)

    min_pts_required = 4 if local_model == "homography" else 3

    for idx, y0 in enumerate(y_starts):
        y1 = y0 + block_length
        pt_indices = np.where(
            finite_mask & (src_pts[:, 1] >= y0) & (src_pts[:, 1] < y1)
        )[0]

        if len(pt_indices) < min_pts_required:
            blocks.append(
                BlockTransform(
                    block_index=idx,
                    y_start=float(y0),
                    y_end=float(y1),
                    transform_matrix=np.eye(3, dtype=np.float32),
                    model_type=local_model,
                    inlier_count=0,
                    inlier_mask=np.zeros(len(pt_indices), dtype=bool),
                    rmse_pixels=None,
                    is_valid=False,
                )
            )
            continue

        b_src = src_pts[pt_indices]
        b_dst = dst_pts[pt_indices]
        b_match = MatchSet(source_points=b_src, reference_points=b_dst)

        est_name = str(estimator or "ransac").strip().lower()
        if est_name in ("magsac", "magsac++", "magsac_plus_plus"):
            from lunar_correspondence.geometry.magsac import (
                estimate_geometric_model_magsac,
            )

            geo = estimate_geometric_model_magsac(
                b_match,
                model_type=local_model,
                reproj_threshold=reproj_threshold,
                max_iters=max_iters,
                confidence=confidence,
                random_seed=int(random_seed) + idx,
                domain_size=domain_size,
                ref_size=ref_size,
            )
        else:
            geo = estimate_geometric_model(
                b_match,
                model_type=local_model,
                reproj_threshold=reproj_threshold,
                max_iters=max_iters,
                confidence=confidence,
                random_seed=int(random_seed) + idx,
                domain_size=domain_size,
                ref_size=ref_size,
            )

        inliers = int(np.sum(geo.inlier_mask)) if geo.inlier_mask is not None else 0
        if inliers >= min_pts_required:
            local_errs = geo.reprojection_errors[geo.inlier_mask]
            local_errs = local_errs[np.isfinite(local_errs)]
            b_rmse = (
                float(np.sqrt(np.mean(local_errs**2))) if len(local_errs) > 0 else None
            )

            # Union of inliers across overlapping blocks. For points accepted by
            # multiple blocks, keep the error from the best-fitting block.
            errs = np.asarray(geo.reprojection_errors, dtype=np.float32)
            inlier_indices = pt_indices[geo.inlier_mask]
            for g_idx, err in zip(inlier_indices, errs[geo.inlier_mask]):
                if not np.isfinite(err):
                    continue
                if (not global_inlier_mask[g_idx]) or (
                    np.isfinite(global_errors[g_idx]) and err < global_errors[g_idx]
                ):
                    global_inlier_mask[g_idx] = True
                    global_errors[g_idx] = float(err)
            # Preserve errors for non-inliers that have not been assigned yet.
            unassigned = ~np.isfinite(global_errors[pt_indices]) & (
                ~global_inlier_mask[pt_indices]
            )
            if np.any(unassigned):
                global_errors[pt_indices[unassigned]] = errs[unassigned]

            blocks.append(
                BlockTransform(
                    block_index=idx,
                    y_start=float(y0),
                    y_end=float(y1),
                    transform_matrix=geo.transform_matrix,
                    model_type=geo.model_type,
                    inlier_count=inliers,
                    inlier_mask=geo.inlier_mask,
                    rmse_pixels=b_rmse,
                    is_valid=True,
                )
            )
        else:
            blocks.append(
                BlockTransform(
                    block_index=idx,
                    y_start=float(y0),
                    y_end=float(y1),
                    transform_matrix=np.eye(3, dtype=np.float32),
                    model_type=local_model,
                    inlier_count=0,
                    inlier_mask=np.zeros(len(pt_indices), dtype=bool),
                    rmse_pixels=None,
                    is_valid=False,
                )
            )

    # Continuity checks between consecutive valid blocks using overlap projections.
    continuity_warnings: list[str] = []
    valid_blocks = [b for b in blocks if b.is_valid]
    is_continuous = True
    if len(valid_blocks) >= 2:
        src_x_min = float(np.min(src_pts[finite_mask, 0])) if np.any(finite_mask) else 0.0
        src_x_max = float(np.max(src_pts[finite_mask, 0])) if np.any(finite_mask) else 1.0

        for i in range(len(valid_blocks) - 1):
            b1 = valid_blocks[i]
            b2 = valid_blocks[i + 1]
            overlap_y0 = max(b1.y_start, b2.y_start)
            overlap_y1 = min(b1.y_end, b2.y_end)
            if overlap_y1 >= overlap_y0:
                y_mid = 0.5 * (overlap_y0 + overlap_y1)
            else:
                y_mid = 0.5 * (b1.y_end + b2.y_start)

            overlap_pt_mask = finite_mask & (src_pts[:, 1] >= overlap_y0) & (
                src_pts[:, 1] <= overlap_y1
            )
            if np.sum(overlap_pt_mask) >= 2:
                probe_pts = src_pts[overlap_pt_mask].astype(np.float64)
            else:
                xs = np.linspace(src_x_min, src_x_max, 5)
                ys = np.full_like(xs, y_mid)
                probe_pts = np.column_stack([xs, ys])

            proj1 = _project_array(probe_pts, b1.transform_matrix)
            proj2 = _project_array(probe_pts, b2.transform_matrix)
            valid_proj = np.all(np.isfinite(proj1), axis=1) & np.all(
                np.isfinite(proj2), axis=1
            )
            if np.any(valid_proj):
                diffs = np.linalg.norm(proj1[valid_proj] - proj2[valid_proj], axis=1)
                trans_drift = float(np.median(diffs))
            else:
                t1 = b1.transform_matrix[:2, 2]
                t2 = b2.transform_matrix[:2, 2]
                trans_drift = float(np.linalg.norm(t2 - t1))

            a1 = b1.transform_matrix[:2, :2]
            a2 = b2.transform_matrix[:2, :2]
            det1 = float(np.linalg.det(a1))
            det2 = float(np.linalg.det(a2))
            scale1 = float(np.sqrt(abs(det1))) if abs(det1) > 0 else 1.0
            scale2 = float(np.sqrt(abs(det2))) if abs(det2) > 0 else 1.0
            scale_diff = abs(scale2 - scale1)

            if trans_drift > max_translation_jump:
                continuity_warnings.append(
                    f"BLOCK_DRIFT: Projection jump {trans_drift:.1f}px between block {b1.block_index} and {b2.block_index}"
                )
                is_continuous = False

            if scale_diff > max_scale_diff:
                continuity_warnings.append(
                    f"SCALE_DISCONTINUITY: Scale difference {scale_diff:.2f} between block {b1.block_index} and {b2.block_index}"
                )
                is_continuous = False
    elif len(valid_blocks) == 0:
        is_continuous = False
        continuity_warnings.append("NO_VALID_BLOCKS")

    total_inliers = int(np.sum(global_inlier_mask))

    return BlockGeometryModel(
        blocks=blocks,
        block_length=block_length,
        block_overlap=block_overlap,
        is_continuous=is_continuous,
        total_inliers=total_inliers,
        inlier_mask=global_inlier_mask,
        reprojection_errors=global_errors,
        continuity_warnings=continuity_warnings,
    )


def project_points_block_geometry(
    points_xy: np.ndarray,
    model: BlockGeometryModel,
) -> np.ndarray:
    """Project source (x, y) coordinates using smooth blended block models.

    Args:
        points_xy: (N, 2) source points in (x, y) coordinates.
        model: Fitted BlockGeometryModel.

    Returns:
        (N, 2) projected points in reference coordinates.
    """
    pts = np.asarray(points_xy, dtype=np.float32)
    if len(pts) == 0:
        return np.zeros((0, 2), dtype=np.float32)

    valid_blocks = [b for b in model.blocks if b.is_valid]
    if not valid_blocks:
        return pts.copy().astype(np.float32)

    n_pts = len(pts)
    n_blocks = len(valid_blocks)
    starts = np.array([b.y_start for b in valid_blocks], dtype=np.float64)
    ends = np.array([b.y_end for b in valid_blocks], dtype=np.float64)
    centers = 0.5 * (starts + ends)

    # Project all points through every block in a vectorized batch.
    proj_all = np.empty((n_blocks, n_pts, 2), dtype=np.float64)
    for bi, block in enumerate(valid_blocks):
        proj_all[bi] = _project_array(pts, block.transform_matrix)

    y = pts[:, 1].astype(np.float64)
    contain = (y[:, None] >= starts[None, :]) & (y[:, None] <= ends[None, :])
    counts = np.sum(contain, axis=1)

    weights = contain.astype(np.float64)
    # Linear blend across each adjacent overlap interval.
    for bi in range(n_blocks - 1):
        ov_start = max(starts[bi], starts[bi + 1])
        ov_end = min(ends[bi], ends[bi + 1])
        if ov_end <= ov_start:
            continue
        in_overlap = (
            (counts >= 2)
            & (y >= ov_start)
            & (y <= ov_end)
            & contain[:, bi]
            & contain[:, bi + 1]
        )
        if np.any(in_overlap):
            t = np.clip((y[in_overlap] - ov_start) / max(1e-9, ov_end - ov_start), 0.0, 1.0)
            weights[in_overlap, :] = 0.0
            weights[in_overlap, bi] = 1.0 - t
            weights[in_overlap, bi + 1] = t

    # Points outside all block intervals: assign nearest block by y center.
    outside = counts == 0
    if np.any(outside):
        nearest = np.argmin(
            np.abs(y[outside, None] - centers[None, :]), axis=1
        )
        weights[outside, :] = 0.0
        weights[outside, nearest] = 1.0

    # Points contained by a single block or >2 blocks: normalize existing weights.
    weight_sum = np.sum(weights, axis=1, keepdims=True)
    zero_weight = weight_sum[:, 0] <= 1e-12
    if np.any(zero_weight):
        nearest = np.argmin(np.abs(y[zero_weight, None] - centers[None, :]), axis=1)
        weights[zero_weight, :] = 0.0
        weights[zero_weight, nearest] = 1.0
        weight_sum = np.sum(weights, axis=1, keepdims=True)
    weights = weights / np.maximum(weight_sum, 1e-12)

    # Zero out non-finite projections so they do not pollute weighted sums.
    proj_clean = np.where(np.isfinite(proj_all), proj_all, 0.0)
    projected = np.einsum("nb,bnd->nd", weights, proj_clean)

    # If selected projections were non-finite, fall back to nearest block's finite
    # projection or identity to keep output finite.
    finite_selected = np.einsum(
        "nb,bn->n", weights, np.all(np.isfinite(proj_all), axis=2).astype(np.float64)
    ) > 0.5
    if not np.all(finite_selected):
        bad = np.where(~finite_selected)[0]
        for idx in bad:
            nearest = int(np.argmin(np.abs(y[idx] - centers)))
            candidate = proj_all[nearest, idx]
            projected[idx] = candidate if np.all(np.isfinite(candidate)) else pts[idx]
    return projected.astype(np.float32)
