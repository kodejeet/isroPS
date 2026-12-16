"""Quantitative evaluation metrics computation module.

Calculates Total Matches, Inlier Matches, Inlier Ratio, RMSE, Median Error,
and Grid-Cell Spatial Coverage Percentage as expected by ISRO PS standards.
"""

from __future__ import annotations

import numpy as np

from lunar_correspondence.io.metadata import EvaluationResult, GeometricModel, MatchSet


def compute_grid_coverage(
    inlier_points_xy: np.ndarray,
    image_shape: tuple[int, int],
    grid_rows: int = 4,
    grid_cols: int = 4,
) -> float:
    """Compute grid-cell spatial coverage percentage across image canvas.

    Divides image canvas (height, width) into grid_rows x grid_cols equal cells,
    and calculates what percentage of cells contain at least one inlier match point.

    Args:
        inlier_points_xy: (N, 2) array of (x, y) point coordinates.
        image_shape: (height, width) tuple of canvas.
        grid_rows: Number of grid rows.
        grid_cols: Number of grid columns.

    Returns:
        Coverage percentage float in range [0.0, 100.0].
    """
    pts = np.asarray(inlier_points_xy, dtype=np.float64)
    if pts.size == 0 or grid_rows <= 0 or grid_cols <= 0:
        return 0.0
    if pts.ndim != 2 or pts.shape[1] < 2:
        return 0.0

    finite = np.all(np.isfinite(pts[:, :2]), axis=1)
    if not np.any(finite):
        return 0.0
    pts = pts[finite, :2]

    h, w = float(image_shape[0]), float(image_shape[1])
    if h <= 0 or w <= 0:
        return 0.0

    cell_h = max(1e-9, h / float(grid_rows))
    cell_w = max(1e-9, w / float(grid_cols))
    cols = np.clip(np.floor(pts[:, 0] / cell_w).astype(np.int64), 0, grid_cols - 1)
    rows = np.clip(np.floor(pts[:, 1] / cell_h).astype(np.int64), 0, grid_rows - 1)
    occupied = np.unique(rows * grid_cols + cols)
    coverage_pct = (len(occupied) / float(grid_rows * grid_cols)) * 100.0
    return float(coverage_pct)


def _count_unique_points(points_xy: np.ndarray, radius: float = 2.0) -> int:
    """Greedy spatial-hash deduplication count (O(N) average)."""
    pts = np.asarray(points_xy, dtype=np.float64)
    if pts.size == 0:
        return 0
    finite = np.all(np.isfinite(pts[:, :2]), axis=1)
    pts = pts[finite, :2]
    if len(pts) == 0:
        return 0

    cell = max(1e-6, float(radius))
    buckets: dict[tuple[int, int], list[tuple[float, float]]] = {}
    kept = 0
    r2 = radius * radius
    for x, y in pts:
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
        if not duplicate:
            buckets.setdefault((cx, cy), []).append((float(x), float(y)))
            kept += 1
    return int(kept)


def _estimate_linear_scale_and_rotation(H: np.ndarray | None) -> tuple[float, float]:
    """Return max scale deviation from 1.0 and rotation magnitude in degrees."""
    if H is None:
        return (0.0, 0.0)
    try:
        H_arr = np.asarray(H, dtype=np.float64)
        if H_arr.shape == (2, 3):
            H_arr = np.vstack([H_arr, [0.0, 0.0, 1.0]])
        if H_arr.shape != (3, 3) or not np.all(np.isfinite(H_arr)):
            return (0.0, 0.0)
        norm_factor = H_arr[2, 2]
        if abs(norm_factor) < 1e-9:
            return (0.0, 0.0)
        A = H_arr[:2, :2] / norm_factor
        sv = np.linalg.svd(A, compute_uv=False)
        # Scale deviation measured using singular values relative to 1.
        scale_disp = max(abs(float(sv[0]) - 1.0), abs(float(sv[1]) - 1.0))
        rot_deg = abs(
            float(np.degrees(np.arctan2(A[1, 0] - A[0, 1], A[0, 0] + A[1, 1])))
        )
        return (scale_disp, rot_deg)
    except (np.linalg.LinAlgError, ValueError, TypeError):
        return (0.0, 0.0)


def evaluate_registration(
    match_set: MatchSet,
    geometric_model: GeometricModel,
    reference_shape: tuple[int, int],
    grid_rows: int = 4,
    grid_cols: int = 4,
    processing_time_seconds: float = 0.0,
    random_seed: int = 42,
    pre_refinement_rmse_pixels: float | None = None,
    post_refinement_rmse_pixels: float | None = None,
    reference_gsd_m: float | None = None,
    raw_matches: int | None = None,
    selected_matches: int | None = None,
    source_shape: tuple[int, int] | None = None,
) -> EvaluationResult:
    """Evaluate registration quality and compute ISRO PS metric deliverables.

    Args:
        match_set: MatchSet containing raw matches and point coordinates.
        geometric_model: Estimated GeometricModel containing inlier mask and reprojection errors.
        reference_shape: (height, width) of reference image canvas.
        grid_rows: Number of grid rows for coverage evaluation.
        grid_cols: Number of grid columns for coverage evaluation.
        processing_time_seconds: Elapsed execution time.
        random_seed: Random seed used during pipeline run.
        pre_refinement_rmse_pixels: Pre-subpixel-refinement RMSE if refinement ran.
        post_refinement_rmse_pixels: Post-subpixel-refinement RMSE if refinement ran.
        reference_gsd_m: Ground Sampling Distance of reference raster in meters per pixel.
        raw_matches: Optional count of putative matches directly from feature matcher.
        selected_matches: Optional count of matches remaining after spatial selection.
        source_shape: Optional (height, width) of source canvas for domain checks.

    Returns:
        EvaluationResult populated with quantitative metrics.
    """
    resolved_raw = raw_matches if raw_matches is not None else (
        getattr(match_set, "raw_matches", 0)
        if getattr(match_set, "raw_matches", 0) > 0
        else len(match_set.source_points)
    )
    resolved_selected = selected_matches if selected_matches is not None else (
        getattr(match_set, "selected_matches", 0)
        if getattr(match_set, "selected_matches", 0) > 0
        else len(match_set.source_points)
    )
    total_matches = resolved_selected
    inliers_mask = (
        np.asarray(geometric_model.inlier_mask, dtype=bool)
        if geometric_model.inlier_mask is not None
        else None
    )
    if inliers_mask is not None and len(inliers_mask) > len(match_set.source_points):
        inliers_mask = inliers_mask[: len(match_set.source_points)]
    inlier_matches = int(np.sum(inliers_mask)) if inliers_mask is not None else 0

    inlier_ratio = (
        (float(inlier_matches) / float(resolved_selected))
        if resolved_selected > 0
        else 0.0
    )

    inlier_pts_src = np.zeros((0, 2), dtype=np.float64)
    inlier_pts_ref = np.zeros((0, 2), dtype=np.float64)
    finite_errors = np.zeros((0,), dtype=np.float64)

    if inlier_matches > 0 and inliers_mask is not None:
        raw_errors = geometric_model.reprojection_errors
        if raw_errors is not None:
            err_arr = np.asarray(raw_errors, dtype=np.float64)
            if len(err_arr) >= len(inliers_mask):
                err_arr = err_arr[: len(inliers_mask)]
                finite_errors = err_arr[inliers_mask]
                finite_errors = finite_errors[np.isfinite(finite_errors)]
        src_arr = np.asarray(match_set.source_points, dtype=np.float64)
        ref_arr = np.asarray(match_set.reference_points, dtype=np.float64)
        if len(src_arr) >= len(inliers_mask):
            inlier_pts_src = src_arr[: len(inliers_mask)][inliers_mask]
            inlier_pts_ref = ref_arr[: len(inliers_mask)][inliers_mask]

    if len(finite_errors) > 0:
        rmse = float(np.sqrt(np.mean(finite_errors**2)))
        median_err = float(np.median(finite_errors))
        p90_err = float(np.percentile(finite_errors, 90))
    else:
        rmse = None
        median_err = None
        p90_err = None

    # Compute physical residuals in meters if reference GSD is available.
    rmse_meters = (
        (rmse * reference_gsd_m)
        if (rmse is not None and reference_gsd_m is not None)
        else None
    )
    med_meters = (
        (median_err * reference_gsd_m)
        if (median_err is not None and reference_gsd_m is not None)
        else None
    )
    p90_meters = (
        (p90_err * reference_gsd_m)
        if (p90_err is not None and reference_gsd_m is not None)
        else None
    )

    coverage = compute_grid_coverage(
        inlier_points_xy=inlier_pts_ref,
        image_shape=reference_shape,
        grid_rows=grid_rows,
        grid_cols=grid_cols,
    )
    spatial_uniformity = coverage / 100.0

    # Backwards-compatible: when no explicit pre-refinement value is supplied,
    # report the model's pre/post RANSAC residual as the baseline RMSE.
    pre_rmse = (
        pre_refinement_rmse_pixels
        if pre_refinement_rmse_pixels is not None
        else rmse
    )

    unique_inlier_count = 0
    is_degenerate = False
    warning_reasons: list[str] = []

    if inlier_matches > 0 and inliers_mask is not None:
        unique_inlier_count = _count_unique_points(inlier_pts_src, radius=2.0)

        if unique_inlier_count < 6:
            warning_reasons.append(
                f"Underconstrained model: only {unique_inlier_count} unique inliers (< 6 required for statistical reliability)"
            )
            is_degenerate = True

        # Check displacement-vector consistency for near-translation models.
        # Transformations with meaningful scale/rotation naturally produce
        # opposing displacements across the canvas and are exempted.
        finite_pts_mask = np.all(np.isfinite(inlier_pts_src), axis=1) & np.all(
            np.isfinite(inlier_pts_ref), axis=1
        )
        if np.sum(finite_pts_mask) >= 2:
            src_f = inlier_pts_src[finite_pts_mask]
            ref_f = inlier_pts_ref[finite_pts_mask]
            dx = ref_f[:, 0] - src_f[:, 0]
            dy = ref_f[:, 1] - src_f[:, 1]
            mag = np.hypot(dx, dy)
            med_mag = float(np.median(mag)) if len(mag) > 0 else 0.0
            tol = max(2.0, 0.5 * med_mag)
            has_opposing = (
                (np.any(dx > tol) and np.any(dx < -tol))
                or (np.any(dy > tol) and np.any(dy < -tol))
            )

            if has_opposing:
                scale_disp, rot_deg = _estimate_linear_scale_and_rotation(
                    geometric_model.transform_matrix
                )
                if not (scale_disp > 0.05 or rot_deg > 3.0):
                    warning_reasons.append(
                        "Inconsistent displacement vectors: opposing directions detected in inlier set"
                    )
                    is_degenerate = True

        # Check homography projective singularity / folding on the SOURCE domain,
        # because H maps source -> reference.
        H = geometric_model.transform_matrix
        if (
            H is not None
            and getattr(geometric_model, "model_type", "homography") == "homography"
        ):
            H_arr = np.asarray(H, dtype=np.float64)
            if H_arr.shape == (3, 3) and np.all(np.isfinite(H_arr)) and abs(H_arr[2, 2]) > 1e-12:
                H_norm = H_arr / H_arr[2, 2]
                if source_shape is None:
                    finite_src = inlier_pts_src[
                        np.all(np.isfinite(inlier_pts_src), axis=1)
                    ]
                    if len(finite_src) > 0:
                        src_w = max(1.0, float(np.max(finite_src[:, 0])) + 1.0)
                        src_h = max(1.0, float(np.max(finite_src[:, 1])) + 1.0)
                    else:
                        src_h, src_w = float(reference_shape[0]), float(reference_shape[1])
                else:
                    src_h, src_w = float(source_shape[0]), float(source_shape[1])
                corners = np.array(
                    [[0.0, 0.0], [src_w, 0.0], [src_w, src_h], [0.0, src_h]],
                    dtype=np.float64,
                )
                denoms = (
                    H_norm[2, 0] * corners[:, 0]
                    + H_norm[2, 1] * corners[:, 1]
                    + H_norm[2, 2]
                )
                if (
                    not np.all(np.isfinite(denoms))
                    or np.any(denoms <= 0.05)
                    or (np.min(denoms) * np.max(denoms) <= 0)
                ):
                    warning_reasons.append(
                        "Homography projective singularity: denominator approaches or crosses zero within source canvas"
                    )
                    is_degenerate = True
    else:
        is_degenerate = True
        warning_reasons.append("Zero inliers established")

    quality_warning = "; ".join(warning_reasons) if warning_reasons else None

    return EvaluationResult(
        total_matches=total_matches,
        inlier_matches=inlier_matches,
        inlier_ratio=inlier_ratio,
        rmse_pixels=rmse,
        median_error_pixels=median_err,
        coverage=coverage,
        spatial_uniformity=spatial_uniformity,
        processing_time_seconds=processing_time_seconds,
        random_seed=random_seed,
        pre_refinement_rmse_pixels=pre_rmse,
        post_refinement_rmse_pixels=post_refinement_rmse_pixels,
        unique_inlier_count=unique_inlier_count,
        is_degenerate=is_degenerate,
        quality_warning=quality_warning,
        reference_gsd_m=reference_gsd_m,
        rmse_meters=rmse_meters,
        median_error_meters=med_meters,
        p90_error_pixels=p90_err,
        p90_error_meters=p90_meters,
        raw_matches=resolved_raw,
        selected_matches=resolved_selected,
        requested_model=getattr(geometric_model, "requested_model", None),
        selected_model=getattr(
            geometric_model, "selected_model", getattr(geometric_model, "model_type", None)
        ),
        fallback_reason=getattr(geometric_model, "fallback_reason", None),
    )
