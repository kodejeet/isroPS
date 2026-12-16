"""MAGSAC++ robust transform matrix estimation module.

References:
- Paper: Barath et al., 'MAGSAC++, a fast, reliable and accurate robust estimator', CVPR 2020.
- Implemented via OpenCV USAC framework (cv2.USAC_MAGSAC).

CRITICAL CONVENTION:
pts_src and pts_ref are shape (N, 2), enforcing (x, y) = (col, row) coordinates.
"""

from __future__ import annotations

import logging
from typing import Any

import cv2
import numpy as np

from lunar_correspondence.geometry.homography import compute_reprojection_errors
from lunar_correspondence.geometry.ransac import (
    _refit_affine,
    _refit_homography,
    is_valid_homography,
)
from lunar_correspondence.io.metadata import GeometricModel, MatchSet

logger = logging.getLogger(__name__)


def check_collinearity(points: np.ndarray, tol: float = 1e-4) -> bool:
    """Check if 2D points are approximately collinear.

    Args:
        points: (N, 2) array of coordinates.
        tol: Tolerance for singular value ratio.

    Returns:
        True if points lie on a line, False otherwise.
    """
    if len(points) < 3:
        return True
    pts = np.asarray(points, dtype=np.float64)
    if not np.all(np.isfinite(pts)):
        return True
    pts_centered = pts - np.mean(pts, axis=0)
    try:
        _, s, _ = np.linalg.svd(pts_centered)
    except np.linalg.LinAlgError:
        return True
    if len(s) < 2 or s[0] <= 1e-12:
        return True
    return bool(s[1] / max(1e-12, s[0]) < tol)


def _derive_domain_size(pts: np.ndarray) -> tuple[float, float]:
    finite = pts[np.all(np.isfinite(pts), axis=1)]
    if len(finite) == 0:
        return (1.0, 1.0)
    return (
        max(1.0, float(np.max(finite[:, 0])) + 1.0),
        max(1.0, float(np.max(finite[:, 1])) + 1.0),
    )


def _estimate_affine_magsac(
    pts_src_f: np.ndarray,
    pts_ref_f: np.ndarray,
    reproj_threshold: float,
    max_iters: int,
    confidence: float,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Run MAGSAC++ affine estimation with graceful fallback to RANSAC."""
    try:
        return cv2.estimateAffine2D(
            pts_src_f,
            pts_ref_f,
            method=cv2.USAC_MAGSAC,
            ransacReprojThreshold=reproj_threshold,
            maxIters=max_iters,
            confidence=confidence,
        )
    except cv2.error:
        return cv2.estimateAffine2D(
            pts_src_f,
            pts_ref_f,
            method=cv2.RANSAC,
            ransacReprojThreshold=reproj_threshold,
            maxIters=max_iters,
            confidence=confidence,
        )


def estimate_geometric_model_magsac(
    match_set: MatchSet,
    model_type: str = "homography",
    reproj_threshold: float = 3.0,
    max_iters: int = 2000,
    confidence: float = 0.99,
    random_seed: int | None = 42,
    domain_size: tuple[int, int] | None = None,
    ref_size: tuple[int, int] | None = None,
) -> GeometricModel:
    """Estimate robust GeometricModel using OpenCV MAGSAC++ (cv2.USAC_MAGSAC).

    Args:
        match_set: MatchSet containing source_points and reference_points in (x, y) coordinates.
        model_type: "homography" or "affine".
        reproj_threshold: Inlier threshold in pixels.
        max_iters: Maximum iteration budget.
        confidence: Desired statistical confidence level (0.0 to 1.0).
        random_seed: Optional seed for reproducible sampling.
        domain_size: Image (width, height) of source canvas for projective distortion validation.
        ref_size: Image (width, height) of reference canvas for bounds validation.

    Returns:
        GeometricModel with transform matrix, inlier mask, reprojection errors, and estimator metadata.
    """
    pts_src = np.asarray(match_set.source_points, dtype=np.float64)
    pts_ref = np.asarray(match_set.reference_points, dtype=np.float64)
    n_pts = len(pts_src)

    if random_seed is not None:
        cv2.setRNGSeed(random_seed)
        np.random.seed(random_seed)

    estimator_params = {
        "estimator": "MAGSAC++",
        "method": "cv2.USAC_MAGSAC",
        "reproj_threshold": float(reproj_threshold),
        "max_iters": int(max_iters),
        "confidence": float(confidence),
    }

    requested_model = model_type.lower()
    selected_model = requested_model
    fallback_reason: str | None = None
    min_pts = 3 if requested_model == "affine" else 4

    nonfinite = not np.all(np.isfinite(pts_src)) or not np.all(np.isfinite(pts_ref))
    if n_pts < 3 or nonfinite:
        return GeometricModel(
            transform_matrix=np.eye(3, dtype=np.float32),
            model_type=requested_model,
            inlier_mask=np.zeros(n_pts, dtype=bool),
            reprojection_errors=np.zeros(n_pts, dtype=np.float32),
            estimator_name="MAGSAC++",
            estimator_params=estimator_params,
            requested_model=requested_model,
            selected_model=requested_model,
            fallback_reason=f"Insufficient or non-finite correspondences ({n_pts} < {min_pts})",
        )

    # A homography needs 4 point correspondences; with 3 well-spread points an
    # affine model is the best supported fallback instead of failing outright.
    if requested_model != "affine" and n_pts < 4:
        selected_model = "affine"
        min_pts = 3
        fallback_reason = f"Homography underconstrained ({n_pts} points < 4 required)"
        logger.info(
            "MAGSAC++ fallback: requested=%s -> selected=%s (%s)",
            requested_model,
            selected_model,
            fallback_reason,
        )

    if domain_size is None:
        domain_size = _derive_domain_size(pts_src)

    # Degenerate collinear correspondences cannot constrain a 2D homography/affine.
    if check_collinearity(pts_src) or check_collinearity(pts_ref):
        logger.warning(
            "MAGSAC++: Collinear correspondences detected; rejecting degenerate geometry."
        )
        return GeometricModel(
            transform_matrix=np.eye(3, dtype=np.float32),
            model_type=selected_model,
            inlier_mask=np.zeros(n_pts, dtype=bool),
            reprojection_errors=compute_reprojection_errors(
                pts_src, pts_ref, np.eye(3, dtype=np.float64)
            ),
            estimator_name="MAGSAC++",
            estimator_params=estimator_params,
            requested_model=requested_model,
            selected_model=selected_model,
            fallback_reason=fallback_reason or "Collinear correspondences (degenerate geometry)",
        )

    pts_src_f = pts_src.astype(np.float32)
    pts_ref_f = pts_ref.astype(np.float32)

    if selected_model == "affine":
        matrix, mask = _estimate_affine_magsac(
            pts_src_f, pts_ref_f, reproj_threshold, max_iters, confidence
        )
        if matrix is None:
            H = np.eye(3, dtype=np.float32)
            errors = compute_reprojection_errors(pts_src, pts_ref, H)
            inlier_mask = np.zeros(n_pts, dtype=bool)
        else:
            H = np.vstack([matrix, [0.0, 0.0, 1.0]]).astype(np.float64)
            errors = compute_reprojection_errors(pts_src, pts_ref, H)
            inlier_mask = (
                mask.ravel().astype(bool)
                if mask is not None
                else (errors <= reproj_threshold)
            )
            # Final least-squares refit on the consensus set.
            if int(np.sum(inlier_mask)) >= 3:
                refit = _refit_affine(pts_src[inlier_mask], pts_ref[inlier_mask])
                if refit is not None:
                    H_refit = np.vstack([refit, [0.0, 0.0, 1.0]])
                    errors_refit = compute_reprojection_errors(
                        pts_src, pts_ref, H_refit
                    )
                    refit_mask = (
                        np.isfinite(errors_refit) & (errors_refit <= reproj_threshold)
                    )
                    if int(np.sum(refit_mask)) >= int(np.sum(inlier_mask)):
                        H = H_refit
                        errors = errors_refit
                        inlier_mask = refit_mask
            H = np.asarray(H, dtype=np.float32)
    else:
        H, mask = cv2.findHomography(
            pts_src_f,
            pts_ref_f,
            cv2.USAC_MAGSAC,
            reproj_threshold,
            maxIters=max_iters,
            confidence=confidence,
        )

        h_valid = is_valid_homography(H, domain_size=domain_size, ref_size=ref_size)
        h_inliers = int(mask.sum()) if (mask is not None and h_valid) else 0

        # Final least-squares refit on consensus before deciding whether fallback is needed.
        if H is not None and mask is not None and int(mask.sum()) >= 4:
            sel = mask.ravel().astype(bool)
            refit = _refit_homography(pts_src[sel], pts_ref[sel])
            if refit is not None and is_valid_homography(
                refit, domain_size=domain_size, ref_size=ref_size
            ):
                errors_refit = compute_reprojection_errors(pts_src, pts_ref, refit)
                refit_mask = (
                    np.isfinite(errors_refit) & (errors_refit <= reproj_threshold)
                )
                if int(np.sum(refit_mask)) >= int(mask.sum()):
                    H = refit
                    mask = refit_mask.reshape(-1, 1)
                    h_inliers = int(np.sum(refit_mask))

        # Fallback to affine only if homography is mathematically invalid or underconstrained (<4 inliers).
        # We do NOT switch to affine simply because affine has more inliers.
        if (not h_valid or h_inliers < 4) and n_pts >= 3:
            aff_matrix, aff_mask = _estimate_affine_magsac(
                pts_src_f, pts_ref_f, reproj_threshold, max_iters, confidence
            )
            if aff_matrix is not None:
                H = np.vstack([aff_matrix, [0.0, 0.0, 1.0]]).astype(np.float64)
                mask = aff_mask
                selected_model = "affine"
                min_pts = 3
                if int(np.sum(mask)) >= 3 if mask is not None else False:
                    sel_aff = mask.ravel().astype(bool)
                    refit_aff = _refit_affine(
                        pts_src[sel_aff], pts_ref[sel_aff]
                    )
                    if refit_aff is not None:
                        H_refit_aff = np.vstack([refit_aff, [0.0, 0.0, 1.0]])
                        err_refit_aff = compute_reprojection_errors(
                            pts_src, pts_ref, H_refit_aff
                        )
                        refit_aff_mask = (
                            np.isfinite(err_refit_aff)
                            & (err_refit_aff <= reproj_threshold)
                        )
                        if int(np.sum(refit_aff_mask)) >= int(np.sum(sel_aff)):
                            H = H_refit_aff
                            mask = refit_aff_mask.reshape(-1, 1)
                if not h_valid:
                    fallback_reason = (
                        "Homography invalid (projective singularity or canvas fold)"
                    )
                else:
                    fallback_reason = (
                        f"Homography underconstrained (inliers={h_inliers} < 4)"
                    )
                logger.info(
                    "MAGSAC++ fallback: requested=%s -> selected=%s (%s)",
                    requested_model,
                    selected_model,
                    fallback_reason,
                )

        if H is None or not np.all(np.isfinite(H)):
            H = np.eye(3, dtype=np.float32)
            errors = compute_reprojection_errors(pts_src, pts_ref, H)
            inlier_mask = np.zeros(n_pts, dtype=bool)
        else:
            H = np.asarray(H, dtype=np.float32)
            errors = compute_reprojection_errors(pts_src, pts_ref, H)
            inlier_mask = (
                mask.ravel().astype(bool)
                if mask is not None
                else (
                    np.isfinite(errors) & (errors <= reproj_threshold)
                )
            )

    # Guard against non-finite errors / inlier masks
    errors = np.nan_to_num(errors, nan=np.inf, posinf=np.inf, neginf=np.inf)
    if inlier_mask is not None:
        inlier_mask = np.asarray(inlier_mask, dtype=bool) & np.isfinite(errors)

    # Inlier collinearity check
    if inlier_mask is not None and np.sum(inlier_mask) >= min_pts:
        if check_collinearity(pts_src[inlier_mask]):
            logger.warning(
                "MAGSAC++: Inlier consensus set is collinear; geometry lacks 2D spatial constraint."
            )

    return GeometricModel(
        transform_matrix=H,
        model_type=selected_model,
        inlier_mask=inlier_mask,
        reprojection_errors=errors,
        estimator_name="MAGSAC++",
        estimator_params=estimator_params,
        requested_model=requested_model,
        selected_model=selected_model,
        fallback_reason=fallback_reason,
    )
