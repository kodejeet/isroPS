"""RANSAC robust transform matrix estimation.

Gloss:
- RANSAC: Random Sample Consensus - iterative algorithm that estimates a geometric transformation model
  while filtering out outlier matches caused by shadow artifacts or texture repetition.

CRITICAL CONVENTION:
pts_src and pts_ref are shape (N, 2), enforcing (x, y) = (col, row) coordinates.
"""

from __future__ import annotations

import cv2
import numpy as np

from lunar_correspondence.geometry.homography import compute_reprojection_errors
from lunar_correspondence.io.metadata import GeometricModel, MatchSet


def _is_collinear(points: np.ndarray, tol: float = 1e-4) -> bool:
    if len(points) < 3:
        return True
    pts_centered = np.asarray(points, dtype=np.float64)
    if not np.all(np.isfinite(pts_centered)):
        return True
    pts_centered = pts_centered - np.mean(pts_centered, axis=0)
    try:
        s = np.linalg.svd(pts_centered, compute_uv=False)
    except np.linalg.LinAlgError:
        return True
    return len(s) < 2 or s[1] / max(1e-12, s[0]) < tol


def is_valid_homography(
    H: np.ndarray | None,
    domain_size: tuple[int, int] | None = None,
    ref_size: tuple[int, int] | None = None,
) -> bool:
    """Validate that homography H maps the source domain without singularities or extreme folding.

    Args:
        H: 3x3 homography mapping source ``(x, y)`` to reference ``(x, y)``.
        domain_size: Source canvas ``(width, height)``. If provided, source corners and
            centre are checked for projective denominator sign changes and folding.
        ref_size: Optional reference canvas ``(width, height)`` for loose bounds checks.
    """
    if H is None:
        return False
    H = np.asarray(H, dtype=np.float64)
    if H.shape == (2, 3):
        H = np.vstack([H, [0.0, 0.0, 1.0]])
    if H.shape != (3, 3) or not np.all(np.isfinite(H)):
        return False
    if abs(H[2, 2]) < 1e-12:
        return False

    H_norm = H / H[2, 2]
    det = float(np.linalg.det(H_norm[:2, :2]))
    if not np.isfinite(det) or det <= 1e-4 or det >= 1e4:
        return False

    if domain_size is not None:
        if len(domain_size) != 2:
            return False
        w, h = float(domain_size[0]), float(domain_size[1])
        if w <= 0 or h <= 0 or not np.isfinite(w) or not np.isfinite(h):
            return False
        corners = np.array(
            [[0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1], [w / 2.0, h / 2.0, 1]],
            dtype=np.float64,
        )
        denoms = corners @ H_norm[2, :]
        if not np.all(np.isfinite(denoms)) or np.any(denoms <= 1e-4):
            return False
        if np.min(denoms) < 0.02 or np.max(denoms) > 50.0:
            return False

        mapped = corners[:4] @ H_norm.T
        if np.any(np.abs(mapped[:, 2]) < 1e-12):
            return False
        mapped_xy = mapped[:, :2] / mapped[:, 2:3]
        if np.any(~np.isfinite(mapped_xy)):
            return False

        # Source corners must map to a convex, positively oriented quadrilateral
        # (a folded or bow-tie quad indicates an unphysical projective mapping).
        edges = np.roll(mapped_xy, -1, axis=0) - mapped_xy
        next_edges = np.roll(edges, -1, axis=0)
        cross = edges[:, 0] * next_edges[:, 1] - edges[:, 1] * next_edges[:, 0]
        if np.any(cross <= 0):
            return False

        if ref_size is not None:
            ref_w, ref_h = float(ref_size[0]), float(ref_size[1])
            if ref_w > 0 and ref_h > 0:
                if np.any(mapped_xy[:, 0] < -2.0 * ref_w) or np.any(
                    mapped_xy[:, 0] > 3.0 * ref_w
                ):
                    return False
                if np.any(mapped_xy[:, 1] < -2.0 * ref_h) or np.any(
                    mapped_xy[:, 1] > 3.0 * ref_h
                ):
                    return False

    return True


def _refit_homography(pts_src: np.ndarray, pts_ref: np.ndarray) -> np.ndarray | None:
    """Least-squares homography refit on the full consensus set (non-minimal)."""
    if len(pts_src) < 4 or _is_collinear(pts_src) or _is_collinear(pts_ref):
        return None
    try:
        H, _ = cv2.findHomography(
            np.asarray(pts_src, dtype=np.float64),
            np.asarray(pts_ref, dtype=np.float64),
            method=0,
        )
    except cv2.error:
        return None
    if H is None or not np.all(np.isfinite(H)):
        return None
    return H


def _refit_affine(pts_src: np.ndarray, pts_ref: np.ndarray) -> np.ndarray | None:
    """Deterministic least-squares affine refit on a non-minimal consensus set.

    Uses NumPy ``lstsq`` rather than ``cv2.estimateAffine2D(method=0)`` because
    OpenCV 5.x rejects ``method=0`` with an unsupported-method error.
    """
    if len(pts_src) < 3 or _is_collinear(pts_src) or _is_collinear(pts_ref):
        return None
    src = np.asarray(pts_src, dtype=np.float64)
    dst = np.asarray(pts_ref, dtype=np.float64)
    if (
        src.ndim != 2
        or dst.ndim != 2
        or src.shape[1] != 2
        or dst.shape[1] != 2
        or len(src) != len(dst)
        or not np.all(np.isfinite(src))
        or not np.all(np.isfinite(dst))
    ):
        return None
    design = np.column_stack([src, np.ones(len(src), dtype=np.float64)])
    try:
        coeffs, _, rank, _ = np.linalg.lstsq(design, dst, rcond=None)
    except np.linalg.LinAlgError:
        return None
    if rank < 3 or coeffs.shape != (3, 2):
        return None
    M = coeffs.T.astype(np.float64)
    if not np.all(np.isfinite(M)):
        return None
    return M


def _derive_domain_size(pts: np.ndarray) -> tuple[float, float] | None:
    finite = pts[np.all(np.isfinite(pts), axis=1)]
    if len(finite) == 0:
        return None
    # Add a small margin so points lying on the bottom/right canvas edge are valid.
    max_x = float(np.max(finite[:, 0]))
    max_y = float(np.max(finite[:, 1]))
    return (max(1.0, max_x + 1.0), max(1.0, max_y + 1.0))


def estimate_geometric_model(
    match_set: MatchSet,
    model_type: str = "homography",
    reproj_threshold: float = 3.0,
    max_iters: int = 2000,
    confidence: float = 0.99,
    random_seed: int | None = 42,
    domain_size: tuple[int, int] | None = None,
    ref_size: tuple[int, int] | None = None,
) -> GeometricModel:
    """Estimate robust GeometricModel (Homography or Affine) using RANSAC.

    Args:
        match_set: MatchSet containing source_points and reference_points in (x, y) coordinates.
        model_type: "homography" or "affine".
        reproj_threshold: Maximum allowable reprojection error in pixels for RANSAC inliers.
        max_iters: Maximum RANSAC iteration count.
        confidence: Desired RANSAC confidence level (0.0 to 1.0).
        random_seed: Optional seed for reproducible RANSAC sampling.
        domain_size: Optional source canvas ``(width, height)`` for geometry validation.
        ref_size: Optional reference canvas ``(width, height)`` for geometry validation.

    Returns:
        GeometricModel instance with transform matrix, inlier mask, and reprojection errors.
    """
    requested_model = model_type.lower()
    pts_src = np.asarray(match_set.source_points, dtype=np.float64)
    pts_ref = np.asarray(match_set.reference_points, dtype=np.float64)

    if random_seed is not None:
        cv2.setRNGSeed(int(random_seed))
        np.random.seed(int(random_seed))

    if len(pts_src) < 4 or not np.all(np.isfinite(pts_src)) or not np.all(np.isfinite(pts_ref)):
        n = len(pts_src)
        return GeometricModel(
            transform_matrix=np.eye(3, dtype=np.float32),
            model_type=requested_model,
            inlier_mask=np.zeros(n, dtype=bool),
            reprojection_errors=np.zeros(n, dtype=np.float32),
            estimator_name="RANSAC",
            requested_model=requested_model,
            selected_model=requested_model,
            fallback_reason="Insufficient or non-finite correspondences",
        )

    if domain_size is None:
        domain_size = _derive_domain_size(pts_src)

    selected_model = requested_model
    fallback_reason: str | None = None

    if requested_model == "affine":
        matrix, mask = cv2.estimateAffine2D(
            pts_src.astype(np.float32),
            pts_ref.astype(np.float32),
            method=cv2.RANSAC,
            ransacReprojThreshold=reproj_threshold,
            maxIters=max_iters,
            confidence=confidence,
        )
        if matrix is None:
            H = np.eye(3, dtype=np.float32)
            errors = compute_reprojection_errors(pts_src, pts_ref, H)
            inlier_mask = np.zeros(len(pts_src), dtype=bool)
        else:
            H = np.vstack([matrix, [0.0, 0.0, 1.0]]).astype(np.float64)
            errors = compute_reprojection_errors(pts_src, pts_ref, H)
            inlier_mask = (
                mask.ravel().astype(bool)
                if mask is not None
                else (errors <= reproj_threshold)
            )
            if int(np.sum(inlier_mask)) >= 3:
                refit = _refit_affine(pts_src[inlier_mask], pts_ref[inlier_mask])
                if refit is not None:
                    H_refit = np.vstack([refit, [0.0, 0.0, 1.0]])
                    errors_refit = compute_reprojection_errors(pts_src, pts_ref, H_refit)
                    refit_mask = errors_refit <= reproj_threshold
                    if int(np.sum(refit_mask)) >= int(np.sum(inlier_mask)):
                        H, errors, inlier_mask = H_refit, errors_refit, refit_mask
            H = H.astype(np.float32)
    else:
        H, mask = cv2.findHomography(
            pts_src.astype(np.float32),
            pts_ref.astype(np.float32),
            method=cv2.RANSAC,
            ransacReprojThreshold=reproj_threshold,
            maxIters=max_iters,
            confidence=confidence,
        )

        if H is not None and mask is not None and int(mask.sum()) >= 4:
            sel = mask.ravel().astype(bool)
            refit = _refit_homography(pts_src[sel], pts_ref[sel])
            if refit is not None and is_valid_homography(
                refit, domain_size=domain_size, ref_size=ref_size
            ):
                errors_refit = compute_reprojection_errors(pts_src, pts_ref, refit)
                refit_mask = errors_refit <= reproj_threshold
                if int(np.sum(refit_mask)) >= int(mask.sum()):
                    H = refit
                    mask = refit_mask.reshape(-1, 1)

        h_valid = is_valid_homography(
            H, domain_size=domain_size, ref_size=ref_size
        )
        h_inliers = int(mask.sum()) if (mask is not None and h_valid) else 0

        # If homography is degenerate or poorly supported (<6 inliers), try affine.
        if (not h_valid or h_inliers < 6) and len(pts_src) >= 3:
            matrix, aff_mask = cv2.estimateAffine2D(
                pts_src.astype(np.float32),
                pts_ref.astype(np.float32),
                method=cv2.RANSAC,
                ransacReprojThreshold=reproj_threshold,
                maxIters=max_iters,
                confidence=confidence,
            )
            aff_inliers = int(aff_mask.sum()) if aff_mask is not None else 0
            if matrix is not None and aff_inliers >= 3:
                if int(aff_inliers) >= h_inliers or not h_valid:
                    H_aff = np.vstack([matrix, [0.0, 0.0, 1.0]]).astype(np.float64)
                    aff_sel = aff_mask.ravel().astype(bool)
                    refit_aff = _refit_affine(pts_src[aff_sel], pts_ref[aff_sel])
                    if refit_aff is not None:
                        H_aff_refit = np.vstack([refit_aff, [0.0, 0.0, 1.0]])
                        err_aff_refit = compute_reprojection_errors(
                            pts_src, pts_ref, H_aff_refit
                        )
                        aff_refit_mask = err_aff_refit <= reproj_threshold
                        if int(np.sum(aff_refit_mask)) >= int(aff_inliers):
                            H_aff = H_aff_refit
                            aff_mask = aff_refit_mask.reshape(-1, 1)
                    H = H_aff
                    mask = aff_mask
                    selected_model = "affine"
                    fallback_reason = (
                        "Homography invalid or underconstrained; affine fallback selected"
                    )

        if H is None or not np.all(np.isfinite(H)):
            H = np.eye(3, dtype=np.float32)
            errors = compute_reprojection_errors(pts_src, pts_ref, H)
            inlier_mask = np.zeros(len(pts_src), dtype=bool)
        else:
            H = np.asarray(H, dtype=np.float32)
            errors = compute_reprojection_errors(pts_src, pts_ref, H)
            inlier_mask = (
                mask.ravel().astype(bool)
                if mask is not None
                else (errors <= reproj_threshold)
            )

    return GeometricModel(
        transform_matrix=H,
        model_type=selected_model,
        inlier_mask=inlier_mask,
        reprojection_errors=errors,
        estimator_name="RANSAC",
        requested_model=requested_model,
        selected_model=selected_model,
        fallback_reason=fallback_reason,
    )
