"""CNSF verification, mismatch removal, duplicate elimination, and geometric fusion.

Faithfully implements Section 2.5 of the CNSFM paper:
'Robust Feature Matching of Multi-Illumination Lunar Orbiter Images Based on Crater Neighborhood Structure'
Remote Sensing 2025, 17, 2302. DOI: 10.3390/rs17132302.

Parameters from the paper:
- epsilon: Pixel distance threshold for local geometric transformation consistency (paper default: 5.0 px).
- xi_min: Minimum number of corresponding neighbor craters (paper default: 3).
"""

from __future__ import annotations

import logging
import math
from typing import Any

import cv2
import numpy as np

from lunar_correspondence.crater.neighborhood import build_cnsfs
from lunar_correspondence.crater.similarity import match_single_cnsf_pair
from lunar_correspondence.crater.types import (
    CNSF,
    CNSFMatch,
    CraterCorrespondence,
    CraterDetection,
    CraterVerificationResult,
)
from lunar_correspondence.geometry.homography import compute_reprojection_errors

logger = logging.getLogger(__name__)


def _is_collinear(points: np.ndarray, tol: float = 1e-6) -> bool:
    """Return True if 2-D points are degenerate/collinear (or non-finite)."""
    if len(points) < 3:
        return True
    pts = np.asarray(points, dtype=np.float64)
    if not np.all(np.isfinite(pts)):
        return True
    centered = pts - np.mean(pts, axis=0)
    try:
        _, singular_values, _ = np.linalg.svd(centered)
    except np.linalg.LinAlgError:
        return True
    if len(singular_values) < 2 or singular_values[0] <= 1e-12:
        return True
    return bool(singular_values[1] / max(1e-12, singular_values[0]) < tol)


def verify_local_affine_consistency(
    cnsf_src: CNSF,
    cnsf_ref: CNSF,
    match: CNSFMatch,
    epsilon_px: float = 5.0,
) -> bool:
    """Verify local geometric transformation consistency for candidate CNSF match.

    Section 2.5 of CNSFM:
    Estimates a local affine transformation between the source neighborhood points and reference
    neighborhood points, and checks that inlier residuals do not exceed epsilon (paper default: 5.0 px).

    The check is deliberately non-vacuous: at least four correspondences
    (center crater + three matched neighbors) are required. With three points any
    correspondence triple fits an affine model exactly, so accepting a 3-point
    fit would provide zero mismatch rejection. The affine model is fitted by
    deterministic least squares on all candidate correspondences instead of a
    RANSAC subset that can fit any three points exactly and ignore an outlier.
    Both point sets must also span two dimensions (non-collinear).

    Args:
        cnsf_src: Source CNSF.
        cnsf_ref: Reference CNSF.
        match: Candidate CNSFMatch.
        epsilon_px: Maximum allowable local transformation residual (paper default: 5.0 px).

    Returns:
        True if locally geometrically consistent, False if mismatched.
    """
    pts_s = [cnsf_src.center_crater.xy]
    pts_r = [cnsf_ref.center_crater.xy]

    for s_idx, r_idx in match.matched_neighbors:
        if not (0 <= s_idx < len(cnsf_src.neighbor_craters)):
            return False
        if not (0 <= r_idx < len(cnsf_ref.neighbor_craters)):
            return False
        pts_s.append(cnsf_src.neighbor_craters[s_idx].xy)
        pts_r.append(cnsf_ref.neighbor_craters[r_idx].xy)

    arr_s = np.array(pts_s, dtype=np.float32)
    arr_r = np.array(pts_r, dtype=np.float32)
    n_pts = len(arr_s)

    # Center + at least 3 matched neighbors: a 3-point affine fit is exact and
    # therefore vacuous as a geometric consistency test.
    if n_pts < 4:
        return False
    if _is_collinear(arr_s) or _is_collinear(arr_r):
        return False

    # Deterministic least-squares affine fit over all correspondences.
    design = np.column_stack(
        [arr_s.astype(np.float64), np.ones(n_pts, dtype=np.float64)]
    )
    try:
        coeffs, _, rank, _ = np.linalg.lstsq(
            design, arr_r.astype(np.float64), rcond=None
        )
    except np.linalg.LinAlgError:
        return False
    if rank < 3 or coeffs.shape != (3, 2) or not np.all(np.isfinite(coeffs)):
        return False
    matrix = coeffs.T.astype(np.float32)  # shape (2, 3)

    linear = matrix[:, :2]
    det = float(np.linalg.det(linear))
    if not np.isfinite(det) or abs(det) < 1e-8:
        return False

    H_local = np.vstack([matrix, [0.0, 0.0, 1.0]])
    errors = compute_reprojection_errors(arr_s, arr_r, H_local)
    if len(errors) != n_pts or not np.all(np.isfinite(errors)):
        return False

    inlier_count = int(np.sum(errors <= float(epsilon_px)))
    min_inliers = max(3, int(math.ceil(0.75 * n_pts)))
    if inlier_count < min_inliers:
        return False

    match.local_affine = matrix
    return True


def merge_and_deduplicate_craters(
    cnsf_matches: list[tuple[CNSF, CNSF, CNSFMatch]],
) -> list[CraterCorrespondence]:
    """Merge valid CNSF correspondences and eliminate duplicate corresponding craters.

    Section 2.5 of CNSFM:
    Aggregates point correspondences established across all valid CNSFs, resolves one-to-many
    ambiguities by voting support and residual distance, and returns unique crater pairs.
    """
    pair_map: dict[tuple[int, int], int] = {}  # (src_c_idx, ref_c_idx) -> support count
    coord_s_map: dict[int, tuple[float, float]] = {}
    coord_r_map: dict[int, tuple[float, float]] = {}

    for cnsf_s, cnsf_r, match in cnsf_matches:
        # Central crater correspondence
        s_center_id = int(cnsf_s.index)
        r_center_id = int(cnsf_r.index)
        if s_center_id >= 0 and r_center_id >= 0:
            key = (s_center_id, r_center_id)
            pair_map[key] = pair_map.get(key, 0) + 1
            coord_s_map[s_center_id] = cnsf_s.center_crater.xy
            coord_r_map[r_center_id] = cnsf_r.center_crater.xy

        # Neighbor crater correspondences
        for s_n_idx, r_n_idx in match.matched_neighbors:
            if not (0 <= s_n_idx < len(cnsf_s.neighbor_craters)):
                continue
            if not (0 <= r_n_idx < len(cnsf_r.neighbor_craters)):
                continue
            s_crater = cnsf_s.neighbor_craters[s_n_idx]
            r_crater = cnsf_r.neighbor_craters[r_n_idx]
            s_c_idx = (
                int(cnsf_s.neighbor_indices[s_n_idx])
                if s_n_idx < len(cnsf_s.neighbor_indices)
                else int(getattr(s_crater, "index", -1))
            )
            r_c_idx = (
                int(cnsf_r.neighbor_indices[r_n_idx])
                if r_n_idx < len(cnsf_r.neighbor_indices)
                else int(getattr(r_crater, "index", -1))
            )
            if s_c_idx >= 0 and r_c_idx >= 0:
                n_key = (s_c_idx, r_c_idx)
                pair_map[n_key] = pair_map.get(n_key, 0) + 1
                coord_s_map[s_c_idx] = s_crater.xy
                coord_r_map[r_c_idx] = r_crater.xy

    # Enforce global one-to-one mapping deterministically: resolve support
    # conflicts by highest support count, then by stable index ordering. The
    # emitted correspondence always uses the selected (s_id, r_id) pair and its
    # matching coordinates/count (never a stale pre-conflict source index).
    ordered_pairs = sorted(
        pair_map.items(), key=lambda item: (-item[1], item[0][0], item[0][1])
    )
    used_src: set[int] = set()
    used_ref: set[int] = set()
    final_correspondences: list[CraterCorrespondence] = []

    for (s_id, r_id), count in ordered_pairs:
        if s_id in used_src or r_id in used_ref:
            continue
        if s_id not in coord_s_map or r_id not in coord_r_map:
            continue
        used_src.add(s_id)
        used_ref.add(r_id)
        conf = float(min(1.0, count / 3.0))
        final_correspondences.append(
            CraterCorrespondence(
                src_xy=coord_s_map[s_id],
                ref_xy=coord_r_map[r_id],
                confidence=conf,
                support_count=int(count),
            )
        )

    return final_correspondences


def verify_crater_structure(
    craters_src: list[CraterDetection] | None,
    craters_ref: list[CraterDetection] | None,
    transform_matrix: np.ndarray | None,
    config: dict[str, Any] | None = None,
    detector_method: str = "radial_gradient",
    detector_available: bool = True,
    source_gsd_m: float | None = None,
    reference_gsd_m: float | None = None,
) -> CraterVerificationResult:
    """Execute complete CNSFM structural verification pipeline and fuse with geometric model.

    Evaluates:
    1. K-nearest-neighbor CNSF construction.
    2. Similarity-invariant matching (angles and scale ratios).
    3. Local affine consistency filtering (mismatch removal).
    4. Duplicate crater elimination.
    5. Fusion with global transform matrix: checks whether crater correspondences reinforce or reject solution.

    Args:
        craters_src: Detected craters in source image (or None if detector was unavailable).
        craters_ref: Detected craters in reference image (or None if detector was unavailable).
        transform_matrix: 3x3 transformation matrix estimated by primary MAGSAC++ matcher.
        config: CNSFM hyperparameters (k, eta_deg, epsilon_px, xi_min, rho_scale,
            ratio_threshold, reproj_threshold, max_structural_dist).
        detector_method: Name of detector actually utilized ('yolov9' or 'radial_gradient').
        detector_available: Whether a crater detector was operational.
        source_gsd_m: Source ground sampling distance in m/px, used to normalize the
            expected pixel-scale ratio between source and reference crater neighborhoods.
        reference_gsd_m: Reference ground sampling distance in m/px.

    Returns:
        CraterVerificationResult with explicit status:
        - 'reinforced': crater structural consensus agrees with geometric model.
        - 'rejected': crater correspondences strongly contradict geometric solution.
        - 'insufficient_crater_evidence': too few detected craters to form confident CNSFs.
        - 'unavailable': crater detector was not available.
    """
    cfg = config or {}
    k = int(cfg.get("k", 15))
    eta_deg = float(cfg.get("eta_deg", 25.0))
    epsilon_px = float(cfg.get("epsilon_px", 5.0))
    xi_min = int(cfg.get("xi_min", 3))
    rho_scale = float(cfg.get("rho_scale", 3.0))
    reproj_threshold = float(cfg.get("reproj_threshold", 4.0))
    max_structural_dist = float(cfg.get("max_structural_dist", 0.60))
    ratio_threshold = float(cfg.get("ratio_threshold", 0.90))
    if not (0.0 < ratio_threshold <= 1.0):
        ratio_threshold = 0.90

    # Normalize pixel-space scale expectations by the GSD ratio so sensors with
    # different ground sampling distances (e.g. TMC-2 5.48 m/px vs LROC 0.928 m/px)
    # are compared in physically equivalent units.
    src_gsd = source_gsd_m if source_gsd_m is not None else cfg.get("source_gsd_m")
    ref_gsd = reference_gsd_m if reference_gsd_m is not None else cfg.get("reference_gsd_m")
    expected_scale = 1.0
    try:
        if (
            src_gsd is not None
            and ref_gsd is not None
            and float(src_gsd) > 0.0
            and float(ref_gsd) > 0.0
        ):
            expected_scale = float(src_gsd) / float(ref_gsd)
        elif cfg.get("expected_scale") is not None:
            expected_scale = float(cfg["expected_scale"])
        elif cfg.get("gsd_ratio") is not None:
            expected_scale = float(cfg["gsd_ratio"])
    except (TypeError, ValueError):
        expected_scale = 1.0
    if not math.isfinite(expected_scale) or expected_scale <= 0.0:
        expected_scale = 1.0

    params = {
        "k": k,
        "eta_deg": eta_deg,
        "epsilon_px": epsilon_px,
        "xi_min": xi_min,
        "rho_scale": rho_scale,
        "reproj_threshold": reproj_threshold,
        "max_structural_dist": max_structural_dist,
        "ratio_threshold": ratio_threshold,
        "expected_scale": expected_scale,
        "source_gsd_m": src_gsd,
        "reference_gsd_m": ref_gsd,
    }

    if craters_src is None or craters_ref is None or not detector_available:
        return CraterVerificationResult(
            status="unavailable",
            craters_src_count=0,
            craters_ref_count=0,
            cnsf_src_count=0,
            cnsf_ref_count=0,
            candidate_matches_count=0,
            structurally_verified_count=0,
            reason="Crater detector weights or framework unavailable.",
            detector_method=detector_method,
            detector_available=False,
            parameters=params,
        )

    n_src = len(craters_src)
    n_ref = len(craters_ref)

    if n_src < 4 or n_ref < 4:
        return CraterVerificationResult(
            status="insufficient_crater_evidence",
            craters_src_count=n_src,
            craters_ref_count=n_ref,
            cnsf_src_count=0,
            cnsf_ref_count=0,
            candidate_matches_count=0,
            structurally_verified_count=0,
            reason=f"Insufficient craters detected (< 4 craters: src={n_src}, ref={n_ref}).",
            detector_method=detector_method,
            detector_available=True,
            parameters=params,
        )

    # 1. Build CNSFs without mutating caller-owned CraterDetection objects.
    cnsfs_src = build_cnsfs(craters_src, k=k)
    cnsfs_ref = build_cnsfs(craters_ref, k=k)

    if not cnsfs_src or not cnsfs_ref:
        return CraterVerificationResult(
            status="insufficient_crater_evidence",
            craters_src_count=n_src,
            craters_ref_count=n_ref,
            cnsf_src_count=len(cnsfs_src),
            cnsf_ref_count=len(cnsfs_ref),
            candidate_matches_count=0,
            structurally_verified_count=0,
            reason="No valid CNSF neighborhoods could be formed.",
            detector_method=detector_method,
            detector_available=True,
            parameters=params,
        )

    # 2. Similarity-invariant structural matching with mutual best-match and
    # ratio filtering. Each source and reference CNSF must be the other's
    # unique best candidate and the best structural distance must be clearly
    # separated from the second-best candidate.
    src_best: dict[int, tuple[float, int, CNSFMatch]] = {}
    src_second: dict[int, float] = {}
    ref_best: dict[int, tuple[float, int]] = {}

    for s_i, s_cnsf in enumerate(cnsfs_src):
        for r_i, r_cnsf in enumerate(cnsfs_ref):
            match_candidate = match_single_cnsf_pair(
                s_cnsf,
                r_cnsf,
                eta_deg=eta_deg,
                rho_scale=rho_scale,
                xi_min=xi_min,
                expected_scale=expected_scale,
            )
            if match_candidate is None:
                continue
            dist = float(match_candidate.structural_distance)
            if not math.isfinite(dist) or dist > max_structural_dist:
                continue

            # Maintain top-2 structural distances per source CNSF.
            current_best = src_best.get(s_i)
            if current_best is None or dist < current_best[0]:
                previous_best = current_best[0] if current_best is not None else float("inf")
                previous_second = src_second.get(s_i, float("inf"))
                src_second[s_i] = min(previous_best, previous_second)
                src_best[s_i] = (dist, r_i, match_candidate)
            else:
                if dist < src_second.get(s_i, float("inf")):
                    src_second[s_i] = dist

            current_ref_best = ref_best.get(r_i)
            if current_ref_best is None or dist < current_ref_best[0]:
                ref_best[r_i] = (dist, s_i)

    candidate_matches: list[tuple[CNSF, CNSF, CNSFMatch]] = []
    for s_i in sorted(src_best.keys()):
        best_dist, r_i, match_candidate = src_best[s_i]
        ref_choice = ref_best.get(r_i)
        if ref_choice is None or ref_choice[1] != s_i:
            continue  # Not a mutual best match
        second_dist = src_second.get(s_i, float("inf"))
        if math.isfinite(second_dist):
            # Reject exact ties (ambiguous) and candidates failing the ratio margin.
            if second_dist <= best_dist + 1e-12:
                continue
            if best_dist > ratio_threshold * second_dist:
                continue
        candidate_matches.append((cnsfs_src[s_i], cnsfs_ref[r_i], match_candidate))

    # 3. Local affine transformation consistency check (mismatch removal)
    verified_matches: list[tuple[CNSF, CNSF, CNSFMatch]] = []
    for s_cnsf, r_cnsf, match in candidate_matches:
        if verify_local_affine_consistency(s_cnsf, r_cnsf, match, epsilon_px=epsilon_px):
            verified_matches.append((s_cnsf, r_cnsf, match))

    # 4. Merge correspondences & remove duplicates
    final_crater_corrs = merge_and_deduplicate_craters(verified_matches)

    # 5. Fusion with global transform matrix from MAGSAC++
    if len(final_crater_corrs) < xi_min:
        status = "insufficient_crater_evidence"
        reason = f"Only {len(final_crater_corrs)} consistent crater correspondences retained (< {xi_min})."
        crater_rmse = None
        mean_res = None
    elif transform_matrix is None or not np.all(np.isfinite(transform_matrix)):
        status = "insufficient_crater_evidence"
        reason = "Primary geometric transform matrix is invalid."
        crater_rmse = None
        mean_res = None
    else:
        pts_s = np.array([c.src_xy for c in final_crater_corrs], dtype=np.float32)
        pts_r = np.array([c.ref_xy for c in final_crater_corrs], dtype=np.float32)
        errors = compute_reprojection_errors(pts_s, pts_r, transform_matrix)

        inlier_mask = errors <= (reproj_threshold * 1.5)
        inlier_count = int(np.sum(inlier_mask))

        if inlier_count >= xi_min:
            inlier_errs = errors[inlier_mask]
            crater_rmse = float(np.sqrt(np.mean(inlier_errs**2)))
            med_err = float(np.median(inlier_errs))
            mean_res = float(np.mean(inlier_errs))
            status = "reinforced"
            reason = (
                f"Crater structural verification reinforced geometric consensus: "
                f"{inlier_count}/{len(final_crater_corrs)} craters verified, "
                f"inlier RMSE={crater_rmse:.2f} px (median={med_err:.2f} px)."
            )
        else:
            # Check if the crater correspondences form a cohesive alternative consensus
            # that statistically contradicts the primary geometric transformation
            has_alternative_consensus = False
            if len(pts_s) >= 4:
                cv2.setRNGSeed(42)
                _, alt_inliers = cv2.estimateAffine2D(
                    pts_s,
                    pts_r,
                    method=cv2.RANSAC,
                    ransacReprojThreshold=reproj_threshold * 1.5,
                )
                alt_count = int(np.sum(alt_inliers)) if alt_inliers is not None else 0
                min_alt_required = max(4, int(0.25 * len(pts_s)))
                if alt_count >= min_alt_required:
                    has_alternative_consensus = True

            if has_alternative_consensus:
                status = "rejected"
                med_err = float(np.median(errors))
                mean_res = float(np.mean(errors))
                crater_rmse = float(np.sqrt(np.mean(errors**2)))
                reason = (
                    f"Crater structural verification rejected geometric consensus: "
                    f"alternative crater consensus detected (median residual under primary model={med_err:.2f} px)."
                )
            else:
                status = "insufficient_crater_evidence"
                crater_rmse = None
                mean_res = None
                reason = (
                    f"Crater evidence insufficient to reinforce or reject primary consensus: "
                    f"only {inlier_count} crater correspondences agree with primary model (< {xi_min} required)."
                )

    return CraterVerificationResult(
        status=status,
        craters_src_count=n_src,
        craters_ref_count=n_ref,
        cnsf_src_count=len(cnsfs_src),
        cnsf_ref_count=len(cnsfs_ref),
        candidate_matches_count=len(candidate_matches),
        structurally_verified_count=len(verified_matches),
        final_correspondences=final_crater_corrs,
        crater_rmse=crater_rmse,
        mean_residual_px=mean_res,
        reason=reason,
        detector_method=detector_method,
        detector_available=detector_available,
        parameters=params,
    )
