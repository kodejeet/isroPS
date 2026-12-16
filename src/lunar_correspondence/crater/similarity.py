"""Similarity invariants and CNSF structural distance calculation.

Faithfully implements Section 2.3 and Section 2.4 of the CNSFM paper:
'Robust Feature Matching of Multi-Illumination Lunar Orbiter Images Based on Crater Neighborhood Structure'
Remote Sensing 2025, 17, 2302. DOI: 10.3390/rs17132302.

Parameters from the paper:
- eta: Angular tolerance threshold in degrees (paper default: 25.0 deg).
- delta: Distance ratio tolerance (paper default: 3.0 / relative diff tolerance).
- rho: Maximum allowable scale disparity factor (paper default: 3.0).
- xi_min: Minimum number of matched neighbors required for a valid CNSF pair (paper default: 3).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from lunar_correspondence.crater.types import CNSF, CNSFMatch


def wrap_angle_deg(angle_deg: float) -> float:
    """Normalize angle to [-180, 180] degrees."""
    return (angle_deg + 180.0) % 360.0 - 180.0


def compute_angle_difference(angle1_rad: float, angle2_rad: float) -> float:
    """Compute shortest angular difference in degrees between two angles in radians."""
    diff_deg = math.degrees(angle1_rad - angle2_rad)
    return abs(wrap_angle_deg(diff_deg))


def match_single_cnsf_pair(
    cnsf_src: CNSF,
    cnsf_ref: CNSF,
    eta_deg: float = 25.0,
    rho_scale: float = 3.0,
    xi_min: int = 3,
    expected_scale: float = 1.0,
) -> CNSFMatch | None:
    """Evaluate structural similarity between a pair of CNSFs under similarity transformation.

    Section 2.3 & 2.4 of CNSFM:
    Tolerates missing or false crater detections by finding a maximal consistent subset
    of corresponding neighbor craters that preserve relative angles and scale ratios.

    Args:
        cnsf_src: Source CNSF.
        cnsf_ref: Reference CNSF.
        eta_deg: Maximum angular discrepancy threshold in degrees (paper default: 25 deg).
        rho_scale: Maximum allowable scale ratio disparity relative to expected scale
            (paper default: 3.0).
        xi_min: Minimum corresponding neighbors required (paper default: 3).
        expected_scale: Expected reference/source pixel distance ratio from the sensor
            GSD ratio (``source_gsd_m / reference_gsd_m``). Normalizing the observed
            pixel scale by this factor makes ``rho_scale`` physically meaningful across
            sensors with different ground sampling distances (e.g. TMC-2 5.48 m/px vs
            LROC NAC 0.928 m/px). Defaults to 1.0 for same-GSD comparisons.

    Returns:
        CNSFMatch if structurally consistent, None otherwise.
    """
    k_src = len(cnsf_src.neighbor_craters)
    k_ref = len(cnsf_ref.neighbor_craters)

    if k_src < xi_min or k_ref < xi_min:
        return None

    try:
        expected_scale = float(expected_scale)
    except (TypeError, ValueError):
        expected_scale = 1.0
    if not math.isfinite(expected_scale) or expected_scale <= 0.0:
        expected_scale = 1.0

    # Check overall scale compatibility between neighborhoods, normalized by the
    # expected pixel scale implied by the GSD ratio.
    mean_dist_src = float(np.mean(cnsf_src.distances)) if len(cnsf_src.distances) else 0.0
    mean_dist_ref = float(np.mean(cnsf_ref.distances)) if len(cnsf_ref.distances) else 0.0
    if mean_dist_src <= 1e-4 or mean_dist_ref <= 1e-4:
        return None

    scale_est = (mean_dist_ref / mean_dist_src) / expected_scale
    if scale_est > rho_scale or scale_est < (1.0 / rho_scale):
        return None

    best_matched_pairs: list[tuple[int, int]] = []
    min_structural_dist = float("inf")

    # Try aligning reference neighbor u with source neighbor i to determine candidate rotation
    # Section 2.4: Structural matching
    for i in range(min(5, k_src)):
        theta_src_i = cnsf_src.angles[i]
        d_src_i = cnsf_src.distances[i]

        for u in range(min(5, k_ref)):
            theta_ref_u = cnsf_ref.angles[u]
            d_ref_u = cnsf_ref.distances[u]

            # Candidate rotation angle aligning i to u
            delta_rot = theta_ref_u - theta_src_i
            raw_scale = d_ref_u / max(1e-4, d_src_i)
            normalized_scale = raw_scale / expected_scale

            if normalized_scale > rho_scale or normalized_scale < (1.0 / rho_scale):
                continue

            # Check how many other neighbors align under (delta_rot, raw_scale)
            matched_pairs: list[tuple[int, int]] = [(i, u)]
            used_ref = {u}
            angular_errs: list[float] = [0.0]
            dist_errs: list[float] = [0.0]

            for s_idx in range(k_src):
                if s_idx == i:
                    continue
                exp_rot_angle = cnsf_src.angles[s_idx] + delta_rot
                exp_dist = cnsf_src.distances[s_idx] * raw_scale

                # Find best matching unused neighbor in reference
                best_r_idx = -1
                best_r_err = float("inf")

                for r_idx in range(k_ref):
                    if r_idx in used_ref:
                        continue
                    ang_diff = compute_angle_difference(exp_rot_angle, cnsf_ref.angles[r_idx])
                    if ang_diff > eta_deg:
                        continue

                    # Relative distance ratio difference
                    d_ratio = abs(exp_dist - cnsf_ref.distances[r_idx]) / max(1e-4, exp_dist)
                    if d_ratio > 0.40:  # 40% distance tolerance
                        continue

                    composite_err = ang_diff + d_ratio * 50.0
                    if composite_err < best_r_err:
                        best_r_err = composite_err
                        best_r_idx = r_idx

                if best_r_idx != -1:
                    matched_pairs.append((s_idx, best_r_idx))
                    used_ref.add(best_r_idx)
                    angular_errs.append(compute_angle_difference(exp_rot_angle, cnsf_ref.angles[best_r_idx]))
                    dist_errs.append(abs(exp_dist - cnsf_ref.distances[best_r_idx]) / max(1e-4, exp_dist))

            if len(matched_pairs) >= xi_min:
                # CNSF distance metric: Eq. (8) in CNSFM paper
                m = len(matched_pairs)
                w1 = 0.5
                w2 = 0.02
                w3 = 1.0
                d_cnsf = (
                    w1 * float(np.mean(dist_errs))
                    + w2 * float(np.mean(angular_errs))
                    + w3 * (1.0 - float(m) / float(max(k_src, k_ref)))
                )

                if d_cnsf < min_structural_dist:
                    min_structural_dist = d_cnsf
                    best_matched_pairs = matched_pairs

    if len(best_matched_pairs) >= xi_min:
        return CNSFMatch(
            src_idx=cnsf_src.index,
            ref_idx=cnsf_ref.index,
            matched_neighbors=best_matched_pairs,
            structural_distance=min_structural_dist,
            is_valid=True,
        )

    return None
