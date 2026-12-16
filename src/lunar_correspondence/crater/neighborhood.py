"""Crater Neighborhood Structure Feature (CNSF) construction module.

Faithfully implements Section 2.2 of the CNSFM paper:
'Robust Feature Matching of Multi-Illumination Lunar Orbiter Images Based on Crater Neighborhood Structure'
Remote Sensing 2025, 17, 2302. DOI: 10.3390/rs17132302.

For a central crater C_0, its CNSF is formed by identifying its K nearest neighboring craters
and recording their geometric invariants (relative distances, direction angles, and radii).
"""

from __future__ import annotations

import numpy as np

from lunar_correspondence.crater.types import CNSF, CraterDetection


def build_cnsfs(
    craters: list[CraterDetection],
    k: int = 15,
) -> list[CNSF]:
    """Construct Crater Neighborhood Structure Features for all craters in an image.

    Args:
        craters: List of detected CraterDetection instances.
        k: Number of nearest neighboring craters to include in each CNSF (paper default: 15).

    Returns:
        List of CNSF objects.
    """
    n_craters = len(craters)
    if n_craters < 4:  # Need at least central crater + 3 neighbors for a geometric basis
        return []

    # Actual number of neighbors to query is min(k, n_craters - 1)
    actual_k = min(k, n_craters - 1)
    if actual_k < 3:
        return []

    coords = np.array([[c.x, c.y] for c in craters], dtype=np.float64)  # (N, 2)

    cnsf_list: list[CNSF] = []

    for i in range(n_craters):
        center = craters[i]
        c_xy = coords[i]

        # Compute Euclidean distances to all other craters
        diffs = coords - c_xy
        dists = np.hypot(diffs[:, 0], diffs[:, 1])

        # Exclude self by setting distance to infinity
        dists[i] = np.inf

        # Find indices of K nearest neighbors
        neighbor_indices = np.argsort(dists)[:actual_k]

        neighbor_craters = [craters[idx] for idx in neighbor_indices]
        neighbor_dists = dists[neighbor_indices].astype(np.float64)

        # Direction angles relative to central crater: theta_i = atan2(y_i - y_0, x_i - x_0)
        n_diffs = coords[neighbor_indices] - c_xy
        angles = np.arctan2(n_diffs[:, 1], n_diffs[:, 0]).astype(np.float64)

        radii = np.array([c.radius for c in neighbor_craters], dtype=np.float64)

        cnsf = CNSF(
            index=i,
            center_crater=center,
            neighbor_craters=neighbor_craters,
            distances=neighbor_dists,
            angles=angles,
            radii=radii,
            neighbor_indices=[int(idx) for idx in neighbor_indices],
        )
        cnsf_list.append(cnsf)

    return cnsf_list
