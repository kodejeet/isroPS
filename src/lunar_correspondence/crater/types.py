"""Data structures for CNSFM crater-neighborhood structural verification.

Conforms strictly to the mathematical formulation in:
'Robust Feature Matching of Multi-Illumination Lunar Orbiter Images Based on Crater Neighborhood Structure'
Remote Sensing 2025, 17, 2302. DOI: 10.3390/rs17132302.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class CraterDetection:
    """Individual crater detection in (x, y) = (col, row) coordinates."""

    x: float  # column coordinate
    y: float  # row coordinate
    radius: float  # estimated circular crater radius in pixels
    confidence: float = 1.0
    class_id: int = 0

    @property
    def xy(self) -> tuple[float, float]:
        return (self.x, self.y)

    @property
    def diameter(self) -> float:
        return 2.0 * self.radius


@dataclass
class CNSF:
    """Crater Neighborhood Structure Feature (CNSF).

    Defined by a central crater and its K nearest neighboring craters.
    Maintains relative geometric layout (distance and directional angle invariants).
    """

    index: int
    center_crater: CraterDetection
    neighbor_craters: list[CraterDetection]
    distances: np.ndarray  # (K,) Euclidean distances from center crater
    angles: np.ndarray  # (K,) Polar angles in [-pi, pi] from central crater reference
    radii: np.ndarray  # (K,) radii of neighboring craters
    neighbor_indices: list[int] = field(default_factory=list)


@dataclass
class CNSFMatch:
    """Pairwise correspondence between source CNSF and reference CNSF."""

    src_idx: int
    ref_idx: int
    matched_neighbors: list[tuple[int, int]]  # Pairs of (src_neighbor_idx, ref_neighbor_idx)
    structural_distance: float  # Computed CNSF distance D_cnsf
    local_affine: np.ndarray | None = None  # Estimated local geometric transformation matrix
    is_valid: bool = True


@dataclass
class CraterCorrespondence:
    """Consolidated crater-to-crater point correspondence."""

    src_xy: tuple[float, float]
    ref_xy: tuple[float, float]
    confidence: float
    support_count: int = 1


@dataclass
class CraterVerificationResult:
    """Comprehensive output of the CNSFM verification module."""

    status: str  # 'reinforced', 'rejected', 'insufficient_crater_evidence', 'unavailable'
    craters_src_count: int
    craters_ref_count: int
    cnsf_src_count: int
    cnsf_ref_count: int
    candidate_matches_count: int
    structurally_verified_count: int
    final_correspondences: list[CraterCorrespondence] = field(default_factory=list)
    crater_rmse: float | None = None
    mean_residual_px: float | None = None
    reason: str = ""
    detector_method: str = "radial_gradient"
    detector_available: bool = True
    parameters: dict[str, Any] = field(default_factory=dict)
