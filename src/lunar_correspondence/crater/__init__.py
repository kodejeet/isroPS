"""CNSFM-inspired crater neighborhood structural verification package."""

from lunar_correspondence.crater.detector import (
    CombinedCraterDetector,
    CraterDetector,
    CraterDetectorUnavailableError,
    RadialGradientCraterDetector,
    YOLOv9CraterDetector,
)
from lunar_correspondence.crater.neighborhood import build_cnsfs
from lunar_correspondence.crater.similarity import match_single_cnsf_pair
from lunar_correspondence.crater.types import (
    CNSF,
    CNSFMatch,
    CraterCorrespondence,
    CraterDetection,
    CraterVerificationResult,
)
from lunar_correspondence.crater.verifier import (
    merge_and_deduplicate_craters,
    verify_crater_structure,
    verify_local_affine_consistency,
)

__all__ = [
    "CNSF",
    "CNSFMatch",
    "CombinedCraterDetector",
    "CraterCorrespondence",
    "CraterDetection",
    "CraterDetector",
    "CraterDetectorUnavailableError",
    "CraterVerificationResult",
    "RadialGradientCraterDetector",
    "YOLOv9CraterDetector",
    "build_cnsfs",
    "match_single_cnsf_pair",
    "merge_and_deduplicate_craters",
    "verify_crater_structure",
    "verify_local_affine_consistency",
]
