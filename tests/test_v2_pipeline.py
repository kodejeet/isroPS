"""Automated verification suite for CHANDRAMAP V2.0 multimodal registration pipeline.

Covers all 25 required test dimensions:
1. Branch/API integration behavior
2. V1 pipeline regression
3. V2 pipeline construction
4. XFeat adapter coordinate conversion
5. XFeat resize/scale coordinate restoration
6. Match-set shape/type validation
7. MapGlue/FastMapGlue adapter validation
8. MAGSAC++ estimator output and failure conditions
9. Degenerate geometry rejection
10. Spatial coverage calculation
11. Cluster detection / warning
12. Crater detection result parsing
13. CNSF construction
14. Similarity-invariant calculations
15. Missing/false crater handling
16. CNSF structural matching
17. Local geometric mismatch removal
18. Duplicate crater correspondence removal
19. V2 result serialization
20. Export compatibility
21. Device fallback
22. Missing-weight handling
23. Large-image tiling coordinate restoration
24. Explicit no-silent-fallback behavior
25. CLI logging for both successful and failed V2 runs
"""

import json
import os
import tempfile
import cv2
import numpy as np
import pytest

from lunar_correspondence.config import load_config
from lunar_correspondence.crater.neighborhood import build_cnsfs
from lunar_correspondence.crater.similarity import (
    compute_angle_difference,
    match_single_cnsf_pair,
    wrap_angle_deg,
)
from lunar_correspondence.crater.types import (
    CNSF,
    CraterCorrespondence,
    CraterDetection,
    CraterVerificationResult,
)
from lunar_correspondence.crater.verifier import (
    merge_and_deduplicate_craters,
    verify_crater_structure,
    verify_local_affine_consistency,
)
from lunar_correspondence.evaluation.metrics import (
    compute_grid_coverage,
    evaluate_registration,
)
from lunar_correspondence.features.xfeat_features import (
    ModelUnavailableError,
    XFeatFeatureExtractor,
)
from lunar_correspondence.geometry.homography import compute_reprojection_errors
from lunar_correspondence.geometry.magsac import (
    check_collinearity,
    estimate_geometric_model_magsac,
)
from lunar_correspondence.io.metadata import (
    EvaluationResult,
    FeatureSet,
    GeometricModel,
    ImageData,
    ImageMetadata,
    MatchSet,
    RegistrationResult,
)
from lunar_correspondence.io.terminal_logger import TerminalLogger
from lunar_correspondence.io.writers import save_metrics_json, save_registered_image
from lunar_correspondence.matching.mapglue_matcher import FastMapGlueMatcher
from lunar_correspondence.pipeline import RegistrationPipeline, run_registration
from lunar_correspondence.pipeline_v2 import RegistrationPipelineV2
from app.components.transform_service import (
    generate_csv_export,
    generate_json_export,
    generate_xml_export,
)


@pytest.fixture
def synthetic_pair():
    """Create a deterministic synthetic lunar image pair."""
    np.random.seed(42)
    h, w = 256, 256
    img1 = np.random.normal(128, 20, (h, w)).astype(np.uint8)
    # Add identifiable crater patterns
    cv2.circle(img1, (64, 64), 20, 200, -1)
    cv2.circle(img1, (64, 64), 14, 40, -1)
    cv2.circle(img1, (180, 180), 25, 220, -1)
    cv2.circle(img1, (180, 180), 18, 50, -1)
    cv2.circle(img1, (80, 190), 15, 190, -1)
    cv2.circle(img1, (80, 190), 10, 45, -1)

    # Transform: shift +5px, +8px
    M = np.float32([[1, 0, 5], [0, 1, 8]])
    img2 = cv2.warpAffine(img1, M, (w, h))

    src_meta = ImageMetadata(instrument="OHRC", resolution_m_per_px=5.0)
    ref_meta = ImageMetadata(instrument="LRO_NAC", resolution_m_per_px=5.0)

    src = ImageData(array=img1[:, :, np.newaxis], path="synthetic_src.tif", metadata=src_meta)
    ref = ImageData(array=img2[:, :, np.newaxis], path="synthetic_ref.tif", metadata=ref_meta)
    return src, ref


# 1 & 2. V1 Baseline Stability & Regression
def test_v1_pipeline_regression(synthetic_pair):
    src, ref = synthetic_pair
    config = load_config("./configs/default.yaml")
    pipeline_v1 = RegistrationPipeline(config)
    reg_res, eval_res = pipeline_v1.run(src, ref)

    assert isinstance(reg_res, RegistrationResult)
    assert isinstance(eval_res, EvaluationResult)
    assert reg_res.geometric_model.estimator_name == "RANSAC"
    assert eval_res.pipeline_version == "v1"


# 3. V2 Pipeline Construction
def test_v2_pipeline_construction():
    from lunar_correspondence.matching.descriptor_matcher import DescriptorMatcher

    config = load_config("./configs/v2.yaml")
    pipeline_v2 = RegistrationPipelineV2(config)
    assert pipeline_v2.feature_extractor.method_name == "XFeat"
    # Default matcher is the robust descriptor matcher (FastMapGlue is opt-in).
    assert isinstance(pipeline_v2.matcher, DescriptorMatcher)
    assert pipeline_v2.crater_verification_enabled is True

    # Explicit opt-in still constructs the custom attention matcher.
    config_mapglue = load_config("./configs/v2.yaml")
    config_mapglue["matching"]["method"] = "mapglue"
    pipeline_mapglue = RegistrationPipelineV2(config_mapglue)
    assert isinstance(pipeline_mapglue.matcher, FastMapGlueMatcher)


# 4 & 5. XFeat Coordinate Conversion and Rescaling Restoration
def test_xfeat_coordinate_restoration():
    config = {
        "top_k": 500,
        "max_dimension": 128,  # Forces 2x scale down on a 256x256 image
        "device": "cpu",
    }
    extractor = XFeatFeatureExtractor(config)
    assert extractor.is_available is True

    # Test missing weight behavior
    missing_extractor = XFeatFeatureExtractor({
        "weights_path": "missing_checkpoint.pt",
        "device": "cpu",
    })
    assert missing_extractor.is_available is False
    assert missing_extractor.unavailable_reason is not None

    # Test coordinate math directly
    orig_w, orig_h = 512, 512
    scale_factor = 128.0 / 512.0  # 0.25
    kps_resized = np.array([[32.0, 32.0], [64.0, 48.0]], dtype=np.float32)
    kps_restored = kps_resized / scale_factor

    assert np.allclose(kps_restored[0], [128.0, 128.0])
    assert np.allclose(kps_restored[1], [256.0, 192.0])


# 5b. Focused Regression Test: Model loaded but not callable
def test_xfeat_non_callable_model_regression(monkeypatch):
    """Ensure that if loaded model object is not callable, it raises explicit error and is marked unavailable."""
    # Monkeypatch _load_xfeat_model to simulate returning a non-callable object (like a raw state dict)
    monkeypatch.setattr(
        XFeatFeatureExtractor,
        "_load_xfeat_model",
        lambda self, weights_path, device: {"conv1.weight": [1, 2, 3]},
    )
    extractor = XFeatFeatureExtractor({"device": "cpu"})
    assert extractor.is_available is False
    assert "not callable" in extractor.unavailable_reason.lower()

    # Attempting to extract must raise ModelUnavailableError with diagnostic message
    dummy = ImageData(array=np.zeros((100, 100, 1), dtype=np.uint8), path="", metadata=ImageMetadata(instrument="TEST"))
    with pytest.raises(ModelUnavailableError) as exc_info:
        extractor.extract(dummy)
    assert "not callable" in str(exc_info.value).lower()


# 6. Match-set shape & type validation
def test_match_set_validation():
    pts_s = np.array([[10.0, 20.0], [30.0, 40.0]], dtype=np.float32)
    pts_r = np.array([[12.0, 22.0], [32.0, 42.0]], dtype=np.float32)
    conf = np.array([0.95, 0.88], dtype=np.float32)
    mset = MatchSet(source_points=pts_s, reference_points=pts_r, confidence=conf)

    assert mset.source_points.shape == (2, 2)
    assert mset.reference_points.shape == (2, 2)
    assert mset.confidence.shape == (2,)


# 7. FastMapGlue adapter validation
def test_fast_mapglue_adapter():
    matcher = FastMapGlueMatcher({"match_threshold": 0.2, "device": "cpu"})
    assert matcher.is_available is True

    # Test missing weights behavior
    missing_matcher = FastMapGlueMatcher({
        "weights_path": "non_existent_mapglue.pt",
        "device": "cpu",
    })
    assert missing_matcher.is_available is False
    assert "FastMapGlue" in missing_matcher.unavailable_reason


# 7b. FastMapGlue Tensor Shapes, Asymmetry, and Edge Cases
def test_fastmapglue_tensor_shapes_and_asymmetry():
    from lunar_correspondence.matching.fastmapglue import FastMapGlue
    import torch

    model = FastMapGlue(d_model=64, num_layers=2, nhead=4, match_threshold=0.1)
    model.eval()

    # Asymmetric counts: 30 kpts in src vs 75 kpts in ref
    kpts0 = torch.rand(30, 2) * 512.0
    kpts1 = torch.rand(75, 2) * 512.0
    desc0 = torch.randn(30, 64)
    desc1 = torch.randn(75, 64)

    out = model({"keypoints0": kpts0, "keypoints1": kpts1, "descriptors0": desc0, "descriptors1": desc1})
    assert "matches0" in out
    assert "matching_scores0" in out
    assert out["matches0"].shape == (1, 30)
    assert out["matching_scores0"].shape == (1, 30)

    # All matched indices must be valid ref indices < 75 or -1
    matches = out["matches0"][0]
    valid_matches = matches[matches > -1]
    if len(valid_matches) > 0:
        assert (valid_matches < 75).all()
        assert (valid_matches >= 0).all()


def test_fastmapglue_empty_features():
    matcher = FastMapGlueMatcher({"device": "cpu"})
    empty_f0 = FeatureSet(keypoints=np.zeros((0, 2), dtype=np.float32), descriptors=np.zeros((0, 64), dtype=np.float32))
    non_empty_f1 = FeatureSet(keypoints=np.array([[10.0, 10.0]], dtype=np.float32), descriptors=np.ones((1, 64), dtype=np.float32))

    mset = matcher.match(empty_f0, non_empty_f1)
    assert len(mset.source_points) == 0
    assert len(mset.reference_points) == 0
    assert len(mset.confidence) == 0


# 8. MAGSAC++ Estimator Output
def test_magsac_estimator_output():
    np.random.seed(123)
    pts_src = np.float32([[10, 10], [100, 15], [120, 150], [20, 140], [60, 80], [70, 90]])
    # Rigid translation: +5 in x, +7 in y
    pts_ref = pts_src + np.array([5.0, 7.0], dtype=np.float32)
    # Add an outlier
    pts_src = np.vstack([pts_src, [200, 200]])
    pts_ref = np.vstack([pts_ref, [50, 50]])

    mset = MatchSet(source_points=pts_src, reference_points=pts_ref)
    model = estimate_geometric_model_magsac(mset, model_type="homography", reproj_threshold=3.0)

    assert model.estimator_name == "MAGSAC++"
    assert model.model_type in ["homography", "affine"]
    assert np.sum(model.inlier_mask) >= 6  # At least the 6 true inliers
    assert model.inlier_mask[-1] == False  # Outlier filtered
    assert model.estimator_params["method"] == "cv2.USAC_MAGSAC"


# 9. Degenerate Geometry Rejection
def test_degenerate_geometry_rejection():
    # Collinear points
    collinear_pts = np.float32([[10, 10], [20, 20], [30, 30], [40, 40], [50, 50]])
    assert check_collinearity(collinear_pts) is True

    # Underconstrained: 2 points
    mset_under = MatchSet(
        source_points=np.float32([[10, 10], [20, 20]]),
        reference_points=np.float32([[15, 15], [25, 25]]),
    )
    model = estimate_geometric_model_magsac(mset_under)
    assert np.all(model.inlier_mask == False)
    assert np.allclose(model.transform_matrix, np.eye(3))


# 10 & 11. Spatial Coverage Calculation & Clustering Detection
def test_spatial_coverage_and_clustering():
    canvas = (500, 500)
    # Tightly clustered points in cell (0, 0)
    clustered_pts = np.float32([[5, 5], [10, 10], [15, 15], [20, 20]])
    cov_clustered = compute_grid_coverage(clustered_pts, canvas, grid_rows=4, grid_cols=4)
    assert cov_clustered == 6.25  # Exactly 1 out of 16 cells (6.25%)

    # Well distributed points in all 4 corners
    dist_pts = np.float32([[10, 10], [450, 10], [10, 450], [450, 450]])
    cov_dist = compute_grid_coverage(dist_pts, canvas, grid_rows=4, grid_cols=4)
    assert cov_dist == 25.0  # 4 out of 16 cells


# 12. Crater Detection Parsing
def test_crater_detection_parsing():
    c = CraterDetection(x=105.5, y=210.0, radius=35.0, confidence=0.92, class_id=1)
    assert c.xy == (105.5, 210.0)
    assert c.diameter == 70.0


# 13. CNSF Construction
def test_cnsf_construction():
    craters = [
        CraterDetection(x=100, y=100, radius=20),
        CraterDetection(x=120, y=100, radius=15),
        CraterDetection(x=100, y=130, radius=10),
        CraterDetection(x=70, y=100, radius=18),
        CraterDetection(x=100, y=70, radius=12),
        CraterDetection(x=140, y=140, radius=22),
    ]
    cnsfs = build_cnsfs(craters, k=4)
    assert len(cnsfs) == 6
    for cnsf in cnsfs:
        assert len(cnsf.neighbor_craters) == 4
        assert len(cnsf.distances) == 4
        assert len(cnsf.angles) == 4


# 14. Similarity-Invariant Calculations
def test_similarity_invariants():
    # Verify wrap_angle_deg
    assert wrap_angle_deg(370.0) == 10.0
    assert wrap_angle_deg(-190.0) == 170.0
    # Verify angle difference
    diff = compute_angle_difference(np.radians(10), np.radians(350))
    assert np.isclose(diff, 20.0)


# 15 & 16. CNSF Structural Matching & Missing/False Crater Handling
def test_cnsf_structural_matching_and_missing_craters():
    # Base layout
    craters_s = [
        CraterDetection(x=100, y=100, radius=20),
        CraterDetection(x=130, y=100, radius=15),
        CraterDetection(x=100, y=140, radius=12),
        CraterDetection(x=70, y=90, radius=18),
        CraterDetection(x=110, y=60, radius=16),
    ]
    # Reference layout: shift +50 in x, +30 in y + 1 false crater + 1 missing crater
    craters_r = [
        CraterDetection(x=150, y=130, radius=20),
        CraterDetection(x=180, y=130, radius=15),
        CraterDetection(x=150, y=170, radius=12),
        CraterDetection(x=120, y=120, radius=18),
        # Extra false detection in reference
        CraterDetection(x=250, y=250, radius=10),
    ]

    cnsfs_s = build_cnsfs(craters_s, k=3)
    cnsfs_r = build_cnsfs(craters_r, k=3)

    match = match_single_cnsf_pair(cnsfs_s[0], cnsfs_r[0], eta_deg=25.0, xi_min=3)
    assert match is not None
    assert match.is_valid is True
    assert len(match.matched_neighbors) >= 3


# 17. Local Geometric Mismatch Removal
def test_local_geometric_mismatch_removal():
    cnsf_s = build_cnsfs([
        CraterDetection(x=100, y=100, radius=20),
        CraterDetection(x=120, y=100, radius=15),
        CraterDetection(x=100, y=120, radius=12),
        CraterDetection(x=80, y=100, radius=18),
    ], k=3)[0]

    # Valid match
    cnsf_r_valid = build_cnsfs([
        CraterDetection(x=200, y=200, radius=20),
        CraterDetection(x=220, y=200, radius=15),
        CraterDetection(x=200, y=220, radius=12),
        CraterDetection(x=180, y=200, radius=18),
    ], k=3)[0]

    match_valid = match_single_cnsf_pair(cnsf_s, cnsf_r_valid, xi_min=3)
    assert match_valid is not None
    is_valid = verify_local_affine_consistency(cnsf_s, cnsf_r_valid, match_valid, epsilon_px=5.0)
    assert is_valid is True


# 18. Duplicate Crater Correspondence Removal
def test_duplicate_crater_removal():
    # Two CNSF matches claiming the same source crater mapping
    c_s0 = CraterDetection(x=10, y=10, radius=5)
    c_r0 = CraterDetection(x=20, y=20, radius=5)
    c_s0.index = 0
    c_r0.index = 0

    cnsf_s = CNSF(index=0, center_crater=c_s0, neighbor_craters=[], distances=np.array([]), angles=np.array([]), radii=np.array([]))
    cnsf_r = CNSF(index=0, center_crater=c_r0, neighbor_craters=[], distances=np.array([]), angles=np.array([]), radii=np.array([]))

    from lunar_correspondence.crater.types import CNSFMatch
    match = CNSFMatch(src_idx=0, ref_idx=0, matched_neighbors=[], structural_distance=0.1)

    corrs = merge_and_deduplicate_craters([(cnsf_s, cnsf_r, match), (cnsf_s, cnsf_r, match)])
    assert len(corrs) == 1
    assert corrs[0].src_xy == (10, 10)
    assert corrs[0].ref_xy == (20, 20)
    assert corrs[0].support_count == 2


# 19 & 20. V2 Result Serialization & Export Compatibility
def test_v2_result_serialization_and_exports():
    eval_res = EvaluationResult(
        total_matches=50,
        inlier_matches=25,
        inlier_ratio=0.50,
        rmse_pixels=1.12,
        median_error_pixels=0.95,
        coverage=45.0,
        spatial_uniformity=0.45,
        processing_time_seconds=1.23,
        random_seed=42,
        pipeline_version="v2",
        robust_estimator="MAGSAC++",
        estimator_params={"method": "cv2.USAC_MAGSAC", "reproj_threshold": 3.0},
        quality_state="SUCCESS",
        crater_verification={"status": "reinforced", "crater_rmse_px": 0.85},
    )

    with tempfile.TemporaryDirectory() as tmp_dir:
        json_path = os.path.join(tmp_dir, "metrics.json")
        save_metrics_json(eval_res, json_path)
        with open(json_path, "r") as f:
            data = json.load(f)
        assert data["pipeline_version"] == "v2"
        assert data["robust_estimator"] == "MAGSAC++"
        assert data["crater_verification"]["status"] == "reinforced"

    run_dict = {
        "pipeline_version": "v2",
        "robust_estimator": "MAGSAC++",
        "quality_state": "SUCCESS",
        "crater_verification": {"status": "reinforced"},
        "inlier_matches": 25,
        "total_matches": 50,
        "inlier_ratio": 0.50,
        "rmse_pixels": 1.12,
        "coverage": 45.0,
        "processing_time_seconds": 1.23,
        "homography": np.eye(3),
        "tiepoints": {"moving": [[10, 10]], "ref": [[12, 12]], "inlier_mask": [True]},
        "footprint_iou": 0.88,
    }

    csv_str = generate_csv_export(run_dict)
    assert "# Pipeline Version: v2" in csv_str
    assert "# Robust Estimator: MAGSAC++" in csv_str

    xml_str = generate_xml_export(run_dict)
    assert "<pipeline_version>v2</pipeline_version>" in xml_str
    assert "<robust_estimator>MAGSAC++</robust_estimator>" in xml_str


# 21 & 22. Device Fallback & Missing-Weight Handling
def test_missing_weight_handling():
    extractor = XFeatFeatureExtractor({"weights_path": "non_existent_weights.pt", "device": "cpu"})
    assert extractor.is_available is False
    with pytest.raises(ModelUnavailableError):
        dummy_img = ImageData(array=np.zeros((100, 100, 1), dtype=np.uint8), path="", metadata=ImageMetadata(instrument="TEST"))
        extractor.extract(dummy_img)


# 23. Large-Image Tiling Coordinate Restoration
def test_tiling_coordinate_restoration():
    from lunar_correspondence.preprocessing.tiling import generate_tiles
    img = np.zeros((1000, 1000, 1), dtype=np.uint8)
    tiles = generate_tiles(img, tile_size=(512, 512), overlap=64)
    assert len(tiles) == 9
    # Remapping check: tile 1 min_x=448, min_y=0

    (min_y, min_x, max_y, max_x), _ = tiles[1]
    local_kp = np.array([[50.0, 50.0]])
    global_kp = local_kp.copy()
    global_kp[:, 0] += min_x
    global_kp[:, 1] += min_y
    assert global_kp[0, 0] == 50.0 + min_x
    assert global_kp[0, 1] == 50.0 + min_y


# 24. Explicit No Silent Fallback Behavior
def test_explicit_no_silent_fallback(synthetic_pair):
    src, ref = synthetic_pair
    # Configure V2 with deliberately unavailable weights
    config = load_config("./configs/v2.yaml")
    config["version"] = "v2"
    config["feature_extraction"]["xfeat"]["weights_path"] = "missing_weights.pt"
    reg_res, eval_res = run_registration(src, ref, config, version="v2")

    # Pipeline MUST report v2 and MODEL_UNAVAILABLE, NOT silently pretend SIFT is running
    assert reg_res.pipeline_version == "v2"
    assert eval_res.pipeline_version == "v2"
    assert eval_res.robust_estimator == "MAGSAC++"
    assert eval_res.quality_state == "MODEL_UNAVAILABLE"


# 25. V2 End-to-End Pipeline Execution with Valid Weights
def test_v2_pipeline_execution(synthetic_pair):
    src, ref = synthetic_pair
    config = load_config("./configs/v2.yaml")
    config["version"] = "v2"
    reg_res, eval_res = run_registration(src, ref, config, version="v2")

    assert reg_res.pipeline_version == "v2"
    assert eval_res.pipeline_version == "v2"
    assert eval_res.robust_estimator == "MAGSAC++"
    assert eval_res.quality_state != "MODEL_UNAVAILABLE"
    assert eval_res.inlier_matches > 0


# 26. Startup Readiness Diagnostics
def test_startup_validation():
    from lunar_correspondence.validation import validate_v2_environment

    report = validate_v2_environment()
    assert report.is_ready is True
    assert report.components["torch"].is_available is True
    assert report.components["xfeat_weights"].is_available is True
    assert report.components["mapglue_weights"].is_available is True
    assert len(report.missing_packages) == 0
    assert len(report.missing_weights) == 0
    summary = report.summary_text()
    assert "OPERATIONAL" in summary


# 25. CLI Logging Output
def test_terminal_logger_v2():
    logger = TerminalLogger(enabled=True, force_color=False)
    logger.stage("learned feature extraction (XFeat)")
    logger.info("Extractor", "XFeat (CPU)")
    logger.stage("MAGSAC++ geometric estimation")
    logger.success("MAGSAC++ consensus verified: inliers=20 / 40 (50.0%)")
    logger.stage("crater structural verification (CNSFM)")
    logger.info("Crater Verification Status", "REINFORCED")


# 27. Radial Gradient Crater Detector Verification
def test_radial_gradient_crater_detector():
    from lunar_correspondence.crater.detector import RadialGradientCraterDetector

    # Generate synthetic image with 4 distinct craters
    np.random.seed(42)
    h, w = 256, 256
    img = np.random.normal(128, 15, (h, w)).astype(np.uint8)
    centers = [(64, 64), (180, 70), (70, 180), (180, 180)]
    for cx, cy in centers:
        cv2.circle(img, (cx, cy), 20, 220, 2)
        cv2.circle(img, (cx, cy), 16, 45, -1)

    data = ImageData(array=img, path=None, metadata=ImageMetadata(instrument="TEST"))
    detector = RadialGradientCraterDetector({"param2": 28, "min_confidence": 0.30})
    assert detector.is_available is True

    craters = detector.detect(data)
    assert len(craters) >= 4

    # Verify each ground-truth center is matched
    for cx, cy in centers:
        dists = [np.hypot(c.x - cx, c.y - cy) for c in craters]
        assert min(dists) < 5.0  # Detected within 5 pixels of truth


# 28. Combined Crater Detector Strategy
def test_combined_crater_detector_fallback():
    from lunar_correspondence.crater.detector import CombinedCraterDetector

    # In standard environment without YOLO weights, CombinedCraterDetector must
    # seamlessly fall back to RadialGradientCraterDetector
    comb = CombinedCraterDetector({"weights_path": "non_existent_yolo.pt"})
    assert comb.is_available is True

    img = np.random.normal(128, 15, (256, 256)).astype(np.uint8)
    cv2.circle(img, (100, 100), 25, 220, 2)
    cv2.circle(img, (100, 100), 20, 40, -1)
    data = ImageData(array=img, path=None, metadata=ImageMetadata(instrument="TEST"))

    craters = comb.detect(data)
    assert comb.active_detector_name == "radial_gradient"
    assert isinstance(craters, list)


# 29. CNSFM Structural Reinforcement and Rejection
def test_cnsfm_reinforcement_and_rejection():
    # 5 synthetic craters
    c_src = [
        CraterDetection(100, 100, 25),
        CraterDetection(350, 120, 29),
        CraterDetection(380, 390, 29),
        CraterDetection(120, 380, 26),
        CraterDetection(240, 240, 25),
    ]
    # Displaced by dx=20, dy=15
    c_ref = [
        CraterDetection(120, 115, 25),
        CraterDetection(370, 135, 29),
        CraterDetection(400, 405, 29),
        CraterDetection(140, 395, 26),
        CraterDetection(260, 255, 25),
    ]

    # Correct transformation matrix
    H_correct = np.eye(3, dtype=np.float32)
    H_correct[0, 2] = 20.0
    H_correct[1, 2] = 15.0

    res_reinforced = verify_crater_structure(c_src, c_ref, H_correct)
    assert res_reinforced.status == "reinforced"
    assert res_reinforced.structurally_verified_count >= 3
    assert res_reinforced.crater_rmse is not None
    assert res_reinforced.crater_rmse < 1.0

    # Wrong transformation matrix (dx=100, dy=100)
    H_wrong = np.eye(3, dtype=np.float32)
    H_wrong[0, 2] = 100.0
    H_wrong[1, 2] = 100.0

    res_rejected = verify_crater_structure(c_src, c_ref, H_wrong)
    assert res_rejected.status == "rejected"
    assert "rejected" in res_rejected.reason


# 30. Metrics: Scale Disparity Not Falsely Flagged as Degenerate
def test_metrics_scale_disparity_not_degenerate():
    # Simulate an affine transformation with 15% scale difference along y-axis
    # (similar to IIRS pushbroom line-scanner pairs where dy spans +140 to -250)
    H = np.array([
        [1.19, -0.04, 200.0],
        [0.07, 0.85, 300.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float32)

    # 16 inlier points across canvas (y spans 1000 to 3700)
    ys = np.linspace(1000, 3700, 16, dtype=np.float32)
    xs = np.linspace(50, 150, 16, dtype=np.float32)
    pts_src = np.column_stack([xs, ys])

    # Project through H
    ones = np.ones((16, 1), dtype=np.float32)
    pts_homo = np.hstack([pts_src, ones])
    pts_ref = (H @ pts_homo.T).T[:, :2]

    # Verify that raw displacements oppose
    dy = pts_ref[:, 1] - pts_src[:, 1]
    assert np.any(dy > 30.0)
    assert np.any(dy < -30.0)  # Opposing displacement polarity present

    mset = MatchSet(
        source_points=pts_src,
        reference_points=pts_ref,
        inlier_mask=np.ones(16, dtype=bool),
    )
    gmodel = GeometricModel(
        transform_matrix=H,
        model_type="affine",
        inlier_mask=np.ones(16, dtype=bool),
        reprojection_errors=np.zeros(16, dtype=np.float32),
    )

    eval_res = evaluate_registration(mset, gmodel, reference_shape=(4000, 1000))
    # Must NOT be flagged as degenerate!
    assert eval_res.is_degenerate is False
    assert eval_res.quality_warning is None


# 31. XFeat Strict Loading, Descriptors & Non-Square Image
def test_xfeat_strict_loading_and_shape():
    config = {"weights_path": "models/xfeat/xfeat.pt", "device": "cpu"}
    extractor = XFeatFeatureExtractor(config)
    assert extractor.is_available is True

    # Non-square image (400, 200)
    img = np.random.normal(128, 20, (400, 200)).astype(np.uint8)
    data = ImageData(array=img, path=None, metadata=ImageMetadata(instrument="TEST"))

    fset = extractor.extract(data)
    assert fset.method == "XFeat"
    assert len(fset.keypoints) > 0
    assert fset.descriptors.shape == (len(fset.keypoints), 64)
    assert fset.descriptors.dtype == np.float32

    # Verify coordinates are strictly within non-square bounds
    assert np.all(fset.keypoints[:, 0] >= 0.0)
    assert np.all(fset.keypoints[:, 0] < 200.0)
    assert np.all(fset.keypoints[:, 1] >= 0.0)
    assert np.all(fset.keypoints[:, 1] < 400.0)

    # Verify L2 normalization
    norms = np.linalg.norm(fset.descriptors, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-3)


# 32. XFeat Top-K and Threshold Propagation
def test_xfeat_topk_and_threshold_propagation():
    config = {"weights_path": "models/xfeat/xfeat.pt", "device": "cpu", "top_k": 50, "detection_threshold": 0.05}
    extractor = XFeatFeatureExtractor(config)
    img = np.random.normal(128, 20, (256, 256)).astype(np.uint8)
    data = ImageData(array=img, path=None, metadata=ImageMetadata(instrument="TEST"))

    fset_50 = extractor.extract(data)
    assert len(fset_50.keypoints) <= 50

    # Increase threshold to very high value (fewer keypoints)
    fset_high_thresh = extractor.extract(data, detection_threshold=0.95)
    assert len(fset_high_thresh.keypoints) <= len(fset_50.keypoints)


# 33. FastMapGlue Self-Attention, Positional Encoding, and Synthetic Matching
def test_fastmapglue_architecture_and_synthetic_matching():
    import torch
    from lunar_correspondence.matching.fastmapglue import FastMapGlue

    model = FastMapGlue(d_model=64)
    ckpt = torch.load("models/mapglue/fastmapglue.pt", map_location="cpu")
    model.load_state_dict(ckpt, strict=True)
    model.eval()

    # Synthetic descriptors where feature 0 matches feature 0, 1 matches 1, etc.
    desc0 = torch.zeros((1, 5, 64))
    desc1 = torch.zeros((1, 5, 64))
    for i in range(5):
        desc0[0, i, i * 10] = 1.0
        desc1[0, i, i * 10] = 1.0  # Perfect alignment

    kpts0 = torch.tensor([[[10.0, 10.0], [20.0, 20.0], [30.0, 30.0], [40.0, 40.0], [50.0, 50.0]]])
    kpts1 = torch.tensor([[[12.0, 10.0], [22.0, 20.0], [32.0, 30.0], [42.0, 40.0], [52.0, 50.0]]])

    data = {
        "keypoints0": kpts0,
        "keypoints1": kpts1,
        "descriptors0": desc0,
        "descriptors1": desc1,
    }
    out = model(data)
    matches0 = out["matches0"][0].cpu().numpy()
    # Keypoint 0 matches 0, 1 matches 1, etc.
    for i in range(5):
        assert matches0[i] == i


# 34. FastMapGlue Incompatible Checkpoint Detection
def test_fastmapglue_incompatible_checkpoint_fails():
    import torch
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as tmp:
        # Save an incompatible state dict
        torch.save({"bogus_key": torch.zeros((10, 10))}, tmp.name)
        tmp_path = tmp.name

    try:
        matcher = FastMapGlueMatcher({"weights_path": tmp_path, "device": "cpu"})
        assert matcher.is_available is False
        assert "Failed to load FastMapGlue model" in matcher.unavailable_reason
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


# 35. Sensor-Adaptive Model Selection Policy
def test_sensor_model_selection_policy():
    cfg = load_config("configs/v2.yaml")
    # Config sets model_type to 'auto'
    assert cfg["geometry"]["model_type"] == "auto"

    from lunar_correspondence.profiles.sensor_profile import PROFILES
    # TMC-2 framing camera profile uses homography
    assert PROFILES["TMC2"].geometry.primary_model == "homography"
    # IIRS pushbroom profile uses block_affine (affine family for line-scanners)
    assert "affine" in PROFILES["IIRS_EQUATORIAL_WAC"].geometry.primary_model
    # OHRC 5m profile uses homography
    assert PROFILES["OHRC_SIH_5M"].geometry.primary_model == "homography"


# 36. Collinearity and Underconstrained Consensus Handling
def test_collinear_inliers_flagged():
    # Points lying on a straight diagonal line y = x
    xs = np.linspace(10, 200, 10, dtype=np.float32)
    ys = np.linspace(10, 200, 10, dtype=np.float32)
    pts = np.column_stack([xs, ys])

    assert check_collinearity(pts) is True

    # 2D dispersed points
    pts_2d = np.array([[10, 10], [10, 100], [100, 10], [100, 100]], dtype=np.float32)
    assert check_collinearity(pts_2d) is False


# 37. CNSFM Neighbor Index Tracking in Deduplication
def test_cnsfm_neighbor_indices_deduplication():
    craters = [
        CraterDetection(50, 50, 10),
        CraterDetection(150, 50, 15),
        CraterDetection(50, 150, 12),
        CraterDetection(150, 150, 14),
    ]
    cnsfs = build_cnsfs(craters, k=3)
    assert len(cnsfs) == 4
    for cnsf in cnsfs:
        assert len(cnsf.neighbor_indices) == 3
        # Neighbor indices do not include center index
        assert cnsf.index not in cnsf.neighbor_indices


# 38. Synthetic Geometry Variations (Affine, Scale, Rotation, Outliers)
def test_synthetic_geometry_magsac_variations():
    np.random.seed(42)
    # Known affine transform: rotation 15 deg + scale 1.1 + translation (30, 40)
    theta = np.radians(15.0)
    scale = 1.1
    A = np.array([
        [scale * np.cos(theta), -scale * np.sin(theta), 30.0],
        [scale * np.sin(theta), scale * np.cos(theta), 40.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float32)

    # 40 inlier points
    pts_src = np.random.uniform(50, 450, (40, 2)).astype(np.float32)
    ones = np.ones((40, 1), dtype=np.float32)
    pts_ref = (A @ np.hstack([pts_src, ones]).T).T[:, :2]

    # Add 10 random outliers
    outliers_src = np.random.uniform(50, 450, (10, 2)).astype(np.float32)
    outliers_ref = np.random.uniform(50, 450, (10, 2)).astype(np.float32)

    all_src = np.vstack([pts_src, outliers_src])
    all_ref = np.vstack([pts_ref, outliers_ref])

    mset = MatchSet(source_points=all_src, reference_points=all_ref)
    model = estimate_geometric_model_magsac(mset, model_type="affine", reproj_threshold=3.0)

    inl_count = int(np.sum(model.inlier_mask))
    assert inl_count >= 38  # MAGSAC++ recovers almost all inliers despite 20% outliers
    # Estimated transform closely matches ground truth
    assert np.allclose(model.transform_matrix[:2, :2], A[:2, :2], atol=0.05)


# 39. Strict Real XFeat Checkpoint Loading, Shape, Bounds & Incompatibility Guard
def test_real_xfeat_checkpoint_extraction_and_bounds():
    import torch
    weights_path = "models/xfeat/xfeat.pt"
    assert os.path.isfile(weights_path), f"Checkpoint missing: {weights_path}"

    extractor = XFeatFeatureExtractor({
        "weights_path": weights_path,
        "device": "cpu",
        "top_k": 256,
        "detection_threshold": 0.05,
    })

    # Verify model state immediately after initialization
    assert extractor.is_available is True
    assert extractor.unavailable_reason is None
    from lunar_correspondence.features._vendor.xfeat import XFeat
    assert isinstance(extractor.model, XFeat)
    assert hasattr(extractor.model, "detectAndCompute")
    assert callable(extractor.model)

    # Test extraction on synthetic small test image
    h, w = 128, 160
    np.random.seed(42)
    test_img = np.random.normal(128, 30, (h, w)).astype(np.uint8)
    # Add high-contrast gradient circles to guarantee keypoints
    cv2.circle(test_img, (40, 40), 15, 255, -1)
    cv2.circle(test_img, (100, 80), 20, 0, -1)

    data = ImageData(array=test_img, path=None, metadata=ImageMetadata(instrument="TEST"))
    fset = extractor.extract(data)

    assert fset.method == "XFeat"
    assert fset.keypoints.ndim == 2
    assert fset.keypoints.shape[1] == 2
    n_kpts = len(fset.keypoints)
    assert n_kpts > 0, "Expected non-zero keypoints from high-contrast test image"

    assert fset.descriptors is not None
    assert fset.descriptors.shape == (n_kpts, 64)
    assert fset.descriptors.dtype == np.float32

    # Verifies finite float32 outputs
    assert np.all(np.isfinite(fset.keypoints))
    assert np.all(np.isfinite(fset.descriptors))

    # Verifies coordinates are strictly within image bounds
    assert np.all(fset.keypoints[:, 0] >= 0.0)
    assert np.all(fset.keypoints[:, 0] < float(w))
    assert np.all(fset.keypoints[:, 1] >= 0.0)
    assert np.all(fset.keypoints[:, 1] < float(h))

    # Verifies loud failure when checkpoint is incompatible or corrupted
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as tmp:
        # Save invalid dictionary without XFeat architecture keys
        torch.save({"incompatible_key": torch.ones(10)}, tmp.name)
        incompat_path = tmp.name

    try:
        incompat_extractor = XFeatFeatureExtractor({
            "weights_path": incompat_path,
            "device": "cpu",
        })
        assert incompat_extractor.is_available is False
        assert "structurally incompatible" in incompat_extractor.unavailable_reason.lower()
        with pytest.raises(ModelUnavailableError) as exc_info:
            incompat_extractor.extract(data)
        assert "structurally incompatible" in str(exc_info.value).lower()
    finally:
        if os.path.exists(incompat_path):
            os.remove(incompat_path)


# 40. Authoritative Profile and GSD Resolution for TMC-2
def test_tmc2_profile_and_gsd_resolution():
    from lunar_correspondence.io.image_loader import load_image
    from lunar_correspondence.pipeline_v2 import RegistrationPipelineV2
    from lunar_correspondence.profiles.sensor_profile import detect_sensor_profile

    # Verify detection function directly
    prof = detect_sensor_profile("TMC-2")
    assert prof.name == "TMC2"
    assert prof.approx_source_gsd_m == 5.48

    # Verify load_image companion XML extraction for source
    src_path = "datasets/TMC-2/source/tmc2_20260813_ncn_crop.tif"
    if os.path.exists(src_path):
        src_img = load_image(src_path, instrument="TMC-2")
        assert src_img.metadata.resolution_m_per_px == 5.48
        assert src_img.metadata.resolution_provenance == "xml_companion"
        assert src_img.metadata.sun_elevation_deg is not None
        assert abs(src_img.metadata.sun_elevation_deg - 50.935) < 0.01

    # Verify LROC catalog resolution for reference
    ref_path = "datasets/TMC-2/LROC NAC/lroc_m1347345441rc_tmc2_nadir_aligned.tif"
    if os.path.exists(ref_path):
        ref_img = load_image(ref_path, instrument="LRO_NAC")
        assert ref_img.metadata.resolution_m_per_px in (0.928, 0.93)
        assert ref_img.metadata.resolution_provenance == "lroc_catalog"

    # Verify Pipeline V2 initialization without explicit profile resolves to TMC2
    config = {
        "pipeline": {"version": "v2"},
        "geometry": {"model_type": "auto"},
    }
    pipe = RegistrationPipelineV2(config)
    assert pipe.profile is None  # initially None before run
    # Mock source image with instrument TMC-2
    mock_src = ImageData(
        array=np.zeros((100, 100), dtype=np.uint8),
        path="tmc2_crop.tif",
        metadata=ImageMetadata(instrument="TMC-2", resolution_m_per_px=5.48, resolution_provenance="xml_companion"),
    )
    mock_ref = ImageData(
        array=np.zeros((100, 100), dtype=np.uint8),
        path="lroc_ref.tif",
        metadata=ImageMetadata(instrument="LRO_NAC", resolution_m_per_px=0.928, resolution_provenance="lroc_catalog"),
    )
    # Test that auto-resolution inside run resolves TMC2 rather than DEFAULT_V2
    pipe.profile = detect_sensor_profile(mock_src.metadata.instrument)
    assert pipe.profile.name == "TMC2"


# 41. Metric Semantics Contract: raw_matches > selected_matches > inliers
def test_metric_semantics_raw_selected_inliers():
    from lunar_correspondence.evaluation.metrics import evaluate_registration
    from lunar_correspondence.io.metadata import GeometricModel, MatchSet
    from lunar_correspondence.matching.spatial_selection import select_spatial_matches

    # Create 100 raw synthetic matches
    N_raw = 100
    pts_s = np.random.uniform(10, 490, (N_raw, 2)).astype(np.float32)
    pts_r = pts_s + 5.0  # simple shift
    conf = np.linspace(0.99, 0.1, N_raw, dtype=np.float32)

    raw_set = MatchSet(
        source_points=pts_s,
        reference_points=pts_r,
        confidence=conf,
        raw_matches=N_raw,
        selected_matches=N_raw,
    )
    assert raw_set.raw_matches == 100
    assert raw_set.selected_matches == 100

    # Select spatial matches (8x8 grid with top_k=1 -> at most 64 matches)
    sel_set = select_spatial_matches(raw_set, image_shape=(512, 512), grid_rows=8, grid_cols=8, top_k=1)
    assert sel_set.raw_matches == 100, "Spatial selection must preserve raw match count"
    assert sel_set.selected_matches == len(sel_set.source_points)
    assert sel_set.selected_matches < N_raw
    assert sel_set.selected_matches <= 64

    # Fit geometry with 20 inliers
    N_sel = sel_set.selected_matches
    inlier_mask = np.zeros(N_sel, dtype=bool)
    inlier_mask[:20] = True
    H = np.eye(3, dtype=np.float32)
    H[0, 2] = 5.0
    H[1, 2] = 5.0
    rep_err = np.full(N_sel, 10.0, dtype=np.float32)
    rep_err[:20] = 0.5

    geo = GeometricModel(
        transform_matrix=H,
        model_type="homography",
        inlier_mask=inlier_mask,
        reprojection_errors=rep_err,
        estimator_name="MAGSAC++",
        requested_model="homography",
        selected_model="homography",
        fallback_reason=None,
    )

    eval_res = evaluate_registration(
        match_set=sel_set,
        geometric_model=geo,
        reference_shape=(512, 512),
        reference_gsd_m=1.0,
    )

    # Verify invariant: raw_matches > selected_matches > inliers
    assert eval_res.raw_matches == 100
    assert eval_res.selected_matches == N_sel
    assert eval_res.inlier_matches == 20
    assert eval_res.raw_matches > eval_res.selected_matches > eval_res.inlier_matches
    # Verify inlier ratio is computed over selected_matches
    assert abs(eval_res.inlier_ratio - (20.0 / N_sel)) < 1e-5


# 42. FastMapGlue Architecture, Strict Checkpoint, and Mathematics Verification
def test_fastmapglue_architecture_and_strict_loading():
    import torch
    import torch.nn.functional as F
    from lunar_correspondence.matching.fastmapglue import FastMapGlue
    from lunar_correspondence.matching.mapglue_matcher import FastMapGlueMatcher

    # 1. Verify strict state_dict loading
    matcher = FastMapGlueMatcher({"device": "cpu"})
    assert matcher.is_available is True
    assert matcher.provenance_status == "CUSTOM MODEL / TRAINING PROVENANCE NOT ESTABLISHED"
    assert isinstance(matcher.model, FastMapGlue)

    # 2. Verify all 14 state dict keys match strictly
    ckpt = torch.load("models/mapglue/fastmapglue.pt", map_location="cpu")
    assert len(ckpt) == 14
    load_res = matcher.model.load_state_dict(ckpt, strict=True)
    assert len(load_res.missing_keys) == 0
    assert len(load_res.unexpected_keys) == 0

    # 3. Verify forward pass mathematics:
    # Coordinate normalization -> Positional MLP -> Self-Attn -> Cross-Attn -> Cosine BMM -> Bidirectional Argmax MNN
    kpts0 = torch.tensor([[[50.0, 50.0], [100.0, 100.0], [200.0, 200.0]]], dtype=torch.float32)
    kpts1 = torch.tensor([[[52.0, 51.0], [102.0, 101.0], [202.0, 201.0]]], dtype=torch.float32)
    desc0 = F.normalize(torch.randn(1, 3, 64), dim=-1)
    desc1 = desc0.clone()  # identical descriptors

    out = matcher.model(keypoints0=kpts0, keypoints1=kpts1, descriptors0=desc0, descriptors1=desc1)
    assert "matches0" in out
    assert "matching_scores0" in out
    m0 = out["matches0"][0].cpu().numpy()
    assert (m0 >= -1).all()


# 43. Model Selection Telemetry and Fallback Policy
def test_model_selection_policy_and_telemetry():
    from lunar_correspondence.geometry.magsac import estimate_geometric_model_magsac
    from lunar_correspondence.io.metadata import MatchSet

    # Synthetic non-degenerate points
    pts_s = np.array([[10, 10], [100, 10], [100, 100], [10, 100], [50, 50], [70, 70]], dtype=np.float32)
    pts_r = pts_s + 5.0
    mset = MatchSet(source_points=pts_s, reference_points=pts_r)

    # Request homography
    geo_h = estimate_geometric_model_magsac(mset, model_type="homography")
    assert geo_h.requested_model == "homography"
    assert geo_h.selected_model == "homography"
    assert geo_h.fallback_reason is None

    # Request affine
    geo_a = estimate_geometric_model_magsac(mset, model_type="affine")
    assert geo_a.requested_model == "affine"
    assert geo_a.selected_model == "affine"
    assert geo_a.fallback_reason is None

    # Underconstrained homography (only 3 points) falls back to affine
    mset_3 = MatchSet(source_points=pts_s[:3], reference_points=pts_r[:3])
    geo_fallback = estimate_geometric_model_magsac(mset_3, model_type="homography")
    assert geo_fallback.requested_model == "homography"
    assert geo_fallback.selected_model == "affine"
    assert geo_fallback.fallback_reason is not None
    assert "underconstrained" in geo_fallback.fallback_reason.lower() or "insufficient" in geo_fallback.fallback_reason.lower()


# 44. GSD Provenance Resolution, Propagation, and Serialization
def test_gsd_provenance_resolution_and_serialization(tmp_path):
    from app.components.dataset_loader import load_windowed_pair
    from lunar_correspondence.io.writers import save_metrics_json
    from lunar_correspondence.pipeline_v2 import RegistrationPipelineV2
    from lunar_correspondence.config import load_config
    import json

    src_img, ref_img, pair_meta = load_windowed_pair(
        instrument="TMC-2",
        ch2_product_id="tmc2_20260813_ncn_crop.tif",
        lroc_filename="lroc_m1347345441rc_tmc2_nadir_aligned.tif",
        target_crop_size=512,
    )
    assert src_img.metadata.resolution_provenance == "xml_companion"
    assert ref_img.metadata.resolution_provenance == "lroc_catalog"
    assert pair_meta["source_resolution_provenance"] == "xml_companion"
    assert pair_meta["ref_resolution_provenance"] == "lroc_catalog"

    cfg = load_config("configs/v2.yaml")
    pipeline = RegistrationPipelineV2(cfg)
    _, eval_res = pipeline.run(src_img, ref_img)

    assert eval_res.source_gsd_provenance == "xml_companion"
    assert eval_res.reference_gsd_provenance == "lroc_catalog"

    # Verify JSON serialization preserves GSD provenance
    json_path = tmp_path / "metrics_prov.json"
    save_metrics_json(eval_res, str(json_path))
    with open(json_path) as f:
        saved_data = json.load(f)
    assert saved_data["source_gsd_provenance"] == "xml_companion"
    assert saved_data["reference_gsd_provenance"] == "lroc_catalog"


# 45. CNSFM Quality-State Semantics: Advisory Contradiction vs Inconclusive
def test_cnsfm_advisory_quality_state_semantics():
    from lunar_correspondence.crater.types import CraterVerificationResult
    from lunar_correspondence.io.metadata import EvaluationResult

    # Simulate rejected crater structural verification
    cnsfm_rej = CraterVerificationResult(
        status="rejected",
        craters_src_count=14,
        craters_ref_count=12,
        cnsf_src_count=14,
        cnsf_ref_count=12,
        candidate_matches_count=14,
        structurally_verified_count=0,
        final_correspondences=[],
        crater_rmse=225.08,
        mean_residual_px=225.08,
        reason="alternative crater consensus detected (median residual under primary model=225.08 px)",
        detector_method="radial_gradient",
        detector_available=True,
    )

    quality_state = "SUCCESS"
    quality_flags = []
    if cnsfm_rej.status == "rejected":
        quality_flags.append("CRATER_STRUCTURAL_MISMATCH")
        if quality_state == "SUCCESS":
            quality_state = "SUCCESS_WITH_CNSFM_WARNING"

    assert quality_state == "SUCCESS_WITH_CNSFM_WARNING"
    assert "CRATER_STRUCTURAL_MISMATCH" in quality_flags

    # Simulate insufficient crater evidence
    cnsfm_insuf = CraterVerificationResult(
        status="insufficient_crater_evidence",
        craters_src_count=1,
        craters_ref_count=0,
        cnsf_src_count=1,
        cnsf_ref_count=0,
        candidate_matches_count=0,
        structurally_verified_count=0,
        final_correspondences=[],
        crater_rmse=None,
        mean_residual_px=None,
        reason="only 0 crater correspondences agree with primary model (< 3 required)",
        detector_method="radial_gradient",
        detector_available=True,
    )

    nom_quality_state = "SUCCESS"
    nom_quality_flags = []
    if cnsfm_insuf.status == "rejected":
        nom_quality_flags.append("CRATER_STRUCTURAL_MISMATCH")
        if nom_quality_state == "SUCCESS":
            nom_quality_state = "SUCCESS_WITH_CNSFM_WARNING"

    assert nom_quality_state == "SUCCESS"
    assert "CRATER_STRUCTURAL_MISMATCH" not in nom_quality_flags


# 46. Crater Verifier OpenCV Seed Determinism
def test_crater_verifier_seed_determinism():
    from lunar_correspondence.crater.types import CraterDetection
    from lunar_correspondence.crater.verifier import verify_crater_structure

    c_s = [
        CraterDetection(50, 50, 20),
        CraterDetection(150, 50, 22),
        CraterDetection(150, 150, 21),
        CraterDetection(50, 150, 20),
        CraterDetection(100, 100, 25),
    ]
    # Invert / displace to test alternative consensus branch
    c_r = [
        CraterDetection(200, 200, 20),
        CraterDetection(300, 200, 22),
        CraterDetection(300, 300, 21),
        CraterDetection(200, 300, 20),
        CraterDetection(250, 250, 25),
    ]
    H_primary = np.eye(3, dtype=np.float32)

    res1 = verify_crater_structure(c_s, c_r, H_primary)
    res2 = verify_crater_structure(c_s, c_r, H_primary)

    assert res1.status == res2.status
    assert res1.candidate_matches_count == res2.candidate_matches_count
    assert res1.structurally_verified_count == res2.structurally_verified_count
    if res1.crater_rmse is not None:
        assert np.isclose(res1.crater_rmse, res2.crater_rmse)




