"""Regression tests for remediation fixes across metadata, IO, geometry, crater and V2."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

import cv2
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from app.components.dataset_loader import compute_footprint_overlap
from app.components.metadata_service import (
    get_ch2_metadata,
    get_combined_planetary_metadata,
    get_lroc_metadata,
)
from app.components.transform_service import generate_json_export, generate_xml_export
from lunar_correspondence.config import load_config
from lunar_correspondence.crater.neighborhood import build_cnsfs
from lunar_correspondence.crater.similarity import match_single_cnsf_pair
from lunar_correspondence.crater.types import CNSF, CNSFMatch, CraterDetection
from lunar_correspondence.crater.verifier import (
    merge_and_deduplicate_craters,
    verify_crater_structure,
    verify_local_affine_consistency,
)
from lunar_correspondence.evaluation.metrics import (
    _count_unique_points,
    compute_grid_coverage,
    evaluate_registration,
)
from lunar_correspondence.geometry.block_geometry import estimate_block_geometry
from lunar_correspondence.geometry.magsac import estimate_geometric_model_magsac
from lunar_correspondence.geometry.ransac import (
    _refit_affine,
    estimate_geometric_model,
    is_valid_homography,
)
from lunar_correspondence.geometry.refinement import (
    _prepare_gray_image,
    refine_subpixel,
)
from lunar_correspondence.geometry.transforms import _clip_to_dtype, warp_image
from lunar_correspondence.io.image_loader import (
    _select_associated_xml,
    find_companion_xml_metadata,
    load_image,
)
from lunar_correspondence.io.metadata import (
    EvaluationResult,
    GeometricModel,
    ImageData,
    ImageMetadata,
    MatchSet,
    RegistrationResult,
)
from lunar_correspondence.io.sih_dataset import discover_sih_pairs, load_sih_image_pair
from lunar_correspondence.io.xml_parser import ISACMetadata, parse_isac_xml
from lunar_correspondence.planetary.footprints import footprint_polygon_iou
from lunar_correspondence.pipeline import run_registration


def _make_cnsf(index: int, center: tuple[float, float], neighbors: list[tuple[float, float]]) -> CNSF:
    cx, cy = center
    neighbor_craters = [CraterDetection(x, y, 5.0) for x, y in neighbors]
    diffs = np.array([[x - cx, y - cy] for x, y in neighbors], dtype=np.float64)
    distances = np.hypot(diffs[:, 0], diffs[:, 1])
    angles = np.arctan2(diffs[:, 1], diffs[:, 0])
    return CNSF(
        index=index,
        center_crater=CraterDetection(cx, cy, 8.0),
        neighbor_craters=neighbor_craters,
        distances=distances,
        angles=angles,
        radii=np.array([c.radius for c in neighbor_craters], dtype=np.float64),
        neighbor_indices=list(range(index + 1, index + 1 + len(neighbors))),
    )


def test_xml_parser_pds4_namespace_and_corner_aliases(tmp_path):
    xml_path = tmp_path / "ch2_tmc_sample.xml"
    xml_path.write_text(
        """<?xml version="1.0"?>
        <isda:product xmlns:isda="urn:isda:ch2">
          <isda:title>Chandrayaan-2 TMC-2</isda:title>
          <isda:imaging_orbit_number>32109</isda:imaging_orbit_number>
          <isda:spacecraft_altitude_in_km>104.5</isda:spacecraft_altitude_in_km>
          <isda:Resolution_in_meter>5.48</isda:Resolution_in_meter>
          <isda:Sun_elevation_in_degree>44.2</isda:Sun_elevation_in_degree>
          <isda:Solar_incidence_angle_in_degree>45.8</isda:Solar_incidence_angle_in_degree>
          <isda:start_date_time>2026-08-13T06:27:37Z</isda:start_date_time>
          <isda:upper_left_latitude>-12.0</isda:upper_left_latitude>
          <isda:upper_left_longitude>141.5</isda:upper_left_longitude>
          <isda:lower_right_latitude>-13.0</isda:lower_right_latitude>
          <isda:lower_right_longitude>142.5</isda:lower_right_longitude>
        </isda:product>
        """,
        encoding="utf-8",
    )
    meta = parse_isac_xml(str(xml_path))
    assert meta.instrument == "TMC-2"
    assert meta.imaging_orbit_number == 32109
    assert meta.resolution_m_px == pytest.approx(5.48)
    assert meta.sun_elevation_deg == pytest.approx(44.2)
    assert meta.solar_incidence_deg == pytest.approx(45.8)
    assert meta.acquisition_time == "2026-08-13T06:27:37Z"
    assert meta.corners_geo["topleft"] == pytest.approx((141.5, -12.0))
    assert meta.corners_geo["bottomright"] == pytest.approx((142.5, -13.0))


def test_companion_xml_exact_association_and_explicit_gsd(tmp_path):
    (tmp_path / "scene_20260101.xml").write_text(
        """<root>
          <title>OHRC</title>
          <Resolution_in_meter>0.25</Resolution_in_meter>
          <Sun_elevation_in_degree>42.0</Sun_elevation_in_degree>
        </root>""",
        encoding="utf-8",
    )
    (tmp_path / "other_20260202.xml").write_text(
        """<root>
          <title>OHRC</title>
          <Resolution_in_meter>99.0</Resolution_in_meter>
        </root>""",
        encoding="utf-8",
    )
    raster = tmp_path / "scene_20260101.png"
    import cv2

    cv2.imwrite(str(raster), np.full((16, 16), 128, dtype=np.uint8))

    meta = find_companion_xml_metadata(str(raster), "OHRC")
    assert meta is not None
    assert meta.resolution_m_px == pytest.approx(0.25)

    # Ambiguous directory with no exact/date match must not pick an arbitrary XML.
    candidates = [str(tmp_path / "scene_20260101.xml"), str(tmp_path / "other_20260202.xml")]
    assert _select_associated_xml(str(tmp_path / "ambiguous_20990101.png"), "OHRC", candidates, True) is None

    # Explicit user GSD is respected while companion sun geometry is still attached.
    loaded = load_image(str(raster), instrument="OHRC", resolution_m_per_px=9.5)
    assert loaded.metadata.resolution_m_per_px == pytest.approx(9.5)
    assert loaded.metadata.resolution_provenance == "user_specified"
    assert loaded.metadata.sun_elevation_deg == pytest.approx(42.0)


def test_sih_discovery_geographic_gsd_and_separate_window_masks(tmp_path):
    base_prefix = "OHRXXD18CHO9999902NNNN25000000000000_V1_0_00"
    src_path = tmp_path / f"{base_prefix}_source_at_5m.tif"
    ref_path = tmp_path / f"{base_prefix}_reference_at_5m.tif"

    src_arr = np.full((4, 6), 100, dtype=np.uint8)
    src_arr[1, 2] = 0  # nodata pixel inside the requested window
    with rasterio.open(
        src_path,
        "w",
        driver="GTiff",
        height=4,
        width=6,
        count=1,
        dtype="uint8",
        nodata=0,
    ) as dst:
        dst.write(src_arr, 1)

    dx = 1e-4
    dy = 1e-4
    transform = from_origin(10.0, -84.0, dx, dy)
    with rasterio.open(
        ref_path,
        "w",
        driver="GTiff",
        height=5,
        width=7,
        count=1,
        dtype="uint8",
        crs="EPSG:4326",
        transform=transform,
    ) as dst:
        dst.write(np.full((5, 7), 50, dtype=np.uint8), 1)

    pairs = discover_sih_pairs(str(tmp_path))
    assert len(pairs) == 1
    pair = pairs[0]
    assert pair.instrument == "OHRC"
    assert pair.source_gsd_m == pytest.approx(5.0)
    center_lat = -84.0 - 2.5 * dy
    moon_radius_m = 1737400.0
    expected_gsd = 0.5 * (
        dy + dx * np.cos(np.radians(center_lat))
    ) * moon_radius_m * np.pi / 180.0
    assert pair.reference_gsd_m == pytest.approx(expected_gsd, rel=1e-3)

    src_img, ref_img = load_sih_image_pair(
        pair,
        source_window=(1, 2, 2, 3),
        reference_window=(0, 1, 4, 5),
    )
    assert src_img.array.shape == (2, 3, 1)
    assert ref_img.array.shape == (4, 5, 1)
    assert src_img.valid_mask is not None
    assert src_img.valid_mask.shape == (2, 3)
    assert src_img.valid_mask[0, 0] == np.False_
    assert src_img.valid_mask[1, 2] == np.True_
    assert src_img.metadata.nodata == 0


def test_footprint_polygon_overlap_and_unavailable_metadata():
    a = [(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)]
    b = [(1.0, 0.0), (3.0, 0.0), (3.0, 2.0), (1.0, 2.0)]
    iou, inter_area, overlap_fraction = footprint_polygon_iou(a, b)
    assert iou == pytest.approx(1.0 / 3.0)
    assert inter_area == pytest.approx(2.0)
    assert overlap_fraction == pytest.approx(0.5)

    iou_c, inter_c, overlap_c = footprint_polygon_iou(a, a)
    assert iou_c == pytest.approx(1.0)
    assert overlap_c == pytest.approx(1.0)

    empty_meta = ISACMetadata(job_id="x", product_id="x", instrument="OHRC")
    result = compute_footprint_overlap(
        "OHRC", "no-footprint", "M1347345441RC.IMG", src_metadata=empty_meta
    )
    assert result["iou"] is None
    assert result["overlap_fraction"] is None
    assert result["method"] == "unavailable_no_source_footprint"


def test_crater_gsd_normalized_scale_matching():
    src = _make_cnsf(0, (100.0, 100.0), [(110.0, 100.0), (100.0, 120.0), (90.0, 100.0)])
    scale = 5.48 / 0.928
    ref = _make_cnsf(
        0,
        (500.0, 500.0),
        [
            (500.0 + 10.0 * scale, 500.0),
            (500.0, 500.0 + 20.0 * scale),
            (500.0 - 10.0 * scale, 500.0),
        ],
    )
    assert match_single_cnsf_pair(src, ref, xi_min=3, expected_scale=1.0) is None
    matched = match_single_cnsf_pair(src, ref, xi_min=3, expected_scale=scale)
    assert matched is not None
    assert len(matched.matched_neighbors) >= 3


def test_local_affine_consistency_is_non_vacuous():
    craters_s = [
        CraterDetection(100, 100, 20),
        CraterDetection(130, 100, 15),
        CraterDetection(100, 140, 12),
        CraterDetection(70, 90, 18),
    ]
    craters_r = [
        CraterDetection(200, 200, 20),
        CraterDetection(230, 200, 15),
        CraterDetection(200, 240, 12),
        CraterDetection(170, 190, 18),
    ]
    cnsf_s = build_cnsfs(craters_s, k=3)[0]
    cnsf_r = build_cnsfs(craters_r, k=3)[0]
    match = match_single_cnsf_pair(cnsf_s, cnsf_r, xi_min=3)
    assert match is not None
    assert len(match.matched_neighbors) == 3
    assert verify_local_affine_consistency(cnsf_s, cnsf_r, match, epsilon_px=5.0) is True

    # Only 2 matched neighbors => 3 total points, an exact affine fit is vacuous.
    short_match = CNSFMatch(
        src_idx=match.src_idx,
        ref_idx=match.ref_idx,
        matched_neighbors=match.matched_neighbors[:2],
        structural_distance=match.structural_distance,
    )
    assert verify_local_affine_consistency(cnsf_s, cnsf_r, short_match, epsilon_px=5.0) is False


def test_verify_crater_structure_gsd_normalization_and_no_mutation():
    base = [
        CraterDetection(100, 100, 25),
        CraterDetection(350, 120, 29),
        CraterDetection(380, 390, 29),
        CraterDetection(120, 380, 26),
        CraterDetection(240, 240, 25),
    ]
    scale = 5.48 / 0.928
    ref = [CraterDetection(c.x * scale, c.y * scale, c.radius * scale) for c in base]
    H = np.diag([scale, scale, 1.0]).astype(np.float32)

    res = verify_crater_structure(
        base,
        ref,
        H,
        config={"k": 4, "xi_min": 3, "epsilon_px": 5.0, "reproj_threshold": 4.0},
        source_gsd_m=5.48,
        reference_gsd_m=0.928,
    )
    assert res.status == "reinforced"
    assert res.parameters["expected_scale"] == pytest.approx(scale)
    assert res.structurally_verified_count >= 3
    assert all(not hasattr(c, "index") for c in base)
    assert all(not hasattr(c, "index") for c in ref)

    # Without GSD normalization the 5.9x pixel scale disparity is rejected.
    res_unscaled = verify_crater_structure(
        base,
        ref,
        H,
        config={"k": 4, "xi_min": 3, "epsilon_px": 5.0, "reproj_threshold": 4.0},
    )
    assert res_unscaled.status == "insufficient_crater_evidence"
    assert res_unscaled.candidate_matches_count == 0


def test_crater_mutual_ratio_filter_rejects_exact_ties(monkeypatch):
    import lunar_correspondence.crater.verifier as verifier

    craters = [
        CraterDetection(50, 50, 10),
        CraterDetection(150, 50, 10),
        CraterDetection(50, 150, 10),
        CraterDetection(150, 150, 10),
    ]

    def fake_match(cnsf_s, cnsf_r, **kwargs):
        return CNSFMatch(
            src_idx=cnsf_s.index,
            ref_idx=cnsf_r.index,
            matched_neighbors=[(0, 0), (1, 1), (2, 2)],
            structural_distance=0.2,
        )

    monkeypatch.setattr(verifier, "match_single_cnsf_pair", fake_match)
    result = verify_crater_structure(craters, craters, np.eye(3))
    assert result.candidate_matches_count == 0
    assert result.structurally_verified_count == 0
    assert result.status == "insufficient_crater_evidence"


def test_merge_and_deduplicate_craters_global_one_to_one_identity():
    c_s = _make_cnsf(
        0,
        (10.0, 10.0),
        [(30.0, 10.0), (10.0, 30.0), (30.0, 30.0)],
    )
    c_r = _make_cnsf(
        0,
        (20.0, 20.0),
        [(40.0, 20.0), (20.0, 40.0), (40.0, 40.0)],
    )
    # Center pair (0,0) gets support 2; two neighbor pairs both claim the
    # same reference crater (one-to-many conflict, support 1 each).
    match_center = CNSFMatch(
        src_idx=0,
        ref_idx=0,
        matched_neighbors=[(0, 0), (1, 0)],
        structural_distance=0.1,
    )
    match_neighbor = CNSFMatch(
        src_idx=0,
        ref_idx=0,
        matched_neighbors=[],
        structural_distance=0.2,
    )
    corrs = merge_and_deduplicate_craters(
        [(c_s, c_r, match_center), (c_s, c_r, match_neighbor)]
    )
    assert len(corrs) == 2
    assert corrs[0].src_xy == (10.0, 10.0)
    assert corrs[0].ref_xy == (20.0, 20.0)
    assert corrs[0].support_count == 2
    assert corrs[1].src_xy == (30.0, 10.0)
    assert corrs[1].ref_xy == (40.0, 20.0)
    assert corrs[1].support_count == 1
    assert len({c.src_xy for c in corrs}) == len(corrs)
    assert len({c.ref_xy for c in corrs}) == len(corrs)


def test_fastmapglue_filter_mutual_config_behavior():
    import torch
    from lunar_correspondence.matching.fastmapglue import FastMapGlue

    model = FastMapGlue(d_model=64, match_threshold=0.0)
    model.eval()
    with torch.no_grad():
        model.pos_weight.zero_()
        model.attn_weight.zero_()

    desc0 = torch.zeros((2, 64))
    desc1 = torch.zeros((2, 64))
    desc0[0, 0] = 1.0
    desc0[1, 0] = 0.99
    desc0[1, 1] = 0.141
    desc1[0, 0] = 1.0
    desc1[1, 1] = 1.0
    kpts = torch.tensor([[10.0, 10.0], [20.0, 20.0]])
    data = {
        "keypoints0": kpts,
        "keypoints1": kpts,
        "descriptors0": desc0,
        "descriptors1": desc1,
    }

    mutual_out = model(data, filter_mutual=True)
    assert mutual_out["matches0"][0].tolist() == [0, -1]

    nn_out = model(data, filter_mutual=False)
    assert nn_out["matches0"][0].tolist() == [0, 0]


def test_export_does_not_fabricate_unknown_provenance():
    run_data = {
        "instrument": "TMC-2",
        "ch2_product_id": "unknown_product",
        "lroc_filename": "unknown_ref.IMG",
        "footprint_iou": None,
        "inlier_matches": 5,
        "total_matches": 10,
        "inlier_ratio": 0.5,
        "rmse_pixels": 1.0,
        "coverage": 25.0,
        "processing_time_seconds": 0.1,
        "decomposition": {
            "shift_x": 0.0,
            "shift_y": 0.0,
            "shift_total": 0.0,
            "rotation_deg": 0.0,
            "scale_x": 1.0,
            "scale_y": 1.0,
            "scale_avg": 1.0,
            "shear": 0.0,
            "perspective": 0.0,
        },
    }
    parsed = json.loads(generate_json_export(run_data))
    prov = parsed["dataset_provenance"]
    assert prov["footprint_iou"] is None
    assert prov["ch2_acquisition_time"] == "Unknown"
    assert prov["lroc_acquisition_time"] == "Unknown"
    assert prov["resolution_ratio"] == "Unavailable"
    xml_str = generate_xml_export(run_data)
    assert "<footprint_iou>unavailable</footprint_iou>" in xml_str
    assert "<source_timestamp>Unknown</source_timestamp>" in xml_str

    unknown_lroc = get_lroc_metadata("M9999999999XX.IMG", "")
    assert unknown_lroc["resolution_m_px"] is None
    assert unknown_lroc["solar_incidence_deg"] is None
    assert unknown_lroc["temperature_fpa_c"] is None
    assert unknown_lroc["metadata_provenance"] == "unavailable"


def _make_synthetic_pair():
    np.random.seed(42)
    h, w = 256, 256
    img1 = np.random.normal(128, 20, (h, w)).astype(np.uint8)
    cv2.circle(img1, (64, 64), 20, 200, -1)
    cv2.circle(img1, (64, 64), 14, 40, -1)
    cv2.circle(img1, (180, 180), 25, 220, -1)
    cv2.circle(img1, (180, 180), 18, 50, -1)
    M = np.float32([[1, 0, 5], [0, 1, 8]])
    img2 = cv2.warpAffine(img1, M, (w, h))
    src = ImageData(
        array=img1[:, :, np.newaxis],
        path="synthetic_src.tif",
        metadata=ImageMetadata(instrument="OHRC", resolution_m_per_px=5.0),
    )
    ref = ImageData(
        array=img2[:, :, np.newaxis],
        path="synthetic_ref.tif",
        metadata=ImageMetadata(instrument="LRO_NAC", resolution_m_per_px=5.0),
    )
    return src, ref


def test_v2_default_and_mapglue_telemetry():
    src, ref = _make_synthetic_pair()
    cfg = load_config("./configs/v2.yaml")
    cfg["version"] = "v2"
    _, eval_default = run_registration(src, ref, cfg, version="v2")
    assert eval_default.feature_method == "XFeat"
    assert eval_default.matcher_method == "DescriptorMatcher"
    assert "CUSTOM_MATCHER_UNVERIFIED_PROVENANCE" not in (eval_default.quality_flags or [])

    cfg_mapglue = load_config("./configs/v2.yaml")
    cfg_mapglue["version"] = "v2"
    cfg_mapglue["matching"]["method"] = "mapglue"
    _, eval_mapglue = run_registration(src, ref, cfg_mapglue, version="v2")
    assert eval_mapglue.feature_method == "XFeat"
    assert eval_mapglue.matcher_method == "FastMapGlue"
    assert "CUSTOM_MATCHER_UNVERIFIED_PROVENANCE" in (eval_mapglue.quality_flags or [])


def test_geometry_dtype_clipping_and_uint16_warp_preservation():
    clipped = _clip_to_dtype(
        np.array([-5.0, 300.25, 65535.0, 70000.0]), np.uint16
    )
    assert clipped.dtype == np.uint16
    assert clipped.tolist() == [0, 300, 65535, 65535]

    img = np.full((16, 16), 40000, dtype=np.uint16)
    identity = GeometricModel(
        transform_matrix=np.eye(3, dtype=np.float32),
        model_type="affine",
        inlier_mask=np.ones(0, dtype=bool),
        reprojection_errors=np.zeros(0, dtype=np.float32),
    )
    warped = warp_image(img[:, :, np.newaxis], identity, (16, 16))
    assert warped.dtype == np.uint16
    assert warped.shape == (16, 16, 1)
    assert np.all(warped[:, :, 0] == 40000)


def test_warp_image_rejects_projective_singularity_and_invalid_h22():
    img = np.zeros((16, 16, 1), dtype=np.uint8)
    singular = GeometricModel(
        transform_matrix=np.array(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-0.1, 0.0, 1.0]], dtype=np.float64
        ),
        model_type="homography",
        inlier_mask=np.ones(0, dtype=bool),
        reprojection_errors=np.zeros(0, dtype=np.float32),
    )
    with pytest.raises(ValueError, match="infinity|denominator|zero"):
        warp_image(img, singular, (16, 16))

    zero_h22 = GeometricModel(
        transform_matrix=np.array(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64
        ),
        model_type="homography",
        inlier_mask=np.ones(0, dtype=bool),
        reprojection_errors=np.zeros(0, dtype=np.float32),
    )
    with pytest.raises(ValueError, match="zero H\\[2, 2\\]"):
        warp_image(img, zero_h22, (16, 16))


def test_magsac_three_point_homography_falls_back_to_affine():
    src = np.array([[10.0, 10.0], [90.0, 15.0], [40.0, 85.0]], dtype=np.float64)
    A = np.array([[1.01, -0.02, 4.0], [0.03, 0.99, -2.0]], dtype=np.float64)
    dst = src @ A[:, :2].T + A[:, 2]
    match_set = MatchSet(source_points=src, reference_points=dst)
    geo = estimate_geometric_model_magsac(
        match_set, model_type="homography", reproj_threshold=0.5
    )
    assert geo.estimator_name == "MAGSAC++"
    assert geo.requested_model == "homography"
    assert geo.selected_model == "affine"
    assert geo.model_type == "affine"
    assert geo.fallback_reason is not None
    assert "underconstrained" in geo.fallback_reason.lower()
    assert geo.transform_matrix.shape == (3, 3)
    assert abs(float(geo.transform_matrix[2, 0])) < 1e-6
    assert abs(float(geo.transform_matrix[2, 1])) < 1e-6
    assert int(np.sum(geo.inlier_mask)) == 3
    errors = np.linalg.norm(
        (src @ geo.transform_matrix[:2, :2].T + geo.transform_matrix[:2, 2]) - dst,
        axis=1,
    )
    assert np.all(errors < 1e-2)


def test_ransac_affine_least_squares_refit_and_invalid_homography():
    src = np.array(
        [[0.0, 0.0], [50.0, 5.0], [10.0, 60.0], [80.0, 70.0], [30.0, 20.0]],
        dtype=np.float64,
    )
    A = np.array([[1.05, 0.03, 7.0], [-0.02, 0.97, -4.0]], dtype=np.float64)
    dst = src @ A[:, :2].T + A[:, 2]
    refit = _refit_affine(src, dst)
    assert refit is not None
    assert refit.shape == (2, 3)
    assert np.allclose(refit, A, atol=1e-8)
    assert _refit_affine(np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]]), np.zeros((3, 2))) is None

    geo = estimate_geometric_model(
        MatchSet(source_points=src, reference_points=dst),
        model_type="affine",
        reproj_threshold=0.5,
    )
    assert geo.model_type == "affine"
    assert geo.estimator_name == "RANSAC"
    assert np.allclose(geo.transform_matrix[:2], A, atol=1e-4)
    assert np.all(geo.inlier_mask)
    assert float(np.sqrt(np.mean(geo.reprojection_errors**2))) < 0.05

    folded = np.array(
        [[-1.0, 0.0, 50.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
    )
    assert is_valid_homography(folded, domain_size=(100, 100)) is False


def test_subpixel_refinement_boundary_safety_and_nan_handling():
    img = np.random.default_rng(7).normal(0, 1, (32, 32)).astype(np.float32)
    img[0, 0] = np.nan
    gray = _prepare_gray_image(img)
    assert gray.shape == (32, 32)
    assert np.all(np.isfinite(gray))
    all_nan = _prepare_gray_image(np.full((8, 8), np.nan, dtype=np.float32))
    assert np.array_equal(all_nan, np.zeros((8, 8), dtype=np.float32))

    pts = np.array(
        [[-1.0, 5.0], [5.0, -1.0], [31.0, 31.0], [2.0, 2.0], [16.0, 16.0]],
        dtype=np.float32,
    )
    refined = refine_subpixel(img, pts, win_size=(3, 3), max_displacement_px=2.0)
    assert refined.shape == pts.shape
    assert np.array_equal(refined[:3], pts[:3])
    assert np.all(np.isfinite(refined[3:]))


def test_block_geometry_estimator_routing_union_and_continuity(monkeypatch):
    src = np.array(
        [
            [10.0, 20.0],
            [60.0, 25.0],
            [20.0, 70.0],
            [70.0, 75.0],
            [15.0, 120.0],
            [65.0, 125.0],
            [25.0, 160.0],
            [75.0, 165.0],
        ],
        dtype=np.float32,
    )
    dst = src.copy()
    dst[4:, 0] += 50.0
    match_set = MatchSet(source_points=src, reference_points=dst)

    import lunar_correspondence.geometry.block_geometry as bg
    import lunar_correspondence.geometry.magsac as magsac_mod
    from lunar_correspondence.geometry.ransac import (
        estimate_geometric_model as original_ransac,
    )

    calls = {"magsac": 0, "ransac": 0}
    original_magsac = magsac_mod.estimate_geometric_model_magsac

    def spy_magsac(*args, **kwargs):
        calls["magsac"] += 1
        return original_magsac(*args, **kwargs)

    def spy_ransac(*args, **kwargs):
        calls["ransac"] += 1
        return original_ransac(*args, **kwargs)

    monkeypatch.setattr(magsac_mod, "estimate_geometric_model_magsac", spy_magsac)
    monkeypatch.setattr(bg, "estimate_geometric_model", spy_ransac)

    model = estimate_block_geometry(
        match_set,
        block_length=100,
        block_overlap=20,
        local_model="affine",
        reproj_threshold=1.0,
        max_translation_jump=10.0,
        estimator="magsac",
    )
    assert calls["magsac"] > 0
    assert calls["ransac"] == 0
    valid_blocks = [b for b in model.blocks if b.is_valid]
    assert len(valid_blocks) == 2
    assert model.total_inliers == 8
    assert model.reprojection_errors.shape == (8,)
    assert np.all(np.isfinite(model.reprojection_errors))
    assert model.is_continuous is False
    assert any("BLOCK_DRIFT" in w for w in model.continuity_warnings)

    # Deterministic seeds: re-running yields identical block matrices/masks.
    model_again = estimate_block_geometry(
        match_set,
        block_length=100,
        block_overlap=20,
        local_model="affine",
        reproj_threshold=1.0,
        max_translation_jump=10.0,
        estimator="magsac",
    )
    assert len(model_again.blocks) == len(model.blocks)
    for b1, b2 in zip(model.blocks, model_again.blocks):
        assert np.array_equal(b1.transform_matrix, b2.transform_matrix)
        assert np.array_equal(b1.inlier_mask, b2.inlier_mask)
    assert np.array_equal(model.inlier_mask, model_again.inlier_mask)


def test_metrics_dedupe_nan_safe_and_projective_domain_check():
    pts = np.array([[10.0, 10.0], [10.5, 10.5], [10.1, 10.2], [100.0, 100.0]], dtype=np.float64)
    assert _count_unique_points(pts, radius=2.0) == 2
    coverage = compute_grid_coverage(
        np.array([[10.0, 10.0], [np.nan, 5.0], [240.0, 240.0]]),
        (256, 256),
    )
    assert coverage == pytest.approx(6.25 * 2)

    src = np.array(
        [
            [10.0, 10.0],
            [100.0, 10.0],
            [10.0, 100.0],
            [100.0, 100.0],
            [180.0, 30.0],
            [30.0, 190.0],
        ],
        dtype=np.float64,
    )
    ref = src + np.array([5.0, 7.0])
    match_set = MatchSet(source_points=src, reference_points=ref)
    model = GeometricModel(
        transform_matrix=np.array(
            [[1.0, 0.0, 5.0], [0.0, 1.0, 7.0], [0.0, 0.0, 1.0]], dtype=np.float64
        ),
        model_type="affine",
        inlier_mask=np.array([True, True, True, True, True, True]),
        reprojection_errors=np.array(
            [1.0, np.nan, np.inf, 3.0, 2.0, 2.0], dtype=np.float32
        ),
    )
    result = evaluate_registration(
        match_set,
        model,
        reference_shape=(256, 256),
        source_shape=(256, 256),
    )
    assert np.isfinite(result.rmse_pixels)
    assert result.rmse_pixels == pytest.approx(np.sqrt((1.0 + 9.0 + 4.0 + 4.0) / 4.0))
    assert result.median_error_pixels == pytest.approx(2.0)
    assert result.p90_error_pixels is not None and np.isfinite(result.p90_error_pixels)
    assert result.unique_inlier_count == 6
    assert result.is_degenerate is False
    assert result.rmse_meters is None

    singular_H = np.array(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-0.01, 0.0, 1.0]], dtype=np.float64
    )
    singular_model = GeometricModel(
        transform_matrix=singular_H,
        model_type="homography",
        inlier_mask=np.ones(6, dtype=bool),
        reprojection_errors=np.zeros(6, dtype=np.float32),
    )
    singular_result = evaluate_registration(
        match_set,
        singular_model,
        reference_shape=(256, 256),
        source_shape=(256, 256),
    )
    assert singular_result.is_degenerate is True
    assert "singularity" in (singular_result.quality_warning or "").lower()


def test_metadata_service_xml_override_and_unknown_combined_fields():
    xml_meta = ISACMetadata(
        job_id="job",
        product_id="TMC2_SCENE",
        instrument="TMC-2",
        imaging_orbit_number=32109,
        spacecraft_altitude_km=None,
        resolution_m_px=5.48,
        sun_elevation_deg=44.2,
        solar_incidence_deg=45.8,
        sun_azimuth_deg=110.0,
        corners_geo={
            "topleft": (141.5, -12.0),
            "topright": (142.5, -12.0),
            "bottomleft": (141.5, -13.0),
            "bottomright": (142.5, -13.0),
        },
        acquisition_time="2026-08-13T06:27:37Z",
    )
    ch2 = get_ch2_metadata(
        "TMC-2",
        "TMC2_SCENE",
        xml_metadata=xml_meta,
        source_resolution_m_px=None,
        source_timestamp=None,
    )
    assert ch2["metadata_provenance"] == "xml_companion"
    assert ch2["orbit_number"] == 32109
    assert ch2["pixel_resolution_m_px"] == pytest.approx(5.48)
    assert ch2["solar_incidence_deg"] == pytest.approx(45.8)
    assert ch2["sun_elevation_deg"] == pytest.approx(44.2)
    assert ch2["acquisition_time"] == "2026-08-13T06:27:37Z"
    assert ch2["spacecraft_altitude_km"] is None
    assert ch2["corner_ul_lat_lon"] == pytest.approx((-12.0, 141.5))
    assert ch2["crop_bounds_lat_lon"] is None

    combined = get_combined_planetary_metadata(
        instrument="TMC-2",
        ch2_product_id="TMC2_SCENE",
        lroc_filename="unknown_ref.IMG",
        lroc_filepath="",
        footprint_iou=None,
        xml_metadata=xml_meta,
        source_resolution_m_px=5.48,
        reference_resolution_m_px=None,
        source_timestamp="2026-08-13T06:27:37Z",
        ref_timestamp=None,
        footprint_overlap_fraction=None,
        footprint_iou_method="unavailable_no_source_footprint",
    )
    assert combined["ch2"]["metadata_provenance"] == "xml_companion"
    assert combined["lroc"]["metadata_provenance"] == "unavailable"
    assert combined["lroc"]["resolution_m_px"] is None
    cross = combined["cross_sensor"]
    assert cross["footprint_iou"] is None
    assert cross["footprint_overlap_fraction"] is None
    assert cross["footprint_iou_method"] == "unavailable_no_source_footprint"
    assert cross["delta_solar_incidence_deg"] is None
    assert cross["resolution_disparity_ratio"] == "unavailable"


def test_v2_block_geometry_and_subpixel_refinement_routing():
    src, ref = _make_synthetic_pair()

    cfg_block = load_config("./configs/v2.yaml")
    cfg_block["version"] = "v2"
    cfg_block["geometry"]["model_type"] = "block_affine"
    cfg_block["geometry"]["block"] = {"length": 64, "overlap": 16}
    _, eval_block = run_registration(src, ref, cfg_block, version="v2")
    assert eval_block.robust_estimator == "MAGSAC++"
    assert eval_block.estimator_params is not None
    assert eval_block.estimator_params["local_model"] == "affine"
    assert eval_block.estimator_params["valid_block_count"] >= 1
    assert "BLOCK_GEOMETRY_DISCONTINUOUS" in (eval_block.quality_flags or [])

    cfg_subpix = load_config("./configs/v2.yaml")
    cfg_subpix["version"] = "v2"
    cfg_subpix["geometry"]["subpixel_refinement"] = {"enabled": True, "win_size": 5}
    _, eval_subpix = run_registration(src, ref, cfg_subpix, version="v2")
    assert eval_subpix.pre_refinement_rmse_pixels is not None
    assert eval_subpix.post_refinement_rmse_pixels is not None
    assert np.isfinite(eval_subpix.pre_refinement_rmse_pixels)
    assert np.isfinite(eval_subpix.post_refinement_rmse_pixels)


def test_benchmark_script_safe_fallbacks_deepcopy_and_labels(tmp_path, monkeypatch):
    script = Path(__file__).resolve().parents[1] / "scripts" / "benchmark_v1_vs_v2.py"
    spec = importlib.util.spec_from_file_location("benchmark_v1_vs_v2", script)
    assert spec is not None and spec.loader is not None
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)

    src_a = tmp_path / "src_a.tif"
    ref_a = tmp_path / "ref_a.tif"
    src_b = tmp_path / "src_b.tif"
    ref_b = tmp_path / "ref_b.tif"
    for p in (src_a, ref_a, src_b, ref_b):
        p.write_bytes(b"placeholder")

    monkeypatch.setattr(
        bench,
        "OFFICIAL_PAIRS",
        [
            {
                "id": "PAIR_A",
                "instrument": "OHRC",
                "source": str(src_a),
                "reference": str(ref_a),
                "ref_gsd": 5.0,
                "profile": "OHRC_SIH_5M",
            },
            {
                "id": "PAIR_B",
                "instrument": "TMC-2",
                "source": str(src_b),
                "reference": str(ref_b),
                "ref_gsd": 1.0,
                "profile": "TMC2",
            },
        ],
    )
    monkeypatch.setattr(
        bench,
        "load_image",
        lambda path, instrument=None: ImageData(
            array=np.zeros((8, 8, 1), dtype=np.uint8),
            path=path,
            metadata=ImageMetadata(instrument=instrument or "UNKNOWN"),
        ),
    )
    cfg_v1 = {"profile": "V1_ORIGINAL"}
    cfg_v2 = {"profile": "V2_ORIGINAL", "matching": {"method": "descriptor"}}
    monkeypatch.setattr(
        bench,
        "load_config",
        lambda path: cfg_v1 if path.endswith("default.yaml") else cfg_v2,
    )

    def fake_run(src_data, ref_data, config, version="v1"):
        geo = GeometricModel(
            transform_matrix=np.eye(3, dtype=np.float32),
            model_type="homography",
            inlier_mask=np.array([], dtype=bool),
            reprojection_errors=np.zeros(0, dtype=np.float32),
        )
        match_set = MatchSet(
            source_points=np.zeros((0, 2), dtype=np.float32),
            reference_points=np.zeros((0, 2), dtype=np.float32),
            raw_matches=0,
            selected_matches=0,
        )
        reg = RegistrationResult(
            registered_image=np.zeros((8, 8, 1), dtype=np.uint8),
            geometric_model=geo,
            match_set=match_set,
            pipeline_version=version,
        )
        if version == "v1":
            evaluation = EvaluationResult(
                total_matches=0,
                inlier_matches=2,
                inlier_ratio=0.0,
                rmse_pixels=None,
                median_error_pixels=None,
                coverage=0.0,
                spatial_uniformity=0.0,
                processing_time_seconds=0.01,
                random_seed=42,
                feature_method="SIFT",
                matcher_method="DescriptorMatcher",
                raw_matches=0,
                selected_matches=0,
            )
        else:
            matcher = "FastMapGlue" if "src_b" in src_data.path else "DescriptorMatcher"
            evaluation = EvaluationResult(
                total_matches=0,
                inlier_matches=3,
                inlier_ratio=0.0,
                rmse_pixels=None,
                median_error_pixels=None,
                coverage=0.0,
                spatial_uniformity=0.0,
                processing_time_seconds=0.01,
                random_seed=42,
                quality_state="GEOMETRY_FAILURE",
                feature_method="XFeat",
                matcher_method=matcher,
                raw_matches=5,
                selected_matches=0,
                crater_verification={
                    "status": "insufficient_crater_evidence",
                    "craters_src": 1,
                    "craters_ref": 1,
                    "cnsf_candidates": 0,
                    "cnsf_verified": 0,
                    "detector_method": "radial_gradient",
                },
            )
        return reg, evaluation

    monkeypatch.setattr(bench, "run_registration", fake_run)
    monkeypatch.chdir(tmp_path)
    bench.run_benchmark()

    assert cfg_v1["profile"] == "V1_ORIGINAL"
    assert cfg_v2["profile"] == "V2_ORIGINAL"
    import pandas as pd

    df = pd.read_csv(tmp_path / "results" / "benchmark_v1_vs_v2.csv")
    assert len(df) == 4
    a_rows = df[df["pair_id"] == "PAIR_A"]
    v1_a = a_rows[a_rows["version"] == "V1 Baseline"].iloc[0]
    v2_a = a_rows[a_rows["version"] == "V2 Enhanced"].iloc[0]
    assert v1_a["final_quality_state"] == "GEOMETRY_FAILURE"
    assert pd.isna(v1_a["rmse_px"])
    assert v1_a["actual_detector"] == "SIFT"
    assert v1_a["matcher_method"] == "DescriptorMatcher"
    assert "XFeat CVPR24 verified + DescriptorMatcher" in v2_a["model_checkpoint_status"]
    assert "FastMapGlue" not in v2_a["model_checkpoint_status"]

    v2_b = df[
        (df["pair_id"] == "PAIR_B") & (df["version"] == "V2 Enhanced")
    ].iloc[0]
    assert "FastMapGlue custom attention" in v2_b["model_checkpoint_status"]
    assert "CUSTOM MODEL / TRAINING PROVENANCE NOT ESTABLISHED" in v2_b[
        "model_checkpoint_status"
    ]
    assert v2_b["final_quality_state"] == "GEOMETRY_FAILURE"
    assert v2_b["selected_matches"] == 0
    assert pd.isna(v2_b["rmse_px"])
