"""CHANDRAMAP V2.0 Multimodal Registration Pipeline Orchestrator.

Combines:
1. XFeat learned local feature extraction.
2. FastMapGlue multimodal correspondence matching.
3. MAGSAC++ robust geometric transformation estimation (cv2.USAC_MAGSAC).
4. CNSFM-inspired crater neighborhood structural verification.
5. Multi-criteria scientific quality gate and strict telemetry.

Does NOT silently fall back to V1 when models or weights are unavailable;
explicitly records failure states and diagnostics.
"""

from __future__ import annotations

import logging
import os
import random
import time
from typing import Any

import cv2
import numpy as np

from lunar_correspondence.crater.detector import (
    CombinedCraterDetector,
    CraterDetector,
    CraterDetectorUnavailableError,
    RadialGradientCraterDetector,
    YOLOv9CraterDetector,
)
from lunar_correspondence.crater.types import CraterDetection, CraterVerificationResult
from lunar_correspondence.crater.verifier import verify_crater_structure
from lunar_correspondence.evaluation.metrics import evaluate_registration
from lunar_correspondence.features.xfeat_features import (
    ModelUnavailableError,
    XFeatFeatureExtractor,
)
from lunar_correspondence.geometry.block_geometry import (
    estimate_block_geometry,
    project_points_block_geometry,
)
from lunar_correspondence.geometry.homography import compute_reprojection_errors
from lunar_correspondence.geometry.magsac import estimate_geometric_model_magsac
from lunar_correspondence.geometry.ransac import is_valid_homography
from lunar_correspondence.geometry.refinement import refine_subpixel
from lunar_correspondence.geometry.transforms import warp_image
from lunar_correspondence.io.metadata import (
    EvaluationResult,
    FeatureSet,
    GeometricModel,
    ImageData,
    MatchSet,
    RegistrationResult,
)
from lunar_correspondence.io.terminal_logger import TerminalLogger
from lunar_correspondence.matching.descriptor_matcher import DescriptorMatcher
from lunar_correspondence.matching.mapglue_matcher import FastMapGlueMatcher
from lunar_correspondence.matching.spatial_selection import select_spatial_matches
from lunar_correspondence.preprocessing.enhancement import apply_clahe
from lunar_correspondence.preprocessing.normalization import create_feature_image
from lunar_correspondence.preprocessing.tiling import (
    deduplicate_features,
    generate_tiles,
)
from lunar_correspondence.profiles.sensor_profile import SensorProfile, get_sensor_profile
from lunar_correspondence.validation import V2ReadinessReport, validate_v2_environment

logger = logging.getLogger(__name__)


class RegistrationPipelineV2:
    """Production V2 Registration Pipeline combining XFeat, FastMapGlue, MAGSAC++, and CNSFM."""

    def __init__(self, config: dict[str, Any]):
        """Initialize V2 pipeline with configuration parameters."""
        self.config = config
        pipe_cfg = config.get("pipeline", {})
        self.random_seed = pipe_cfg.get("random_seed", 42)

        # Technical CLI Streaming Logger
        term_log = config.get("terminal_logging", True) and not config.get("quiet", False)
        self.logger = TerminalLogger(enabled=term_log)

        # Startup readiness diagnostics
        self.readiness_report: V2ReadinessReport = validate_v2_environment(config)

        # Sensor profile resolution
        prof_obj = None
        if "profile" in config:
            p_val = config["profile"]
            if isinstance(p_val, str):
                try:
                    prof_obj = get_sensor_profile(p_val)
                except Exception:
                    pass
            elif isinstance(p_val, SensorProfile):
                prof_obj = p_val
        self.profile = prof_obj

        # Preprocessing setup
        prep_cfg = config.get("preprocessing", {})
        clahe_cfg = prep_cfg.get("clahe", {})
        default_clahe = self.profile.radiometry.apply_clahe if self.profile else False
        self.clahe_enabled = clahe_cfg.get("enabled", default_clahe)
        default_clip = self.profile.radiometry.clahe_clip_limit if self.profile else 2.0
        self.clahe_clip_limit = float(clahe_cfg.get("clip_limit", default_clip))
        default_grid = self.profile.radiometry.clahe_grid_size if self.profile else (8, 8)
        grid_size = clahe_cfg.get("tile_grid_size", list(default_grid))
        self.clahe_grid_size = (
            tuple(grid_size) if isinstance(grid_size, (list, tuple)) else (8, 8)
        )

        # Processing & Tiling
        tiling_cfg = config.get("processing", {}).get("tiling", {}) or prep_cfg.get("tiling", {})
        self.tiling_enabled = tiling_cfg.get("enabled", False)
        tile_sz = tiling_cfg.get("tile_size", [512, 512])
        self.tile_size = tuple(tile_sz) if isinstance(tile_sz, (list, tuple)) else (512, 512)
        self.tile_overlap = int(tiling_cfg.get("overlap", 64))

        # Instantiate V2 Feature Extractor (XFeat)
        feat_cfg = config.get("feature_extraction", {}).get("xfeat", {})
        self.feature_extractor = XFeatFeatureExtractor(feat_cfg)

        # Instantiate V2 Matcher.
        # The custom FastMapGlue attention matcher has unverified training
        # provenance (no established training recipe/checkpoint), so the
        # default is the robust descriptor matcher (Lowe ratio + optional
        # reciprocal cross-check) applied to XFeat descriptors. FastMapGlue is
        # only used when explicitly requested via matching.method = "mapglue".
        match_root = config.get("matching", {}) or {}
        method = str(match_root.get("method", "descriptor")).strip().lower()
        self.matching_method = method
        if method in ("mapglue", "fastmapglue", "fast_map_glue"):
            match_cfg = match_root.get("mapglue", {}) or {}
            self.matcher = FastMapGlueMatcher(match_cfg)
            self.matcher_name = "FastMapGlue"
            self.matcher_label = "FastMapGlue (custom attention; provenance unverified)"
        elif method in (
            "descriptor",
            "descriptor_matcher",
            "bf",
            "flann",
            "ratio",
        ):
            descriptor_cfg = match_root.get("descriptor")
            if not isinstance(descriptor_cfg, dict):
                descriptor_cfg = {
                    k: v
                    for k, v in match_root.items()
                    if k not in ("method", "spatial_selection", "mapglue")
                }
            self.matcher = DescriptorMatcher(descriptor_cfg)
            self.matcher_name = "DescriptorMatcher"
            self.matcher_label = "DescriptorMatcher (XFeat descriptors, Lowe ratio + cross-check)"
        else:
            raise ValueError(
                f"Unsupported V2 matching.method='{method}'. "
                "Use 'descriptor' (default) or 'mapglue' (explicit opt-in)."
            )

        # Instantiate V2 Crater Detector (Combined: YOLOv9 + Radial Gradient fallback)
        crater_cfg = config.get("crater", {}) or config.get("crater_verification", {})
        self.crater_detector: CraterDetector = CombinedCraterDetector(
            crater_cfg.get("detector", crater_cfg)
        )
        self.crater_verification_enabled = crater_cfg.get("enabled", True)
        self.cnsfm_config = crater_cfg.get("cnsfm", crater_cfg)

    def _extract_tiled_features(self, image: ImageData) -> FeatureSet:
        """Extract features with grid tiling if enabled.

        Keypoints detected in overlapping tile margins are deduplicated in
        global image coordinates so the same physical feature is not matched
        multiple times.
        """
        if not self.tiling_enabled:
            return self.feature_extractor.extract(image)

        tiles = generate_tiles(image.array, tile_size=self.tile_size, overlap=self.tile_overlap)
        tile_results: list[tuple[int, int, FeatureSet]] = []

        for (min_y, min_x, max_y, max_x), tile_crop in tiles:
            tile_data = ImageData(array=tile_crop, path=image.path, metadata=image.metadata)
            fset = self.feature_extractor.extract(tile_data)
            if len(fset.keypoints) > 0:
                tile_results.append((int(min_y), int(min_x), fset))

        if not tile_results:
            return FeatureSet(
                keypoints=np.zeros((0, 2), dtype=np.float32),
                descriptors=None,
                scores=None,
                method="XFeat-Tiled",
            )

        kp_arrays: list[np.ndarray] = []
        desc_arrays: list[np.ndarray] = []
        score_arrays: list[np.ndarray] = []
        have_all_descs = True
        have_all_scores = True
        for min_y, min_x, fset in tile_results:
            offset_kps = fset.keypoints.copy().astype(np.float32)
            offset_kps[:, 0] += min_x
            offset_kps[:, 1] += min_y
            kp_arrays.append(offset_kps)
            if fset.descriptors is None:
                have_all_descs = False
            else:
                desc_arrays.append(fset.descriptors)
            if fset.scores is None:
                have_all_scores = False
            else:
                score_arrays.append(fset.scores)

        merged_kps = np.vstack(kp_arrays).astype(np.float32)
        merged_descs = np.vstack(desc_arrays) if have_all_descs and desc_arrays else None
        merged_scores = np.concatenate(score_arrays) if have_all_scores and score_arrays else None

        dedup_kps, dedup_descs, dedup_scores = deduplicate_features(
            merged_kps,
            merged_descs,
            merged_scores,
            radius=float(self.config.get("processing", {}).get("tiling", {}).get("dedupe_radius_px", 2.0)),
        )
        return FeatureSet(
            keypoints=dedup_kps,
            descriptors=dedup_descs,
            scores=dedup_scores,
            method="XFeat-Tiled",
        )

    def run(
        self, source_image: ImageData, reference_image: ImageData
    ) -> tuple[RegistrationResult, EvaluationResult]:
        """Execute end-to-end V2 registration pipeline."""
        start_time = time.time()
        stage_timings: dict[str, float] = {}

        if self.random_seed is not None:
            random.seed(self.random_seed)
            np.random.seed(self.random_seed)
            cv2.setRNGSeed(self.random_seed)

        # Stage 1: loading
        t0 = time.time()
        self.logger.log_loading(
            src_desc=os.path.basename(source_image.path) if source_image.path else "source_array",
            src_shape=source_image.array.shape,
            src_dtype=str(source_image.array.dtype),
            ref_desc=os.path.basename(reference_image.path) if reference_image.path else "reference_array",
            ref_shape=reference_image.array.shape,
            ref_dtype=str(reference_image.array.dtype),
        )
        stage_timings["loading"] = time.time() - t0

        # Stage 2: metadata/profile
        t0 = time.time()
        src_meta = source_image.metadata
        ref_meta = reference_image.metadata
        src_inst = getattr(src_meta, "instrument", "UNKNOWN") if src_meta else "UNKNOWN"
        ref_inst = getattr(ref_meta, "instrument", "UNKNOWN") if ref_meta else "UNKNOWN"
        src_gsd = getattr(src_meta, "resolution_m_per_px", None) if src_meta else None
        ref_gsd = getattr(ref_meta, "resolution_m_per_px", None) if ref_meta else None

        if self.profile is None:
            from lunar_correspondence.profiles.sensor_profile import detect_sensor_profile
            self.profile = detect_sensor_profile(src_inst, gsd=src_gsd)

        prof_name = self.profile.name if self.profile else "DEFAULT_V2"
        if src_gsd is None and self.profile:
            src_gsd = self.profile.approx_source_gsd_m
        if ref_gsd is None and self.profile:
            ref_gsd = self.profile.approx_reference_gsd_m

        sun_el = getattr(src_meta, "sun_elevation_deg", None) if src_meta else None
        sun_az = getattr(src_meta, "sun_azimuth_deg", None) if src_meta else None
        sol_inc = getattr(src_meta, "solar_incidence_deg", None) if src_meta else None
        is_night = getattr(src_meta, "is_night_pass", False) if src_meta else False

        src_prov = getattr(src_meta, "resolution_provenance", None) if src_meta else None
        ref_prov = getattr(ref_meta, "resolution_provenance", None) if ref_meta else None

        from lunar_correspondence.io.image_loader import _inspect_companion_metadata

        if not src_prov or src_prov in ("default", "UNKNOWN"):
            s_path = getattr(source_image, "path", "")
            _, auto_el, auto_az, resolved_src_prov = _inspect_companion_metadata(s_path, src_inst)
            if resolved_src_prov and resolved_src_prov != "default":
                src_prov = resolved_src_prov
                if sun_el is None:
                    sun_el = auto_el
                if sun_az is None:
                    sun_az = auto_az
            elif self.profile:
                src_prov = "sensor_profile"
            else:
                src_prov = "default"

        if not ref_prov or ref_prov in ("default", "UNKNOWN"):
            r_path = getattr(reference_image, "path", "")
            _, _, _, resolved_ref_prov = _inspect_companion_metadata(r_path, ref_inst)
            if resolved_ref_prov and resolved_ref_prov != "default":
                ref_prov = resolved_ref_prov
            elif self.profile:
                ref_prov = "sensor_profile"
            else:
                ref_prov = "default"

        scale_strat = None
        if src_gsd and ref_gsd:
            ratio = max(src_gsd, ref_gsd) / max(1e-4, min(src_gsd, ref_gsd))
            if ratio >= 1.5:
                scale_strat = f"Multimodal resolution bridge (disparity {ratio:.1f}x preserved in native coordinates)"

        geo_cfg = self.config.get("geometry", {})
        cfg_model = geo_cfg.get("model_type", "auto")
        default_model = self.profile.geometry.primary_model if self.profile else "homography"
        if "affine" in default_model.lower():
            default_model = "affine"
        elif "homography" in default_model.lower():
            default_model = "homography"
        resolved_policy = default_model if (cfg_model == "auto" or not cfg_model) else cfg_model
        model_policy = f"{cfg_model} -> {resolved_policy}"

        self.logger.log_metadata(
            profile_name=prof_name,
            src_inst=src_inst,
            ref_inst=ref_inst,
            src_gsd=src_gsd,
            ref_gsd=ref_gsd,
            src_gsd_provenance=src_prov,
            ref_gsd_provenance=ref_prov,
            model_policy=model_policy,
            sun_elevation=sun_el,
            sun_azimuth=sun_az,
            solar_incidence=sol_inc,
            is_night_pass=is_night,
            scale_strategy=scale_strat,
        )
        stage_timings["metadata"] = time.time() - t0

        # Stage 3: preprocessing
        t0 = time.time()
        norm_cfg = self.config.get("preprocessing", {}).get("normalization", {})
        is_float_source = np.issubdtype(source_image.array.dtype, np.floating)
        is_float_ref = np.issubdtype(reference_image.array.dtype, np.floating)
        prof_rad = self.profile.radiometry if self.profile else None
        use_norm = (
            norm_cfg.get("enabled", False)
            or is_float_source
            or is_float_ref
            or (prof_rad is not None and prof_rad.method == "percentile")
        )

        if use_norm:
            method = norm_cfg.get("method", prof_rad.method if prof_rad else ("percentile" if is_float_source else "minmax"))
            p_low = norm_cfg.get("percentile_low", prof_rad.p_low if prof_rad else 0.5)
            p_high = norm_cfg.get("percentile_high", prof_rad.p_high if prof_rad else 99.5)
            mask_neg = norm_cfg.get("mask_negatives", prof_rad.mask_negatives if prof_rad else is_float_source)
            apply_c = norm_cfg.get("apply_clahe", self.clahe_enabled)

            src_feat_img, _ = create_feature_image(
                source_image.array,
                method=method,
                p_low=p_low,
                p_high=p_high,
                mask_negatives=mask_neg,
                apply_clahe=apply_c,
                clahe_clip_limit=self.clahe_clip_limit,
                clahe_grid_size=self.clahe_grid_size,
            )
            ref_feat_img, _ = create_feature_image(
                reference_image.array,
                method=method if is_float_ref else "minmax",
                p_low=p_low,
                p_high=p_high,
                mask_negatives=False,
                apply_clahe=apply_c,
                clahe_clip_limit=self.clahe_clip_limit,
                clahe_grid_size=self.clahe_grid_size,
            )
            src_to_process = ImageData(
                array=src_feat_img[:, :, np.newaxis] if src_feat_img.ndim == 2 else src_feat_img,
                path=source_image.path,
                metadata=source_image.metadata,
            )
            ref_to_process = ImageData(
                array=ref_feat_img[:, :, np.newaxis] if ref_feat_img.ndim == 2 else ref_feat_img,
                path=reference_image.path,
                metadata=reference_image.metadata,
            )
        elif self.clahe_enabled:
            src_clahe = apply_clahe(source_image.array, clip_limit=self.clahe_clip_limit, tile_grid_size=self.clahe_grid_size)
            ref_clahe = apply_clahe(reference_image.array, clip_limit=self.clahe_clip_limit, tile_grid_size=self.clahe_grid_size)
            src_to_process = ImageData(array=src_clahe, path=source_image.path, metadata=source_image.metadata)
            ref_to_process = ImageData(array=ref_clahe, path=reference_image.path, metadata=reference_image.metadata)
        else:
            src_to_process = source_image
            ref_to_process = reference_image

        src_min = float(np.nanmin(source_image.array))
        src_max = float(np.nanmax(source_image.array))
        ref_min = float(np.nanmin(reference_image.array))
        ref_max = float(np.nanmax(reference_image.array))
        neg_count = int(np.sum(source_image.array < 0)) if is_float_source else 0
        src_prep_desc = "Percentile norm + CLAHE" if use_norm else ("CLAHE" if self.clahe_enabled else "Pass-through")
        ref_prep_desc = "MinMax norm + CLAHE" if use_norm else ("CLAHE" if self.clahe_enabled else "Pass-through")

        self.logger.log_preprocessing(
            src_prep=src_prep_desc,
            ref_prep=ref_prep_desc,
            src_minmax=(src_min, src_max),
            ref_minmax=(ref_min, ref_max),
            is_float_radiance=is_float_source,
            negatives_masked=neg_count,
        )
        stage_timings["preprocessing"] = time.time() - t0

        # Stage 4: learned feature extraction (XFeat)
        t0 = time.time()
        model_error: str | None = None
        features_src = FeatureSet(np.zeros((0, 2), dtype=np.float32), method="XFeat")
        features_ref = FeatureSet(np.zeros((0, 2), dtype=np.float32), method="XFeat")

        try:
            features_src = self._extract_tiled_features(src_to_process)
            features_ref = self._extract_tiled_features(ref_to_process)
        except ModelUnavailableError as exc:
            model_error = str(exc)
            logger.warning("V2 Learned Model Unavailable: %s", model_error)

        t_feat = time.time() - t0
        stage_timings["feature_extraction"] = t_feat
        self.logger.stage("learned feature extraction (XFeat)")
        self.logger.info("Extractor", f"XFeat ({self.feature_extractor.device.upper()})")
        if model_error:
            self.logger.warning(f"Model Unavailable: {model_error}")
        else:
            self.logger.info(
                "Keypoints Extracted",
                f"source={len(features_src.keypoints):,d} | reference={len(features_ref.keypoints):,d}",
            )
            self.logger.info("Extraction Runtime", f"{t_feat:.3f} s")

        # Stage 5: multimodal matching (FastMapGlue)
        t0 = time.time()
        raw_match_set = MatchSet(
            source_points=np.zeros((0, 2), dtype=np.float32),
            reference_points=np.zeros((0, 2), dtype=np.float32),
        )

        if not model_error:
            try:
                raw_match_set = self.matcher.match(features_src, features_ref)
            except ModelUnavailableError as exc:
                model_error = str(exc)
                logger.warning("V2 Matcher Model Unavailable: %s", model_error)

        t_match = time.time() - t0
        stage_timings["matching"] = t_match
        self.logger.stage(f"multimodal matching ({self.matcher_name})")
        self.logger.info("Matcher", self.matcher_label)
        raw_cnt = len(raw_match_set.source_points)
        raw_match_set.raw_matches = raw_cnt
        raw_match_set.selected_matches = raw_cnt
        if model_error:
            self.logger.warning(f"Matcher Unavailable: {model_error}")
        else:
            self.logger.info("Putative Matches", f"{raw_cnt:,d}")
            self.logger.info("Matching Runtime", f"{t_match:.3f} s")

        # Spatial Filtering prior to robust geometry
        match_cfg = self.config.get("matching", {})
        spatial_cfg = match_cfg.get("spatial_selection", {})
        if spatial_cfg.get("enabled", True) and raw_cnt > 0:
            src_shape = (source_image.height, source_image.width)
            match_set = select_spatial_matches(
                match_set=raw_match_set,
                image_shape=src_shape,
                grid_rows=spatial_cfg.get("grid_rows", 8),
                grid_cols=spatial_cfg.get("grid_cols", 8),
                top_k=spatial_cfg.get("top_k", 10),
            )
        else:
            match_set = raw_match_set

        selected_cnt = len(match_set.source_points)
        match_set.raw_matches = raw_cnt
        match_set.selected_matches = selected_cnt

        if spatial_cfg.get("enabled", True) and raw_cnt > selected_cnt:
            self.logger.info("Spatial Filter", f"{raw_cnt:,d} -> {selected_cnt:,d} (spatial grid selection)")
            self.logger.info("Filtered Pool", f"{selected_cnt:,d} correspondences passed to MAGSAC++")

        # Stage 6: robust geometry estimation (MAGSAC++ / block geometry)
        t0 = time.time()
        geo_cfg = self.config.get("geometry", {}) or {}
        magsac_cfg = geo_cfg.get("magsac", {}) or {}
        ref_shape = (reference_image.height, reference_image.width)
        default_model = self.profile.geometry.primary_model if self.profile else "homography"
        if "block" in default_model.lower():
            default_model = "block_affine" if "affine" in default_model.lower() else "block_homography"
        elif "affine" in default_model.lower():
            default_model = "affine"
        elif "homography" in default_model.lower():
            default_model = "homography"

        cfg_model = geo_cfg.get("model_type", "auto") or "auto"
        model_type = default_model if str(cfg_model).lower() == "auto" else str(cfg_model)
        reproj_thresh = float(
            magsac_cfg.get(
                "reproj_threshold",
                geo_cfg.get(
                    "reproj_threshold",
                    self.profile.geometry.reproj_threshold if self.profile else 3.0,
                ),
            )
        )
        max_iters = int(magsac_cfg.get("max_iters", 2000))
        confidence = float(magsac_cfg.get("confidence", 0.99))

        src_domain_sz = (source_image.width, source_image.height)
        ref_domain_sz = (reference_image.width, reference_image.height)
        magsac_params = {
            "estimator": "MAGSAC++",
            "method": "cv2.USAC_MAGSAC",
            "reproj_threshold": reproj_thresh,
            "max_iters": max_iters,
            "confidence": confidence,
        }

        if model_type.lower() in ("block_affine", "block_homography"):
            local_model = "affine" if "affine" in model_type.lower() else "homography"
            prof_geo = self.profile.geometry if self.profile else None
            block_cfg = geo_cfg.get("block", {}) or {}
            default_block_len = getattr(prof_geo, "block_length_px", 1500)
            default_block_ov = getattr(prof_geo, "block_overlap_px", 300)
            block_len = int(
                block_cfg.get(
                    "length",
                    geo_cfg.get(
                        "block_length",
                        geo_cfg.get("block_length_px", default_block_len),
                    ),
                )
            )
            block_ov = int(
                block_cfg.get(
                    "overlap",
                    geo_cfg.get(
                        "block_overlap",
                        geo_cfg.get("block_overlap_px", default_block_ov),
                    ),
                )
            )
            block_model = estimate_block_geometry(
                match_set=match_set,
                block_length=block_len,
                block_overlap=block_ov,
                local_model=local_model,
                reproj_threshold=reproj_thresh,
                max_iters=max_iters,
                random_seed=self.random_seed,
                domain_size=src_domain_sz,
                ref_size=ref_domain_sz,
                estimator="magsac",
                confidence=confidence,
            )

            # Fit a composite global matrix on the union of block inliers for
            # downstream warping / evaluation compatibility.
            comp_H = np.eye(3, dtype=np.float32)
            inl_idx = np.where(block_model.inlier_mask)[0]
            min_pts = 4 if local_model == "homography" else 3
            if len(inl_idx) >= min_pts:
                inl_src = match_set.source_points[block_model.inlier_mask].astype(np.float64)
                inl_dst = match_set.reference_points[block_model.inlier_mask].astype(np.float64)
                cand_H = None
                try:
                    if local_model == "homography":
                        cand_H, _ = cv2.findHomography(
                            inl_src, inl_dst, cv2.RANSAC, reproj_thresh
                        )
                    else:
                        design = np.column_stack(
                            [inl_src, np.ones(len(inl_src), dtype=np.float64)]
                        )
                        coeffs, _, rank, _ = np.linalg.lstsq(design, inl_dst, rcond=None)
                        if rank >= 3:
                            cand_H = np.vstack([coeffs.T, [0.0, 0.0, 1.0]])
                except (cv2.error, np.linalg.LinAlgError):
                    cand_H = None
                if (
                    cand_H is not None
                    and np.all(np.isfinite(cand_H))
                    and is_valid_homography(
                        cand_H, domain_size=src_domain_sz, ref_size=ref_domain_sz
                    )
                ):
                    comp_H = cand_H.astype(np.float32)

            geom_params = {
                **magsac_params,
                "model_type": model_type,
                "block_length": block_len,
                "block_overlap": block_ov,
                "local_model": local_model,
                "valid_block_count": int(
                    sum(1 for b in getattr(block_model, "blocks", []) if getattr(b, "is_valid", False))
                ),
            }
            geometric_model = GeometricModel(
                transform_matrix=comp_H,
                model_type=model_type,
                inlier_mask=block_model.inlier_mask,
                reprojection_errors=block_model.reprojection_errors,
                estimator_name="MAGSAC++",
                estimator_params=geom_params,
                requested_model=model_type,
                selected_model=model_type,
                fallback_reason=None,
            )
            geometric_model.block_model = block_model
        else:
            geometric_model = estimate_geometric_model_magsac(
                match_set=match_set,
                model_type=model_type,
                reproj_threshold=reproj_thresh,
                max_iters=max_iters,
                confidence=confidence,
                random_seed=self.random_seed,
                domain_size=src_domain_sz,
                ref_size=ref_domain_sz,
            )
            geometric_model.model_type = geometric_model.selected_model or model_type
        match_set.inlier_mask = geometric_model.inlier_mask
        t_geo = time.time() - t0
        stage_timings["geometry"] = t_geo

        inl_count = int(np.sum(geometric_model.inlier_mask)) if geometric_model.inlier_mask is not None else 0
        inl_ratio = float(inl_count / max(1, selected_cnt))

        self.logger.stage("robust geometric estimation")
        self.logger.info(
            "Estimator",
            f"{geometric_model.estimator_name or 'MAGSAC++'} ({geometric_model.model_type})",
        )
        self.logger.info("Parameters", f"thresh={reproj_thresh:.1f}px, conf={confidence:.2f}, iters={max_iters}")
        if geometric_model.fallback_reason:
            self.logger.warning(
                f"Model Fallback: {geometric_model.requested_model} -> {geometric_model.selected_model} ({geometric_model.fallback_reason})"
            )
        val_str = f"{inl_count:,d} / {selected_cnt:,d} ({inl_ratio * 100.0:.1f}%) [raw={raw_cnt:,d}]"
        if inl_count >= 12:
            self.logger.success(f"MAGSAC++ consensus verified: inliers={val_str}")
        elif inl_count >= 4:
            self.logger.warning(f"MAGSAC++ weak consensus: inliers={val_str}")
        else:
            self.logger.error(f"MAGSAC++ underconstrained: inliers={val_str}")

        # Stage 6b: optional sub-pixel refinement on inlier correspondences.
        t0 = time.time()
        subpix_cfg = geo_cfg.get("subpixel_refinement", {}) or {}
        profile_subpix = (
            bool(getattr(self.profile, "subpixel_refinement_enabled", False))
            if self.profile is not None
            else False
        )
        subpix_enabled = bool(subpix_cfg.get("enabled", profile_subpix))
        pre_refinement_rmse: float | None = None
        post_refinement_rmse: float | None = None
        if inl_count > 0 and geometric_model.reprojection_errors is not None:
            pre_errs = np.asarray(
                geometric_model.reprojection_errors, dtype=np.float64
            )[np.asarray(geometric_model.inlier_mask, dtype=bool)]
            pre_errs = pre_errs[np.isfinite(pre_errs)]
            if len(pre_errs) > 0:
                pre_refinement_rmse = float(np.sqrt(np.mean(pre_errs**2)))

        if subpix_enabled and inl_count > 0:
            win_val = subpix_cfg.get("win_size", 5)
            win_size = (
                (int(win_val), int(win_val))
                if isinstance(win_val, int)
                else tuple(int(v) for v in win_val)
            )
            zz_val = subpix_cfg.get("zero_zone", -1)
            zero_zone = (
                (int(zz_val), int(zz_val))
                if isinstance(zz_val, int)
                else tuple(int(v) for v in zz_val)
            )
            max_disp = float(subpix_cfg.get("max_displacement_px", 2.0))
            inlier_mask_bool = np.asarray(geometric_model.inlier_mask, dtype=bool)
            refined_src = refine_subpixel(
                image_array=src_to_process.array,
                keypoints_xy=match_set.source_points[inlier_mask_bool],
                win_size=win_size,
                zero_zone=zero_zone,
                max_displacement_px=max_disp,
            )
            refined_ref = refine_subpixel(
                image_array=ref_to_process.array,
                keypoints_xy=match_set.reference_points[inlier_mask_bool],
                win_size=win_size,
                zero_zone=zero_zone,
                max_displacement_px=max_disp,
            )
            match_set.source_points[inlier_mask_bool] = refined_src
            match_set.reference_points[inlier_mask_bool] = refined_ref

            block_model_obj = getattr(geometric_model, "block_model", None)
            if block_model_obj is not None:
                projected = project_points_block_geometry(
                    match_set.source_points, block_model_obj
                )
                all_errors = np.linalg.norm(
                    projected.astype(np.float64)
                    - match_set.reference_points.astype(np.float64),
                    axis=1,
                ).astype(np.float32)
                geometric_model.reprojection_errors = all_errors
            else:
                model_for_refit = geometric_model.model_type
                refit_H = None
                min_refit_pts = 4 if model_for_refit == "homography" else 3
                if len(refined_src) >= min_refit_pts:
                    try:
                        if model_for_refit == "homography":
                            cand, _ = cv2.findHomography(
                                refined_src.astype(np.float64),
                                refined_ref.astype(np.float64),
                                method=0,
                            )
                            refit_H = cand
                        else:
                            design = np.column_stack(
                                [
                                    refined_src.astype(np.float64),
                                    np.ones(len(refined_src), dtype=np.float64),
                                ]
                            )
                            coeffs, _, rank, _ = np.linalg.lstsq(
                                design, refined_ref.astype(np.float64), rcond=None
                            )
                            if rank >= 3:
                                refit_H = np.vstack([coeffs.T, [0.0, 0.0, 1.0]])
                    except (cv2.error, np.linalg.LinAlgError):
                        refit_H = None
                if (
                    refit_H is not None
                    and np.all(np.isfinite(refit_H))
                    and is_valid_homography(
                        refit_H, domain_size=src_domain_sz, ref_size=ref_domain_sz
                    )
                ):
                    geometric_model.transform_matrix = np.asarray(
                        refit_H, dtype=np.float32
                    )
                all_errors = compute_reprojection_errors(
                    match_set.source_points,
                    match_set.reference_points,
                    geometric_model.transform_matrix,
                )
                geometric_model.reprojection_errors = np.asarray(
                    all_errors, dtype=np.float32
                )

            post_mask = np.asarray(geometric_model.inlier_mask, dtype=bool)
            post_errs = np.asarray(
                geometric_model.reprojection_errors, dtype=np.float64
            )[post_mask]
            post_errs = post_errs[np.isfinite(post_errs)]
            if len(post_errs) > 0:
                post_refinement_rmse = float(np.sqrt(np.mean(post_errs**2)))
        stage_timings["subpixel_refinement"] = time.time() - t0
        self.logger.stage("sub-pixel refinement")
        if subpix_enabled and inl_count > 0:
            self.logger.info(
                "Refinement",
                f"pre_rmse={pre_refinement_rmse if pre_refinement_rmse is not None else 'N/A'}, "
                f"post_rmse={post_refinement_rmse if post_refinement_rmse is not None else 'N/A'}",
            )
        else:
            self.logger.info("Refinement", "disabled")

        # Stage 7: Crater Detection & CNSFM Structural Verification
        t0 = time.time()
        craters_src: list[CraterDetection] | None = None
        craters_ref: list[CraterDetection] | None = None

        if self.crater_verification_enabled:
            try:
                craters_src = self.crater_detector.detect(src_to_process)
                craters_ref = self.crater_detector.detect(ref_to_process)
            except CraterDetectorUnavailableError as exc:
                logger.info("Crater detector unavailable: %s", exc)
                craters_src = None
                craters_ref = None

        active_det_name = getattr(self.crater_detector, "active_detector_name", "radial_gradient")
        det_avail = (
            self.crater_verification_enabled
            and craters_src is not None
            and craters_ref is not None
            and self.crater_detector is not None
            and getattr(self.crater_detector, "is_available", False)
        )
        if not det_avail:
            active_det_name = "unavailable"

        cnsfm_res = verify_crater_structure(
            craters_src=craters_src,
            craters_ref=craters_ref,
            transform_matrix=geometric_model.transform_matrix,
            config=self.cnsfm_config,
            detector_method=active_det_name,
            detector_available=det_avail,
            source_gsd_m=src_gsd,
            reference_gsd_m=ref_gsd,
        )
        t_crater = time.time() - t0
        stage_timings["crater_verification"] = t_crater

        self.logger.stage("crater structural verification (CNSFM)")
        self.logger.info("Detector Method", active_det_name)
        self.logger.info("Crater Verification Status", cnsfm_res.status.upper())
        if cnsfm_res.status == "reinforced":
            self.logger.success(cnsfm_res.reason)
        elif cnsfm_res.status == "rejected":
            self.logger.error(cnsfm_res.reason)
        else:
            self.logger.info("Crater Note", cnsfm_res.reason or "Crater verification inactive/unavailable")

        # Stage 8: Warping
        registered_img = warp_image(
            image_array=source_image.array,
            geometric_model=geometric_model,
            output_shape=ref_shape,
        )

        reg_result = RegistrationResult(
            registered_image=registered_img,
            geometric_model=geometric_model,
            match_set=match_set,
            pipeline_version="v2",
        )

        # Stage 9: Evaluation & Multi-criteria Quality Gate
        elapsed_time = time.time() - start_time
        eval_cfg = self.config.get("evaluation", {})
        ref_gsd_val = getattr(ref_meta, "resolution_m_per_px", None) or self.config.get("reference_gsd_m")
        if ref_gsd_val is None and self.profile:
            ref_gsd_val = self.profile.approx_reference_gsd_m

        eval_result = evaluate_registration(
            match_set=match_set,
            geometric_model=geometric_model,
            reference_shape=ref_shape,
            grid_rows=eval_cfg.get("grid_rows", 4),
            grid_cols=eval_cfg.get("grid_cols", 4),
            processing_time_seconds=elapsed_time,
            random_seed=self.random_seed,
            pre_refinement_rmse_pixels=pre_refinement_rmse,
            post_refinement_rmse_pixels=post_refinement_rmse,
            reference_gsd_m=ref_gsd_val,
            raw_matches=raw_cnt,
            selected_matches=selected_cnt,
            source_shape=(source_image.height, source_image.width),
        )

        # Determine Multi-Factor Quality State
        quality_state = "SUCCESS"
        quality_flags: list[str] = []

        if is_night or (sun_el is not None and sun_el < 0.0):
            quality_state = "ILLUMINATION_FAILURE"
            quality_flags.append("INSUFFICIENT_ILLUMINATION")
        elif model_error is not None:
            quality_state = "MODEL_UNAVAILABLE"
            quality_flags.append(f"DEPENDENCY_UNAVAILABLE: {model_error}")
        elif inl_count < 4 or eval_result.is_degenerate:
            quality_state = "GEOMETRY_FAILURE"
            quality_flags.append("DEGENERATE_GEOMETRY")
        elif eval_result.coverage < 15.0:
            quality_state = "INSUFFICIENT_COVERAGE"
            quality_flags.append("SPATIALLY_CLUSTERED_INLIERS")
        elif inl_count < 12 or inl_ratio < 0.15:
            quality_state = "WEAK_CONSENSUS"
            quality_flags.append("WEAK_INLIER_CONSENSUS")

        block_model_obj = getattr(geometric_model, "block_model", None)
        if block_model_obj is not None:
            for warn_msg in getattr(block_model_obj, "continuity_warnings", []) or []:
                if warn_msg not in quality_flags:
                    quality_flags.append(str(warn_msg))
            if not getattr(block_model_obj, "is_continuous", True):
                if quality_state == "SUCCESS":
                    quality_state = "WEAK_CONSENSUS"
                if "BLOCK_GEOMETRY_DISCONTINUOUS" not in quality_flags:
                    quality_flags.append("BLOCK_GEOMETRY_DISCONTINUOUS")

        if self.matcher_name == "FastMapGlue":
            if "CUSTOM_MATCHER_UNVERIFIED_PROVENANCE" not in quality_flags:
                quality_flags.append("CUSTOM_MATCHER_UNVERIFIED_PROVENANCE")

        if cnsfm_res.status == "rejected":
            quality_flags.append("CRATER_STRUCTURAL_MISMATCH")
            if quality_state == "SUCCESS":
                quality_state = "SUCCESS_WITH_CNSFM_WARNING"
                self.logger.warning("Crater verification contradiction (Advisory policy):")
                self.logger.info("  GLOBAL GEOMETRY", "ACCEPTED (MAGSAC++ consensus verified)")
                self.logger.info("  CRATER STRUCTURE", "REJECTED (alternative crater consensus detected)")
                self.logger.info("  OVERALL QUALITY STATE", "SUCCESS_WITH_CNSFM_WARNING")
        elif cnsfm_res.status == "reinforced":
            self.logger.info("  GLOBAL GEOMETRY", "ACCEPTED")
            self.logger.info("  CRATER STRUCTURE", "REINFORCED")
            self.logger.info("  OVERALL QUALITY STATE", "SUCCESS")
        elif cnsfm_res.status == "insufficient_crater_evidence":
            # Insufficient crater evidence to reinforce or reject; retain verified global consensus
            pass

        eval_result.pipeline_version = "v2"
        eval_result.robust_estimator = geometric_model.estimator_name or "MAGSAC++"
        eval_result.estimator_params = geometric_model.estimator_params
        eval_result.quality_state = quality_state
        eval_result.requested_model = geometric_model.requested_model
        eval_result.selected_model = geometric_model.selected_model
        eval_result.fallback_reason = geometric_model.fallback_reason
        eval_result.source_gsd_m = src_gsd
        eval_result.source_gsd_provenance = src_prov
        eval_result.reference_gsd_provenance = ref_prov
        eval_result.crater_verification = {
            "status": cnsfm_res.status,
            "craters_src": cnsfm_res.craters_src_count,
            "craters_ref": cnsfm_res.craters_ref_count,
            "cnsf_candidates": cnsfm_res.candidate_matches_count,
            "cnsf_verified": cnsfm_res.structurally_verified_count,
            "crater_rmse_px": cnsfm_res.crater_rmse,
            "detector_method": cnsfm_res.detector_method,
            "detector_available": cnsfm_res.detector_available,
            "reason": cnsfm_res.reason,
            "expected_scale": cnsfm_res.parameters.get("expected_scale")
            if cnsfm_res.parameters
            else None,
            "ratio_threshold": cnsfm_res.parameters.get("ratio_threshold")
            if cnsfm_res.parameters
            else None,
        }
        eval_result.stage_timings = stage_timings
        eval_result.quality_flags = quality_flags
        eval_result.feature_method = "XFeat-Tiled" if self.tiling_enabled else "XFeat"
        eval_result.matcher_method = self.matcher_name
        eval_result.scale_strategy = scale_strat

        # Stage 10: Final logging
        self.logger.log_evaluation(
            rmse_px=eval_result.rmse_pixels,
            rmse_m=eval_result.rmse_meters,
            median_px=eval_result.median_error_pixels,
            median_m=eval_result.median_error_meters,
            p90_px=eval_result.p90_error_pixels,
            coverage_pct=eval_result.coverage,
            elapsed_sec=elapsed_time,
            reference_gsd_m=ref_gsd_val,
            p90_m=eval_result.p90_error_meters,
        )

        status_tag = (
            "SUCCESS"
            if quality_state == "SUCCESS"
            else (
                "SUCCESS_WITH_CNSFM_WARNING"
                if quality_state == "SUCCESS_WITH_CNSFM_WARNING"
                else ("WARNING" if quality_state == "WEAK_CONSENSUS" else quality_state)
            )
        )
        self.logger.log_final_result(
            status=status_tag,
            inliers=eval_result.inlier_matches,
            rmse_px=eval_result.rmse_pixels,
            rmse_m=eval_result.rmse_meters,
            coverage_pct=eval_result.coverage,
            model_type=geometric_model.model_type,
            reference_gsd_m=ref_gsd_val,
        )

        return reg_result, eval_result
