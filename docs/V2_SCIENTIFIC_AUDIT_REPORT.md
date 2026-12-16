# CHANDRAMAP V2.0 — Scientific Audit & Integration Report
**ISRO Problem Statement 26166 — Smart India Hackathon (SIH 2026)**
**Audit Date**: December 17, 2026  
**Execution Environment**: Python 3.14.0, PyTorch `2.16.0+cpu`, TorchVision `0.29.2+cpu`, OpenCV `5.1.0` (`cv2.USAC_MAGSAC`)

---

## A. Architecture Actually Implemented

The CHANDRAMAP V2 registration engine implements a modular, learned-feature correspondence pipeline with strict separation from the V1 classical baseline. The active execution graph comprises:

```
[Source & Ref Lunar Rasters]
       │
       ▼
[Stage 1-2: Ingestion & Radiometry]
  - Native GSD & metadata extraction (ISAC/PDS4 XML, GeoTIFF, LROC catalog)
  - Multimodal percentile contrast normalization & CLAHE
       │
       ▼
[Stage 3: Learned Local Feature Extraction (XFeat)]
  - Architecture: Accelerated Features (CVPR 2024, Potje et al.)
  - Outputs: 64-D L2-normalized descriptors + subpixel keypoint coordinates
  - Coordinate mapping: per-axis scale restoration and boundary clamping
  - Optional tiled extraction with spatial-hash overlap deduplication
       │
       ▼
[Stage 4: Keypoint Matching]
  - Default: robust descriptor matching on XFeat descriptors (L2 norm,
    Lowe ratio test + optional reciprocal cross-check) via DescriptorMatcher
  - Opt-in: FastMapGlue custom attention matcher (matching.method: "mapglue")
    with positional encoding, self/cross attention, and configurable mutual
    consistency (filter_mutual). It is NOT the official MapGlue checkpoint.
       │
       ▼
[Stage 5: Spatial Grid Selection & Outlier Thinning]
  - Uniform cell distribution to prevent clustering over high-contrast rims
       │
       ▼
[Stage 6: Robust Geometric Estimation (USAC_MAGSAC++)]
  - Estimator: `cv2.USAC_MAGSAC`
  - Sensor-adaptive policy: framing cameras route to homography; pushbroom
    line-scanners route to affine or block_affine/block_homography
  - Block geometry uses MAGSAC++ per block with deterministic seeds, union
    inlier/error consistency, overlap projection continuity checks, and
    `BLOCK_GEOMETRY_DISCONTINUOUS` telemetry when blocks disagree
  - Degeneracy controls: collinearity rejection, domain/reference canvas
    validation, minimum inlier thresholds (N >= 4 affine, N >= 5 homography)
       │
       ▼
[Stage 6b: Optional Sub-Pixel Refinement]
  - Boundary-safe keypoint refinement with max-displacement guard
  - Inlier refit (homography/affine) or block reprojection recompute
  - Pre/post refinement RMSE recorded in evaluation metrics
       │
       ▼
[Stage 7: GSD-Aware Crater Neighborhood Structural Verification (CNSFM)]
  - Detector: RadialGradientCraterDetector structural fallback when YOLOv9
    weights are unavailable
  - Expected pixel-scale ratio normalized by source/reference GSD
  - Mutual best-match + ratio filtering across CNSF candidates
  - Non-vacuous local affine consistency (>= 4 correspondences, deterministic
    NumPy least squares, >= 75% inliers within epsilon)
  - Deterministic global 1:1 correspondence deduplication without mutating
    caller-owned crater objects
       │
       ▼
[Stage 8: Multi-Criteria Quality Gate & Telemetry Serialization]
  - Discrete states: `SUCCESS`, `WEAK_CONSENSUS`, `INSUFFICIENT_COVERAGE`,
    `GEOMETRY_FAILURE`, `MODEL_UNAVAILABLE`, `ILLUMINATION_FAILURE`
  - Crater advisory warning state: `SUCCESS_WITH_CNSFM_WARNING`
  - Minimal-fit and degenerate-geometry rejection from SUCCESS
```

---

## B. Model & Checkpoint Provenance Status

| Component | Asset File | Provenance Classification | Verification |
| :--- | :--- | :--- | :--- |
| **XFeat** | `models/xfeat/xfeat.pt` | **Official CVPR 2024 Pretrained Weights** (Verlab / Potje et al.) | Strict state-key verification; loaded with `weights_only=True` |
| **FastMapGlue (opt-in)** | `models/mapglue/fastmapglue.pt` | **CUSTOM ATTENTION MATCHER** (CUSTOM MODEL / TRAINING PROVENANCE NOT ESTABLISHED) | Strict 14-key checkpoint load; opt-in only |
| **Crater Detector (YOLOv9)** | `models/crater/crater_yolov9.pt` | **Unavailable** (structural `RadialGradientCraterDetector` fallback active) | Graceful degradation; no fake weights |

> [!IMPORTANT]
> FastMapGlue is not the default matcher and its weights are an internal prototype, not the published MapGlue model. Selecting `matching.method: "mapglue"` records `CUSTOM_MATCHER_UNVERIFIED_PROVENANCE` in quality telemetry. The default V2 matcher requires no additional learned checkpoint beyond XFeat.

---

## C. Exact Configuration Used

Configurations are frozen under `configs/v2.yaml` and sensor profiles in `src/lunar_correspondence/profiles/sensor_profile.py`:

```yaml
feature_extraction:
  method: "xfeat"
  xfeat:
    top_k: 4096
    detection_threshold: 0.05
    device: "cpu"
    weights_path: "models/xfeat/xfeat.pt"

matching:
  method: "descriptor"
  descriptor:
    norm_type: "L2"
    ratio_test_threshold: 0.75
    cross_check: true
  mapglue:
    match_threshold: 0.1
    filter_mutual: true
    device: "cpu"
    weights_path: "models/mapglue/fastmapglue.pt"
  spatial_selection:
    enabled: true
    grid_rows: 8
    grid_cols: 8
    top_k: 10

geometry:
  model_type: "auto"
  estimator: "magsac"
  magsac:
    reproj_threshold: 3.0
    max_iters: 2000
    confidence: 0.99

crater:
  enabled: true
  cnsfm:
    k: 15
    eta_deg: 25.0
    epsilon_px: 5.0
    xi_min: 3
    ratio_threshold: 0.90
    rho_scale: 3.0
    reproj_threshold: 4.0
    max_structural_dist: 0.60

processing:
  max_dimension: 4096
```

---

## D. Test Results

All repository tests pass:

- **Full Suite**: `179 passed, 1 skipped, 10 warnings` in ~59s (the skip is intentional when optional gigabyte rasters are absent; remaining warnings are rasterio `NotGeoreferencedWarning` on synthetic test fixtures).
- **V2 Core Pipeline & Hardening**: `44 passed` (`tests/test_v2_pipeline.py`).
- **Remediation Regression Suite**: `22 passed` (`tests/test_remediation_regressions.py`).

Key behaviors covered by regression tests:
- Namespace-agnostic ISAC/PDS4 XML parsing, corner aliases, exact companion XML association, explicit-GSD sun metadata retention.
- Configurable SIH discovery, latitude-aware geographic GSD conversion, separate source/reference windowed reads with nodata masks.
- Polygon footprint IoU/overlap fractions and explicit `unavailable` provenance when footprints are missing.
- GSD-normalized CNSF scale matching, non-vacuous local affine consistency, mutual/ratio filtering, non-mutating crater verification, and deterministic global 1:1 deduplication.
- V2 default descriptor matcher vs. explicit FastMapGlue opt-in telemetry (`CUSTOM_MATCHER_UNVERIFIED_PROVENANCE`), block MAGSAC++ routing, subpixel refinement, and truthful export provenance (no fabricated timestamps/IoU/resolution gaps).
- Geometry and metric hardening: dtype-range clipping and uint16 warp preservation, projective denominator rejection, 3-point MAGSAC++ homography-to-affine fallback, deterministic NumPy least-squares affine refit, boundary-safe/NaN-safe subpixel refinement, deterministic block union/continuity checks, spatial-hash dedupe and NaN-safe residuals, metadata XML override, and benchmark failure-fallback/deepcopy/label integrity.

---

## E. V1 vs V2 Benchmark Table

Executed with the fixed `scripts/benchmark_v1_vs_v2.py` against all six official ISRO pairs plus the TMC-2/LROC validation pair. Fresh output is stored in `results/benchmark_v1_vs_v2.{csv,md}`:

| pair_id | version | sensor | dimensions_src_ref | actual_detector | feature_method | matcher_method | raw_matches | selected_matches | inliers | inlier_ratio | model_type | spatial_coverage | rmse_px | median_error_px | crater_counts | cnsf_counts | crater_verification_state | final_quality_state | total_runtime_s | model_checkpoint_status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| IIRS_EQ | V1 Baseline | IIRS | 7783x250 / 7681x960 | SIFT | SIFT | DescriptorMatcher | 357 | 141 | 30 | 21.3% | affine | 6.2% | 0.390 | 0.260 | N/A | N/A | N/A | SUCCESS | 0.40s | CLASSICAL (None Needed) |
| IIRS_EQ | V2 Enhanced | IIRS | 7783x250 / 7681x960 | XFeat (crater: radial_gradient) | XFeat | DescriptorMatcher | 2 | 2 | 0 | 0.0% | block_affine | 0.0% | N/A | N/A | src=0, ref=33 | cand=0, ver=0 | insufficient_crater_evidence | GEOMETRY_FAILURE | 1.81s | XFeat CVPR24 verified + DescriptorMatcher (no additional learned checkpoint required) |
| IIRS_SP | V1 Baseline | IIRS | 4851x104 / 3874x3175 | SIFT | SIFT | DescriptorMatcher | 54 | 54 | 3 | 5.6% | affine | 18.8% | 0.000 | 0.000 | N/A | N/A | N/A | GEOMETRY_FAILURE | 1.95s | CLASSICAL (None Needed) |
| IIRS_SP | V2 Enhanced | IIRS | 4851x104 / 3874x3175 | XFeat (crater: radial_gradient) | XFeat | DescriptorMatcher | 1 | 1 | 0 | 0.0% | block_affine | 0.0% | N/A | N/A | src=0, ref=70 | cand=0, ver=0 | insufficient_crater_evidence | GEOMETRY_FAILURE | 2.58s | XFeat CVPR24 verified + DescriptorMatcher (no additional learned checkpoint required) |
| OHRC_23596 | V1 Baseline | OHRC | 4872x624 / 4232x5916 | SIFT | SIFT | DescriptorMatcher | 38 | 38 | 4 | 10.5% | affine | 12.5% | 0.572 | 0.408 | N/A | N/A | N/A | WEAK_CONSENSUS | 1.52s | CLASSICAL (None Needed) |
| OHRC_23596 | V2 Enhanced | OHRC | 4872x624 / 4232x5916 | XFeat (crater: radial_gradient) | XFeat | DescriptorMatcher | 0 | 0 | 0 | 0.0% | homography | 0.0% | N/A | N/A | src=25, ref=85 | cand=0, ver=0 | insufficient_crater_evidence | GEOMETRY_FAILURE | 3.03s | XFeat CVPR24 verified + DescriptorMatcher (no additional learned checkpoint required) |
| OHRC_24365 | V1 Baseline | OHRC | 5059x648 / 6279x2593 | SIFT | SIFT | DescriptorMatcher | 78 | 78 | 3 | 3.8% | affine | 12.5% | 0.000 | 0.000 | N/A | N/A | N/A | GEOMETRY_FAILURE | 0.87s | CLASSICAL (None Needed) |
| OHRC_24365 | V2 Enhanced | OHRC | 5059x648 / 6279x2593 | XFeat (crater: radial_gradient) | XFeat | DescriptorMatcher | 2 | 2 | 0 | 0.0% | homography | 0.0% | N/A | N/A | src=53, ref=75 | cand=0, ver=0 | insufficient_crater_evidence | GEOMETRY_FAILURE | 1.85s | XFeat CVPR24 verified + DescriptorMatcher (no additional learned checkpoint required) |
| OHRC_24705 | V1 Baseline | OHRC | 5054x600 / 6316x2416 | SIFT | SIFT | DescriptorMatcher | 79 | 78 | 6 | 7.7% | affine | 18.8% | 1.032 | 0.545 | N/A | N/A | N/A | WEAK_CONSENSUS | 0.68s | CLASSICAL (None Needed) |
| OHRC_24705 | V2 Enhanced | OHRC | 5054x600 / 6316x2416 | XFeat (crater: radial_gradient) | XFeat | DescriptorMatcher | 2 | 2 | 0 | 0.0% | homography | 0.0% | N/A | N/A | src=25, ref=73 | cand=1, ver=0 | insufficient_crater_evidence | GEOMETRY_FAILURE | 1.99s | XFeat CVPR24 verified + DescriptorMatcher (no additional learned checkpoint required) |
| OHRC_27367 | V1 Baseline | OHRC | 4649x552 / 6322x3164 | SIFT | SIFT | DescriptorMatcher | 46 | 46 | 3 | 6.5% | affine | 18.8% | 0.000 | 0.000 | N/A | N/A | N/A | GEOMETRY_FAILURE | 1.32s | CLASSICAL (None Needed) |
| OHRC_27367 | V2 Enhanced | OHRC | 4649x552 / 6322x3164 | XFeat (crater: radial_gradient) | XFeat | DescriptorMatcher | 3 | 3 | 3 | 100.0% | affine | 18.8% | 0.495 | 0.000 | src=20, ref=94 | cand=1, ver=0 | insufficient_crater_evidence | ILLUMINATION_FAILURE | 2.79s | XFeat CVPR24 verified + DescriptorMatcher (no additional learned checkpoint required) |
| TMC2_LROC | V1 Baseline | TMC-2 | 512x512 / 512x512 | SIFT | SIFT | DescriptorMatcher | 1219 | 395 | 373 | 94.4% | homography | 81.2% | 0.565 | 0.386 | N/A | N/A | N/A | SUCCESS | 0.18s | CLASSICAL (None Needed) |
| TMC2_LROC | V2 Enhanced | TMC-2 | 512x512 / 512x512 | XFeat (crater: radial_gradient) | XFeat | DescriptorMatcher | 761 | 333 | 327 | 98.2% | homography | 75.0% | 0.816 | 0.082 | src=14, ref=16 | cand=0, ver=0 | insufficient_crater_evidence | SUCCESS | 2.68s | XFeat CVPR24 verified + DescriptorMatcher (no additional learned checkpoint required) |

---

## F. Official Six-Pair Analysis

1. **Extreme Aspect Ratios & Pushbroom Distortion**: Official IIRS/OHRC strips have aspect ratios exceeding 30:1. IIRS is a line-scanner pushbroom sensor, so perspective distortion varies along-track.
2. **Descriptor Matcher vs. Custom Attention Matcher**: With the default descriptor matcher (Lowe ratio + reciprocal cross-check), the official 5m OHRC and IIRS strips yield 0–3 raw matches and fail the geometry gate (`GEOMETRY_FAILURE`, plus `ILLUMINATION_FAILURE` where the solar elevation gate rejects a pair). The previous custom FastMapGlue benchmark produced more matches but still only 3 consensus inliers on those strips.
3. **Scientific Significance of `GEOMETRY_FAILURE`**: A 3-point affine fit yields an exact zero-residual solution; V2's quality gate rejects such underconstrained fits rather than reporting misleading "perfect" registration.
4. **V1 Baseline Behavior**: V1 SIFT baseline achieves 30 inliers on `IIRS_EQ` (21.3% inlier ratio, 6.2% coverage) and 3–6 inliers on the other official strips, classified as `GEOMETRY_FAILURE` or `WEAK_CONSENSUS`; only `IIRS_EQ` and `TMC2_LROC` meet the V1 SUCCESS threshold.

---

## G. TMC-2 Descriptive Evaluation Results

The Chandrayaan-2 TMC-2 Nadir crop registered against NASA LROC NAC (`TMC2_LROC`) provides descriptive comparison metrics between V1 and V2:
- **Raw Match Count (`raw_matches`)**: 1,219 (V1 SIFT) vs **761 (V2 XFeat + DescriptorMatcher)**.
- **Post-Selection Match Count (`selected_matches`)**: 395 (V1) vs **333 (V2)**.
- **Inlier Count (`inliers`)**: 373 (V1) vs **327 (V2)** (accepted by robust consensus estimator).
- **Inlier Ratio**: **98.2%** (327 / 333 selected matches) under MAGSAC++ for V2 vs 94.4% for V1.
- **Reprojection Residuals (In-Sample)**:
  - V1 Baseline: Median residual = 0.386 px, RMSE = 0.565 px (over 373 consensus inliers).
  - V2 Enhanced: Median residual = 0.082 px, RMSE = 0.816 px (over 327 consensus inliers).
  - Scope: These quantify in-sample geometric consistency over the estimated homography consensus set. They do not demonstrate absolute geodetic or subpixel cartographic accuracy in lunar coordinates.
- **Geometric Model**: 3x3 planar **homography** validated against domain/reference bounds.
- **Spatial Coverage**: **75.0%** across a 4x4 spatial grid.
- **Generalization Limitation**: V2 cannot be claimed universally superior based on this single framing pair. Independent Ground Control Point (GCP) or LOLA DEM validation is required for external accuracy claims.

---

## H. Known Failure Modes

1. **Global Monolithic Registration on Extreme Pushbroom Strips**: Registering full-length strips (>4000 px long, <300 px wide) with a single global homography/affine fails due to unmodeled attitude jitter and line-rate variance; block geometry is available for affine-family profiles but official strips still lack sufficient matched consensus in this environment.
2. **Underconstrained Minimal Point Fits**: When N=3 (affine) or N=4 (homography), the linear system has zero degrees of freedom and produces zero residual regardless of true alignment.
3. **Extreme Solar Phase Angle Divergence**: Large incidence-angle differences invert crater shadows and degrade descriptor matching unless phase-congruency or shadow masking is used.

---

## I. Scientific Limitations

1. **In-Sample Reprojection Error is NOT Absolute Geodetic Accuracy**: Reported RMSE reflects internal consistency on consensus inliers and is not selenographic ground-truth accuracy without GCP/LOLA DEM validation.
2. **FastMapGlue Weights (Opt-In)**: The weights are a custom attention matcher prototype (`CUSTOM MODEL / TRAINING PROVENANCE NOT ESTABLISHED`), not published MapGlue weights.
3. **Crater Detector Weights**: The lunar YOLOv9 model is offline in this environment; structural verification uses `RadialGradientCraterDetector` (`radial_gradient` fallback).
4. **CNSFM Advisory Structural Verification Policy**: When crater evidence contradicts the primary geometric model, the global MAGSAC++ solution is retained but quality transitions to `SUCCESS_WITH_CNSFM_WARNING`. Inconclusive crater evidence (`insufficient_crater_evidence`) retains nominal status.
5. **Missing Metadata**: When companion XML/LROC catalog/GeoTIFF georeferencing is unavailable, the app and exports report `N/A`/`Unknown`/`unavailable` rather than fabricating values.

---

## J. What Can Honestly Be Claimed in the SIH Presentation/Demo

- **Real, Verified CVPR 2024 XFeat Deep Features**: Integrated with strict coordinate reversibility and boundary-safe extraction.
- **Robust Descriptor Matching by Default**: XFeat descriptors matched with Lowe ratio + reciprocal cross-check, with FastMapGlue available only as an explicitly flagged opt-in prototype.
- **MAGSAC++ Robust Estimation**: Integrated OpenCV `USAC_MAGSAC` with sensor-adaptive routing (homography for framing cameras, affine/block geometry for pushbroom profiles) and optional subpixel refinement.
- **High-Consensus Registration on TMC-2 / LROC NAC**: 327 consensus inliers, 98.2% inlier ratio, and 0.082 px median in-sample residual under the default V2 descriptor matcher.
- **Scientifically Defensible Quality Gate**: Explicit rejection of minimal-fit/degenerate solutions, GSD-aware crater verification, and truthful provenance telemetry.
- **Preserved V1 Baseline**: Classical SIFT/RIFT baseline remains operational and backward compatible.

---

## K. What Must NOT Be Claimed

- **DO NOT claim** sub-meter geodetic accuracy on uncalibrated whole-moon coordinates (RMSE is an in-sample reprojection residual).
- **DO NOT claim** FastMapGlue is the default matcher or that it uses published official MapGlue weights.
- **DO NOT claim** that official 5m OHRC or IIRS strips achieve successful global registration with V2. The benchmark truthfully reports `GEOMETRY_FAILURE`/`ILLUMINATION_FAILURE`.
- **DO NOT claim** zero-pixel error when inliers are at minimal-fit counts (N=3 affine / N=4 homography).
- **DO NOT claim** stale benchmark numbers (e.g. 444 inliers or 84.1% inlier ratio); use the refreshed `results/benchmark_v1_vs_v2.{csv,md}` table.
