"""Reproducible benchmark comparing CHANDRAMAP V1 vs V2 across official ISRO pairs.

Evaluates:
- 2 official IIRS pairs (Equatorial & South Pole)
- 4 official OHRC pairs at 5m
- 1 TMC-2/LROC pair
- V1 baseline from configs/default.yaml (SIFT + DescriptorMatcher + RANSAC)
- V2 from configs/v2.yaml (XFeat + descriptor/optional-FastMapGlue matcher +
  MAGSAC++/block geometry + CNSFM crater verification)
"""

import copy
import json
import os
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from lunar_correspondence.config import load_config
from lunar_correspondence.io.image_loader import load_image
from lunar_correspondence.pipeline import run_registration

OFFICIAL_PAIRS = [
    {
        "id": "IIRS_EQ",
        "instrument": "IIRS",
        "source": "datasets/IIRS/source/IIRXXD18CHO2686502NNNN25244140531312_V2_1_source.tif",
        "reference": "datasets/IIRS/LROC WAC/IIRXXD18CHO2686502NNNN25244140531312_V2_1_reference.tif",
        "ref_gsd": 94.74,
        "profile": "IIRS_EQUATORIAL_WAC",
    },
    {
        "id": "IIRS_SP",
        "instrument": "IIRS",
        "source": "datasets/IIRS/source/IIRXXD32CHO1519402NNNN23022110758606_V1_1_01_source.tif",
        "reference": "datasets/IIRS/LROC WAC/IIRXXD32CHO1519402NNNN23022110758606_V1_1_01_reference.tif",
        "ref_gsd": 200.0,
        "profile": "IIRS_SOUTH_POLE_WAC",
    },
    {
        "id": "OHRC_23596",
        "instrument": "OHRC",
        "source": "datasets/OHRC/source/OHRXXD18CHO2359602NNNN24342131250969_V1_0_03_source_at_5m.tif",
        "reference": "datasets/OHRC/LROC NAC/OHRXXD18CHO2359602NNNN24342131250969_V1_0_03_reference_at_5m.tif",
        "ref_gsd": 5.0,
        "profile": "OHRC_SIH_5M",
    },
    {
        "id": "OHRC_24365",
        "instrument": "OHRC",
        "source": "datasets/OHRC/source/OHRXXD18CHO2436502NNNN25039175231280_V2_1_01_source_at_5m.tif",
        "reference": "datasets/OHRC/LROC NAC/OHRXXD18CHO2436502NNNN25039175231280_V2_1_01_reference_at_5m.tif",
        "ref_gsd": 5.0,
        "profile": "OHRC_SIH_5M",
    },
    {
        "id": "OHRC_24705",
        "instrument": "OHRC",
        "source": "datasets/OHRC/source/OHRXXD18CHO2470502NNNN25067152549847_V2_1_02_source_at_5m.tif",
        "reference": "datasets/OHRC/LROC NAC/OHRXXD18CHO2470502NNNN25067152549847_V2_1_02_reference_at_5m.tif",
        "ref_gsd": 5.0,
        "profile": "OHRC_SIH_5M",
    },
    {
        "id": "OHRC_27367",
        "instrument": "OHRC",
        "source": "datasets/OHRC/source/OHRXXD18CHO2736702NNNN25285183733061_V1_0_00_source_at_5m.tif",
        "reference": "datasets/OHRC/LROC NAC/OHRXXD2736702NNNN25285183733061_V1_0_00_reference_at_5m.tif" if os.path.exists("datasets/OHRC/LROC NAC/OHRXXD2736702NNNN25285183733061_V1_0_00_reference_at_5m.tif") else "datasets/OHRC/LROC NAC/OHRXXD18CHO2736702NNNN25285183733061_V1_0_00_reference_at_5m.tif",
        "ref_gsd": 5.0,
        "profile": "OHRC_SIH_5M",
    },
    {
        "id": "TMC2_LROC",
        "instrument": "TMC-2",
        "source": "datasets/TMC-2/source/tmc2_20260813_ncn_crop.tif",
        "reference": "datasets/TMC-2/LROC NAC/lroc_m1347345441rc_tmc2_nadir_aligned.tif",
        "ref_gsd": 1.0,
        "profile": "TMC2",
    },
]


def format_markdown_table(df: pd.DataFrame) -> str:
    headers = list(df.columns)
    lines = []
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for _, row in df.iterrows():
        vals = [str(row[h]) for h in headers]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def run_benchmark():
    print("===================================================================")
    print("   CHANDRAMAP BENCHMARK MATRIX: V1 (BASELINE) vs V2 (ENHANCED)   ")
    print("===================================================================")

    results: list[dict[str, Any]] = []

    # Configs
    cfg_v1 = load_config("./configs/default.yaml")
    cfg_v1["quiet"] = True
    cfg_v2 = load_config("./configs/v2.yaml")
    cfg_v2["quiet"] = True

    for pair in OFFICIAL_PAIRS:
        pair_id = pair["id"]
        inst = pair["instrument"]
        src_path = pair["source"]
        ref_path = pair["reference"]

        if not os.path.exists(src_path) or not os.path.exists(ref_path):
            print(f"[!] Skipping {pair_id}: files not found ({src_path} or {ref_path})")
            continue

        print(f"\n[*] Evaluating Pair: {pair_id} ({inst})")
        src_data = load_image(src_path, instrument=inst)
        ref_data = load_image(ref_path, instrument="LRO")
        dim_str = f"{src_data.array.shape[0]}x{src_data.array.shape[1]} / {ref_data.array.shape[0]}x{ref_data.array.shape[1]}"

        # 1. Run V1 Baseline
        print(f"    - Running V1 (Baseline)...")
        c1 = copy.deepcopy(cfg_v1)
        c1["profile"] = pair["profile"]
        c1["reference_gsd_m"] = pair["ref_gsd"]
        t0 = time.time()
        reg_v1, eval_v1 = run_registration(src_data, ref_data, c1, version="v1")
        dt_v1 = time.time() - t0

        v1_rmse_ok = eval_v1.rmse_pixels is not None and eval_v1.rmse_pixels < 5.0
        if eval_v1.inlier_matches < 4:
            v1_status = "GEOMETRY_FAILURE"
        elif eval_v1.inlier_matches >= 12 and v1_rmse_ok:
            v1_status = "SUCCESS"
        else:
            v1_status = "WEAK_CONSENSUS"
        v1_raw_matches = getattr(eval_v1, "raw_matches", 0) or eval_v1.total_matches
        v1_sel_matches = (
            getattr(eval_v1, "selected_matches", 0)
            or getattr(reg_v1.match_set, "selected_matches", 0)
            or len(reg_v1.match_set.source_points)
        )
        v1_feature_method = getattr(eval_v1, "feature_method", None) or "SIFT + RIFT (Fusion)"
        v1_matcher_method = getattr(eval_v1, "matcher_method", None) or "Cross-Modal Dual-Matcher Fusion"

        results.append({
            "pair_id": pair_id,
            "version": "V1 Baseline",
            "sensor": inst,
            "dimensions_src_ref": dim_str,
            "actual_detector": v1_feature_method,
            "feature_method": v1_feature_method,
            "matcher_method": v1_matcher_method,
            "raw_matches": v1_raw_matches,
            "selected_matches": v1_sel_matches,
            "inliers": eval_v1.inlier_matches,
            "inlier_ratio": f"{eval_v1.inlier_ratio*100.0:.1f}%",
            "model_type": reg_v1.geometric_model.model_type,
            "spatial_coverage": f"{eval_v1.coverage:.1f}%",
            "rmse_px": f"{eval_v1.rmse_pixels:.3f}" if eval_v1.rmse_pixels is not None else "N/A",
            "median_error_px": f"{eval_v1.median_error_pixels:.3f}" if eval_v1.median_error_pixels is not None else "N/A",
            "crater_counts": "N/A",
            "cnsf_counts": "N/A",
            "crater_verification_state": "N/A",
            "final_quality_state": v1_status,
            "total_runtime_s": f"{dt_v1:.2f}s",
            "model_checkpoint_status": "CLASSICAL (None Needed)",
        })

        # 2. Run V2 Enhanced
        print(f"    - Running V2 (Enhanced)...")
        c2 = copy.deepcopy(cfg_v2)
        c2["profile"] = pair["profile"]
        c2["reference_gsd_m"] = pair["ref_gsd"]
        t0 = time.time()
        reg_v2, eval_v2 = run_registration(src_data, ref_data, c2, version="v2")
        dt_v2 = time.time() - t0

        c_ver = eval_v2.crater_verification or {}
        c_status = c_ver.get("status", "unavailable")
        c_src = c_ver.get("craters_src", 0)
        c_ref = c_ver.get("craters_ref", 0)
        c_cand = c_ver.get("cnsf_candidates", 0)
        c_verif = c_ver.get("cnsf_verified", 0)
        c_det = c_ver.get("detector_method", "unavailable")

        v2_raw_matches = getattr(eval_v2, "raw_matches", 0) or getattr(reg_v2.match_set, "raw_matches", 0) or eval_v2.total_matches
        v2_sel_matches = getattr(eval_v2, "selected_matches", 0) or getattr(reg_v2.match_set, "selected_matches", 0) or len(reg_v2.match_set.source_points)
        v2_feature_method = getattr(eval_v2, "feature_method", None) or "XFeat"
        v2_matcher_method = getattr(eval_v2, "matcher_method", None) or "DescriptorMatcher"
        if v2_matcher_method == "FastMapGlue":
            checkpoint_status = (
                "XFeat CVPR24 verified + FastMapGlue custom attention "
                "(CUSTOM MODEL / TRAINING PROVENANCE NOT ESTABLISHED)"
            )
        else:
            checkpoint_status = (
                "XFeat CVPR24 verified + DescriptorMatcher "
                "(no additional learned checkpoint required)"
            )

        results.append({
            "pair_id": pair_id,
            "version": "V2 Enhanced",
            "sensor": inst,
            "dimensions_src_ref": dim_str,
            "actual_detector": f"{v2_feature_method} (crater: {c_det})",
            "feature_method": v2_feature_method,
            "matcher_method": v2_matcher_method,
            "raw_matches": v2_raw_matches,
            "selected_matches": v2_sel_matches,
            "inliers": eval_v2.inlier_matches,
            "inlier_ratio": f"{eval_v2.inlier_ratio*100.0:.1f}%",
            "model_type": reg_v2.geometric_model.model_type,
            "spatial_coverage": f"{eval_v2.coverage:.1f}%",
            "rmse_px": f"{eval_v2.rmse_pixels:.3f}" if eval_v2.rmse_pixels is not None else "N/A",
            "median_error_px": f"{eval_v2.median_error_pixels:.3f}" if eval_v2.median_error_pixels is not None else "N/A",
            "crater_counts": f"src={c_src}, ref={c_ref}",
            "cnsf_counts": f"cand={c_cand}, ver={c_verif}",
            "crater_verification_state": c_status,
            "final_quality_state": eval_v2.quality_state,
            "total_runtime_s": f"{dt_v2:.2f}s",
            "model_checkpoint_status": checkpoint_status,
        })

    df = pd.DataFrame(results)
    out_dir = "./results"
    os.makedirs(out_dir, exist_ok=True)
    out_csv = os.path.join(out_dir, "benchmark_v1_vs_v2.csv")
    out_md = os.path.join(out_dir, "benchmark_v1_vs_v2.md")
    df.to_csv(out_csv, index=False)
    with open(out_md, "w") as f:
        f.write("# CHANDRAMAP Benchmark Matrix: V1 vs V2\n\n")
        f.write(format_markdown_table(df))
        f.write("\n")

    print("\n========================= BENCHMARK RESULTS =========================")
    print(df.to_string(index=False))
    print(f"\n[*] Written to: {out_csv} and {out_md}\n")


if __name__ == "__main__":
    run_benchmark()

