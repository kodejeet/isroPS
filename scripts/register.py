"""CLI driver for registering real lunar image pairs.

Uses the single orchestration function run_registration() from pipeline.py.
Outputs results to timestamped per-run subdirectories.
"""

import argparse
import os
import sys
from datetime import datetime

import pandas as pd

sys.path.insert(
    0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
)
sys.path.insert(
    0, os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
)

from app.components.dataset_loader import load_windowed_pair
from lunar_correspondence.config import load_config
from lunar_correspondence.io.image_loader import load_image
from lunar_correspondence.io.writers import save_metrics_json, save_registered_image
from lunar_correspondence.pipeline import run_registration
from lunar_correspondence.validation import validate_v2_environment
from lunar_correspondence.visualization.matches import draw_match_lines
from lunar_correspondence.visualization.registration import plot_registration_overlay


def main():
    parser = argparse.ArgumentParser(
        description="Register real lunar image pairs using SIFT baseline pipeline."
    )
    parser.add_argument(
        "--source", type=str, required=True, help="Path to source (moving) image"
    )
    parser.add_argument(
        "--reference", type=str, required=True, help="Path to reference (fixed) image"
    )
    parser.add_argument(
        "--source-instrument",
        type=str,
        default="UNKNOWN",
        help="Metadata hint for source sensor (OHRC, TMC-2, IIRS, LRO_NAC, SELENE)",
    )
    parser.add_argument(
        "--reference-instrument",
        type=str,
        default="UNKNOWN",
        help="Metadata hint for reference sensor (OHRC, TMC-2, IIRS, LRO_NAC, SELENE)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="./configs/default.yaml",
        help="Path to pipeline configuration YAML",
    )
    parser.add_argument(
        "--output-dir", type=str, default="./outputs", help="Base output directory"
    )
    parser.add_argument(
        "--subpixel",
        action="store_true",
        help="Enable sub-pixel corner refinement on inlier tiepoints for benchmarking",
    )
    parser.add_argument(
        "--version",
        type=str,
        choices=["v1", "v2"],
        default=None,
        help="Registration pipeline version: 'v1' (classical) or 'v2' (learned + MAGSAC++ + CNSFM)",
    )
    args = parser.parse_args()

    cfg_path = args.config
    if args.version == "v2" and args.config == "./configs/default.yaml":
        cfg_path = "./configs/v2.yaml"
    config = load_config(cfg_path)
    if args.version:
        config["version"] = args.version
    if config.get("version") == "v2" or args.version == "v2":
        report = validate_v2_environment(config)
        print(report.summary_text(use_color=True))
    if args.subpixel:
        if "geometry" not in config:
            config["geometry"] = {}
        if "subpixel_refinement" not in config["geometry"]:
            config["geometry"]["subpixel_refinement"] = {}
        config["geometry"]["subpixel_refinement"]["enabled"] = True


    source_exists = os.path.isfile(args.source)
    ref_exists = os.path.isfile(args.reference)

    inst = args.source_instrument
    if inst == "UNKNOWN":
        s_low = args.source.lower()
        if "tmc" in s_low:
            inst = "TMC-2"
        elif "ohrc" in s_low:
            inst = "OHRC"
        elif "iirs" in s_low:
            inst = "IIRS"
        else:
            inst = "TMC-2"

    ref_inst = args.reference_instrument
    if ref_inst == "UNKNOWN":
        r_low = args.reference.lower()
        if "wac" in r_low:
            ref_inst = "LRO_WAC"
        elif "lroc" in r_low or "nac" in r_low or "m1" in r_low:
            ref_inst = "LRO_NAC"
        else:
            ref_inst = "LRO_NAC"

    if "profile" not in config or not config["profile"]:
        from lunar_correspondence.profiles.sensor_profile import detect_sensor_profile
        is_polar = "15194" in args.source or "south" in args.source.lower() or "polar" in args.source.lower()
        config["profile"] = detect_sensor_profile(inst, is_polar=is_polar).name

    if (
        source_exists
        and ref_exists
        and not (args.source.lower().endswith(".img") or args.reference.lower().endswith(".img"))
    ):
        source_data = load_image(args.source, instrument=inst)
        ref_data = load_image(args.reference, instrument=ref_inst)
    else:
        ref_file = args.reference if ref_exists else ""
        source_data, ref_data, pair_meta = load_windowed_pair(
            instrument=inst,
            ch2_product_id=args.source,
            lroc_filename=os.path.basename(args.reference),
            lroc_filepath=ref_file,
            target_crop_size=512,
        )

    reg_result, eval_result = run_registration(source_data, ref_data, config)

    # Per-run timestamped output directory
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    src_stem = os.path.splitext(os.path.basename(args.source))[0]
    ref_stem = os.path.splitext(os.path.basename(args.reference))[0]
    run_output_dir = os.path.join(args.output_dir, f"{timestamp}_{src_stem}_{ref_stem}")
    os.makedirs(run_output_dir, exist_ok=True)

    reg_out_path = os.path.join(run_output_dir, "registered_output.png")
    matches_viz_path = os.path.join(run_output_dir, "match_visualization.png")
    overlay_viz_path = os.path.join(run_output_dir, "registration_overlay.png")
    metrics_json_path = os.path.join(run_output_dir, "metrics.json")
    csv_matches_path = os.path.join(run_output_dir, "matches.csv")

    save_registered_image(reg_result, reg_out_path)
    draw_match_lines(
        source_data.array,
        ref_data.array,
        reg_result.match_set,
        output_path=matches_viz_path,
    )
    plot_registration_overlay(
        ref_data.array, reg_result.registered_image, output_path=overlay_viz_path
    )
    save_metrics_json(eval_result, metrics_json_path)

    # run_registration() returns matches in native full-resolution coordinates.
    match_set = reg_result.match_set
    src_pts = match_set.source_points
    ref_pts = match_set.reference_points
    conf = (
        match_set.confidence
        if match_set.confidence is not None
        else [0.0] * len(src_pts)
    )
    inliers = (
        match_set.inlier_mask
        if match_set.inlier_mask is not None
        else [True] * len(src_pts)
    )

    df_matches = pd.DataFrame(
        {
            "source_x": src_pts[:, 0],
            "source_y": src_pts[:, 1],
            "reference_x": ref_pts[:, 0],
            "reference_y": ref_pts[:, 1],
            "confidence_or_descriptor_distance": conf,
            "inlier": inliers,
        }
    )
    df_matches.to_csv(csv_matches_path, index=False)

    print(f"[*] Artifacts successfully written to: {os.path.abspath(run_output_dir)}")
    print(f"    - Registered image:   {os.path.basename(reg_out_path)}")
    print(f"    - Match lines plot:   {os.path.basename(matches_viz_path)}")
    print(f"    - Blend overlay:      {os.path.basename(overlay_viz_path)}")
    print(f"    - Evaluation metrics: {os.path.basename(metrics_json_path)}")
    print(f"    - Inlier tiepoints:   {os.path.basename(csv_matches_path)}\n")


if __name__ == "__main__":
    main()
