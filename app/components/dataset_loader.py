"""Dataset discovery, windowed rasterio ingestion, and planetary footprint utility.

Reads local archive files through configurable dataset roots; never invents
footprint overlap scores. Geometric overlap is computed from XML corner
footprints and georeferenced raster extents (or verified LROC catalog corners)
when available; otherwise it is reported as unavailable.
"""

from __future__ import annotations

import glob
import os
import re
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np

from lunar_correspondence.io.image_loader import (
    _inspect_companion_metadata,
    find_companion_xml_metadata,
)
from lunar_correspondence.io.metadata import ImageData, ImageMetadata
from lunar_correspondence.io.sih_dataset import (
    SIHDatasetPair,
    discover_sih_pairs,
    load_sih_image_pair,
)
from lunar_correspondence.io.xml_parser import ISACMetadata
from lunar_correspondence.paths import get_project_root
from lunar_correspondence.planetary.footprints import (
    bounds_to_polygon,
    corners_to_polygon,
    estimate_geospatial_roi,
    footprint_polygon_iou,
)
from lunar_correspondence.planetary.lroc_catalog import LROC_CATALOG


def _resolve_base_data_dir() -> str:
    env_root = os.environ.get("LUNAR_DATA_ROOT")
    if env_root and os.path.isdir(env_root):
        return os.path.abspath(env_root)
    root = get_project_root()
    candidates = [root.parent, root, os.getcwd()]
    for cand in candidates:
        if os.path.isdir(os.path.join(cand, "LROC")) or os.path.isdir(
            os.path.join(cand, "TMC-2")
        ):
            return os.path.abspath(cand)
    return os.path.abspath(root)


BASE_DATA_DIR = _resolve_base_data_dir()
EXAMPLES_REAL_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "data", "examples", "real")
)


@dataclass
class ProductInfo:
    product_id: str
    instrument: str
    folder_path: str
    image_file: str
    timestamp_utc: str
    resolution_m_px: float


@dataclass
class ReferenceInfo:
    filename: str
    instrument: str
    file_path: str
    timestamp_utc: str
    resolution_m_px: float
    true_overlap_pct: float | None


def get_available_ch2_products(instrument: str) -> list[str]:
    """Return CH2 product folders, cropped GeoTIFFs, and official SIH pairs."""
    sih_items = []
    try:
        sih_pairs = discover_sih_pairs()
        for p in sih_pairs:
            if instrument == "IIRS" and p.instrument == "IIRS":
                sih_items.append(f"[Official Benchmark] {p.pair_id}")
            elif instrument == "OHRC" and p.instrument == "OHRC":
                sih_items.append(f"[SIH 5m Benchmark] {p.pair_id}")
    except Exception:
        pass

    if instrument == "IIRS":
        return sih_items

    inst_dir = "OHRC" if instrument == "OHRC" else "TMC-2"
    target_path = os.path.join(BASE_DATA_DIR, inst_dir)
    subfolders = []
    if os.path.exists(target_path):
        subfolders = [
            d
            for d in sorted(os.listdir(target_path))
            if os.path.isdir(os.path.join(target_path, d))
        ]

    crops = []
    if os.path.exists(EXAMPLES_REAL_DIR):
        prefix = "ohrc" if instrument == "OHRC" else "tmc2"
        for f in sorted(os.listdir(EXAMPLES_REAL_DIR)):
            if f.startswith(prefix) and f.endswith(".tif"):
                crops.append(f)

    return sih_items + subfolders + crops


def get_available_lroc_references(instrument: str) -> list[dict[str, str]]:
    """Return list of available LROC/LRO references for the chosen instrument."""
    results: list[dict[str, str]] = []

    if instrument == "IIRS":
        try:
            sih_pairs = discover_sih_pairs()
            for p in sih_pairs:
                if p.instrument == "IIRS":
                    results.append(
                        {
                            "filename": os.path.basename(p.reference_path),
                            "filepath": p.reference_path,
                        }
                    )
        except Exception:
            pass
        return results

    if instrument == "OHRC":
        try:
            sih_pairs = discover_sih_pairs()
            for p in sih_pairs:
                if p.instrument == "OHRC":
                    results.append(
                        {
                            "filename": os.path.basename(p.reference_path),
                            "filepath": p.reference_path,
                        }
                    )
        except Exception:
            pass

        ohrc_ref_dir = os.path.join(BASE_DATA_DIR, "LROC", "for OHRC")
        if os.path.exists(ohrc_ref_dir):
            for fname in sorted(os.listdir(ohrc_ref_dir)):
                fpath = os.path.join(ohrc_ref_dir, fname)
                if os.path.isfile(fpath) and fname.lower().endswith((".tif", ".tiff")):
                    results.append({"filename": fname, "filepath": fpath})
    else:
        tmc_ref_dir = os.path.join(BASE_DATA_DIR, "LROC", "for TMC2")
        if os.path.exists(tmc_ref_dir):
            all_imgs = glob.glob(
                os.path.join(tmc_ref_dir, "**", "*.IMG"), recursive=True
            )
            all_imgs = sorted(
                all_imgs,
                key=lambda p: (
                    -(get_internal_overlap_pct(p) or -1.0),
                    os.path.basename(p),
                ),
            )
            for fpath in all_imgs:
                results.append(
                    {"filename": os.path.basename(fpath), "filepath": fpath}
                )

        if os.path.exists(EXAMPLES_REAL_DIR):
            for f in sorted(os.listdir(EXAMPLES_REAL_DIR)):
                if f.startswith("lroc") and f.endswith((".tif", ".tiff")):
                    fpath = os.path.join(EXAMPLES_REAL_DIR, f)
                    results.append({"filename": f, "filepath": fpath})

    return results


def get_internal_overlap_pct(lroc_filepath: str) -> float | None:
    """Read an explicit percentage folder tag if the archive provides one.

    Returns None when no such annotation exists; unknown files never receive
    invented overlap percentages.
    """
    if not lroc_filepath:
        return None
    parent = os.path.basename(os.path.dirname(lroc_filepath))
    m = re.match(r"^(\d+)%$", parent)
    if m:
        return float(m.group(1))
    return None


def _catalog_entry_for_filename(filename: str) -> dict[str, Any] | None:
    upper = (filename or "").upper()
    for key, entry in LROC_CATALOG.items():
        if key.upper() in upper:
            return entry
    return None


def _resolve_source_metadata(
    instrument: str,
    ch2_product_id: str,
    src_path: str | None = None,
    src_metadata: ISACMetadata | None = None,
) -> ISACMetadata | None:
    if src_metadata is not None:
        return src_metadata
    for candidate in (src_path, ch2_product_id):
        if not candidate:
            continue
        meta = find_companion_xml_metadata(candidate, instrument)
        if meta is not None:
            return meta
    return None


def compute_footprint_overlap(
    instrument: str,
    ch2_product_id: str,
    lroc_filename: str,
    lroc_path: str = "",
    src_metadata: ISACMetadata | None = None,
    src_path: str | None = None,
    ref_path: str | None = None,
) -> dict[str, Any]:
    """Compute geometric footprint overlap from real geospatial metadata.

    Uses source XML corner polygons and reference raster bounds/catalog corners
    in a common coordinate mode (projected meters or geographic degrees). When
    no meaningful geometric footprint is available, returns ``None`` values
    with an explanatory method rather than invented numbers.
    """
    meta = _resolve_source_metadata(
        instrument, ch2_product_id, src_path=src_path, src_metadata=src_metadata
    )
    if meta is None or (not meta.corners_geo and not meta.corners_projected):
        return {
            "iou": None,
            "overlap_fraction": None,
            "method": "unavailable_no_source_footprint",
        }

    use_projected = False
    ref_bounds: tuple[float, float, float, float] | None = None
    ref_crs = None
    candidate_ref = ref_path or lroc_path
    if candidate_ref and os.path.isfile(candidate_ref):
        try:
            import rasterio

            with rasterio.open(candidate_ref) as r_src:
                transform = r_src.transform
                non_identity = transform is not None and not transform.is_identity
                if non_identity and r_src.crs is not None:
                    ref_crs = r_src.crs
                    b = r_src.bounds
                    ref_bounds = (float(b.left), float(b.bottom), float(b.right), float(b.top))
                    scale = max(abs(float(transform.a)), abs(float(transform.e)))
                    # Geographic CRS with degree-sized pixels uses lon/lat;
                    # projected-looking transforms (even with mislabeled
                    # geographic CRS) use projected corner coordinates.
                    use_projected = bool(
                        getattr(r_src.crs, "is_projected", False) or scale >= 1.0
                    )
                _ = ref_crs
        except Exception:
            ref_bounds = None

    if ref_bounds is not None:
        if use_projected and meta.corners_projected:
            src_poly = corners_to_polygon(meta.corners_projected)
            ref_poly = bounds_to_polygon(ref_bounds)
            lat_lon = False
        elif meta.corners_geo:
            src_poly = corners_to_polygon(meta.corners_geo)
            ref_poly = bounds_to_polygon(ref_bounds)
            lat_lon = True
        else:
            return {
                "iou": None,
                "overlap_fraction": None,
                "method": "unavailable_coordinate_mode_mismatch",
            }
        iou, _, overlap = footprint_polygon_iou(src_poly, ref_poly, lat_lon=lat_lon)
        return {
            "iou": iou,
            "overlap_fraction": overlap,
            "method": "geotiff_bounds_polygon",
        }

    # Fallback to verified LROC catalog corners or center sanity check.
    catalog = _catalog_entry_for_filename(lroc_filename or candidate_ref or "")
    if catalog is None:
        # Try catalog lookup from full lroc_path basename if filename lacked ID.
        catalog = _catalog_entry_for_filename(os.path.basename(candidate_ref or ""))
    if catalog is not None:
        corner_keys = (
            "corner_ul_lat_lon",
            "corner_ur_lat_lon",
            "corner_lr_lat_lon",
            "corner_ll_lat_lon",
        )
        if all(k in catalog and isinstance(catalog[k], (tuple, list)) for k in corner_keys):
            if not meta.corners_geo:
                return {
                    "iou": None,
                    "overlap_fraction": None,
                    "method": "unavailable_coordinate_mode_mismatch",
                }
            # Catalog corners are (lat, lon) pairs.
            ref_corners = {
                "topleft": (float(catalog["corner_ul_lat_lon"][1]), float(catalog["corner_ul_lat_lon"][0])),
                "topright": (float(catalog["corner_ur_lat_lon"][1]), float(catalog["corner_ur_lat_lon"][0])),
                "bottomright": (float(catalog["corner_lr_lat_lon"][1]), float(catalog["corner_lr_lat_lon"][0])),
                "bottomleft": (float(catalog["corner_ll_lat_lon"][1]), float(catalog["corner_ll_lat_lon"][0])),
            }
            src_poly = corners_to_polygon(meta.corners_geo)
            ref_poly = corners_to_polygon(ref_corners)
            iou, _, overlap = footprint_polygon_iou(src_poly, ref_poly, lat_lon=True)
            return {
                "iou": iou,
                "overlap_fraction": overlap,
                "method": "lroc_catalog_corners_polygon",
            }
        center_lat = catalog.get("center_latitude_deg")
        center_lon = catalog.get("center_longitude_deg")
        if center_lat is not None and center_lon is not None and meta.corners_geo:
            lons = [p[0] for p in meta.corners_geo.values()]
            lats = [p[1] for p in meta.corners_geo.values()]
            # If the catalog center is separated from the source footprint by
            # more than 1 degree in latitude/longitude, the scenes are disjoint.
            far = (
                float(center_lat) < min(lats) - 1.0
                or float(center_lat) > max(lats) + 1.0
                or float(center_lon) < min(lons) - 1.0
                or float(center_lon) > max(lons) + 1.0
            )
            if far:
                return {
                    "iou": 0.0,
                    "overlap_fraction": 0.0,
                    "method": "lroc_catalog_center_disjoint",
                }

    return {
        "iou": None,
        "overlap_fraction": None,
        "method": "unavailable_no_reference_footprint",
    }


def calculate_footprint_iou(
    instrument: str,
    ch2_product_id: str,
    lroc_filename: str,
    lroc_path: str,
    src_metadata: ISACMetadata | None = None,
    src_path: str | None = None,
    ref_path: str | None = None,
) -> float | None:
    """Compute true geometric Intersection-over-Union between selected pair.

    Returns None when valid geospatial footprints for both images are not
    available.
    """
    result = compute_footprint_overlap(
        instrument,
        ch2_product_id,
        lroc_filename,
        lroc_path=lroc_path,
        src_metadata=src_metadata,
        src_path=src_path,
        ref_path=ref_path,
    )
    return result["iou"]


def _normalize_uint8(arr: np.ndarray) -> np.ndarray:
    """Robust 1-99 percentile normalization to uint8 (NaN-safe)."""
    flat = arr.astype(np.float32)
    finite = np.isfinite(flat)
    if not np.any(finite):
        return np.zeros(flat.shape, dtype=np.uint8)
    vals = flat[finite]
    p1, p99 = float(np.percentile(vals, 1)), float(np.percentile(vals, 99))
    if p99 > p1:
        scaled = np.clip((flat - p1) / (p99 - p1) * 255.0, 0, 255.0)
    else:
        scaled = np.zeros_like(flat)
    scaled = np.nan_to_num(scaled, nan=0.0, posinf=255.0, neginf=0.0)
    return scaled.astype(np.uint8)


def _read_raster_window(
    path: str,
    target_crop_size: int,
    roi: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    """Read a raster crop/window, centered or at geospatial ROI."""
    import rasterio
    from rasterio.windows import Window

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore")
        with rasterio.open(path) as s:
            h, w = s.shape
            if h <= target_crop_size and w <= target_crop_size:
                return s.read(1)
            if roi is not None:
                min_r, min_c, max_r, max_c = roi
                row = int(np.clip(min_r, 0, max(0, h - target_crop_size)))
                col = int(np.clip(min_c, 0, max(0, w - target_crop_size)))
            else:
                row = max(0, (h - target_crop_size) // 2)
                col = max(0, (w - target_crop_size) // 2)
            win_h = min(target_crop_size, h - row)
            win_w = min(target_crop_size, w - col)
            return s.read(1, window=Window(col, row, win_w, win_h))


def _resolve_source_crop_path(
    instrument: str, ch2_product_id: str
) -> str | None:
    """Resolve committed example crop for a product when available."""
    if not os.path.exists(EXAMPLES_REAL_DIR):
        return None
    if ch2_product_id.endswith((".tif", ".tiff")):
        candidate = os.path.join(EXAMPLES_REAL_DIR, ch2_product_id)
        if os.path.exists(candidate):
            return candidate
        return None
    if instrument == "TMC-2":
        name = ch2_product_id.lower()
        if "nra" in name or "nca" in name:
            candidate = os.path.join(EXAMPLES_REAL_DIR, "tmc2_20260813_nra_crop.tif")
        else:
            candidate = os.path.join(EXAMPLES_REAL_DIR, "tmc2_20260813_ncn_crop.tif")
        return candidate if os.path.exists(candidate) else None
    if instrument == "OHRC":
        m = re.search(r"(20\d{6}T\d{6})", ch2_product_id)
        if m:
            candidate = os.path.join(
                EXAMPLES_REAL_DIR, f"ohrc_{m.group(1)}_crop.tif"
            )
            if os.path.exists(candidate):
                return candidate
        # Fallback: match hhmmss tag used by known product ids.
        for f in sorted(os.listdir(EXAMPLES_REAL_DIR)):
            if not (f.startswith("ohrc_") and f.endswith("_crop.tif")):
                continue
            file_ts = re.search(r"(20\d{6}T\d{6})", f)
            prod_ts = re.search(r"T(\d{6})", ch2_product_id)
            if file_ts and prod_ts and file_ts.group(1).endswith(prod_ts.group(1)):
                return os.path.join(EXAMPLES_REAL_DIR, f)
    return None


def _resolve_reference_local_path(
    instrument: str, lroc_filename: str, lroc_filepath: str
) -> str | None:
    """Resolve an existing local reference image path for the selected name."""
    if lroc_filepath and os.path.isfile(lroc_filepath):
        return lroc_filepath
    if lroc_filename.endswith((".tif", ".tiff")):
        cand = os.path.join(EXAMPLES_REAL_DIR, lroc_filename)
        if os.path.isfile(cand):
            return cand
    if lroc_filepath and os.path.isdir(lroc_filepath):
        return None
    return None


def load_windowed_pair(
    instrument: str,
    ch2_product_id: str,
    lroc_filename: str,
    lroc_filepath: str = "",
    target_crop_size: int = 512,
) -> tuple[ImageData, ImageData, dict[str, Any]]:
    """Windowed-read moving and reference crops via rasterio.

    Returns:
        (source_image, reference_image, pair_metadata)
    """
    if not lroc_filepath and lroc_filename:
        for ref in get_available_lroc_references(instrument):
            if ref["filename"] == lroc_filename or os.path.basename(
                ref["filepath"]
            ) == lroc_filename:
                lroc_filepath = ref["filepath"]
                break

    try:
        import rasterio
        from rasterio.windows import Window
    except ImportError as e:
        raise ImportError(f"rasterio required for windowed reads: {e}")

    # 0. Check if loading an official SIH dataset pair
    is_sih = (
        "[Official Benchmark]" in ch2_product_id
        or "[SIH 5m Benchmark]" in ch2_product_id
        or instrument == "IIRS"
    )
    if is_sih:
        clean_id = (
            ch2_product_id.replace("[Official Benchmark] ", "")
            .replace("[SIH 5m Benchmark] ", "")
            .strip()
        )
        sih_pairs = discover_sih_pairs()
        matched = [p for p in sih_pairs if p.pair_id == clean_id]
        if not matched:
            # Only accept exact product-id association; never silently fall
            # back to an unrelated first pair.
            raise ValueError(
                f"Official benchmark pair '{clean_id}' not found in configured dataset root."
            )
        pair = matched[0]

        # Determine native pixel windows before reading so multi-thousand
        # pixel source strips are never loaded into memory in full.
        s_h, s_w = pair.source_shape
        s_win_h = min(int(target_crop_size), int(s_h))
        s_win_w = min(int(target_crop_size), int(s_w))
        source_window = (0, 0, s_win_h, s_win_w)

        ref_h, ref_w = pair.reference_shape
        reference_window = (
            0,
            0,
            min(int(target_crop_size), int(ref_h)),
            min(int(target_crop_size), int(ref_w)),
        )
        # Use geospatial ROI in the reference to select a reference window at
        # the source footprint location when georeferencing is available.
        ref_roi = estimate_geospatial_roi(pair.metadata, pair.reference_path, margin_px=0)
        if ref_roi is not None:
            roi_r0, roi_c0, roi_r1, roi_c1 = ref_roi
            roi_h = max(0, roi_r1 - roi_r0)
            roi_w = max(0, roi_c1 - roi_c0)
            if roi_h > 0 and roi_w > 0:
                reference_window = (
                    roi_r0,
                    roi_c0,
                    min(int(target_crop_size), roi_h),
                    min(int(target_crop_size), roi_w),
                )
        src_img, ref_img = load_sih_image_pair(
            pair,
            source_window=source_window,
            reference_window=reference_window,
        )
        s_crop = src_img.array
        r_crop = ref_img.array
        if s_crop.ndim == 2:
            s_crop = s_crop[:, :, np.newaxis]
        if r_crop.ndim == 2:
            r_crop = r_crop[:, :, np.newaxis]

        overlap_info = compute_footprint_overlap(
            pair.instrument,
            pair.pair_id,
            os.path.basename(pair.reference_path),
            lroc_path=pair.reference_path,
            src_metadata=pair.metadata,
            ref_path=pair.reference_path,
        )
        res_gap_ratio = max(pair.source_gsd_m, pair.reference_gsd_m) / max(
            0.001, min(pair.source_gsd_m, pair.reference_gsd_m)
        )
        metadata = {
            "instrument": pair.instrument,
            "ch2_product_id": pair.pair_id,
            "lroc_filename": os.path.basename(pair.reference_path),
            "lroc_filepath": pair.reference_path,
            "footprint_iou": overlap_info["iou"],
            "footprint_overlap_fraction": overlap_info["overlap_fraction"],
            "footprint_iou_method": overlap_info["method"],
            "source_resolution_m_px": pair.source_gsd_m,
            "ref_resolution_m_px": pair.reference_gsd_m,
            "source_resolution_provenance": src_img.metadata.resolution_provenance,
            "ref_resolution_provenance": ref_img.metadata.resolution_provenance,
            "resolution_gap": f"{pair.source_gsd_m:.2f} m/px vs {pair.reference_gsd_m:.2f} m/px ({res_gap_ratio:.1f}x)",
            "source_timestamp": getattr(pair.metadata, "acquisition_time", None)
            or "ISRO Chandrayaan-2",
            "ref_timestamp": "LRO Standard Basemap",
            "is_night_pass": pair.is_night_pass,
            "quality_flags": pair.quality_flags,
            "sun_elevation_deg": pair.metadata.sun_elevation_deg if pair.metadata else None,
            "sun_azimuth_deg": pair.metadata.sun_azimuth_deg if pair.metadata else None,
            "solar_incidence_deg": pair.metadata.solar_incidence_deg if pair.metadata else None,
            "orbit_number": pair.metadata.imaging_orbit_number if pair.metadata else None,
            "spacecraft_altitude_km": pair.metadata.spacecraft_altitude_km if pair.metadata else None,
            "xml_metadata": pair.metadata,
        }
        src_meta = ImageMetadata(
            **{
                **vars(src_img.metadata),
            }
        )
        ref_meta = ImageMetadata(**vars(ref_img.metadata))
        return (
            ImageData(
                s_crop,
                pair.source_path,
                src_meta,
                valid_mask=src_img.valid_mask,
            ),
            ImageData(
                r_crop,
                pair.reference_path,
                ref_meta,
                valid_mask=ref_img.valid_mask,
            ),
            metadata,
        )

    # 1. Determine Source Path and Window
    inst_dir = "OHRC" if instrument == "OHRC" else "TMC-2"
    product_dir = os.path.join(BASE_DATA_DIR, inst_dir, ch2_product_id)

    xml_files = sorted(
        glob.glob(os.path.join(product_dir, "data", "**", "*.xml"), recursive=True)
    )
    img_files = sorted(
        glob.glob(os.path.join(product_dir, "data", "**", "*.img"), recursive=True)
    )
    cal_xmls = [f for f in xml_files if "calibrated" in f.lower()]
    cal_imgs = [f for f in img_files if "calibrated" in f.lower()]
    # Prefer calibrated image data; XML is metadata only, not a raster.
    if cal_imgs:
        src_data_file = cal_imgs[0]
    elif img_files:
        src_data_file = img_files[0]
    elif cal_xmls:
        src_data_file = cal_xmls[0]
    elif xml_files:
        src_data_file = xml_files[0]
    else:
        src_data_file = product_dir

    src_crop_path = _resolve_source_crop_path(instrument, ch2_product_id)
    src_time = "Unknown"
    t_match = re.search(r"(\d{8}T\d{6,})", ch2_product_id)
    if t_match:
        t_raw = t_match.group(1)
        src_time = (
            f"{t_raw[:4]}-{t_raw[4:6]}-{t_raw[6:8]} {t_raw[9:11]}:{t_raw[11:13]}:{t_raw[13:15]} UTC"
        )

    # Companion XML metadata for source image (if genuinely associated).
    src_xml_meta = _resolve_source_metadata(
        instrument,
        ch2_product_id,
        src_path=src_crop_path or src_data_file,
    )
    if src_xml_meta and src_xml_meta.acquisition_time:
        src_time = src_xml_meta.acquisition_time

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore")

        # Read Source Image via committed crop or native raster window
        if src_crop_path and os.path.isfile(src_crop_path):
            with rasterio.open(src_crop_path) as s:
                src_arr = s.read(1)
        else:
            if not os.path.isfile(src_data_file):
                raise FileNotFoundError(
                    f"No readable source raster found for {ch2_product_id} (looked for {src_data_file})"
                )
            with rasterio.open(src_data_file) as s:
                h, w = s.shape
                row = max(0, (h - target_crop_size) // 2)
                col = max(0, (w - target_crop_size) // 2)
                win_h = min(target_crop_size, h - row)
                win_w = min(target_crop_size, w - col)
                src_arr = s.read(1, window=Window(col, row, win_w, win_h))

        src_arr = _normalize_uint8(src_arr)

        # 2. Read Reference Image
        ref_local = _resolve_reference_local_path(
            instrument, lroc_filename, lroc_filepath
        )
        ref_crop_path = ref_local
        ref_roi = None
        if (
            instrument == "OHRC"
            and ref_local
            and os.path.isfile(ref_local)
            and src_xml_meta is not None
        ):
            ref_roi = estimate_geospatial_roi(src_xml_meta, ref_local, margin_px=0)

        if ref_local and os.path.isfile(ref_local):
            # For LROC IMG references with a matching committed aligned crop,
            # prefer the aligned crop (same scene, windowed for UI speed).
            if lroc_filename.upper().endswith(".IMG"):
                aligned = None
                m_pid = re.search(r"(M\d{9,}[A-Z]{2})", lroc_filename.upper())
                if m_pid:
                    cand = os.path.join(
                        EXAMPLES_REAL_DIR,
                        f"lroc_{m_pid.group(1).lower()}_tmc2_nadir_aligned.tif",
                    )
                    if os.path.isfile(cand):
                        aligned = cand
                if aligned:
                    ref_crop_path = aligned
            ref_arr = _read_raster_window(ref_crop_path, target_crop_size, roi=ref_roi)
        else:
            raise FileNotFoundError(
                f"No readable reference raster found for {lroc_filename} (looked for {lroc_filepath})"
            )

        ref_arr = _normalize_uint8(ref_arr)

    if src_arr.ndim == 2:
        src_arr = src_arr[:, :, np.newaxis]
    if ref_arr.ndim == 2:
        ref_arr = ref_arr[:, :, np.newaxis]

    # Footprint overlap from geospatial metadata (no invented bucket scores).
    overlap_info = compute_footprint_overlap(
        instrument,
        ch2_product_id,
        lroc_filename,
        lroc_path=lroc_filepath,
        src_metadata=src_xml_meta,
        src_path=src_crop_path or src_data_file,
        ref_path=ref_crop_path or lroc_filepath,
    )
    iou = overlap_info["iou"]

    auto_src_res, src_el, src_az, src_prov = _inspect_companion_metadata(
        src_crop_path or src_data_file or ch2_product_id, instrument
    )
    if src_xml_meta is not None:
        if src_el is None:
            src_el = src_xml_meta.sun_elevation_deg
        if src_az is None:
            src_az = src_xml_meta.sun_azimuth_deg
        if src_xml_meta.resolution_m_px is not None:
            auto_src_res = src_xml_meta.resolution_m_px
            src_prov = "xml_companion"
    src_res = auto_src_res
    if not src_prov or src_prov == "default":
        src_prov = (
            "xml_companion"
            if src_xml_meta is not None
            else ("sensor_profile" if instrument in ("TMC-2", "OHRC", "IIRS") else "default")
        )
    # Never invent a source GSD when neither companion XML nor a verified
    # sensor profile provided one; leave None and report unavailable.

    ref_path_for_meta = ref_crop_path or lroc_filepath
    auto_ref_res, ref_el, ref_az, ref_prov = _inspect_companion_metadata(
        ref_path_for_meta or lroc_filename, "LRO_NAC"
    )
    ref_res = auto_ref_res
    if not ref_prov or ref_prov == "default":
        ref_prov = (
            "lroc_catalog"
            if _catalog_entry_for_filename(lroc_filename or ref_path_for_meta or "") is not None
            else "sensor_profile"
        )
    # Same honesty rule for the reference GSD: only report measured/profile
    # values, otherwise leave None.

    ref_time = "Unknown"
    if lroc_filename and "NAC_POLE_SOUTH" in lroc_filename:
        ref_time = "Controlled Mosaic Average (Multi-Season)"
    elif lroc_filepath and os.path.isfile(lroc_filepath):
        try:
            with open(lroc_filepath, "rb") as fp:
                head = fp.read(3000).decode("latin-1", errors="ignore")
            for line in head.splitlines():
                if "START_TIME" in line and "=" in line:
                    ref_time = line.split("=")[1].strip().replace("T", " ")
                    break
        except Exception:
            ref_time = "Unknown"
    catalog_entry = _catalog_entry_for_filename(lroc_filename or ref_path_for_meta or "")
    if ref_time == "Unknown" and catalog_entry and catalog_entry.get("acquisition_time"):
        ref_time = catalog_entry["acquisition_time"]

    if src_res is not None and ref_res is not None:
        res_gap = (
            f"{src_res:.2f} m/px vs {ref_res:.2f} m/px "
            f"({max(src_res, ref_res) / max(1e-4, min(src_res, ref_res)):.1f}x)"
        )
    else:
        res_gap = "Unavailable"

    metadata = {
        "instrument": instrument,
        "ch2_product_id": ch2_product_id,
        "lroc_filename": lroc_filename,
        "lroc_filepath": lroc_filepath,
        "footprint_iou": iou,
        "footprint_overlap_fraction": overlap_info["overlap_fraction"],
        "footprint_iou_method": overlap_info["method"],
        "source_resolution_m_px": src_res,
        "ref_resolution_m_px": ref_res,
        "source_resolution_provenance": src_prov,
        "ref_resolution_provenance": ref_prov,
        "resolution_gap": res_gap,
        "source_timestamp": src_time,
        "ref_timestamp": ref_time,
        "sun_elevation_deg": src_el,
        "sun_azimuth_deg": src_az,
        "solar_incidence_deg": src_xml_meta.solar_incidence_deg if src_xml_meta else None,
        "orbit_number": src_xml_meta.imaging_orbit_number if src_xml_meta else None,
        "spacecraft_altitude_km": src_xml_meta.spacecraft_altitude_km if src_xml_meta else None,
        "is_night_pass": src_xml_meta.is_night_pass if src_xml_meta else False,
        "quality_flags": list(src_xml_meta.quality_flags) if src_xml_meta else [],
        "xml_metadata": src_xml_meta,
    }

    src_img = ImageData(
        array=src_arr,
        path=src_crop_path or src_data_file,
        metadata=ImageMetadata(
            instrument=instrument,
            source_path=src_crop_path or src_data_file,
            resolution_m_per_px=src_res,
            acquisition_time=src_time,
            sun_elevation_deg=src_el,
            sun_azimuth_deg=src_az,
            projection=src_xml_meta.projection if src_xml_meta else None,
            resolution_provenance=src_prov,
        ),
    )

    ref_img = ImageData(
        array=ref_arr,
        path=ref_crop_path or lroc_filepath,
        metadata=ImageMetadata(
            instrument="LRO_NAC",
            source_path=ref_crop_path or lroc_filepath,
            resolution_m_per_px=ref_res,
            acquisition_time=ref_time,
            sun_elevation_deg=ref_el,
            sun_azimuth_deg=ref_az,
            resolution_provenance=ref_prov,
        ),
    )

    return src_img, ref_img, metadata
