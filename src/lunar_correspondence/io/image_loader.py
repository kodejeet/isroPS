"""Format-agnostic image loader module.

Supports standard raster formats (PNG, JPEG, TIFF) natively.
Includes lazy-import stubs for GeoTIFF (via rasterio) and PDS4 formats.
Ensures returned ImageData.array always has shape (H, W, C) with C >= 1.
"""

from __future__ import annotations

import os
import re
import warnings

import cv2
import numpy as np
from PIL import Image

from lunar_correspondence.io.formats import ImageFormat, detect_image_format
from lunar_correspondence.io.metadata import ImageData, ImageMetadata
from lunar_correspondence.io.xml_parser import ISACMetadata, parse_isac_xml
from lunar_correspondence.planetary.instruments import get_instrument_info
from lunar_correspondence.planetary.lroc_catalog import LROC_CATALOG
from lunar_correspondence.paths import get_project_root


def _instrument_family(instrument: str) -> str | None:
    inst = (instrument or "").upper()
    if "OHR" in inst:
        return "OHRC"
    if "TMC" in inst:
        return "TMC-2"
    if "IIR" in inst:
        return "IIRS"
    return None


def _instrument_key_matches(meta_instrument: str, requested: str) -> bool:
    fam = _instrument_family(requested)
    if fam is None:
        return True
    return _instrument_family(meta_instrument) == fam or meta_instrument.upper() == fam


def _xml_dirs_for_instrument(path: str, instrument: str) -> list[str]:
    """Candidate companion XML directories, without machine-specific paths."""
    dirs: list[str] = []
    local_dir = os.path.dirname(os.path.abspath(path))
    if local_dir and os.path.isdir(local_dir):
        dirs.append(local_dir)

    fam = _instrument_family(instrument)
    root = get_project_root()
    search_roots: list[str] = []
    for base in (root, root.parent, os.getcwd()):
        search_roots.append(os.path.join(base, "datasets"))
        search_roots.append(os.path.join(base, "data_for_sih_2026"))
    env_root = os.environ.get("LUNAR_DATA_ROOT")
    if env_root:
        search_roots.append(env_root)
        search_roots.append(os.path.join(env_root, "datasets"))
        search_roots.append(os.path.join(env_root, "data_for_sih_2026"))

    inst_dirs = {
        "OHRC": ("OHRC", "ohrc"),
        "TMC-2": ("TMC-2", "tmc-2"),
        "IIRS": ("IIRS", "iirs"),
    }
    for base in search_roots:
        if fam in inst_dirs:
            for inst_dir in inst_dirs[fam]:
                source_dir = os.path.join(base, inst_dir, "source")
                if os.path.isdir(source_dir) and source_dir not in dirs:
                    dirs.append(source_dir)
                inst_root = os.path.join(base, inst_dir)
                if os.path.isdir(inst_root) and inst_root not in dirs:
                    dirs.append(inst_root)
        elif os.path.isdir(base) and base not in dirs:
            dirs.append(base)
    return dirs


def _date_tokens(text: str) -> set[str]:
    """Extract YYYYMMDD date tokens from a filename/metadata string."""
    tokens: set[str] = set()
    for m in re.finditer(r"(?<!\d)(20\d{2})[-_]?(\d{2})[-_]?(\d{2})(?!\d)", text):
        tokens.add(f"{m.group(1)}{m.group(2)}{m.group(3)}")
    return tokens


def _xml_candidates_in_dir(directory: str) -> list[str]:
    try:
        names = sorted(
            n
            for n in os.listdir(directory)
            if n.lower().endswith(".xml") and os.path.isfile(os.path.join(directory, n))
        )
    except OSError:
        return []
    return [os.path.join(directory, n) for n in names]


def _select_associated_xml(
    raster_path: str,
    instrument: str,
    candidates: list[str],
    allow_unique_fallback: bool,
) -> ISACMetadata | None:
    """Select an XML companion that is genuinely associated with raster_path.

    Association rules (in order):
    1. Exact same stem (<stem>.xml) or stripped product-prefix stem.
    2. Shared date token (YYYYMMDD) between raster basename and XML basename
       or XML acquisition timestamp.
    3. Exactly one instrument-compatible XML in the same directory, only when
       ``allow_unique_fallback`` is True.

    Ambiguous directories are never resolved to an arbitrary first XML.
    """
    stem = os.path.splitext(os.path.basename(raster_path))[0]
    stem_lower = stem.lower()
    raster_base_upper = os.path.basename(raster_path).upper()

    # 1. Exact stem/prefix matches
    exact_names = {f"{stem}.xml".lower()}
    for suffix in (
        "_source_at_5m",
        "_reference_at_5m",
        "_source",
        "_reference",
        "_crop",
        "_calibrated",
    ):
        if stem_lower.endswith(suffix):
            exact_names.add(f"{stem[: -len(suffix)]}.xml".lower())
    for xml_path in candidates:
        if os.path.basename(xml_path).lower() in exact_names:
            try:
                meta = parse_isac_xml(xml_path)
            except Exception:
                continue
            if _instrument_key_matches(meta.instrument, instrument):
                return meta

    parsed: list[tuple[str, ISACMetadata]] = []
    for xml_path in candidates:
        try:
            meta = parse_isac_xml(xml_path)
        except Exception:
            continue
        if _instrument_key_matches(meta.instrument, instrument):
            parsed.append((xml_path, meta))
    if not parsed:
        return None

    # 2. Shared date token association
    raster_dates = _date_tokens(stem)
    if raster_dates:
        date_matches: list[tuple[str, ISACMetadata]] = []
        for xml_path, meta in parsed:
            xml_dates = _date_tokens(os.path.basename(xml_path))
            if meta.acquisition_time:
                xml_dates |= _date_tokens(meta.acquisition_time)
            if raster_dates & xml_dates:
                date_matches.append((xml_path, meta))
        if len(date_matches) == 1:
            return date_matches[0][1]

    # 3. Unique compatible XML in same directory
    if allow_unique_fallback and len(parsed) == 1:
        return parsed[0][1]

    _ = raster_base_upper
    return None


def find_companion_xml_metadata(
    path: str, instrument: str = "UNKNOWN"
) -> ISACMetadata | None:
    """Find and parse the XML label associated with a raster path.

    Looks first in the raster's own directory (exact stem / prefix / date /
    unique-instrument rules) and then in configured repository dataset
    locations. Returns ``None`` when no unambiguous association exists.
    """
    if not path:
        return None
    local_dir = os.path.dirname(os.path.abspath(path))
    local_candidates = _xml_candidates_in_dir(local_dir)
    meta = _select_associated_xml(
        path,
        instrument,
        local_candidates,
        allow_unique_fallback=True,
    )
    if meta is not None:
        return meta

    for directory in _xml_dirs_for_instrument(path, instrument):
        if os.path.abspath(directory) == os.path.abspath(local_dir):
            continue
        candidates = _xml_candidates_in_dir(directory)
        if not candidates:
            continue
        meta = _select_associated_xml(
            path,
            instrument,
            candidates,
            allow_unique_fallback=True,
        )
        if meta is not None:
            return meta
    return None


def _inspect_companion_metadata(
    path: str, instrument: str
) -> tuple[float | None, float | None, float | None, str]:
    """Inspect companion XML, LROC catalog, or sensor profiles.

    Returns:
        (resolution_m_per_px, sun_elevation_deg, sun_azimuth_deg, provenance)
    """
    base_upper = os.path.basename(path).upper() if path else ""
    inst_upper = instrument.upper()

    # 1. Associated companion XML label (ISAC OHRC/IIRS or PDS4 TMC-2)
    companion = find_companion_xml_metadata(path, instrument)
    if companion is not None:
        if companion.resolution_m_px is not None:
            return (
                float(companion.resolution_m_px),
                companion.sun_elevation_deg,
                companion.sun_azimuth_deg,
                "xml_companion",
            )
        if companion.sun_elevation_deg is not None or companion.sun_azimuth_deg is not None:
            # Keep sun geometry even if resolution missing; continue to profile
            # fallback only when resolution truly unavailable.
            pass

    # 2. LROC catalog inspection if reference camera or LROC filename pattern
    if "LRO" in inst_upper or "NAC" in inst_upper or "M1" in base_upper:
        for key, entry in LROC_CATALOG.items():
            if key.upper() in base_upper:
                res = float(entry.get("resolution_m_px", 0.928))
                inc = entry.get("solar_incidence_deg")
                el = (90.0 - float(inc)) if inc is not None and float(inc) <= 90.0 else None
                az = entry.get("sub_solar_azimuth_deg")
                return (
                    res,
                    el,
                    float(az) if az is not None else None,
                    "lroc_catalog",
                )
        if "LRO" in inst_upper or "NAC" in inst_upper or base_upper.startswith("M1"):
            return 0.93, None, None, "lroc_default"

    # 3. Sensor profile inspection
    try:
        from lunar_correspondence.profiles.sensor_profile import detect_sensor_profile

        prof = detect_sensor_profile(instrument)
        if prof is not None:
            if "TMC" in inst_upper:
                return float(prof.approx_source_gsd_m), None, None, "sensor_profile"
            elif "OHR" in inst_upper:
                # Official SIH 5m downsampled products vs native ~0.25m OHRC.
                if "5M" in base_upper or "BENCHMARK" in base_upper:
                    res = float(prof.approx_source_gsd_m)
                else:
                    inst_info = get_instrument_info("OHRC")
                    rng = inst_info.get("approx_resolution_m_per_px")
                    res = float(rng[0]) if rng else 0.25
                return res, companion.sun_elevation_deg if companion else None, companion.sun_azimuth_deg if companion else None, "sensor_profile"
            elif "IIR" in inst_upper:
                return float(prof.approx_source_gsd_m), None, None, "sensor_profile"
    except Exception:
        pass

    if companion is not None and (
        companion.sun_elevation_deg is not None or companion.sun_azimuth_deg is not None
    ):
        return (
            None,
            companion.sun_elevation_deg,
            companion.sun_azimuth_deg,
            "xml_companion",
        )

    # 4. Fallback: Instrument registry range midpoint
    inst_info = get_instrument_info(instrument)
    if inst_info.get("approx_resolution_m_per_px") is not None:
        res_range = inst_info["approx_resolution_m_per_px"]
        return float(np.mean(res_range)), None, None, "instrument_registry"

    return None, None, None, "default"


def load_image(
    path: str,
    instrument: str = "UNKNOWN",
    resolution_m_per_px: float | None = None,
    sun_azimuth_deg: float | None = None,
    sun_elevation_deg: float | None = None,
    resolution_provenance: str | None = None,
) -> ImageData:
    """Load image from disk and return a unified ImageData structure.

    Args:
        path: Path to target image file.
        instrument: Instrument string identifier (OHRC, TMC-2, IIRS, LRO_NAC, SELENE, UNKNOWN).
        resolution_m_per_px: Optional Ground Sampling Distance (GSD) in meters per pixel.
        sun_azimuth_deg: Optional Sun Azimuth angle in degrees.
        sun_elevation_deg: Optional Sun Elevation angle in degrees.
        resolution_provenance: Optional provenance label for GSD metadata.

    Returns:
        ImageData object containing (H, W, C) array and metadata.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Image file not found: {path}")

    fmt = detect_image_format(path)

    if fmt == ImageFormat.PDS4:
        raise NotImplementedError(
            "Direct raw PDS4-style ingestion (.xml, .lbl, .img, .qub, .dat) is not supported in this prototype. "
            "Please convert the planetary product to GeoTIFF using GDAL (e.g. gdal_translate <input.xml> <output.tif>) before processing."
        )

    array = None
    if fmt == ImageFormat.TIFF:
        try:
            import rasterio
            from rasterio.errors import NotGeoreferencedWarning

            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)
                with rasterio.open(path) as src:
                    array = src.read()  # (C, H, W)
                    array = np.moveaxis(array, 0, -1)  # reshape to (H, W, C)
        except ImportError:
            img_cv = cv2.imread(path, cv2.IMREAD_UNCHANGED)
            if img_cv is not None:
                array = img_cv
        except Exception as exc:
            warnings.warn(
                f"Rasterio failed to read '{path}': {exc}. "
                f"Falling back to OpenCV/tifffile.",
                RuntimeWarning,
                stacklevel=2,
            )
            array = None

    if array is None:
        img_cv = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if img_cv is not None:
            if img_cv.ndim == 3 and img_cv.shape[2] == 3:
                array = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)
            else:
                array = img_cv
        else:
            with Image.open(path) as pil_img:
                array = np.array(pil_img)

    if array is None:
        raise ValueError(f"Failed to decode image data from file: {path}")

    if array.ndim == 2:
        array = np.expand_dims(array, axis=-1)

    # Inspect companion metadata even when explicit GSD is provided so solar
    # geometry is not silently dropped.
    auto_res, auto_el, auto_az, auto_prov = _inspect_companion_metadata(path, instrument)
    if sun_elevation_deg is None:
        sun_elevation_deg = auto_el
    if sun_azimuth_deg is None:
        sun_azimuth_deg = auto_az

    if resolution_m_per_px is None:
        resolution_m_per_px = auto_res
        provenance = resolution_provenance or auto_prov
    else:
        provenance = resolution_provenance or "user_specified"

    metadata = ImageMetadata(
        instrument=instrument.upper(),
        acquisition_time=None,
        resolution_m_per_px=resolution_m_per_px,
        sun_azimuth_deg=sun_azimuth_deg,
        sun_elevation_deg=sun_elevation_deg,
        geographic_bounds=None,
        projection=None,
        source_path=path,
        resolution_provenance=provenance,
    )

    return ImageData(array=array, path=path, metadata=metadata)
