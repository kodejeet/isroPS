"""Official SIH 2026 dataset discovery and ingestion module.

Discovers, verifies, and loads official ISRO benchmark pairs:
1. OHRC 5m source + 5m LRO reference GeoTIFFs + ISAC XML
2. IIRS unrectified pushbroom radiance + LRO WAC reference GeoTIFFs + ISAC XML

Supports configurable data roots (env vars / repository datasets layout) and
native rasterio windows/nodata masks without machine-specific absolute paths.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import glob
import os
import rasterio
from rasterio.windows import Window
import numpy as np

from lunar_correspondence.io.metadata import ImageData, ImageMetadata
from lunar_correspondence.io.xml_parser import ISACMetadata, parse_isac_xml
from lunar_correspondence.paths import get_project_root


MOON_RADIUS_M = 1737400.0


@dataclass
class SIHDatasetPair:
    """Represents a verified source-reference-metadata pair from SIH 2026 benchmarks."""

    pair_id: str
    instrument: str  # "OHRC" or "IIRS"
    source_path: str
    reference_path: str
    xml_path: str | None
    metadata: ISACMetadata | None
    source_gsd_m: float
    reference_gsd_m: float
    source_shape: tuple[int, int]  # (height, width)
    reference_shape: tuple[int, int]  # (height, width)
    source_dtype: str
    reference_dtype: str
    reference_crs: str
    is_night_pass: bool = False
    quality_flags: list[str] = field(default_factory=list)


def _default_base_candidates() -> list[str]:
    candidates: list[str] = []
    for env_name in ("LUNAR_SIH_DATA_DIR", "LUNAR_DATA_ROOT"):
        env_val = os.environ.get(env_name)
        if env_val:
            candidates.extend(
                [
                    env_val,
                    os.path.join(env_val, "data_for_sih_2026"),
                    os.path.join(env_val, "datasets"),
                ]
            )
    root = get_project_root()
    for base in (root, root.parent, os.getcwd()):
        candidates.extend(
            [
                os.path.join(base, "data_for_sih_2026"),
                os.path.join(base, "datasets"),
            ]
        )
    # Deduplicate while preserving priority order.
    seen: set[str] = set()
    ordered: list[str] = []
    for c in candidates:
        norm = os.path.abspath(c)
        if norm not in seen:
            seen.add(norm)
            ordered.append(norm)
    return ordered


def resolve_default_base_dir() -> str | None:
    """Return the first existing configured dataset root, if any."""
    for candidate in _default_base_candidates():
        if os.path.isdir(candidate):
            return candidate
    return None


def _find_reference_for_source(
    src_path: str,
    ref_suffix: str,
    ref_index: dict[str, str],
) -> str | None:
    """Find matching reference beside source or anywhere under dataset root."""
    base_prefix = src_path[: -len("_source_at_5m.tif")] if "_source_at_5m.tif" in src_path else src_path[: -len("_source.tif")]
    sibling = f"{base_prefix}{ref_suffix}"
    if os.path.exists(sibling):
        return sibling
    ref_name = os.path.basename(sibling)
    return ref_index.get(ref_name)


def _find_exact_xml(base_prefix: str) -> str | None:
    """Resolve only the exact companion XML for a product prefix."""
    exact = f"{base_prefix}.xml"
    if os.path.isfile(exact):
        return exact
    parent = os.path.dirname(base_prefix)
    stem = os.path.basename(base_prefix)
    try:
        matches = sorted(
            os.path.join(parent, name)
            for name in os.listdir(parent)
            if name.lower() == f"{stem}.xml".lower()
        )
    except OSError:
        matches = []
    return matches[0] if len(matches) == 1 else None


def _raster_reference_gsd_m(r_src: rasterio.DatasetReader) -> float:
    """Compute reference GSD in meters, honoring CRS units and latitude.

    Geographic rasters store pixel sizes in degrees; converting degrees to
    meters without latitude scaling overestimates east-west ground distance
    away from the equator. For geographic rasters we average the latitude and
    longitude ground sampling distances at the raster's center latitude.
    """
    transform = r_src.transform
    if not transform or transform.is_identity:
        return 5.0 if "OHRC" in str(r_src.crs or "") else 1.0
    x_scale = abs(float(transform.a))
    y_scale = abs(float(transform.e))
    crs = r_src.crs
    is_geographic = bool(crs is not None and getattr(crs, "is_geographic", False))
    if is_geographic and x_scale < 1.0 and y_scale < 1.0:
        bounds = r_src.bounds
        center_lat = 0.5 * (float(bounds.bottom) + float(bounds.top))
        meters_per_deg = MOON_RADIUS_M * np.pi / 180.0
        lat_scale = y_scale * meters_per_deg
        lon_scale = x_scale * meters_per_deg * max(1e-6, float(np.cos(np.radians(center_lat))))
        return float(0.5 * (lat_scale + lon_scale))
    unit_factor = 1.0
    if crs is not None:
        try:
            _, factor = crs.linear_units_factor
            if factor and float(factor) > 0:
                unit_factor = float(factor)
        except Exception:
            unit_factor = 1.0
    if x_scale >= 1.0 and y_scale >= 1.0:
        return float(0.5 * (x_scale + y_scale) * unit_factor)
    # Last-resort: treat value as meters (legacy geotransforms)
    return float(max(x_scale, y_scale))


def discover_sih_pairs(
    base_dir: str | None = None,
) -> list[SIHDatasetPair]:
    """Scan base directory for all official OHRC and IIRS dataset pairs.

    Args:
        base_dir: Root directory containing official benchmark files. When
            omitted, environment variables and repository-relative dataset
            locations are searched.

    Returns:
        List of discovered and verified SIHDatasetPair instances.
    """
    if base_dir is None:
        base_dir = resolve_default_base_dir()
    pairs: list[SIHDatasetPair] = []
    if not base_dir or not os.path.exists(base_dir):
        return pairs

    ohrc_ref_index: dict[str, str] = {}
    for ref_path in sorted(
        glob.glob(os.path.join(base_dir, "**", "*_reference_at_5m.tif"), recursive=True)
    ):
        ohrc_ref_index.setdefault(os.path.basename(ref_path), ref_path)

    iirs_ref_index: dict[str, str] = {}
    for ref_path in sorted(
        glob.glob(os.path.join(base_dir, "**", "*_reference.tif"), recursive=True)
    ):
        if "at_5m" not in ref_path:
            iirs_ref_index.setdefault(os.path.basename(ref_path), ref_path)

    # 1. Discover OHRC pairs (*_source_at_5m.tif)
    ohrc_sources = sorted(
        glob.glob(os.path.join(base_dir, "**", "*_source_at_5m.tif"), recursive=True)
    )
    for src_path in ohrc_sources:
        ref_path = _find_reference_for_source(
            src_path, "_reference_at_5m.tif", ohrc_ref_index
        )
        if not ref_path or not os.path.exists(ref_path):
            continue

        base_prefix = src_path[: -len("_source_at_5m.tif")]
        xml_path = _find_exact_xml(base_prefix)
        metadata = parse_isac_xml(xml_path) if xml_path and os.path.exists(xml_path) else None

        with rasterio.open(src_path) as s_src, rasterio.open(ref_path) as r_src:
            s_shape = (s_src.height, s_src.width)
            r_shape = (r_src.height, r_src.width)
            s_dtype = str(s_src.dtypes[0])
            r_dtype = str(r_src.dtypes[0])
            ref_crs = str(r_src.crs) if r_src.crs else "Unknown"
            ref_res = _raster_reference_gsd_m(r_src)

        pair_id = os.path.basename(base_prefix).rstrip("_")
        quality_flags = list(metadata.quality_flags) if metadata else []
        is_night = metadata.is_night_pass if metadata else False

        pairs.append(
            SIHDatasetPair(
                pair_id=pair_id,
                instrument="OHRC",
                source_path=src_path,
                reference_path=ref_path,
                xml_path=xml_path,
                metadata=metadata,
                source_gsd_m=5.0,  # Official downsampled 5m benchmark
                reference_gsd_m=ref_res,
                source_shape=s_shape,
                reference_shape=r_shape,
                source_dtype=s_dtype,
                reference_dtype=r_dtype,
                reference_crs=ref_crs,
                is_night_pass=is_night,
                quality_flags=quality_flags,
            )
        )

    # 2. Discover IIRS pairs (*_source.tif)
    iirs_sources = sorted(
        p
        for p in glob.glob(os.path.join(base_dir, "**", "*_source.tif"), recursive=True)
        if "at_5m" not in p
    )
    for src_path in iirs_sources:
        ref_path = _find_reference_for_source(
            src_path, "_reference.tif", iirs_ref_index
        )
        if not ref_path or not os.path.exists(ref_path):
            continue

        base_prefix = src_path[: -len("_source.tif")]
        xml_path = _find_exact_xml(base_prefix)
        metadata = parse_isac_xml(xml_path) if xml_path and os.path.exists(xml_path) else None

        with rasterio.open(src_path) as s_src, rasterio.open(ref_path) as r_src:
            s_shape = (s_src.height, s_src.width)
            r_shape = (r_src.height, r_src.width)
            s_dtype = str(s_src.dtypes[0])
            r_dtype = str(r_src.dtypes[0])
            ref_crs = str(r_src.crs) if r_src.crs else "Unknown"
            ref_res_m = _raster_reference_gsd_m(r_src)

        source_gsd = metadata.resolution_m_px if (metadata and metadata.resolution_m_px) else 80.0
        pair_id = os.path.basename(base_prefix).rstrip("_")
        quality_flags = list(metadata.quality_flags) if metadata else []

        pairs.append(
            SIHDatasetPair(
                pair_id=pair_id,
                instrument="IIRS",
                source_path=src_path,
                reference_path=ref_path,
                xml_path=xml_path,
                metadata=metadata,
                source_gsd_m=float(source_gsd),
                reference_gsd_m=float(ref_res_m),
                source_shape=s_shape,
                reference_shape=r_shape,
                source_dtype=s_dtype,
                reference_dtype=r_dtype,
                reference_crs=ref_crs,
                is_night_pass=metadata.is_night_pass if metadata else False,
                quality_flags=quality_flags,
            )
        )

    return pairs


def _read_raster_with_nodata(
    path: str, window: tuple[int, int, int, int] | None = None
) -> tuple[np.ndarray, np.ndarray | None, float | None]:
    """Read raster (H, W, C), masking nodata pixels.

    Args:
        path: Raster path.
        window: Optional (row, col, height, width) window.

    Returns:
        (array, valid_mask, nodata). ``valid_mask`` is None when all pixels
        are valid (or the source has no explicit nodata/mask metadata).
    """
    with rasterio.open(path) as src:
        win = None
        if window is not None:
            row, col, height, width = (int(v) for v in window)
            win = Window(col, row, width, height)
        data = src.read(window=win)  # (C, H, W)
        masks = src.read_masks(window=win)  # (C, H, W) uint8 0 or 255
        nodata = src.nodata
        arr = np.moveaxis(data, 0, -1).copy()

    invalid_chw = masks == 0
    valid_mask = None
    if np.any(invalid_chw):
        invalid_hwc = np.moveaxis(invalid_chw, 0, -1)
        valid_mask = ~np.any(invalid_chw, axis=0)
        if np.issubdtype(arr.dtype, np.floating):
            arr[invalid_hwc] = np.nan
        else:
            arr[invalid_hwc] = 0
    return arr, valid_mask, nodata


def load_sih_image_pair(
    pair: SIHDatasetPair,
    window: tuple[int, int, int, int] | None = None,
    *,
    source_window: tuple[int, int, int, int] | None = None,
    reference_window: tuple[int, int, int, int] | None = None,
) -> tuple[ImageData, ImageData]:
    """Load source and reference rasters preserving native dtypes and values.

    Args:
        pair: Verified SIHDatasetPair.
        window: Optional (row, col, height, width) native pixel window applied
            to both rasters when per-raster windows are not provided.
        source_window: Optional source-only (row, col, height, width) window.
        reference_window: Optional reference-only (row, col, height, width) window.

    Returns:
        Tuple of (source_image_data, reference_image_data).
    """
    s_win = source_window if source_window is not None else window
    r_win = reference_window if reference_window is not None else window
    s_arr, s_valid, s_nodata = _read_raster_with_nodata(pair.source_path, s_win)
    r_arr, r_valid, r_nodata = _read_raster_with_nodata(pair.reference_path, r_win)

    s_bounds = None
    if pair.metadata and "topleft" in pair.metadata.corners_geo:
        c = pair.metadata.corners_geo
        corners = [v for v in c.values()]
        s_bounds = (
            min(p[0] for p in corners),
            min(p[1] for p in corners),
            max(p[0] for p in corners),
            max(p[1] for p in corners),
        )

    s_prov = (
        "xml_companion"
        if (pair.xml_path and os.path.exists(pair.xml_path) and pair.metadata)
        else "sensor_profile"
    )
    ref_upper = os.path.basename(pair.reference_path).upper()
    if "M1" in ref_upper and pair.instrument != "OHRC":
        r_prov = "lroc_catalog"
    else:
        try:
            with rasterio.open(pair.reference_path) as r_src:
                has_georef = bool(
                    r_src.crs is not None
                    and r_src.transform is not None
                    and not r_src.transform.is_identity
                )
        except Exception:
            has_georef = False
        r_prov = "geotiff_transform" if has_georef else "sensor_profile"

    s_meta = ImageMetadata(
        instrument=pair.instrument,
        acquisition_time=pair.metadata.acquisition_time if pair.metadata else None,
        resolution_m_per_px=pair.source_gsd_m,
        sun_azimuth_deg=pair.metadata.sun_azimuth_deg if pair.metadata else None,
        sun_elevation_deg=pair.metadata.sun_elevation_deg if pair.metadata else None,
        geographic_bounds=s_bounds,
        projection=pair.metadata.projection if pair.metadata else None,
        source_path=pair.source_path,
        resolution_provenance=s_prov,
        nodata=s_nodata,
    )

    r_meta = ImageMetadata(
        instrument="LRO_WAC" if pair.instrument == "IIRS" else "LRO_NAC",
        acquisition_time=None,
        resolution_m_per_px=pair.reference_gsd_m,
        sun_azimuth_deg=None,
        sun_elevation_deg=None,
        geographic_bounds=None,
        projection=pair.reference_crs,
        source_path=pair.reference_path,
        resolution_provenance=r_prov,
        nodata=r_nodata,
    )

    return (
        ImageData(array=s_arr, path=pair.source_path, metadata=s_meta, valid_mask=s_valid),
        ImageData(array=r_arr, path=pair.reference_path, metadata=r_meta, valid_mask=r_valid),
    )
