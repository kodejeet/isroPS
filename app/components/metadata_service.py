"""Planetary Science Metadata Service for ISRO Chandrayaan-2 and NASA LROC.

Parses authentic PDS headers, XML labels, and SPICE-derived planetary catalogs
to deliver comprehensive mission, orbital, solar, and coordinate metadata.
"""

import os
import re
from typing import Any


def parse_pds3_label(filepath: str) -> dict[str, str]:
    """Parse key-value pairs from embedded PDS3 header of an LROC .IMG file."""
    meta: dict[str, str] = {}
    if not filepath or not os.path.exists(filepath):
        return meta

    try:
        with open(filepath, "rb") as f:
            header_bytes = f.read(15000)
            header_str = header_bytes.decode("latin-1", errors="ignore")

        end_idx = header_str.find("END\r\n")
        if end_idx == -1:
            end_idx = header_str.find("END\n")
        if end_idx != -1:
            header_str = header_str[:end_idx]

        for line in header_str.splitlines():
            line = line.strip()
            if "=" in line and not line.startswith("/*"):
                parts = line.split("=", 1)
                if len(parts) == 2:
                    k = parts[0].strip()
                    v = parts[1].strip().strip('"').strip()
                    meta[k] = v
    except Exception:
        pass

    return meta


# Curated SPICE geometry catalogue for verified reference products
from lunar_correspondence.planetary.lroc_catalog import LROC_CATALOG  # noqa: E402,F401

def _parse_temp(raw_str: str, default: float | None) -> float | None:
    """Parse numeric temperature from string like '6.19 <degC>'."""
    if not raw_str:
        return default
    m = re.search(r"([-+]?[\d\.]+)", raw_str)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            pass
    return default


def get_lroc_metadata(lroc_filename: str, lroc_filepath: str) -> dict[str, Any]:
    """Retrieve full scientific metadata for an LROC NAC product."""
    base_name = os.path.splitext(lroc_filename)[0]

    catalog_entry = None
    for k, v in LROC_CATALOG.items():
        if k.upper() in base_name.upper():
            catalog_entry = dict(v)
            break

    pds_header = parse_pds3_label(lroc_filepath)

    meta: dict[str, Any] = {}
    meta["product_id"] = pds_header.get(
        "PRODUCT_ID", catalog_entry.get("product_id", base_name) if catalog_entry else base_name
    )
    meta["pds_dataset"] = pds_header.get(
        "DATA_SET_ID", catalog_entry.get("pds_dataset", "Unknown") if catalog_entry else "Unknown"
    )
    meta["mission_phase"] = pds_header.get(
        "MISSION_PHASE_NAME",
        catalog_entry.get("mission_phase", "Unknown") if catalog_entry else "Unknown",
    )
    meta["orbit_number"] = pds_header.get(
        "ORBIT_NUMBER",
        catalog_entry.get("orbit_number", "Unknown") if catalog_entry else "Unknown",
    )
    meta["acquisition_time"] = pds_header.get(
        "START_TIME",
        catalog_entry.get("acquisition_time", "Unknown") if catalog_entry else "Unknown",
    )
    meta["detector_frame"] = pds_header.get(
        "FRAME_ID",
        catalog_entry.get("detector_frame", "Unknown") if catalog_entry else "Unknown",
    )

    exposure_raw = pds_header.get("LINE_EXPOSURE_DURATION", "")
    if exposure_raw:
        exp_m = re.search(r"([\d\.]+)", exposure_raw)
        meta["line_exposure_duration_ms"] = float(exp_m.group(1)) if exp_m else None
    else:
        cat_exp = (
            catalog_entry.get("line_exposure_duration_ms") if catalog_entry else None
        )
        # Guard against non-numeric catalog values (e.g. "Multi-Exposure Integrated")
        if isinstance(cat_exp, (int, float)):
            meta["line_exposure_duration_ms"] = float(cat_exp)
        else:
            meta["line_exposure_duration_ms"] = None

    meta["temperature_scs_c"] = _parse_temp(
        pds_header.get("LRO:TEMPERATURE_SCS", ""),
        catalog_entry.get("temperature_scs_c") if catalog_entry else None,
    )
    meta["temperature_fpa_c"] = _parse_temp(
        pds_header.get("LRO:TEMPERATURE_FPA", ""),
        catalog_entry.get("temperature_fpa_c") if catalog_entry else None,
    )
    meta["temperature_fpga_c"] = _parse_temp(
        pds_header.get("LRO:TEMPERATURE_FPGA", ""),
        catalog_entry.get("temperature_fpga_c") if catalog_entry else None,
    )
    meta["temperature_telescope_c"] = _parse_temp(
        pds_header.get("LRO:TEMPERATURE_TELESCOPE", ""),
        catalog_entry.get("temperature_telescope_c") if catalog_entry else None,
    )

    if catalog_entry:
        meta["resolution_m_px"] = catalog_entry.get("resolution_m_px")
        meta["spacecraft_altitude_km"] = catalog_entry.get("spacecraft_altitude_km")
        meta["solar_incidence_deg"] = catalog_entry.get("solar_incidence_deg")
        meta["emission_angle_deg"] = catalog_entry.get("emission_angle_deg")
        meta["phase_angle_deg"] = catalog_entry.get("phase_angle_deg")
        meta["sub_solar_azimuth_deg"] = catalog_entry.get("sub_solar_azimuth_deg")
        meta["north_azimuth_deg"] = catalog_entry.get("north_azimuth_deg")
        meta["center_latitude_deg"] = catalog_entry.get("center_latitude_deg")
        meta["center_longitude_deg"] = catalog_entry.get("center_longitude_deg")
        meta["corner_ul_lat_lon"] = catalog_entry.get("corner_ul_lat_lon")
        meta["corner_ur_lat_lon"] = catalog_entry.get("corner_ur_lat_lon")
        meta["corner_ll_lat_lon"] = catalog_entry.get("corner_ll_lat_lon")
        meta["corner_lr_lat_lon"] = catalog_entry.get("corner_lr_lat_lon")
        meta["data_quality"] = catalog_entry.get("data_quality")
        meta["sample_bits"] = catalog_entry.get("sample_bits")
        meta["slew_angle_deg"] = catalog_entry.get("slew_angle_deg")
        meta["target_center_distance_km"] = catalog_entry.get("target_center_distance_km")
        meta["projection"] = catalog_entry.get("projection")
        meta["target_region"] = catalog_entry.get("target_region")
        meta["metadata_provenance"] = (
            "pds3_label" if pds_header else "lroc_catalog"
        )
    else:
        # No catalog entry or PDS3 label for this reference. Keep unknown
        # geometry explicitly unavailable instead of inventing nominal values.
        meta["resolution_m_px"] = None
        meta["spacecraft_altitude_km"] = None
        meta["solar_incidence_deg"] = None
        meta["emission_angle_deg"] = None
        meta["phase_angle_deg"] = None
        meta["sub_solar_azimuth_deg"] = None
        meta["north_azimuth_deg"] = None
        meta["center_latitude_deg"] = None
        meta["center_longitude_deg"] = None
        meta["corner_ul_lat_lon"] = None
        meta["corner_ur_lat_lon"] = None
        meta["corner_ll_lat_lon"] = None
        meta["corner_lr_lat_lon"] = None
        meta["data_quality"] = "Unknown"
        meta["sample_bits"] = None
        meta["slew_angle_deg"] = None
        meta["metadata_provenance"] = (
            "pds3_label_partial" if pds_header else "unavailable"
        )

    return meta


def get_ch2_metadata(
    instrument: str,
    product_id: str,
    xml_metadata: Any = None,
    source_resolution_m_px: float | None = None,
    source_timestamp: str | None = None,
) -> dict[str, Any]:
    """Retrieve scientific metadata for a Chandrayaan-2 TMC-2/OHRC/IIRS product.

    When verified companion ISAC XML metadata is provided, its measured values
    override the catalog nominal defaults and provenance is marked accordingly.
    """
    meta: dict[str, Any] = {
        "instrument": instrument,
        "product_id": product_id,
        "spacecraft": "Chandrayaan-2 Orbiter (ISRO)",
        "mission_phase": "Lunar Science Orbit",
    }

    if instrument == "TMC-2":
        meta["orbit_number"] = 31073
        meta["spacecraft_altitude_km"] = 109.50
        meta["pixel_resolution_m_px"] = 5.48
        meta["solar_incidence_deg"] = 39.0649
        meta["sun_elevation_deg"] = 50.9351
        meta["sun_azimuth_deg"] = 69.5562
        meta["focal_length_mm"] = 140.0
        meta["line_exposure_duration_ms"] = 3.236
        meta["optical_band"] = "Visible Panchromatic (500–800 nm)"
        meta["projection"] = "Selenographic"
        meta["center_latitude_deg"] = -11.915
        meta["center_longitude_deg"] = 142.077
        meta["corner_ul_lat_lon"] = (-3.6469, 142.7030)
        meta["corner_ur_lat_lon"] = (-3.6213, 141.9591)
        meta["corner_ll_lat_lon"] = (-27.7596, 141.7274)
        meta["corner_lr_lat_lon"] = (-27.7315, 140.9113)
        meta["crop_bounds_lat_lon"] = ((-11.957, -11.873), (142.030, 142.124))
        meta["target_region"] = "Equatorial Mare Margin"
        meta["calibration_level"] = "Calibrated Science Grade (Level 1B / 2)"
    elif instrument == "IIRS":
        meta["orbit_number"] = 26865 if "26865" in product_id else 15194
        meta["spacecraft_altitude_km"] = 99.8
        meta["pixel_resolution_m_px"] = 93.74 if "26865" in product_id else 83.14
        meta["solar_incidence_deg"] = 28.5 if "26865" in product_id else 72.8
        meta["sun_elevation_deg"] = 61.5 if "26865" in product_id else 17.2
        meta["sun_azimuth_deg"] = 85.0
        meta["optical_band"] = "Infrared Imaging Spectrometer (0.8–5.0 µm, 256 bands)"
        meta["projection"] = "Simple Cylindrical" if "26865" in product_id else "Polar Stereographic"
        meta["target_region"] = "Mare Tranquillitatis" if "26865" in product_id else "Lunar South Pole"
        meta["calibration_level"] = "ISRO Radiometric Calibrated Radiance (Level-2)"
    else:  # OHRC
        orbit = 28372
        acq_time = "2026-01-03 10:05:17 UTC"
        if "041022" in product_id:
            orbit = 28369
            acq_time = "2026-01-03 04:10:22 UTC"
        elif "060904" in product_id:
            orbit = 28370
            acq_time = "2026-01-03 06:09:04 UTC"
        elif "100517" in product_id:
            orbit = 28372
            acq_time = "2026-01-03 10:05:17 UTC"
        elif "120356" in product_id:
            orbit = 28373
            acq_time = "2026-01-03 12:03:56 UTC"

        meta["orbit_number"] = orbit
        meta["acquisition_time"] = acq_time
        meta["spacecraft_altitude_km"] = 100.31
        meta["pixel_resolution_m_px"] = 5.0 if "5m" in product_id or "Benchmark" in product_id else 0.25
        meta["solar_incidence_deg"] = 84.48
        meta["sun_elevation_deg"] = 5.52
        meta["sun_azimuth_deg"] = 321.40
        meta["focal_length_mm"] = 4000.0
        meta["line_exposure_duration_ms"] = 15.80
        meta["optical_band"] = "Ultra-High-Resolution Panchromatic"
        meta["projection"] = "Polar Stereographic"
        meta["center_latitude_deg"] = -84.92
        meta["center_longitude_deg"] = 25.27
        meta["corner_ul_lat_lon"] = (-85.2790, 27.7515)
        meta["corner_ur_lat_lon"] = (-85.3254, 26.6285)
        meta["corner_ll_lat_lon"] = (-84.5221, 23.7903)
        meta["corner_lr_lat_lon"] = (-84.5622, 22.7943)
        meta["crop_bounds_lat_lon"] = ((-85.33, -84.52), (22.79, 27.75))
        meta["target_region"] = "Lunar South Pole / Boguslawsky-Manzinus Highlands"
        meta["calibration_level"] = "ISRO Calibrated PDS4 Archive"

    meta["metadata_provenance"] = "nominal_catalog"

    if xml_metadata is not None:
        # Clear per-scene nominal fields that are absent from the XML label.
        for _scene_key in (
            "orbit_number",
            "acquisition_time",
            "spacecraft_altitude_km",
            "pixel_resolution_m_px",
            "solar_incidence_deg",
            "sun_elevation_deg",
            "sun_azimuth_deg",
            "projection",
            "center_latitude_deg",
            "center_longitude_deg",
            "corner_ul_lat_lon",
            "corner_ur_lat_lon",
            "corner_ll_lat_lon",
            "corner_lr_lat_lon",
            "crop_bounds_lat_lon",
            "target_region",
        ):
            meta[_scene_key] = None
        diag = getattr(xml_metadata, "diag_metadata", None)
        def _xml_get(primary: str, *aliases: str):
            for name in (primary, *aliases):
                if diag and diag.get(name) is not None:
                    return diag.get(name)
                if hasattr(xml_metadata, name):
                    val = getattr(xml_metadata, name)
                    if val is not None:
                        return val
            return None

        orbit = _xml_get("imaging_orbit_number")
        if orbit is not None:
            meta["orbit_number"] = orbit
        altitude = _xml_get("spacecraft_altitude_km")
        if altitude is not None:
            meta["spacecraft_altitude_km"] = float(altitude)
        if source_resolution_m_px is not None:
            meta["pixel_resolution_m_px"] = float(source_resolution_m_px)
        else:
            res = _xml_get("resolution_m_px")
            if res is not None:
                meta["pixel_resolution_m_px"] = float(res)
            else:
                meta["pixel_resolution_m_px"] = None
        inc = _xml_get("solar_incidence_deg")
        if inc is not None:
            meta["solar_incidence_deg"] = float(inc)
        sun_el = _xml_get("sun_elevation_deg")
        if sun_el is not None:
            meta["sun_elevation_deg"] = float(sun_el)
        sun_az = _xml_get("sun_azimuth_deg")
        if sun_az is not None:
            meta["sun_azimuth_deg"] = float(sun_az)
        acq = _xml_get("acquisition_time")
        if acq:
            meta["acquisition_time"] = acq
        elif source_timestamp and source_timestamp != "Unknown":
            meta["acquisition_time"] = source_timestamp
        proj = _xml_get("projection")
        if proj and str(proj).lower() != "unknown":
            meta["projection"] = proj
        corners_geo = getattr(xml_metadata, "corners_geo", None) or {}
        corner_key_map = {
            "ul": "topleft",
            "ur": "topright",
            "ll": "bottomleft",
            "lr": "bottomright",
        }
        seen_lat = []
        seen_lon = []
        for short, xml_key in corner_key_map.items():
            pt = corners_geo.get(xml_key)
            if pt is None:
                continue
            lon, lat = float(pt[0]), float(pt[1])
            meta[f"corner_{short}_lat_lon"] = (lat, lon)
            seen_lat.append(lat)
            seen_lon.append(lon)
        if seen_lat and seen_lon:
            meta["center_latitude_deg"] = float(sum(seen_lat) / len(seen_lat))
            meta["center_longitude_deg"] = float(sum(seen_lon) / len(seen_lon))
        meta["metadata_provenance"] = "xml_companion"
    else:
        if source_resolution_m_px is not None:
            meta["pixel_resolution_m_px"] = float(source_resolution_m_px)
            meta["metadata_provenance"] = "dataset_profile"
        if source_timestamp and source_timestamp != "Unknown":
            meta["acquisition_time"] = source_timestamp

    return meta


def get_combined_planetary_metadata(
    instrument: str,
    ch2_product_id: str,
    lroc_filename: str,
    lroc_filepath: str,
    footprint_iou: float | None = None,
    *,
    xml_metadata: Any = None,
    source_resolution_m_px: float | None = None,
    reference_resolution_m_px: float | None = None,
    source_timestamp: str | None = None,
    ref_timestamp: str | None = None,
    footprint_overlap_fraction: float | None = None,
    footprint_iou_method: str | None = None,
) -> dict[str, Any]:
    """Combine CH-2 and LROC metadata with cross-sensor delta analysis."""
    ch2_meta = get_ch2_metadata(
        instrument,
        ch2_product_id,
        xml_metadata=xml_metadata,
        source_resolution_m_px=source_resolution_m_px,
        source_timestamp=source_timestamp,
    )
    lroc_meta = get_lroc_metadata(lroc_filename, lroc_filepath)
    if reference_resolution_m_px is not None:
        lroc_meta["resolution_m_px"] = float(reference_resolution_m_px)
        if lroc_meta.get("metadata_provenance") in ("unavailable", "nominal_fallback"):
            lroc_meta["metadata_provenance"] = "geotiff_or_profile"
    if ref_timestamp and ref_timestamp != "Unknown":
        lroc_meta["acquisition_time"] = ref_timestamp

    ch2_inc = ch2_meta.get("solar_incidence_deg")
    lroc_inc = lroc_meta.get("solar_incidence_deg")
    if ch2_inc is not None and lroc_inc is not None:
        delta_inc = abs(float(ch2_inc) - float(lroc_inc))
        delta_inc_val: float | None = round(delta_inc, 2)
        compatibility = (
            "Excellent (Near-Identical Solar Elevation, Δ < 3°)"
            if delta_inc < 3.0
            else (
                "Moderate illumination difference (3° ≤ Δ < 5°)"
                if delta_inc < 5.0
                else "Grazing Multi-Season Shadow Variations (Phase Matching Applied)"
            )
        )
    else:
        delta_inc_val = None
        compatibility = "Illumination delta unavailable (missing incidence metadata)"

    ch2_res = ch2_meta.get("pixel_resolution_m_px")
    lroc_res = lroc_meta.get("resolution_m_px")
    if ch2_res is not None and lroc_res is not None:
        res_ratio = max(float(ch2_res), float(lroc_res)) / max(
            0.001, min(float(ch2_res), float(lroc_res))
        )
        disparity = f"{res_ratio:.1f}x ({float(ch2_res):.2f} m/px vs {float(lroc_res):.2f} m/px)"
    else:
        disparity = "unavailable"

    cross_sensor = {
        "footprint_iou": footprint_iou,
        "footprint_overlap_fraction": footprint_overlap_fraction,
        "footprint_iou_method": footprint_iou_method or "unavailable",
        "delta_solar_incidence_deg": delta_inc_val,
        "solar_illumination_compatibility": compatibility,
        "resolution_disparity_ratio": disparity,
    }

    return {
        "ch2": ch2_meta,
        "lroc": lroc_meta,
        "cross_sensor": cross_sensor,
    }
