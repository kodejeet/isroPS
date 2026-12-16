"""ISAC / PDS4 Chandrayaan-2 XML metadata parser for OHRC, IIRS and TMC-2.

Parses official ISRO ISDA/ISAC XML metadata and PDS4-style namespaced TMC-2
XML labels, extracting:
- Orbital geometry and spacecraft attitude (orbit number, altitude, roll/pitch/yaw)
- Solar illumination (elevation, azimuth, incidence)
- Sensor dimensions and detector health diagnostics
- Geographic (lon/lat) and projected (Easting/Northing) corner coordinates
- Automatic scene quality screening (e.g. night-pass detection)
"""

from dataclasses import dataclass, field
import os
import re
import xml.etree.ElementTree as ET


@dataclass
class ISACMetadata:
    """Parsed metadata from Chandrayaan-2 product XML (ISAC or PDS4)."""

    job_id: str
    product_id: str
    instrument: str  # "OHRC", "IIRS", "TMC-2" etc.
    imaging_orbit_number: int | None = None
    spacecraft_altitude_km: float | None = None
    resolution_m_px: float | None = None
    sun_elevation_deg: float | None = None
    sun_azimuth_deg: float | None = None
    solar_incidence_deg: float | None = None
    roll_deg: float | None = None
    pitch_deg: float | None = None
    yaw_deg: float | None = None
    projection: str = "Unknown"
    reference_used: str = "System"
    corners_geo: dict[str, tuple[float, float]] = field(default_factory=dict)
    corners_projected: dict[str, tuple[float, float]] = field(default_factory=dict)
    raw_qube_height: int | None = None
    raw_qube_width: int | None = None
    line_loss_pct: float | None = None
    detector_temp_k: float | None = None
    dewar_temp_c: float | None = None
    is_night_pass: bool = False
    quality_flags: list[str] = field(default_factory=list)
    acquisition_time: str | None = None


def _safe_float(text: str | None) -> float | None:
    if text is None or not str(text).strip():
        return None
    try:
        return float(str(text).strip())
    except (TypeError, ValueError):
        return None


def _safe_int(text: str | None) -> int | None:
    if text is None or not str(text).strip():
        return None
    try:
        return int(float(str(text).strip()))
    except (TypeError, ValueError):
        return None


def _local_name(tag: str) -> str:
    """Return XML local tag name without namespace or prefix."""
    if "}" in tag:
        tag = tag.rsplit("}", 1)[-1]
    if ":" in tag:
        tag = tag.split(":", 1)[-1]
    return tag


def parse_isac_xml(xml_path: str) -> ISACMetadata:
    """Parse an ISAC or PDS4 Chandrayaan-2 XML file into structured metadata.

    Namespace prefixes (e.g. ``isda:``) and XML namespaces are ignored so both
    ISAC OHRC/IIRS labels and PDS4 TMC-2 labels are parsed consistently.
    """
    if not os.path.exists(xml_path):
        raise FileNotFoundError(f"XML metadata file not found: {xml_path}")

    tree = ET.parse(xml_path)
    root = tree.getroot()

    # Build first-non-empty local-name text lookup (namespace agnostic).
    values: dict[str, str] = {}
    for elem in root.iter():
        name = _local_name(elem.tag)
        text = (elem.text or "").strip()
        if name and text and name not in values:
            values[name] = text

    def get_text(*tags: str) -> str | None:
        for tag in tags:
            if tag in values:
                return values[tag]
        return None

    base_upper = os.path.basename(xml_path).upper()
    title_upper = (values.get("title", "") + " " + values.get("mission", "")).upper()
    instrument = "UNKNOWN"
    if (
        "OHR" in base_upper
        or "OHR" in title_upper
        or any(k.startswith("ohr") or "OHR" in k for k in values)
    ):
        instrument = "OHRC"
    elif "TMC" in base_upper or "TMC" in title_upper or "TMC" in values.get("logical_identifier", "").upper():
        instrument = "TMC-2"
    elif (
        "IIR" in base_upper
        or "IIRS" in title_upper
        or "raw_qube_image_height" in values
        or "raw_qube_image_width" in values
    ):
        instrument = "IIRS"

    job_id = get_text("job_id", "logical_identifier", "product_id") or os.path.basename(xml_path)
    product_id = (
        get_text("product_id", "logical_identifier", "level0_dataset", "dataset_id")
        or job_id
    )

    orbit_num = _safe_int(
        get_text("imaging_orbit_number", "orbit_number")
    ) or _safe_int(get_text("dumping_orbit_number"))
    altitude_km = _safe_float(
        get_text("spacecraft_altitude_in_km", "spacecraft_altitude")
    )
    resolution_m = _safe_float(
        get_text(
            "Resolution_in_meter",
            "pixel_resolution",
            "spatial_resolution",
            "spatial_resolution_m",
            "resolution_in_meter",
        )
    )

    sun_elev = _safe_float(
        get_text("Sun_elevation_in_degree", "sun_elevation", "sun_elevation_deg")
    )
    sun_azim = _safe_float(
        get_text("Sun_azimuth_in_degree", "sun_azimuth", "sun_azimuth_deg")
    )
    solar_inc = _safe_float(
        get_text(
            "Solar_incidence_angle_in_degree",
            "solar_incidence",
            "solar_incidence_angle",
        )
    )

    roll = _safe_float(get_text("Roll_in_degree", "roll"))
    pitch = _safe_float(get_text("Pitch_in_degree", "pitch"))
    yaw = _safe_float(get_text("Yaw_in_degree", "yaw"))

    projection = get_text("projection", "map_projection") or "Unknown"
    reference_used = get_text("ReferenceUsed", "reference_used") or "System"

    acquisition_time = get_text(
        "start_date_time", "StartTime", "start_time_utc", "acquisition_time"
    )

    # IIRS specific diagnostics
    qube_height = _safe_int(
        get_text("raw_qube_image_height", "source_image_lines")
    )
    qube_width = _safe_int(
        get_text("raw_qube_image_width", "source_image_samples")
    )
    line_loss = _safe_float(
        get_text(
            "line_loss_percentage",
            "reconstructible_line_loss_percentage",
            "non_reconstructible_line_loss_percentage",
        )
    )
    det_temp = _safe_float(
        get_text("detector_temperature_kelvin", "detector_temperature")
    )
    dewar_temp = _safe_float(get_text("dewar_vwt_temperature", "dewar_temperature"))

    # Extract corners (ISAC uses topleft_*, PDS4 uses upper_left_*).
    corners_geo: dict[str, tuple[float, float]] = {}
    corners_projected: dict[str, tuple[float, float]] = {}
    corner_aliases = {
        "topleft": ("topleft", "upper_left"),
        "topright": ("topright", "upper_right"),
        "bottomleft": ("bottomleft", "lower_left"),
        "bottomright": ("bottomright", "lower_right"),
    }
    for pos, aliases in corner_aliases.items():
        for alias in aliases:
            lat = _safe_float(get_text(f"{alias}_latitude"))
            lon = _safe_float(get_text(f"{alias}_longitude"))
            if lat is not None and lon is not None:
                corners_geo[pos] = (lon, lat)
                break
        for alias in aliases:
            # ISAC projected corners store easting in *_longitude_en and
            # northing in *_latitude_en (historical naming).
            northing = _safe_float(get_text(f"{alias}_latitude_en"))
            easting = _safe_float(get_text(f"{alias}_longitude_en"))
            if easting is not None and northing is not None:
                corners_projected[pos] = (easting, northing)
                break

    quality_flags: list[str] = []
    is_night = False
    if sun_elev is not None and sun_elev < 0.0:
        is_night = True
        quality_flags.append("INSUFFICIENT_ILLUMINATION")

    if line_loss is not None and line_loss > 5.0:
        quality_flags.append("HIGH_LINE_LOSS")

    if det_temp is not None and det_temp > 120.0:
        quality_flags.append("ELEVATED_DETECTOR_TEMPERATURE")

    return ISACMetadata(
        job_id=job_id,
        product_id=product_id,
        instrument=instrument,
        imaging_orbit_number=orbit_num,
        spacecraft_altitude_km=altitude_km,
        resolution_m_px=resolution_m,
        sun_elevation_deg=sun_elev,
        sun_azimuth_deg=sun_azim,
        solar_incidence_deg=solar_inc,
        roll_deg=roll,
        pitch_deg=pitch,
        yaw_deg=yaw,
        projection=projection,
        reference_used=reference_used,
        corners_geo=corners_geo,
        corners_projected=corners_projected,
        raw_qube_height=qube_height,
        raw_qube_width=qube_width,
        line_loss_pct=line_loss,
        detector_temp_k=det_temp,
        dewar_temp_c=dewar_temp,
        is_night_pass=is_night,
        quality_flags=quality_flags,
        acquisition_time=acquisition_time,
    )
