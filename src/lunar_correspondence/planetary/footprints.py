"""Spatial footprint overlap detection utilities."""

from typing import Any
import numpy as np


def calculate_footprint_intersection(
    bounds1: tuple[float, float, float, float],
    bounds2: tuple[float, float, float, float],
) -> tuple[float, float, float, float] | None:
    """Compute bounding box intersection between two image geographical footprints.

    Args:
        bounds1: (min_lon1, min_lat1, max_lon1, max_lat1)
        bounds2: (min_lon2, min_lat2, max_lon2, max_lat2)

    Returns:
        Intersection (min_lon, min_lat, max_lon, max_lat) or None if no overlap.
    """
    min_lon = max(bounds1[0], bounds2[0])
    min_lat = max(bounds1[1], bounds2[1])
    max_lon = min(bounds1[2], bounds2[2])
    max_lat = min(bounds1[3], bounds2[3])

    if min_lon < max_lon and min_lat < max_lat:
        return (min_lon, min_lat, max_lon, max_lat)
    return None


def estimate_geospatial_roi(
    metadata: Any,
    reference_path: str,
    margin_px: int = 64,
) -> tuple[int, int, int, int] | None:
    """Estimate pixel bounding box (min_y, min_x, max_y, max_x) in reference raster.

    Uses XML corner coordinates (projected easting/northing or geographic lon/lat)
    and the reference GeoTIFF inverse affine geotransform.

    Args:
        metadata: ISACMetadata or object containing corners_geo / corners_projected.
        reference_path: Path to georeferenced reference GeoTIFF file.
        margin_px: Pixel margin padding around the computed footprint.

    Returns:
        (min_y, min_x, max_y, max_x) slice coordinates in reference raster, or None.
    """
    import os
    import rasterio

    if not os.path.exists(reference_path):
        return None

    try:
        with rasterio.open(reference_path) as ref_src:
            if not ref_src.transform or ref_src.transform.is_identity:
                return None

            inv_transform = ~ref_src.transform
            h, w = ref_src.height, ref_src.width
            pixel_scale = abs(ref_src.transform[0])
            is_meter_coords = (pixel_scale >= 1.0) or (ref_src.crs and ref_src.crs.is_projected)

            corners: dict[str, tuple[float, float]] = {}
            if getattr(metadata, "corners_projected", None) and len(metadata.corners_projected) >= 3 and is_meter_coords:
                corners = metadata.corners_projected
            elif getattr(metadata, "corners_geo", None) and len(metadata.corners_geo) >= 3:
                corners = metadata.corners_geo


            if not corners:
                return None

            cols: list[float] = []
            rows: list[float] = []
            for _pos, (x_coord, y_coord) in corners.items():
                c = (
                    inv_transform.a * x_coord
                    + inv_transform.b * y_coord
                    + inv_transform.c
                )
                r = (
                    inv_transform.d * x_coord
                    + inv_transform.e * y_coord
                    + inv_transform.f
                )
                cols.append(c)
                rows.append(r)

            min_c = max(0, int(np.floor(min(cols))) - margin_px)
            max_c = min(w, int(np.ceil(max(cols))) + margin_px)
            min_r = max(0, int(np.floor(min(rows))) - margin_px)
            max_r = min(h, int(np.ceil(max(rows))) + margin_px)

            if max_c > min_c and max_r > min_r:
                return (min_r, min_c, max_r, max_c)
            return None
    except Exception:
        return None



def _polygon_area(polygon: list[tuple[float, float]], lat_lon: bool = False) -> float:
    """Absolute area of a 2-D polygon using the shoelace formula.

    For geographic lon/lat polygons, longitude spans are weighted by the cosine
    of the mean latitude so that overlap fractions remain physically meaningful.
    """
    if len(polygon) < 3:
        return 0.0
    area = 0.0
    n = len(polygon)
    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    area = abs(area) * 0.5
    if lat_lon and area > 0.0:
        mean_lat = float(np.mean([p[1] for p in polygon]))
        area *= max(1e-6, float(np.cos(np.radians(mean_lat))))
    return float(area)


def _clip_polygon(
    subject: list[tuple[float, float]],
    clip: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Sutherland-Hodgman clipping of a polygon against a convex clip polygon."""
    if len(subject) < 3 or len(clip) < 3:
        return []

    def signed_area(poly: list[tuple[float, float]]) -> float:
        return 0.5 * sum(
            poly[i][0] * poly[(i + 1) % len(poly)][1]
            - poly[(i + 1) % len(poly)][0] * poly[i][1]
            for i in range(len(poly))
        )

    # Ensure clip polygon orientation is positive for consistent inside test.
    clip_poly = list(clip)
    if signed_area(clip_poly) < 0:
        clip_poly.reverse()
    output = list(subject)
    for i in range(len(clip_poly)):
        if not output:
            break
        a = clip_poly[i]
        b = clip_poly[(i + 1) % len(clip_poly)]
        edge_x, edge_y = b[0] - a[0], b[1] - a[1]

        def inside(pt: tuple[float, float]) -> bool:
            return edge_x * (pt[1] - a[1]) - edge_y * (pt[0] - a[0]) >= -1e-12

        def intersection(
            p1: tuple[float, float], p2: tuple[float, float]
        ) -> tuple[float, float]:
            rx, ry = b[0] - a[0], b[1] - a[1]
            sx, sy = p2[0] - p1[0], p2[1] - p1[1]
            denom = rx * sy - ry * sx
            if abs(denom) < 1e-15:
                return p2
            t = ((p1[0] - a[0]) * sy - (p1[1] - a[1]) * sx) / denom
            return (a[0] + t * rx, a[1] + t * ry)

        new_output: list[tuple[float, float]] = []
        prev = output[-1]
        for curr in output:
            curr_in = inside(curr)
            prev_in = inside(prev)
            if curr_in:
                if not prev_in:
                    new_output.append(intersection(prev, curr))
                new_output.append(curr)
            elif prev_in:
                new_output.append(intersection(prev, curr))
            prev = curr
        output = new_output
    return output


def footprint_polygon_iou(
    poly_a: list[tuple[float, float]],
    poly_b: list[tuple[float, float]],
    lat_lon: bool = False,
) -> tuple[float, float, float]:
    """Compute geometric footprint overlap between two convex polygons.

    Args:
        poly_a: First polygon vertices.
        poly_b: Second polygon vertices.
        lat_lon: Whether coordinates are longitude/latitude degrees.

    Returns:
        (iou, intersection_area, overlap_fraction) where ``overlap_fraction``
        is intersection / min(area_a, area_b). Returns (0, 0, 0) on empty or
        degenerate inputs.
    """
    area_a = _polygon_area(poly_a, lat_lon=lat_lon)
    area_b = _polygon_area(poly_b, lat_lon=lat_lon)
    if area_a <= 0.0 or area_b <= 0.0:
        return 0.0, 0.0, 0.0
    inter_poly = _clip_polygon(poly_a, poly_b)
    inter_area = _polygon_area(inter_poly, lat_lon=lat_lon) if len(inter_poly) >= 3 else 0.0
    inter_area = min(inter_area, area_a, area_b)
    union = area_a + area_b - inter_area
    iou = inter_area / union if union > 0.0 else 0.0
    overlap_fraction = inter_area / min(area_a, area_b)
    return float(max(0.0, min(1.0, iou))), float(inter_area), float(max(0.0, min(1.0, overlap_fraction)))


def corners_to_polygon(
    corners: dict[str, tuple[float, float]]
) -> list[tuple[float, float]]:
    """Convert labelled corner mappings to a consistently ordered polygon."""
    if not corners:
        return []
    ordered_keys = ("topleft", "topright", "bottomright", "bottomleft")
    poly = [corners[k] for k in ordered_keys if k in corners]
    if len(poly) >= 3:
        return [(float(x), float(y)) for x, y in poly]
    # Fallback: convex ordering by angle around centroid.
    pts = [(float(x), float(y)) for x, y in corners.values()]
    if len(pts) < 3:
        return []
    cx = sum(p[0] for p in pts) / len(pts)
    cy = sum(p[1] for p in pts) / len(pts)
    import math

    pts.sort(key=lambda p: math.atan2(p[1] - cy, p[0] - cx))
    return pts


def bounds_to_polygon(bounds: tuple[float, float, float, float]) -> list[tuple[float, float]]:
    """Convert (min_x, min_y, max_x, max_y) bounds to a polygon."""
    min_x, min_y, max_x, max_y = bounds
    return [(min_x, min_y), (max_x, min_y), (max_x, max_y), (min_x, max_y)]
