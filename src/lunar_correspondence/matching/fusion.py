"""Multi-matcher score fusion module.

Combines match confidences across multiple matcher methods using configurable weights.
"""

from __future__ import annotations

import numpy as np

from lunar_correspondence.io.metadata import MatchSet


def fuse_match_sets(
    match_sets: list[MatchSet], weights: list[float] | None = None
) -> MatchSet:
    """Fuse multiple MatchSet predictions into a weighted, deduplicated MatchSet.

    Each matcher's confidence scores are scaled by its normalized weight.
    Corresponcences that round to the same integer pixel pair across matchers are
    merged (confidence accumulated) instead of duplicated.

    Args:
        match_sets: List of MatchSet instances from different matchers.
        weights: Optional non-negative confidence weights for each matcher.

    Returns:
        Fused MatchSet with populated confidence array.
    """
    n_sets = len(match_sets)
    if n_sets == 0:
        return MatchSet(
            source_points=np.zeros((0, 2), dtype=np.float32),
            reference_points=np.zeros((0, 2), dtype=np.float32),
            confidence=np.zeros((0,), dtype=np.float32),
        )

    if weights is None or len(weights) != n_sets:
        norm_weights = [1.0 / n_sets] * n_sets
    else:
        w_arr = np.clip(np.asarray(weights, dtype=np.float64), 0.0, None)
        w_sum = float(np.sum(w_arr))
        if w_sum <= 1e-12 or not np.isfinite(w_sum):
            norm_weights = [1.0 / n_sets] * n_sets
        else:
            norm_weights = (w_arr / w_sum).tolist()

    merged: dict[tuple[int, int, int, int], dict[str, float | int]] = {}
    order: list[tuple[int, int, int, int]] = []

    for mset, weight in zip(match_sets, norm_weights):
        src = np.asarray(mset.source_points, dtype=np.float64)
        ref = np.asarray(mset.reference_points, dtype=np.float64)
        if len(src) == 0 or len(src) != len(ref):
            continue
        if mset.confidence is not None and len(mset.confidence) == len(src):
            conf = np.asarray(mset.confidence, dtype=np.float64)
        else:
            conf = np.ones(len(src), dtype=np.float64)
        conf = np.nan_to_num(conf, nan=0.0, posinf=1.0, neginf=0.0)

        valid = np.all(np.isfinite(src), axis=1) & np.all(np.isfinite(ref), axis=1)
        for sx, sy, rx, ry, c in zip(src[:, 0], src[:, 1], ref[:, 0], ref[:, 1], conf):
            if not np.isfinite(sx) or not np.isfinite(sy):
                continue
            key = (int(round(sx)), int(round(sy)), int(round(rx)), int(round(ry)))
            weighted_conf = float(c) * float(weight)
            if key in merged:
                merged[key]["confidence"] += weighted_conf
                merged[key]["count"] += 1
            else:
                merged[key] = {
                    "sx": float(sx),
                    "sy": float(sy),
                    "rx": float(rx),
                    "ry": float(ry),
                    "confidence": weighted_conf,
                    "count": 1,
                }
                order.append(key)

    if not order:
        return MatchSet(
            source_points=np.zeros((0, 2), dtype=np.float32),
            reference_points=np.zeros((0, 2), dtype=np.float32),
            confidence=np.zeros((0,), dtype=np.float32),
        )

    src_pts = np.array([[merged[k]["sx"], merged[k]["sy"]] for k in order], dtype=np.float32)
    ref_pts = np.array([[merged[k]["rx"], merged[k]["ry"]] for k in order], dtype=np.float32)
    conf = np.array([merged[k]["confidence"] for k in order], dtype=np.float32)

    out = MatchSet(
        source_points=src_pts,
        reference_points=ref_pts,
        confidence=conf,
        inlier_mask=None,
    )
    out.raw_matches = len(src_pts)
    out.selected_matches = len(src_pts)
    return out
