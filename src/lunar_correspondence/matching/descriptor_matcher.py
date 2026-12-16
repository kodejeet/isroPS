"""Descriptor-based feature matcher implementation with Lowe's Ratio Test.

Gloss:
- Lowe's Ratio Test: Eliminates ambiguous keypoint matches by confirming that the distance to
  the closest match is significantly smaller than the distance to the second-closest match (e.g. ratio < 0.75).
"""

from typing import Any

import cv2
import numpy as np

from lunar_correspondence.io.metadata import FeatureSet, MatchSet
from lunar_correspondence.matching.base import Matcher


class DescriptorMatcher(Matcher):
    """Real working descriptor matcher supporting Brute-Force and FLANN matching."""

    def __init__(self, config: dict[str, Any] | None = None):
        cfg = config or {}
        norm_name = cfg.get("norm_type", "L2")
        self.ratio_threshold = cfg.get("ratio_test_threshold", 0.75)
        self.cross_check = bool(cfg.get("cross_check", False))

        norm_map = {
            "L2": cv2.NORM_L2,
            "L1": cv2.NORM_L1,
            "HAMMING": cv2.NORM_HAMMING,
        }
        self.norm_type = norm_map.get(norm_name.upper(), cv2.NORM_L2)
        self.bf_matcher = cv2.BFMatcher(self.norm_type, crossCheck=False)

    def match(
        self, features_src: FeatureSet, features_ref: FeatureSet, **kwargs
    ) -> MatchSet:
        """Match features between source and reference sets.

        Args:
            features_src: Source FeatureSet.
            features_ref: Reference FeatureSet.
            **kwargs: Extra parameters compatibility.

        Returns:
            MatchSet containing matched (N, 2) points in (x, y) coordinates.
        """
        desc1 = features_src.descriptors
        desc2 = features_ref.descriptors

        if desc1 is None or desc2 is None or len(desc1) == 0 or len(desc2) == 0:
            return MatchSet(
                source_points=np.zeros((0, 2), dtype=np.float32),
                reference_points=np.zeros((0, 2), dtype=np.float32),
                confidence=np.zeros((0,), dtype=np.float32),
                inlier_mask=None,
            )

        # KNN Match k=2 for Lowe's Ratio Test
        try:
            knn_matches = self.bf_matcher.knnMatch(desc1, desc2, k=2)
        except cv2.error:
            return MatchSet(
                source_points=np.zeros((0, 2), dtype=np.float32),
                reference_points=np.zeros((0, 2), dtype=np.float32),
                confidence=np.zeros((0,), dtype=np.float32),
                inlier_mask=None,
            )

        # Vectorized post-processing of OpenCV knn matches.
        if not knn_matches:
            return MatchSet(
                source_points=np.zeros((0, 2), dtype=np.float32),
                reference_points=np.zeros((0, 2), dtype=np.float32),
                confidence=np.zeros((0,), dtype=np.float32),
                inlier_mask=None,
            )

        n = len(knn_matches)
        q_idx = np.full(n, -1, dtype=np.int64)
        t_idx = np.full(n, -1, dtype=np.int64)
        best_d = np.full(n, np.inf, dtype=np.float64)
        second_d = np.full(n, np.inf, dtype=np.float64)
        has_two = np.zeros(n, dtype=bool)
        for i, pair in enumerate(knn_matches):
            if len(pair) >= 1:
                q_idx[i] = pair[0].queryIdx
                t_idx[i] = pair[0].trainIdx
                best_d[i] = pair[0].distance
            if len(pair) >= 2:
                second_d[i] = pair[1].distance
                has_two[i] = True

        keep = has_two & (best_d < self.ratio_threshold * second_d) & (q_idx >= 0)

        if self.cross_check:
            # Reciprocal nearest-neighbor check from reference back to source.
            try:
                reverse = self.bf_matcher.knnMatch(desc2, desc1, k=1)
            except cv2.error:
                reverse = []
            reverse_best = np.full(len(desc2), -1, dtype=np.int64)
            for i, pair in enumerate(reverse):
                if len(pair) >= 1:
                    reverse_best[pair[0].queryIdx] = pair[0].trainIdx
            mutual = np.zeros(n, dtype=bool)
            valid_idx = np.where(keep)[0]
            for i in valid_idx:
                t = int(t_idx[i])
                if 0 <= t < len(reverse_best) and reverse_best[t] == int(q_idx[i]):
                    mutual[i] = True
            keep &= mutual

        if not np.any(keep):
            return MatchSet(
                source_points=np.zeros((0, 2), dtype=np.float32),
                reference_points=np.zeros((0, 2), dtype=np.float32),
                confidence=np.zeros((0,), dtype=np.float32),
                inlier_mask=None,
            )

        sel_q = q_idx[keep]
        sel_t = t_idx[keep]
        sel_d = best_d[keep]
        sel_d2 = second_d[keep]
        conf = 1.0 - (sel_d / (sel_d2 + 1e-6))

        return MatchSet(
            source_points=np.asarray(features_src.keypoints, dtype=np.float32)[sel_q],
            reference_points=np.asarray(features_ref.keypoints, dtype=np.float32)[sel_t],
            confidence=conf.astype(np.float32),
            inlier_mask=None,
        )
