"""MapGlue / FastMapGlue multimodal correspondence matcher module.

References:
- Paper: Wu et al., 'MapGlue: Multi-modal Remote Sensing Matching with Semantic Context', arXiv:2503.16185 (2025).
- Official implementation: https://github.com/PeihaoWu/MapGlue

SCIENTIFIC ARCHITECTURE DISTINCTIONS:
- Full MapGlue: A dual-graph guided neural matching framework using deep semantic context and graph neural networks (Wu et al., 2025).
- FastMapGlue in CHANDRAMAP: Custom FastMapGlue attention matcher adapter implementing coordinate normalization, positional MLP, multi-head self/cross attention, and bidirectional MNN consensus.
- Training Provenance: CUSTOM MODEL / TRAINING PROVENANCE NOT ESTABLISHED (internal prototype, not published MapGlue paper weights).
"""

from __future__ import annotations

import logging
import os
from typing import Any

import numpy as np

from lunar_correspondence.features.xfeat_features import ModelUnavailableError
from lunar_correspondence.io.metadata import FeatureSet, MatchSet
from lunar_correspondence.matching.base import Matcher
from lunar_correspondence.paths import resolve_model_path

logger = logging.getLogger(__name__)


class FastMapGlueMatcher(Matcher):
    """Matcher adapter for the FastMapGlue multimodal remote sensing correspondence model.

    Distinguishes the released FastMapGlue inference model from the full MapGlue graph/semantic paper.
    Strictly verifies model assets and emits explicit failure telemetry if unavailable.
    """

    def __init__(self, config: dict[str, Any] | None = None):
        """Initialize FastMapGlue matcher with configuration parameters.

        Args:
            config: Configuration dictionary with optional keys:
                - weights_path: path to FastMapGlue TorchScript or state checkpoint.
                - match_threshold: minimum confidence score for match retention (default: 0.1).
                - filter_mutual: whether to enforce bidirectional mutual nearest consistency (default: True).
                - device: 'auto', 'cpu', or 'cuda' (default: 'auto').
        """
        self.config = config or {}
        self.match_threshold = float(self.config.get("match_threshold", 0.05))
        self.filter_mutual = bool(self.config.get("filter_mutual", True))

        requested_device = self.config.get("device", "auto").lower()

        # Check weights location from config, env, or default candidate paths
        self.weights_path = resolve_model_path(
            self.config.get("weights_path"),
            "models/mapglue/fastmapglue.pt",
            env_var="CHANDRAMAP_MAPGLUE_WEIGHTS",
        )

        self.torch: Any = None
        self.model: Any = None
        self.device: str = "cpu"
        self.is_available: bool = False
        self.unavailable_reason: str | None = None

        self._initialize_backend(requested_device)

    def _initialize_backend(self, requested_device: str) -> None:
        """Inspect PyTorch and load FastMapGlue model weights if available."""
        try:
            import torch  # type: ignore

            self.torch = torch
        except ImportError:
            self.is_available = False
            self.unavailable_reason = (
                "PyTorch is not installed in the current environment. "
                "FastMapGlue matching requires 'torch>=1.12.0'."
            )
            logger.warning(self.unavailable_reason)
            return

        if requested_device == "cuda" or (
            requested_device == "auto" and self.torch.cuda.is_available()
        ):
            self.device = "cuda" if self.torch.cuda.is_available() else "cpu"
        else:
            self.device = "cpu"

        if not os.path.isfile(self.weights_path):
            self.is_available = False
            self.unavailable_reason = (
                f"FastMapGlue model weights not found at: '{self.weights_path}'. "
                "Provide the custom attention matcher checkpoint at 'models/mapglue/fastmapglue.pt' "
                "or set environment variable 'CHANDRAMAP_MAPGLUE_WEIGHTS'."
            )
            logger.warning(self.unavailable_reason)
            return

        self.provenance_status = "CUSTOM MODEL / TRAINING PROVENANCE NOT ESTABLISHED"

        try:
            checkpoint = self.torch.load(self.weights_path, map_location=self.device, weights_only=True)
            if isinstance(checkpoint, dict):
                from lunar_correspondence.matching.fastmapglue import FastMapGlue

                model = FastMapGlue(
                    d_model=64,
                    match_threshold=self.match_threshold,
                )
                # Strict state_dict verification against the defined architecture
                load_res = model.load_state_dict(checkpoint, strict=True)
                logger.debug("FastMapGlue state_dict strictly loaded: %s", load_res)
                model.to(self.device).eval()
                self.model = model
                self.is_available = True
            elif hasattr(checkpoint, "eval"):
                checkpoint.eval()
                self.model = checkpoint
                self.is_available = True
            else:
                self.is_available = False
                self.unavailable_reason = f"Unrecognized FastMapGlue checkpoint type: {type(checkpoint).__name__}"
                logger.error(self.unavailable_reason)
        except Exception as exc:
            self.is_available = False
            self.unavailable_reason = (
                f"Failed to load FastMapGlue model from '{self.weights_path}': {exc}"
            )
            logger.error(self.unavailable_reason)

    def match(
        self, features_src: FeatureSet, features_ref: FeatureSet, **kwargs: Any
    ) -> MatchSet:
        """Match source and reference features using FastMapGlue.

        Args:
            features_src: Source FeatureSet with (N, 2) keypoints and (N, D) descriptors.
            features_ref: Reference FeatureSet with (M, 2) keypoints and (M, D) descriptors.
            **kwargs: Extra runtime options.

        Returns:
            MatchSet with paired (K, 2) coordinates and confidence scores.
        """
        if not self.is_available:
            raise ModelUnavailableError(
                f"Cannot execute FastMapGlue matching: {self.unavailable_reason}"
            )

        kps0 = features_src.keypoints
        kps1 = features_ref.keypoints
        desc0 = features_src.descriptors
        desc1 = features_ref.descriptors

        if len(kps0) == 0 or len(kps1) == 0 or desc0 is None or desc1 is None:
            return MatchSet(
                source_points=np.zeros((0, 2), dtype=np.float32),
                reference_points=np.zeros((0, 2), dtype=np.float32),
                confidence=np.zeros((0,), dtype=np.float32),
                inlier_mask=None,
            )

        torch = self.torch
        t_kps0 = torch.from_numpy(kps0).float().unsqueeze(0).to(self.device)
        t_kps1 = torch.from_numpy(kps1).float().unsqueeze(0).to(self.device)
        t_desc0 = torch.from_numpy(desc0).float().unsqueeze(0).to(self.device)
        t_desc1 = torch.from_numpy(desc1).float().unsqueeze(0).to(self.device)

        payload = {
            "keypoints0": t_kps0,
            "keypoints1": t_kps1,
            "descriptors0": t_desc0,
            "descriptors1": t_desc1,
        }
        img_size0 = kwargs.get("image_size_src") or kwargs.get("image_size0")
        img_size1 = kwargs.get("image_size_ref") or kwargs.get("image_size1")
        if img_size0 is not None:
            payload["image_size0"] = torch.tensor(
                [[float(img_size0[0]), float(img_size0[1])]],
                dtype=torch.float32,
                device=self.device,
            )
        if img_size1 is not None:
            payload["image_size1"] = torch.tensor(
                [[float(img_size1[0]), float(img_size1[1])]],
                dtype=torch.float32,
                device=self.device,
            )

        from lunar_correspondence.matching.fastmapglue import FastMapGlue

        with torch.no_grad():
            if not callable(self.model):
                raise ModelUnavailableError("FastMapGlue model instance is not callable.")
            if isinstance(self.model, FastMapGlue):
                out = self.model(payload, filter_mutual=self.filter_mutual)
            else:
                # Scripted checkpoints expose a fixed signature implementing
                # mutual MNN internally; honor them as-is.
                out = self.model(payload)

        # Extract matches indices and confidences
        matches = out["matches0"][0].cpu().numpy()  # shape (N,), index in ref or -1
        scores = (
            out["matching_scores0"][0].cpu().numpy()
            if "matching_scores0" in out
            else np.ones(len(matches), dtype=np.float32)
        )

        valid = (matches > -1) & (scores >= self.match_threshold)
        idx0 = np.where(valid)[0]
        idx1 = matches[valid]

        pts_src = kps0[idx0]
        pts_ref = kps1[idx1]
        conf = scores[valid]

        return MatchSet(
            source_points=pts_src.astype(np.float32),
            reference_points=pts_ref.astype(np.float32),
            confidence=conf.astype(np.float32),
            inlier_mask=None,
        )
