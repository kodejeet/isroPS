"""XFeat: Accelerated Features for Lightweight Image Matching (CVPR 2024).

Learned local feature detector and descriptor extractor.
Preserves (x, y) = (col, row) OpenCV coordinate conventions and reversibly maps
coordinates from any internal resize or padding back to native source image coordinates.

References:
- Paper: Potje et al., 'XFeat: Accelerated Features for Lightweight Image Matching', CVPR 2024.
- Official implementation: https://github.com/verlab/accelerated_features
"""

from __future__ import annotations

import logging
import os
from typing import Any

import cv2
import numpy as np

from lunar_correspondence.features.base import FeatureExtractor
from lunar_correspondence.io.metadata import FeatureSet, ImageData
from lunar_correspondence.paths import resolve_model_path
from lunar_correspondence.preprocessing.normalization import to_grayscale

logger = logging.getLogger(__name__)


class ModelUnavailableError(RuntimeError):
    """Raised when required deep learning framework or pretrained model weights are unavailable."""

    pass


class XFeatFeatureExtractor(FeatureExtractor):
    """XFeat learned feature detector and 64D local descriptor extractor.

    Accurately tracks scale and padding transformations to guarantee all returned keypoints
    are in original un-rescaled image coordinates.
    """

    method_name = "XFeat"

    def __init__(self, config: dict[str, Any] | None = None):
        """Initialize XFeat extractor with configuration parameters.

        Args:
            config: Configuration dictionary with optional keys:
                - top_k: maximum number of keypoints to detect (default: 4096)
                - detection_threshold: keypoint confidence threshold (default: 0.05)
                - device: 'auto', 'cpu', or 'cuda' (default: 'auto')
                - weights_path: path to xfeat.pt weights file
                - max_dimension: maximum dimension for inference scaling (default: None / native)
        """
        self.config = config or {}
        self.top_k = int(self.config.get("top_k", 4096))
        self.detection_threshold = float(self.config.get("detection_threshold", 0.05))
        self.max_dimension = self.config.get("max_dimension", None)

        requested_device = self.config.get("device", "auto").lower()

        # Check weights location from config, env, or default candidate paths
        self.weights_path = resolve_model_path(
            self.config.get("weights_path"),
            "models/xfeat/xfeat.pt",
            env_var="CHANDRAMAP_XFEAT_WEIGHTS",
        )

        # Runtime availability detection
        self.torch: Any = None
        self.model: Any = None
        self.device: str = "cpu"
        self.is_available: bool = False
        self.unavailable_reason: str | None = None

        self._initialize_backend(requested_device)

    def _initialize_backend(self, requested_device: str) -> None:
        """Inspect PyTorch and load model weights if available."""
        try:
            import torch  # type: ignore

            self.torch = torch
        except ImportError:
            self.is_available = False
            self.unavailable_reason = (
                "PyTorch is not installed in the current Python environment. "
                "XFeat learned inference requires 'torch>=1.12.0'."
            )
            logger.warning(self.unavailable_reason)
            return

        # Resolve compute device
        if requested_device == "cuda" or (
            requested_device == "auto" and self.torch.cuda.is_available()
        ):
            self.device = "cuda" if self.torch.cuda.is_available() else "cpu"
        else:
            self.device = "cpu"

        # Validate weights existence
        if not os.path.isfile(self.weights_path):
            self.is_available = False
            self.unavailable_reason = (
                f"XFeat pretrained weights not found at path: '{self.weights_path}'. "
                "Download official weights from https://github.com/verlab/accelerated_features "
                "and configure 'weights_path' or set environment variable 'CHANDRAMAP_XFEAT_WEIGHTS'."
            )
            logger.warning(self.unavailable_reason)
            return

        # Attempt model weight loading
        try:
            self.model = self._load_xfeat_model(self.weights_path, self.device)
            # Explicit callability verification
            if not (hasattr(self.model, "detectAndCompute") or callable(self.model)):
                self.is_available = False
                self.unavailable_reason = (
                    f"Loaded XFeat model from '{self.weights_path}' is not callable "
                    f"(type: {type(self.model).__name__})."
                )
                logger.error(self.unavailable_reason)
                return
            self.is_available = True
        except Exception as exc:
            self.is_available = False
            self.unavailable_reason = f"Failed to initialize XFeat model from '{self.weights_path}': {exc}"
            logger.error(self.unavailable_reason)

    def _load_xfeat_model(self, weights_path: str, device: str) -> Any:
        """Load XFeat neural architecture and weights with strict state_dict validation.
        
        Removes any silent fallback to TorchScript, ensuring explicit loading of genuine CVPR 2024 weights.
        """
        dev = self.torch.device(device)

        # Inspect checkpoint contents directly
        try:
            ckpt = self.torch.load(weights_path, map_location=dev, weights_only=True)
        except Exception as load_err:
            raise ModelUnavailableError(
                f"Failed to read XFeat checkpoint '{weights_path}': {load_err}"
            )

        if isinstance(ckpt, dict):
            from lunar_correspondence.features._vendor.xfeat import XFeat

            model = XFeat(
                weights=None,
                top_k=self.top_k,
                detection_threshold=self.detection_threshold,
            )
            # Strict state-dict validation against genuine CVPR 2024 architecture (122 keys)
            try:
                load_res = model.net.load_state_dict(ckpt, strict=True)
                logger.info(
                    "Explicitly loaded XFeat CVPR 2024 architecture with strict state_dict from '%s' (%d state keys verified): %s",
                    weights_path,
                    len(ckpt),
                    load_res,
                )
            except Exception as exc:
                raise ModelUnavailableError(
                    f"XFeat checkpoint '{weights_path}' is structurally incompatible with XFeat CVPR 2024 architecture: {exc}"
                )
            model.to(dev).eval()
            return model
        elif hasattr(ckpt, "eval") and hasattr(ckpt, "detectAndCompute"):
            ckpt.eval()
            logger.info("Loaded pre-instantiated XFeat model instance from '%s'.", weights_path)
            return ckpt
        else:
            raise ModelUnavailableError(
                f"Unrecognized checkpoint object type in '{weights_path}': {type(ckpt).__name__} (expected state_dict dict with 122 keys)"
            )

    def extract(self, image: ImageData, **kwargs: Any) -> FeatureSet:
        """Extract learned XFeat keypoints and 64D descriptors.

        Args:
            image: Input ImageData containing array in (H, W, C) or (H, W).
            **kwargs: Extra runtime parameters (top_k, detection_threshold).

        Returns:
            FeatureSet containing:
                - keypoints: (N, 2) in (x, y) = (col, row) original image coordinates.
                - descriptors: (N, 64) float32 descriptor matrix.
                - scores: (N,) detection response scores.
                - method: 'XFeat'
        """
        if not self.is_available:
            raise ModelUnavailableError(
                f"Cannot extract XFeat features: {self.unavailable_reason}"
            )

        orig_h, orig_w = image.height, image.width
        raw_gray = to_grayscale(image.array)

        # Scale normalization if max_dimension is specified
        scale_x = 1.0
        scale_y = 1.0
        proc_img = raw_gray
        if self.max_dimension is not None:
            max_side = max(orig_h, orig_w)
            if max_side > self.max_dimension:
                scale_factor = float(self.max_dimension) / float(max_side)
                new_w = max(32, int(round(orig_w * scale_factor)))
                new_h = max(32, int(round(orig_h * scale_factor)))
                proc_img = cv2.resize(raw_gray, (new_w, new_h), interpolation=cv2.INTER_AREA)
                scale_x = float(new_w) / float(orig_w)
                scale_y = float(new_h) / float(orig_h)

        cur_h, cur_w = proc_img.shape[:2]

        top_k = kwargs.get("top_k", self.top_k)
        thresh = kwargs.get("detection_threshold", self.detection_threshold)

        with self.torch.no_grad():
            if hasattr(self.model, "detectAndCompute"):
                out = self.model.detectAndCompute(
                    proc_img, top_k=top_k, detection_threshold=thresh
                )
                if isinstance(out, list) and len(out) > 0 and isinstance(out[0], dict):
                    res = out[0]
                    kps = res["keypoints"].cpu().numpy()
                    descs = res["descriptors"].cpu().numpy()
                    scores = (
                        res["scores"].cpu().numpy()
                        if "scores" in res
                        else np.ones(len(kps), dtype=np.float32)
                    )
                elif isinstance(out, dict) and "keypoints" in out:
                    kps = (
                        out["keypoints"].cpu().numpy()
                        if hasattr(out["keypoints"], "cpu")
                        else np.asarray(out["keypoints"])
                    )
                    descs = (
                        out["descriptors"].cpu().numpy()
                        if hasattr(out["descriptors"], "cpu")
                        else np.asarray(out["descriptors"])
                    )
                    scores = out.get("scores", np.ones(len(kps), dtype=np.float32))
                    if hasattr(scores, "cpu"):
                        scores = scores.cpu().numpy()
                else:
                    raise ModelUnavailableError("XFeat output format not recognized.")
            elif callable(self.model):
                out = self.model(proc_img)
                if isinstance(out, (tuple, list)):
                    kps = out[0].cpu().numpy()
                    descs = out[1].cpu().numpy()
                    scores = (
                        out[2].cpu().numpy()
                        if len(out) > 2
                        else np.ones(len(kps), dtype=np.float32)
                    )
                else:
                    kps = out["keypoints"].cpu().numpy()
                    descs = out["descriptors"].cpu().numpy()
                    scores = out.get("scores", np.ones(len(kps), dtype=np.float32))
            else:
                raise ModelUnavailableError("Loaded XFeat model is not callable.")

        if len(kps) == 0:
            return FeatureSet(
                keypoints=np.zeros((0, 2), dtype=np.float32),
                descriptors=np.zeros((0, 64), dtype=np.float32),
                scores=np.zeros((0,), dtype=np.float32),
                method=self.method_name,
            )

        # Coordinate Validation & Restoration:
        # Keypoints are currently in (x, y) = (col, row) of the processed canvas.
        valid_mask = (
            (kps[:, 0] >= 0.0)
            & (kps[:, 0] < float(cur_w))
            & (kps[:, 1] >= 0.0)
            & (kps[:, 1] < float(cur_h))
        )
        kps = kps[valid_mask]
        descs = descs[valid_mask]
        scores = scores[valid_mask]

        if len(kps) == 0:
            return FeatureSet(
                keypoints=np.zeros((0, 2), dtype=np.float32),
                descriptors=np.zeros((0, 64), dtype=np.float32),
                scores=np.zeros((0,), dtype=np.float32),
                method=self.method_name,
            )

        # Invert scaling back to original coordinate space per-axis
        restored_kps = kps.copy()
        if scale_x != 1.0 or scale_y != 1.0:
            restored_kps[:, 0] = kps[:, 0] / scale_x
            restored_kps[:, 1] = kps[:, 1] / scale_y

        # Clamp restored keypoints to native image canvas bounds
        restored_kps[:, 0] = np.clip(restored_kps[:, 0], 0.0, max(0.0, float(orig_w - 1)))
        restored_kps[:, 1] = np.clip(restored_kps[:, 1], 0.0, max(0.0, float(orig_h - 1)))

        # Descriptor sanitization: check for NaNs/infs and enforce float32 L2 normalization
        descs = np.nan_to_num(descs.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        norms = np.linalg.norm(descs, axis=-1, keepdims=True)
        nonzero_mask = (norms.squeeze(-1) > 1e-7)
        if np.any(nonzero_mask):
            descs[nonzero_mask] = descs[nonzero_mask] / norms[nonzero_mask]

        return FeatureSet(
            keypoints=restored_kps.astype(np.float32),
            descriptors=descs.astype(np.float32),
            scores=scores.astype(np.float32),
            method=self.method_name,
        )
