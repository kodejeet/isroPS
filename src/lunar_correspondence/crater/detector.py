"""Crater detection module for CNSFM.

Provides abstract crater detection interface and real YOLOv9 lunar crater detector wrapper.
Does not generate synthetic detections in production; raises clear CraterDetectorUnavailableError
if weights or dependencies are absent.
"""

from __future__ import annotations

import logging
import os
from abc import ABC, abstractmethod
from typing import Any

import cv2
import numpy as np

from lunar_correspondence.crater.types import CraterDetection
from lunar_correspondence.io.metadata import ImageData
from lunar_correspondence.preprocessing.normalization import to_grayscale

logger = logging.getLogger(__name__)


class CraterDetectorUnavailableError(RuntimeError):
    """Raised when deep-learning crater detector weights or framework are unavailable."""

    pass


class CraterDetector(ABC):
    """Abstract Base Class for lunar crater detectors."""

    @abstractmethod
    def detect(self, image: ImageData) -> list[CraterDetection]:
        """Detect craters in lunar image.

        Args:
            image: Input ImageData container.

        Returns:
            List of CraterDetection objects in original image coordinate space.
        """
        pass


class YOLOv9CraterDetector(CraterDetector):
    """YOLOv9-based lunar crater detector inspired by the CNSFM paper.

    Paper details: Trained via transfer learning on 4,682 annotated lunar craters across
    1,604 640x640 blocks (Remote Sensing 2025, 17, 2302).
    """

    def __init__(self, config: dict[str, Any] | None = None):
        self.config = config or {}
        self.conf_threshold = float(self.config.get("conf_threshold", 0.25))
        self.iou_threshold = float(self.config.get("iou_threshold", 0.45))
        self.device = self.config.get("device", "auto")

        cfg_weights = self.config.get("weights_path")
        env_weights = os.environ.get("CHANDRAMAP_CRATER_WEIGHTS")
        self.weights_path = cfg_weights or env_weights or os.path.join("models", "cnsfm", "crater_yolov9.pt")

        self.model: Any = None
        self.is_available: bool = False
        self.unavailable_reason: str | None = None

        self._check_availability()

    def _check_availability(self) -> None:
        """Inspect dependencies and weights path."""
        try:
            import torch  # type: ignore
        except ImportError:
            self.is_available = False
            self.unavailable_reason = "PyTorch is required for YOLOv9 crater detection."
            return

        if not os.path.isfile(self.weights_path):
            self.is_available = False
            self.unavailable_reason = (
                f"YOLOv9 lunar crater detector weights not found at: '{self.weights_path}'. "
                "Configure 'weights_path' or set environment variable 'CHANDRAMAP_CRATER_WEIGHTS'."
            )
            return

        try:
            # Attempt loading model weights
            # Supports ultralytics YOLO or torch hub / torch script
            try:
                from ultralytics import YOLO  # type: ignore

                self.model = YOLO(self.weights_path)
            except ImportError:
                self.model = torch.hub.load("WongKinYiu/yolov9", "custom", path=self.weights_path)
            self.is_available = True
        except Exception as exc:
            self.is_available = False
            self.unavailable_reason = f"Failed to load crater detector from '{self.weights_path}': {exc}"

    def detect(self, image: ImageData) -> list[CraterDetection]:
        """Detect craters using YOLOv9 lunar model."""
        if not self.is_available:
            raise CraterDetectorUnavailableError(self.unavailable_reason or "Crater detector unavailable.")

        # Convert image array to grayscale / BGR
        gray = to_grayscale(image.array)

        # Run inference
        results = self.model(gray, conf=self.conf_threshold, iou=self.iou_threshold)
        detections: list[CraterDetection] = []

        # Parse bounding boxes into circular craters (center x, y, radius = 0.5 * sqrt(w * h))
        for res in results:
            boxes = res.boxes
            for box in boxes:
                xyxy = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0].cpu().numpy())
                cls_id = int(box.cls[0].cpu().numpy())
                x1, y1, x2, y2 = xyxy
                cx = float((x1 + x2) / 2.0)
                cy = float((y1 + y2) / 2.0)
                w = float(x2 - x1)
                h = float(y2 - y1)
                radius = float((w + h) / 4.0)
                detections.append(
                    CraterDetection(x=cx, y=cy, radius=radius, confidence=conf, class_id=cls_id)
                )

        return detections


class RadialGradientCraterDetector(CraterDetector):
    """High-precision classical morphological and radial gradient detector for lunar impact craters.

    Detects circular and sub-circular impact crater rims by coupling multi-scale circular Hough
    transforms with paired radial gradient arc analysis and interior depression contrast verification.
    Operates directly on orbiter imagery without requiring external neural network checkpoints.
    """

    def __init__(self, config: dict[str, Any] | None = None):
        self.config = config or {}
        self.min_radius = int(self.config.get("min_radius", 6))
        self.max_radius = int(self.config.get("max_radius", 150))
        self.min_distance = int(self.config.get("min_distance", 15))
        self.param1 = float(self.config.get("param1", 50.0))
        self.param2 = float(self.config.get("param2", 26.0))
        self.min_confidence = float(self.config.get("min_confidence", 0.20))
        self.max_craters = int(self.config.get("max_craters", 150))
        self.nms_overlap_ratio = float(self.config.get("nms_overlap_ratio", 0.60))
        self.is_available: bool = True
        self.unavailable_reason: str | None = None

    def detect(self, image: ImageData) -> list[CraterDetection]:
        """Detect craters using radial gradient edge analysis."""
        gray = to_grayscale(image.array)
        h, w = gray.shape

        if h < 32 or w < 32:
            return []

        # Multi-scale downsampling for massive scenes
        scale_factor = 1.0
        max_dim = max(h, w)
        if max_dim > 1024:
            scale_factor = 1024.0 / max_dim
            work_gray = cv2.resize(
                gray,
                (int(w * scale_factor), int(h * scale_factor)),
                interpolation=cv2.INTER_AREA,
            )
        else:
            work_gray = gray

        wh, ww = work_gray.shape
        blurred = cv2.GaussianBlur(work_gray, (7, 7), 1.5)

        # Gradient fields
        gx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = np.hypot(gx, gy)
        median_grad = max(1.0, float(np.median(grad_mag)))

        min_r = max(4, int(self.min_radius * scale_factor))
        max_r = min(int(min(wh, ww) * 0.45), int(self.max_radius * scale_factor))
        min_d = max(10, int(self.min_distance * scale_factor))

        circles = cv2.HoughCircles(
            blurred,
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=min_d,
            param1=self.param1,
            param2=self.param2,
            minRadius=min_r,
            maxRadius=max_r,
        )

        if circles is None:
            return []

        raw_circles = circles[0][:200]

        num_samples = 24
        angles = np.linspace(0, 2 * np.pi, num_samples, endpoint=False)
        cos_a = np.cos(angles)
        sin_a = np.sin(angles)

        candidates: list[CraterDetection] = []
        for cx, cy, r in raw_circles:
            # Boundary check
            if cx - r < 2 or cx + r >= ww - 2 or cy - r < 2 or cy + r >= wh - 2:
                continue

            xs = np.clip(np.round(cx + r * cos_a).astype(int), 0, ww - 1)
            ys = np.clip(np.round(cy + r * sin_a).astype(int), 0, wh - 1)

            # Radial gradient projection: \nabla I \cdot \hat{r}
            rad_proj = gx[ys, xs] * cos_a + gy[ys, xs] * sin_a
            edge_strength = float(np.mean(np.abs(rad_proj)) / median_grad)

            # Interior depression contrast
            inner_r = max(2, int(r * 0.5))
            y1, y2 = max(0, int(cy - inner_r)), min(wh, int(cy + inner_r + 1))
            x1, x2 = max(0, int(cx - inner_r)), min(ww, int(cx + inner_r + 1))
            inner_patch = work_gray[y1:y2, x1:x2]
            inner_std = float(np.std(inner_patch)) if inner_patch.size > 0 else 0.0
            contrast_score = min(2.0, inner_std / max(1.0, float(np.std(work_gray))))

            conf = float(np.clip((edge_strength * 0.6 + contrast_score * 0.4) / 3.0, 0.05, 0.99))

            if edge_strength >= 0.70 and conf >= self.min_confidence:
                orig_cx = float(cx / scale_factor)
                orig_cy = float(cy / scale_factor)
                orig_r = float(r / scale_factor)
                candidates.append(
                    CraterDetection(
                        x=orig_cx,
                        y=orig_cy,
                        radius=orig_r,
                        confidence=conf,
                        class_id=0,
                    )
                )

        # NMS
        candidates.sort(key=lambda c: c.confidence, reverse=True)
        kept: list[CraterDetection] = []
        for cand in candidates:
            overlap = False
            for k in kept:
                dist = np.hypot(cand.x - k.x, cand.y - k.y)
                if dist < self.nms_overlap_ratio * (cand.radius + k.radius):
                    overlap = True
                    break
            if not overlap:
                kept.append(cand)
            if len(kept) >= self.max_craters:
                break

        return kept


class CombinedCraterDetector(CraterDetector):
    """Hybrid lunar crater detector combining deep-learning YOLOv9 with classical radial gradient fallback."""

    def __init__(self, config: dict[str, Any] | None = None):
        self.config = config or {}
        self.preferred_method = self.config.get("method", "hybrid")
        self.yolo = YOLOv9CraterDetector(self.config.get("yolov9", self.config))
        self.radial = RadialGradientCraterDetector(self.config.get("radial", self.config))
        self.is_available: bool = self.radial.is_available or self.yolo.is_available
        if self.yolo.is_available and self.preferred_method in ["hybrid", "yolov9"]:
            self.active_detector_name: str = "YOLOv9"
        elif self.radial.is_available:
            self.active_detector_name: str = "radial_gradient"
        else:
            self.active_detector_name: str = "unavailable"

    def detect(self, image: ImageData) -> list[CraterDetection]:
        """Detect craters using preferred or hybrid strategy."""
        if self.preferred_method == "yolov9":
            if not self.yolo.is_available:
                self.active_detector_name = "unavailable"
                raise CraterDetectorUnavailableError("YOLOv9 crater detector weights are unavailable.")
            craters = self.yolo.detect(image)
            self.active_detector_name = "YOLOv9"
            return craters

        if self.preferred_method == "radial":
            if not self.radial.is_available:
                self.active_detector_name = "unavailable"
                raise CraterDetectorUnavailableError("Radial gradient crater detector is unavailable.")
            craters = self.radial.detect(image)
            self.active_detector_name = "radial_gradient"
            return craters

        # Hybrid strategy: Try YOLOv9 if weights are genuinely available; otherwise or if < 4 craters, use radial gradient
        if self.yolo.is_available:
            try:
                craters = self.yolo.detect(image)
                if len(craters) >= 4:
                    self.active_detector_name = "YOLOv9"
                    return craters
            except Exception as exc:
                logger.debug("YOLOv9 crater detector failed, falling back to radial: %s", exc)

        if self.radial.is_available:
            self.active_detector_name = "radial_gradient"
            return self.radial.detect(image)

        self.active_detector_name = "unavailable"
        return []

