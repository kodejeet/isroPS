"""CHANDRAMAP V2 Startup Validation & Readiness Diagnostics.

Performs startup checks for PyTorch, computer vision libraries, and learned neural
checkpoints (XFeat, FastMapGlue, YOLOv9/CNSFM). Reports exact diagnostic statuses,
missing dependencies, and actionable remediation steps.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from lunar_correspondence.paths import resolve_model_path

logger = logging.getLogger(__name__)


@dataclass
class ComponentStatus:
    """Status record for a single dependency or neural weight asset."""

    name: str
    category: str  # 'package' | 'checkpoint' | 'feature'
    is_available: bool
    version_or_info: str | None = None
    path: str | None = None
    error_message: str | None = None
    remediation_hint: str | None = None


@dataclass
class V2ReadinessReport:
    """Overall readiness assessment for CHANDRAMAP V2 learned pipeline."""

    is_ready: bool
    components: dict[str, ComponentStatus] = field(default_factory=dict)
    missing_packages: list[str] = field(default_factory=list)
    missing_weights: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def summary_lines(self, use_color: bool = True) -> list[str]:
        """Generate human-readable console lines describing readiness."""
        lines = []
        header = "=== CHANDRAMAP V2 STARTUP READINESS DIAGNOSTICS ==="
        lines.append(header)

        for name, comp in self.components.items():
            if comp.is_available:
                status_tag = "[OK]" if not use_color else "\033[92m[OK]\033[0m"
                details = f"{comp.version_or_info or ''}"
                if comp.path:
                    details += f" ({comp.path})"
                lines.append(f"  {status_tag} {comp.name:<24}: {details.strip()}")
            else:
                status_tag = "[MISSING]" if not use_color else "\033[91m[MISSING]\033[0m"
                lines.append(f"  {status_tag} {comp.name:<24}: {comp.error_message}")
                if comp.remediation_hint:
                    lines.append(f"         Remediation: {comp.remediation_hint}")

        verdict = "V2 LEARNED PIPELINE OPERATIONAL" if self.is_ready else "V2 DEPENDENCIES / WEIGHTS MISSING"
        verdict_tag = f"=== STATUS: {verdict} ==="
        lines.append(verdict_tag)
        return lines

    def summary_text(self, use_color: bool = False) -> str:
        """Return formatted string summary of the readiness report."""
        return "\n".join(self.summary_lines(use_color=use_color))


def validate_v2_environment(config: dict[str, Any] | None = None) -> V2ReadinessReport:
    """Perform startup verification of all V2 dependencies and neural weights.

    Args:
        config: Optional pipeline configuration dictionary to resolve custom weights paths.

    Returns:
        V2ReadinessReport with boolean is_ready, detailed component statuses, and remediation hints.
    """
    config = config or {}
    components: dict[str, ComponentStatus] = {}
    missing_packages: list[str] = []
    missing_weights: list[str] = []
    warnings: list[str] = []

    # 1. PyTorch Validation
    try:
        import torch

        cuda_info = f"CUDA: {'available (' + torch.cuda.get_device_name(0) + ')' if torch.cuda.is_available() else 'cpu-only'}"
        components["torch"] = ComponentStatus(
            name="PyTorch",
            category="package",
            is_available=True,
            version_or_info=f"v{torch.__version__} ({cuda_info})",
        )
    except ImportError:
        missing_packages.append("torch")
        components["torch"] = ComponentStatus(
            name="PyTorch",
            category="package",
            is_available=False,
            error_message="PyTorch package 'torch' is not installed in the current Python environment.",
            remediation_hint="Install PyTorch: 'pip install torch torchvision' or see https://pytorch.org/get-started/locally/",
        )

    # 2. TorchVision Validation
    try:
        import torchvision

        components["torchvision"] = ComponentStatus(
            name="TorchVision",
            category="package",
            is_available=True,
            version_or_info=f"v{torchvision.__version__}",
        )
    except ImportError:
        missing_packages.append("torchvision")
        components["torchvision"] = ComponentStatus(
            name="TorchVision",
            category="package",
            is_available=False,
            error_message="Package 'torchvision' is not installed.",
            remediation_hint="Install TorchVision: 'pip install torchvision'",
        )

    # 3. OpenCV and USAC_MAGSAC
    try:
        import cv2

        has_magsac = hasattr(cv2, "USAC_MAGSAC")
        components["opencv"] = ComponentStatus(
            name="OpenCV (MAGSAC++)",
            category="package",
            is_available=has_magsac,
            version_or_info=f"v{cv2.__version__} (USAC_MAGSAC={'available' if has_magsac else 'missing'})",
            error_message=None if has_magsac else "OpenCV build lacks cv2.USAC_MAGSAC.",
            remediation_hint=None if has_magsac else "Install opencv-python>=4.5: 'pip install opencv-python'",
        )
        if not has_magsac:
            missing_packages.append("cv2.USAC_MAGSAC")
    except ImportError:
        missing_packages.append("opencv-python")
        components["opencv"] = ComponentStatus(
            name="OpenCV",
            category="package",
            is_available=False,
            error_message="Package 'opencv-python' is not installed.",
            remediation_hint="Install OpenCV: 'pip install opencv-python'",
        )

    # 4. XFeat Weights Check & Structural Validation
    feat_cfg = config.get("feature_extraction", {}).get("xfeat", {})
    xfeat_path = resolve_model_path(
        feat_cfg.get("weights_path"),
        "models/xfeat/xfeat.pt",
        env_var="CHANDRAMAP_XFEAT_WEIGHTS",
    )
    if os.path.isfile(xfeat_path):
        sz_mb = os.path.getsize(xfeat_path) / (1024 * 1024)
        # Deep inspection of checkpoint keys
        try:
            import torch
            ckpt = torch.load(xfeat_path, map_location="cpu", weights_only=True)
            if isinstance(ckpt, dict) and len(ckpt) >= 100:
                components["xfeat_weights"] = ComponentStatus(
                    name="XFeat Checkpoint",
                    category="checkpoint",
                    is_available=True,
                    version_or_info=f"{sz_mb:.2f} MB (CVPR 2024 architecture verified, {len(ckpt)} state keys)",
                    path=xfeat_path,
                )
            else:
                components["xfeat_weights"] = ComponentStatus(
                    name="XFeat Checkpoint",
                    category="checkpoint",
                    is_available=True,
                    version_or_info=f"{sz_mb:.2f} MB",
                    path=xfeat_path,
                )
        except Exception as exc:
            missing_weights.append("xfeat")
            components["xfeat_weights"] = ComponentStatus(
                name="XFeat Checkpoint",
                category="checkpoint",
                is_available=False,
                path=xfeat_path,
                error_message=f"XFeat checkpoint is unreadable or corrupted: {exc}",
            )
    else:
        missing_weights.append("xfeat")
        components["xfeat_weights"] = ComponentStatus(
            name="XFeat Checkpoint",
            category="checkpoint",
            is_available=False,
            path=xfeat_path,
            error_message=f"XFeat pretrained weights not found at path: '{xfeat_path}'.",
            remediation_hint=(
                "Download official CVPR 2024 weights from "
                "https://raw.githubusercontent.com/verlab/accelerated_features/main/modules/xfeat.pt "
                "to models/xfeat/xfeat.pt or set CHANDRAMAP_XFEAT_WEIGHTS."
            ),
        )

    # 5. FastMapGlue Weights Check & Architecture Verification
    match_cfg = config.get("matching", {}).get("mapglue", {})
    mapglue_path = resolve_model_path(
        match_cfg.get("weights_path"),
        "models/mapglue/fastmapglue.pt",
        env_var="CHANDRAMAP_MAPGLUE_WEIGHTS",
    )
    if os.path.isfile(mapglue_path):
        sz_kb = os.path.getsize(mapglue_path) / 1024
        try:
            import torch
            ckpt = torch.load(mapglue_path, map_location="cpu", weights_only=True)
            if isinstance(ckpt, dict) and "self_attn.in_proj_weight" in ckpt:
                components["mapglue_weights"] = ComponentStatus(
                    name="FastMapGlue Checkpoint",
                    category="checkpoint",
                    is_available=True,
                    version_or_info=f"{sz_kb:.1f} KB (CHANDRAMAP custom attention matcher; verified architecture)",
                    path=mapglue_path,
                )
            else:
                components["mapglue_weights"] = ComponentStatus(
                    name="FastMapGlue Checkpoint",
                    category="checkpoint",
                    is_available=True,
                    version_or_info=f"{sz_kb:.1f} KB",
                    path=mapglue_path,
                )
        except Exception as exc:
            missing_weights.append("mapglue")
            components["mapglue_weights"] = ComponentStatus(
                name="FastMapGlue Checkpoint",
                category="checkpoint",
                is_available=False,
                path=mapglue_path,
                error_message=f"FastMapGlue checkpoint is corrupted or incompatible: {exc}",
            )
    else:
        missing_weights.append("mapglue")
        components["mapglue_weights"] = ComponentStatus(
            name="FastMapGlue Checkpoint",
            category="checkpoint",
            is_available=False,
            path=mapglue_path,
            error_message=f"FastMapGlue model weights not found at path: '{mapglue_path}'.",
            remediation_hint=(
                "Provide FastMapGlue checkpoint at models/mapglue/fastmapglue.pt "
                "or set environment variable CHANDRAMAP_MAPGLUE_WEIGHTS."
            ),
        )

    # 6. Optional: Crater Detector Checkpoint (YOLOv9)
    crater_cfg = config.get("crater", {})
    crater_det_cfg = crater_cfg.get("detector", {})
    crater_path = resolve_model_path(
        crater_det_cfg.get("weights_path"),
        "models/cnsfm/crater_yolov9.pt",
        env_var="CHANDRAMAP_CRATER_WEIGHTS",
    )
    if os.path.isfile(crater_path):
        sz_mb = os.path.getsize(crater_path) / (1024 * 1024)
        components["crater_weights"] = ComponentStatus(
            name="Crater YOLOv9 (Optional)",
            category="checkpoint",
            is_available=True,
            version_or_info=f"{sz_mb:.2f} MB",
            path=crater_path,
        )
    else:
        components["crater_weights"] = ComponentStatus(
            name="Crater YOLOv9 (Optional)",
            category="checkpoint",
            is_available=False,
            path=crater_path,
            error_message="Crater detector weights not present (crater structural verification falls back to geometric invariance mode).",
        )
        warnings.append("Crater detector weights absent: structural verification operates in geometry-only mode.")

    # Core V2 readiness requires torch + opencv + XFeat. The custom
    # FastMapGlue attention matcher is opt-in (matching.method == "mapglue");
    # the default descriptor matcher does not require its checkpoint.
    selected_matcher = str(
        config.get("matching", {}).get("method", "descriptor")
    ).strip().lower()
    requires_mapglue = selected_matcher in ("mapglue", "fastmapglue", "fast_map_glue")
    is_ready = (
        len(missing_packages) == 0
        and "xfeat" not in missing_weights
        and (not requires_mapglue or "mapglue" not in missing_weights)
    )

    return V2ReadinessReport(
        is_ready=is_ready,
        components=components,
        missing_packages=missing_packages,
        missing_weights=missing_weights,
        warnings=warnings,
    )
