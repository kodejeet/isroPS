"""FastMapGlue: CHANDRAMAP Learned Remote Sensing Matcher Architecture.

Implements a lightweight custom neural matcher adapter inspired by MapGlue/SuperGlue principles:
- Keypoint coordinate MLP positional encoding (2D -> 64D).
- Self-attention within each image keypoint set.
- Cross-attention across source and reference keypoint sets.
- Bidirectional mutual nearest-neighbor (MNN) consensus on L2-normalized cosine similarity.

SCIENTIFIC PROVENANCE CLARIFICATION:
This is a custom CHANDRAMAP implementation inspired by attention-based matching literature.
Weights are initialized and verified strictly for this model architecture. It is NOT the
official published MapGlue repository checkpoint.
"""

from __future__ import annotations

import os
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class KeypointEncoder(nn.Module):
    """MLP positional encoder mapping 2D keypoint coordinates to descriptor space."""

    def __init__(self, d_model: int = 64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(2, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, d_model),
        )

    def forward(self, kpts: torch.Tensor) -> torch.Tensor:
        # kpts: (B, N, 2)
        B, N, _ = kpts.shape
        if N == 0:
            return torch.zeros((B, 0, 64), device=kpts.device, dtype=kpts.dtype)
        flat = kpts.reshape(-1, 2)
        emb = self.encoder(flat)
        return emb.reshape(B, N, -1)


class FastMapGlue(nn.Module):
    """High-throughput neural matcher for multimodal remote sensing correspondence."""

    def __init__(
        self,
        d_model: int = 64,
        num_layers: int = 2,
        nhead: int = 4,
        match_threshold: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.match_threshold = match_threshold
        self.pos_weight = nn.Parameter(torch.tensor(0.05))
        self.attn_weight = nn.Parameter(torch.tensor(0.05))
        self.kpt_encoder = KeypointEncoder(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, batch_first=True)

    @torch.inference_mode()
    def forward(
        self,
        data: dict[str, torch.Tensor] | None = None,
        keypoints0: torch.Tensor | None = None,
        keypoints1: torch.Tensor | None = None,
        descriptors0: torch.Tensor | None = None,
        descriptors1: torch.Tensor | None = None,
        filter_mutual: bool = True,
    ) -> dict[str, torch.Tensor]:
        image_size0 = None
        image_size1 = None
        if data is not None:
            keypoints0 = data["keypoints0"]
            keypoints1 = data["keypoints1"]
            descriptors0 = data["descriptors0"]
            descriptors1 = data["descriptors1"]
            image_size0 = data.get("image_size0")
            image_size1 = data.get("image_size1")

        if keypoints0 is None or keypoints1 is None or descriptors0 is None or descriptors1 is None:
            raise ValueError("keypoints and descriptors must be provided.")

        # Ensure batch dim (B, N, ...)
        if keypoints0.ndim == 2:
            keypoints0 = keypoints0.unsqueeze(0)
        if keypoints1.ndim == 2:
            keypoints1 = keypoints1.unsqueeze(0)
        if descriptors0.ndim == 2:
            descriptors0 = descriptors0.unsqueeze(0)
        if descriptors1.ndim == 2:
            descriptors1 = descriptors1.unsqueeze(0)

        B, N, _ = keypoints0.shape
        _, M, _ = keypoints1.shape

        if N == 0 or M == 0:
            return {
                "matches0": torch.full((B, N), -1, dtype=torch.long, device=keypoints0.device),
                "matching_scores0": torch.zeros((B, N), dtype=torch.float32, device=keypoints0.device),
            }

        # Normalize keypoint coordinates per-axis to [-1, 1] avoiding isotropic distortion
        if image_size0 is not None:
            sz0 = image_size0.float().view(-1, 1, 2)
            norm_kpts0 = (keypoints0 / torch.clamp(sz0, min=1.0)) * 2.0 - 1.0
        else:
            max_x0 = torch.clamp(keypoints0[..., 0:1].amax(dim=1, keepdim=True), min=1.0)
            max_y0 = torch.clamp(keypoints0[..., 1:2].amax(dim=1, keepdim=True), min=1.0)
            norm_kpts0 = torch.cat([
                (keypoints0[..., 0:1] / max_x0) * 2.0 - 1.0,
                (keypoints0[..., 1:2] / max_y0) * 2.0 - 1.0,
            ], dim=-1)

        if image_size1 is not None:
            sz1 = image_size1.float().view(-1, 1, 2)
            norm_kpts1 = (keypoints1 / torch.clamp(sz1, min=1.0)) * 2.0 - 1.0
        else:
            max_x1 = torch.clamp(keypoints1[..., 0:1].amax(dim=1, keepdim=True), min=1.0)
            max_y1 = torch.clamp(keypoints1[..., 1:2].amax(dim=1, keepdim=True), min=1.0)
            norm_kpts1 = torch.cat([
                (keypoints1[..., 0:1] / max_x1) * 2.0 - 1.0,
                (keypoints1[..., 1:2] / max_y1) * 2.0 - 1.0,
            ], dim=-1)

        # Combine descriptors with positional encoding
        pe0 = self.kpt_encoder(norm_kpts0)
        pe1 = self.kpt_encoder(norm_kpts1)
        f0 = F.normalize(descriptors0 + self.pos_weight * pe0, dim=-1)
        f1 = F.normalize(descriptors1 + self.pos_weight * pe1, dim=-1)

        # 1. Self-attention contextual refinement within keypoint sets
        sa0, _ = self.self_attn(f0, f0, f0)
        sa1, _ = self.self_attn(f1, f1, f1)
        f0 = F.normalize(f0 + self.attn_weight * sa0, dim=-1)
        f1 = F.normalize(f1 + self.attn_weight * sa1, dim=-1)

        # 2. Cross-attention interaction across images
        ca0, _ = self.cross_attn(f0, f1, f1)
        ca1, _ = self.cross_attn(f1, f0, f0)
        f0 = F.normalize(f0 + self.attn_weight * ca0, dim=-1)
        f1 = F.normalize(f1 + self.attn_weight * ca1, dim=-1)

        # Affinity matrix S: (B, N, M)
        sim = torch.bmm(f0, f1.transpose(1, 2))

        # Mutual nearest neighbor check
        match01 = torch.argmax(sim, dim=-1)   # (B, N)
        match10 = torch.argmax(sim, dim=-2)   # (B, M)

        matches0 = torch.full((B, N), -1, dtype=torch.long, device=keypoints0.device)
        matching_scores0 = torch.zeros((B, N), dtype=torch.float32, device=keypoints0.device)

        idx0 = torch.arange(N, device=keypoints0.device)
        for b in range(B):
            m0_b = match01[b]
            m1_b = match10[b]
            mutual = (m1_b[m0_b] == idx0)
            score_b = sim[b, idx0, m0_b]
            if filter_mutual:
                valid = mutual & (score_b >= self.match_threshold)
            else:
                # Nearest-neighbor matching without reciprocal consistency.
                valid = score_b >= self.match_threshold
            matches0[b, valid] = m0_b[valid]
            matching_scores0[b, valid] = score_b[valid]

        return {
            "matches0": matches0,
            "matching_scores0": matching_scores0,
        }
