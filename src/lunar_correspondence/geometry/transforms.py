"""Image geometric transformation and un-warping functions."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from lunar_correspondence.io.metadata import GeometricModel


def _clip_to_dtype(array: np.ndarray, dtype: np.dtype) -> np.ndarray:
    """Cast an array to ``dtype`` while respecting the full representable range."""
    dtype = np.dtype(dtype)
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        return np.clip(np.rint(array), info.min, info.max).astype(dtype)
    if dtype == np.dtype(np.bool_):
        return (array > 0).astype(dtype)
    return array.astype(dtype)


def _cv_supported_dtype(dtype: np.dtype) -> bool:
    return np.dtype(dtype) in {
        np.dtype(np.uint8),
        np.dtype(np.uint16),
        np.dtype(np.int16),
        np.dtype(np.float32),
        np.dtype(np.float64),
    }


def _validate_perspective_on_source(
    H: np.ndarray, src_w: int, src_h: int
) -> None:
    """Reject homographies whose projective horizon crosses the source canvas."""
    h33 = H[2, 2]
    if abs(h33) <= 1e-12:
        raise ValueError("Homography has zero H[2, 2] component")
    H_norm = H / h33

    corners = np.array(
        [
            [0.0, 0.0, 1.0],
            [float(src_w), 0.0, 1.0],
            [float(src_w), float(src_h), 1.0],
            [0.0, float(src_h), 1.0],
            [float(src_w) / 2.0, float(src_h) / 2.0, 1.0],
        ],
        dtype=np.float64,
    )
    denoms = corners @ H_norm[2, :]
    if not np.all(np.isfinite(denoms)) or np.any(denoms <= 1e-4):
        raise ValueError(
            "Homography maps part of the source canvas through infinity"
        )
    # Extreme perspective fan-out is numerically unsafe for both H and its inverse.
    if np.any(denoms < 1e-3) or np.any(denoms > 1e3):
        raise ValueError(
            "Homography projective denominator is numerically extreme on source canvas"
        )


def _warp_single(
    channel: np.ndarray,
    H: np.ndarray,
    target_size: tuple[int, int],
    is_affine: bool,
) -> np.ndarray:
    """Warp one 2-D channel, converting unsupported dtypes via float32."""
    target_w, target_h = target_size
    orig_dtype = channel.dtype
    work = channel
    converted = False
    if not _cv_supported_dtype(orig_dtype):
        work = channel.astype(np.float32)
        converted = True

    if is_affine:
        M = H[:2, :].astype(np.float32)
        out = cv2.warpAffine(
            work,
            M,
            (target_w, target_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
    else:
        out = cv2.warpPerspective(
            work,
            H.astype(np.float32),
            (target_w, target_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )

    if converted:
        out = _clip_to_dtype(out, orig_dtype)
    elif orig_dtype == np.uint8 and not is_affine:
        out = out.astype(orig_dtype, copy=False)
    return out


def _is_affine_matrix(H: np.ndarray) -> bool:
    return (
        abs(float(H[2, 0])) < 1e-9
        and abs(float(H[2, 1])) < 1e-9
        and abs(float(H[2, 2])) > 1e-12
    )


def warp_image(
    image_array: np.ndarray,
    geometric_model: GeometricModel,
    output_shape: tuple[int, int],
) -> np.ndarray:
    """Warp source image array into reference image coordinate frame using GeometricModel.

    Args:
        image_array: Source image array (H, W, C) or (H, W).
        geometric_model: Estimated homography or affine transformation matrix.
        output_shape: Target canvas dimensions (height, width).

    Returns:
        Warped image array aligned to reference frame.
    """
    valid_blocks = []
    block_model = getattr(geometric_model, "block_model", None)
    if (
        block_model is not None
        and getattr(block_model, "is_continuous", False)
        and len(getattr(block_model, "blocks", [])) > 1
    ):
        valid_blocks = [b for b in block_model.blocks if getattr(b, "is_valid", False)]

    if len(valid_blocks) > 1:
        return _warp_block_geometry(image_array, valid_blocks, output_shape)

    H = np.asarray(geometric_model.transform_matrix, dtype=np.float64)
    if H.shape == (2, 3):
        H = np.vstack([H, [0.0, 0.0, 1.0]])
    if H.shape != (3, 3) or not np.all(np.isfinite(H)):
        raise ValueError("Invalid geometric transform matrix for warping")

    target_h, target_w = output_shape
    src_h, src_w = image_array.shape[:2]

    is_affine = _is_affine_matrix(H)
    if not is_affine:
        _validate_perspective_on_source(H, src_w, src_h)

    if image_array.ndim == 3:
        channels = [
            _warp_single(image_array[:, :, c], H, (target_w, target_h), is_affine)
            for c in range(image_array.shape[2])
        ]
        return np.stack(channels, axis=-1)
    return _warp_single(image_array, H, (target_w, target_h), is_affine)


def _warp_block_geometry(
    image_array: np.ndarray,
    valid_blocks: list[Any],
    output_shape: tuple[int, int],
) -> np.ndarray:
    """Piecewise along-track warping and blending across consecutive blocks.

    Block transforms map global source coordinates to reference coordinates. Each
    source block sub-image is warped with ``H_block @ T_offset`` where
    ``T_offset`` shifts local sub-image row coordinates into global source rows.
    """
    target_h, target_w = output_shape
    is_3d = image_array.ndim == 3
    num_channels = image_array.shape[2] if is_3d else 1

    accum = np.zeros((target_h, target_w, num_channels), dtype=np.float32)
    weights = np.zeros((target_h, target_w, 1), dtype=np.float32)

    for block in valid_blocks:
        y0 = max(0, int(round(block.y_start)))
        y1 = min(image_array.shape[0], int(round(block.y_end)))
        if y1 <= y0:
            continue

        block_sub = image_array[y0:y1, :]
        bh, bw = block_sub.shape[:2]
        if bh == 0 or bw == 0:
            continue

        H_block = np.asarray(block.transform_matrix, dtype=np.float64)
        if H_block.shape == (2, 3):
            H_block = np.vstack([H_block, [0.0, 0.0, 1.0]])
        T_offset = np.array(
            [[1.0, 0.0, 0.0], [0.0, 1.0, float(y0)], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        H_local = H_block @ T_offset
        is_affine = _is_affine_matrix(H_local)
        if not is_affine:
            try:
                _validate_perspective_on_source(H_local, bw, bh)
            except ValueError:
                # Skip a locally degenerate block rather than corrupting the mosaic.
                continue

        # Feathering weights along along-track dimension to blend block overlaps.
        feather = np.ones((bh, bw), dtype=np.float32)
        margin = min(100, bh // 4)
        if margin > 0 and len(valid_blocks) > 1:
            ramp = np.linspace(0.0, 1.0, margin, dtype=np.float32)
            if y0 > 0:
                feather[:margin, :] *= ramp[:, np.newaxis]
            if y1 < image_array.shape[0]:
                feather[bh - margin :, :] *= ramp[::-1, np.newaxis]

        def _warp(channel: np.ndarray) -> np.ndarray:
            src = channel.astype(np.float32)
            if is_affine:
                return cv2.warpAffine(
                    src,
                    H_local[:2, :].astype(np.float32),
                    (target_w, target_h),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=0.0,
                )
            return cv2.warpPerspective(
                src,
                H_local.astype(np.float32),
                (target_w, target_h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0.0,
            )

        if is_3d:
            warped_sub = np.stack(
                [_warp(block_sub[:, :, c]) for c in range(num_channels)],
                axis=-1,
            )
        else:
            warped_sub = _warp(block_sub)[:, :, np.newaxis]

        warped_w = _warp(feather)[:, :, np.newaxis]

        accum += warped_sub * warped_w
        weights += warped_w

    valid_mask = weights > 1e-4
    np.divide(accum, weights, out=accum, where=valid_mask)
    accum[~valid_mask] = 0.0

    if np.issubdtype(image_array.dtype, np.integer):
        accum = _clip_to_dtype(accum, image_array.dtype)
    else:
        accum = accum.astype(image_array.dtype)

    return accum if is_3d else accum[:, :, 0]
