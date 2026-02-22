from __future__ import annotations

import cv2
import numpy as np


def _sigmoid_tone_curve(x01: np.ndarray, gain: float) -> np.ndarray:
    clipped = np.clip(x01, 0.0, 1.0)
    shaped = 1.0 / (1.0 + np.exp(-gain * (clipped - 0.5)))
    lo = 1.0 / (1.0 + np.exp(0.5 * gain))
    hi = 1.0 / (1.0 + np.exp(-0.5 * gain))
    return np.clip((shaped - lo) / max(hi - lo, 1e-6), 0.0, 1.0)


def enhance_ct_slice_uint8(img_u8: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """
    Apply CT enhancement to a single 2D uint8 slice.

    Args:
        img_u8: HxW uint8 image in [0, 255].
        strength: Enhancement strength in [0, 2].
    """
    if img_u8.ndim != 2:
        raise ValueError(f"Expected 2D slice, received shape={img_u8.shape}")

    strength = float(np.clip(strength, 0.0, 2.0))
    x = np.asarray(img_u8, dtype=np.uint8)
    if strength <= 1e-6:
        return x.copy()

    # Normalize to [0, 1] scale for stable parameter interpolation.
    s = strength / 2.0

    # 1) Denoise while preserving anatomy edges.
    denoise_h = 3.0 + 7.0 * s
    denoised = cv2.fastNlMeansDenoising(
        x,
        None,
        h=denoise_h,
        templateWindowSize=7,
        searchWindowSize=21,
    )

    # 2) Local contrast expansion for soft tissue visibility.
    clip = 1.8 + 2.8 * s
    tile = 8 if s < 0.75 else 6
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile))
    local = clahe.apply(denoised)
    local_f = local.astype(np.float32)

    # 3) Edge-aware detail boost (avoids flat over-sharpening).
    sigma = 1.1 + 0.9 * s
    base = cv2.GaussianBlur(local_f, (0, 0), sigmaX=sigma, sigmaY=sigma)
    detail = local_f - base

    grad_x = cv2.Sobel(base, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(base, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.magnitude(grad_x, grad_y)
    p90 = float(np.percentile(grad, 90.0))
    edge_mask = np.clip(grad / max(p90, 1e-3), 0.0, 1.0)
    edge_mask = 0.35 + 0.65 * edge_mask

    detail_gain = 0.20 + 0.65 * s
    boosted = np.clip(local_f + detail_gain * detail * edge_mask, 0.0, 255.0)

    # 4) Global tone shaping for stronger perceptual contrast.
    gamma = max(0.82, 1.0 - 0.18 * s)
    toned = np.power(boosted / 255.0, gamma)
    toned = _sigmoid_tone_curve(toned, gain=2.2 + 1.6 * s)

    # 5) Blend with original to keep windowing context natural.
    alpha = 0.55 + 0.40 * s
    out = (1.0 - alpha) * x.astype(np.float32) + alpha * (toned * 255.0)
    return np.clip(out, 0, 255).astype(np.uint8)
