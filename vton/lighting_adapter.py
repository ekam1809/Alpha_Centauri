"""Perceptual lighting adaptation via gamma correction.

Computes the mean luminance of the user's face (from the webcam frame)
and of the warped garment, then applies a gamma transform so the
garment's apparent brightness matches the scene illumination:

    gamma = ln(L_face) / ln(L_cloth)
    I_out(x) = I_cloth(x) ^ gamma

Luminance uses ITU-R BT.601 weights: L = 0.299R + 0.587G + 0.114B.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from . import config


def _luminance(img: np.ndarray) -> np.ndarray:
    """Compute per-pixel luminance (float32) from a BGR image."""
    r, g, b = config.LUM_WEIGHTS
    # OpenCV stores BGR
    return (
        img[:, :, 2].astype(np.float32) * r
        + img[:, :, 1].astype(np.float32) * g
        + img[:, :, 0].astype(np.float32) * b
    )


def _face_roi(
    frame: np.ndarray,
    landmarks: Dict[str, Tuple[float, float]],
) -> Optional[np.ndarray]:
    """Extract a face bounding-box patch from *frame*.

    Uses nose + ear landmarks to estimate head centre and width,
    then expands by ``config.FACE_ROI_EXPAND``.
    """
    nose = landmarks.get("nose")
    if nose is None:
        return None

    l_ear = landmarks.get("left_ear")
    r_ear = landmarks.get("right_ear")

    if l_ear is not None and r_ear is not None:
        head_w = abs(l_ear[0] - r_ear[0])
    else:
        # Fallback: estimate from shoulder width
        ls = landmarks.get("left_shoulder")
        rs = landmarks.get("right_shoulder")
        if ls is None or rs is None:
            return None
        head_w = abs(ls[0] - rs[0]) * 0.4

    half = head_w * config.FACE_ROI_EXPAND / 2
    h, w = frame.shape[:2]
    x0 = int(max(nose[0] - half, 0))
    y0 = int(max(nose[1] - half, 0))
    x1 = int(min(nose[0] + half, w))
    y1 = int(min(nose[1] + half, h))

    if x1 <= x0 or y1 <= y0:
        return None
    return frame[y0:y1, x0:x1]


def adapt_lighting(
    frame: np.ndarray,
    garment_warped: np.ndarray,
    landmarks: Dict[str, Tuple[float, float]],
    mask: np.ndarray,
) -> np.ndarray:
    """Adjust garment brightness to match scene illumination.

    Parameters
    ----------
    frame : (H, W, 3) BGR webcam frame
    garment_warped : (H, W, 3) BGR warped garment
    landmarks : smoothed landmark dict
    mask : (H, W) float32 garment mask in [0, 1]

    Returns
    -------
    adjusted : (H, W, 3) brightness-adjusted garment (same dtype as input)
    """
    face_patch = _face_roi(frame, landmarks)
    if face_patch is None or face_patch.size == 0:
        return garment_warped

    l_face = float(np.mean(_luminance(face_patch)))

    garment_lum = _luminance(garment_warped)
    cloth_pixels = garment_lum[mask > 0.5]
    if cloth_pixels.size == 0:
        return garment_warped
    l_cloth = float(np.mean(cloth_pixels))

    # Clamp luminances away from 0 and 255 to keep log well-defined
    l_face = np.clip(l_face, 1.0, 254.0)
    l_cloth = np.clip(l_cloth, 1.0, 254.0)

    gamma = np.log(l_face) / np.log(l_cloth)
    gamma = float(np.clip(gamma, *config.GAMMA_CLAMP))

    adjusted = np.power(garment_warped.astype(np.float32) / 255.0, gamma)
    adjusted = np.clip(adjusted * 255.0, 0, 255).astype(np.uint8)
    return adjusted
