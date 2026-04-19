"""Alpha blending of the warped garment onto the webcam frame.

Supports two mask sources:
1. An RGBA garment with a real alpha channel.
2. A white-background garment where the mask is derived by thresholding
   the grayscale image (pixels above ``config.MASK_THRESHOLD`` are
   treated as background).

The mask is morphologically closed to fill holes and Gaussian-blurred
to produce soft edges.
"""

from __future__ import annotations

import cv2
import numpy as np

from . import config


def generate_garment_mask(garment: np.ndarray) -> np.ndarray:
    """Create a soft [0, 1] float32 mask from a garment image.

    If the image has 4 channels (BGRA) the alpha channel is used directly.
    Otherwise a white-background removal heuristic is applied.

    Parameters
    ----------
    garment : (H, W) or (H, W, 1|3|4) garment image

    Returns
    -------
    mask : (H, W) float32 in [0, 1]
    """
    if garment.ndim == 3 and garment.shape[2] == 4:
        raw = garment[:, :, 3]
    else:
        if garment.ndim == 2:
            gray = garment
        elif garment.ndim == 3 and garment.shape[2] == 3:
            gray = cv2.cvtColor(garment, cv2.COLOR_BGR2GRAY)
        elif garment.ndim == 3 and garment.shape[2] == 1:
            gray = garment[:, :, 0]
        else:
            raise ValueError(
                f"garment must be (H,W) or (H,W,1|3|4), got shape {garment.shape}"
            )
        h, w = gray.shape
        # Flood-fill from every corner to label the connected white background.
        # Stops at garment edges (loDiff=10 won't cross a shadow/outline).
        # This correctly handles white garments on white backgrounds where a
        # simple brightness threshold would mask out the shirt body.
        flooded = gray.copy()
        flood_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
        for r, c in ((0, 0), (0, w - 1), (h - 1, 0), (h - 1, w - 1)):
            if flooded[r, c] >= config.MASK_THRESHOLD - 20:
                cv2.floodFill(flooded, flood_mask, (c, r), 0,
                              loDiff=10, upDiff=10)
        raw = np.where(flooded > 0, 255, 0).astype(np.uint8)

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (config.MASK_MORPH_KERNEL, config.MASK_MORPH_KERNEL),
    )
    raw = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, kernel)
    soft = cv2.GaussianBlur(raw, (0, 0), config.MASK_BLUR_SIGMA)
    return soft.astype(np.float32) / 255.0


def blend(
    frame: np.ndarray,
    garment_warped: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    """Composite *garment_warped* onto *frame* using *mask*.

    Parameters
    ----------
    frame : (H, W, 3) BGR webcam frame
    garment_warped : (H, W, 3) BGR warped + light-adjusted garment
    mask : (H, W) float32 in [0, 1]

    Returns
    -------
    composited : (H, W, 3) BGR result
    """
    mask_3ch = mask[:, :, np.newaxis]  # (H, W, 1) for broadcasting
    out = (
        frame.astype(np.float32) * (1.0 - mask_3ch)
        + garment_warped.astype(np.float32) * mask_3ch
    )
    return np.clip(out, 0, 255).astype(np.uint8)
