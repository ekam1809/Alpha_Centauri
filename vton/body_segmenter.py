"""Body segmentation using MediaPipe Selfie Segmentation.

Produces a per-pixel body mask that can be intersected with the garment
mask to clip the overlay to the body silhouette, enabling proper
occlusion and eliminating background bleed.
"""

from __future__ import annotations

import cv2
import mediapipe as mp
import numpy as np


class BodySegmenter:
    """Thin wrapper around MediaPipe Selfie Segmentation."""

    def __init__(self, model_selection: int = 0) -> None:
        """
        Parameters
        ----------
        model_selection : 0 = general (more accurate), 1 = landscape (faster)
        """
        self._seg = mp.solutions.selfie_segmentation.SelfieSegmentation(
            model_selection=model_selection,
        )

    def segment(self, frame: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Return a soft body mask for the given BGR frame.

        Parameters
        ----------
        frame : (H, W, 3) BGR image
        threshold : confidence threshold for binary mask base

        Returns
        -------
        mask : (H, W) float32 in [0, 1]
        """
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self._seg.process(rgb)
        if result.segmentation_mask is None:
            return np.ones(frame.shape[:2], dtype=np.float32)

        raw = result.segmentation_mask  # float32 (H, W) in [0, 1]

        # Dilate slightly so the garment covers the full body edge
        # (segmentation can be a few pixels tight)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        dilated = cv2.dilate(raw, kernel, iterations=1)

        # Smooth the edges for soft blending
        soft = cv2.GaussianBlur(dilated, (0, 0), 3.0)

        return soft

    def close(self) -> None:
        self._seg.close()
