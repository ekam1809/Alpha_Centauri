"""MediaPipe selfie segmentation — full-frame person confidence mask."""

from __future__ import annotations

import cv2
import mediapipe as mp
import numpy as np

from . import config

_BaseOptions = mp.tasks.BaseOptions
_ImageSegmenter = mp.tasks.vision.ImageSegmenter
_ImageSegmenterOptions = mp.tasks.vision.ImageSegmenterOptions
_RunningMode = mp.tasks.vision.RunningMode


class PersonSegmenter:
    """Runs the lightweight selfie segmenter; returns a float mask aligned to
    the input RGB frame (values in ``[0, 1]``, shape ``(H, W)``).
    """

    def __init__(self) -> None:
        opts = _ImageSegmenterOptions(
            base_options=_BaseOptions(
                model_asset_path=config.SEGMENTER_MODEL_PATH,
            ),
            running_mode=_RunningMode.IMAGE,
            output_confidence_masks=True,
            output_category_mask=False,
        )
        self._seg = _ImageSegmenter.create_from_options(opts)

    def segment(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Segment *frame_bgr* (H, W, 3) BGR.  Returns (H, W) float32."""
        h, w = frame_bgr.shape[:2]
        rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._seg.segment(mp_img)
        if not result.confidence_masks:
            return np.zeros((h, w), dtype=np.float32)
        mask_hwc = result.confidence_masks[0].numpy_view()
        m = np.asarray(mask_hwc, dtype=np.float32).squeeze()
        if m.shape != (h, w):
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
        return np.clip(m, 0.0, 1.0)

    def close(self) -> None:
        self._seg.close()
