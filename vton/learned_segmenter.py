"""PyTorch U-Net person mask — train with ``training/train_segmenter.py``."""

from __future__ import annotations

import os
from typing import Optional

import cv2
import numpy as np

from . import config


class LearnedPersonSegmenter:
    """Runs ``UNetPerson`` on GPU (or CPU); output matches input frame (H, W) float32."""

    def __init__(
        self,
        weights_path: Optional[str] = None,
        img_size: Optional[int] = None,
        device: Optional[str] = None,
    ) -> None:
        import torch

        self._torch = torch
        self._weights_path = weights_path or config.LEARNED_SEGMENTER_PATH
        self._img_size = img_size or config.LEARNED_SEG_INFER_SIZE

        if device is None:
            device = config.LEARNED_SEG_DEVICE
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self._device = torch.device(device)

        from .models.unet_person import UNetPerson

        self._model = UNetPerson(in_ch=3, base=32).to(self._device)
        if not os.path.isfile(self._weights_path):
            raise FileNotFoundError(
                f"Learned segmenter weights not found: {self._weights_path}\n"
                "Train with:  python training/train_segmenter.py --data_root ...\n"
                "Or set SEGMENTER_BACKEND=mediapipe in vton/config.py"
            )
        try:
            state = torch.load(
                self._weights_path, map_location=self._device, weights_only=True
            )
        except TypeError:
            state = torch.load(self._weights_path, map_location=self._device)
        self._model.load_state_dict(state)
        self._model.eval()

    def segment(self, frame_bgr: np.ndarray) -> np.ndarray:
        torch = self._torch
        h, w = frame_bgr.shape[:2]
        small = cv2.resize(frame_bgr, (self._img_size, self._img_size), interpolation=cv2.INTER_LINEAR)
        rgb = small[:, :, ::-1].astype(np.float32) / 255.0
        chw = np.transpose(rgb, (2, 0, 1))
        x = torch.from_numpy(chw).unsqueeze(0).to(self._device)

        with torch.no_grad():
            logits = self._model(x)
            prob = torch.sigmoid(logits)[0, 0].float().cpu().numpy()

        out = cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR)
        return np.clip(out.astype(np.float32), 0.0, 1.0)

    def close(self) -> None:
        pass
