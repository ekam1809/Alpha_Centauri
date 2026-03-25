"""Learned person mask: segmentation-models-pytorch U-Net (ImageNet encoder).

Supports checkpoints saved by ``training/train_segmenter.py`` as
``{state_dict, encoder_name}``.  Older flat ``UNetPerson`` weights still load
if key names match the legacy module.
"""

from __future__ import annotations

import os
from typing import Any, Optional

import cv2
import numpy as np

from . import config


def _load_checkpoint(path: str, map_location: Any) -> dict:
    import torch

    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=map_location)


def _is_legacy_unet_person(keys: list[str]) -> bool:
    return any(k.startswith("enc1.") or k.startswith("bridge.") for k in keys)


class LearnedPersonSegmenter:
    """Runs SMP U-Net on GPU/CPU; mask matches input frame (H, W) float32."""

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
        self._encoder_name = config.LEARNED_SMP_ENCODER

        if device is None:
            device = config.LEARNED_SEG_DEVICE
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self._device = torch.device(device)

        if not os.path.isfile(self._weights_path):
            raise FileNotFoundError(
                f"Learned segmenter weights not found: {self._weights_path}\n"
                "Train with:  python training/train_segmenter.py --data_root ...\n"
                "Or set SEGMENTER_BACKEND=mediapipe in vton/config.py"
            )

        blob = _load_checkpoint(self._weights_path, self._device)

        if isinstance(blob, dict) and "state_dict" in blob:
            self._encoder_name = blob.get("encoder_name", self._encoder_name)
            state = blob["state_dict"]
        else:
            state = blob

        from .smp_unet import build_unet, get_preprocessing_fn

        if isinstance(state, dict) and _is_legacy_unet_person(list(state.keys())):
            from .models.unet_person import UNetPerson

            self._model = UNetPerson(in_ch=3, base=32).to(self._device)
            self._model.load_state_dict(state)
            self._preprocess = None
        else:
            self._model = build_unet(self._encoder_name, encoder_weights=None).to(
                self._device
            )
            self._model.load_state_dict(state)
            self._preprocess = get_preprocessing_fn(
                self._encoder_name, pretrained="imagenet"
            )

        self._model.eval()

    def segment(self, frame_bgr: np.ndarray) -> np.ndarray:
        torch = self._torch
        h, w = frame_bgr.shape[:2]
        small = cv2.resize(
            frame_bgr, (self._img_size, self._img_size), interpolation=cv2.INTER_LINEAR
        )
        rgb = small[:, :, ::-1].astype(np.float32)

        if self._preprocess is not None:
            x_np = self._preprocess(rgb)
            chw = np.transpose(x_np, (2, 0, 1))
        else:
            chw = np.transpose(rgb / 255.0, (2, 0, 1))

        x = torch.from_numpy(chw.astype(np.float32)).unsqueeze(0).to(self._device)

        with torch.no_grad():
            logits = self._model(x)
            prob = torch.sigmoid(logits)[0, 0].float().cpu().numpy()

        out = cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR)
        return np.clip(out.astype(np.float32), 0.0, 1.0)

    def close(self) -> None:
        pass
