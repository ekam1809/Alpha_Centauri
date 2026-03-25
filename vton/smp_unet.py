"""segmentation-models-pytorch U-Net factory + ImageNet preprocessing.

Matches https://github.com/qubvel/segmentation_models.pytorch (PyTorch port of smp).
"""

from __future__ import annotations

from typing import Any, Callable, Optional

import numpy as np


def build_unet(
    encoder_name: str,
    encoder_weights: Optional[str] = "imagenet",
) -> Any:
    import segmentation_models_pytorch as smp

    return smp.Unet(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=3,
        classes=1,
        activation=None,
    )


def get_preprocessing_fn(
    encoder_name: str,
    pretrained: str = "imagenet",
) -> Callable[[np.ndarray], np.ndarray]:
    import segmentation_models_pytorch as smp

    return smp.encoders.get_preprocessing_fn(encoder_name, pretrained=pretrained)
