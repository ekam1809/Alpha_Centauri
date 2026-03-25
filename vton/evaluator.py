"""Evaluation utilities: FPS tracking and SSIM computation.

FPSTracker uses a fixed-size ring buffer of timestamps to report a
rolling-average frames-per-second measurement.

``compute_ssim`` wraps scikit-image's structural similarity index for
comparing a rendered composite frame against a reference.
"""

from __future__ import annotations

import time
from collections import deque

import numpy as np
from skimage.metrics import structural_similarity  # type: ignore[import-untyped]


class FPSTracker:
    """Rolling-average FPS counter backed by a ring buffer of timestamps."""

    def __init__(self, window: int = 60) -> None:
        self._times: deque[float] = deque(maxlen=window)

    def tick(self) -> None:
        """Record the current timestamp."""
        self._times.append(time.perf_counter())

    def fps(self) -> float:
        """Return the rolling average FPS.

        Returns 0.0 when fewer than two frames have been recorded.
        """
        if len(self._times) < 2:
            return 0.0
        elapsed = self._times[-1] - self._times[0]
        if elapsed <= 0:
            return 0.0
        return (len(self._times) - 1) / elapsed


def compute_ssim(
    frame_a: np.ndarray,
    frame_b: np.ndarray,
) -> float:
    """Compute the Structural Similarity Index between two BGR images.

    Both images must have the same shape.  Returns a float in [-1, 1]
    (1 = identical).

    Parameters
    ----------
    frame_a, frame_b : (H, W, 3) uint8 BGR images

    Returns
    -------
    ssim : float
    """
    return float(
        structural_similarity(
            frame_a,
            frame_b,
            channel_axis=2,
            data_range=255,
        )
    )
