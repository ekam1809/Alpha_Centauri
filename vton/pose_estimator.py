"""MediaPipe Pose wrapper that returns pixel-coordinate landmarks for
the upper-body joints needed by the virtual try-on pipeline.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import mediapipe as mp
import numpy as np

from . import config

# MediaPipe landmark enum → friendly name mapping (upper-body subset)
_MP_LANDMARK = mp.solutions.pose.PoseLandmark
_LANDMARK_MAP: Dict[str, int] = {
    "nose":            _MP_LANDMARK.NOSE,
    "left_ear":        _MP_LANDMARK.LEFT_EAR,
    "right_ear":       _MP_LANDMARK.RIGHT_EAR,
    "left_shoulder":   _MP_LANDMARK.LEFT_SHOULDER,
    "right_shoulder":  _MP_LANDMARK.RIGHT_SHOULDER,
    "left_elbow":      _MP_LANDMARK.LEFT_ELBOW,
    "right_elbow":     _MP_LANDMARK.RIGHT_ELBOW,
    "left_hip":        _MP_LANDMARK.LEFT_HIP,
    "right_hip":       _MP_LANDMARK.RIGHT_HIP,
}


class PoseEstimator:
    """Thin wrapper around MediaPipe Pose that yields a dict of
    ``{landmark_name: (x_px, y_px)}`` for each frame.
    """

    def __init__(self) -> None:
        self._pose = mp.solutions.pose.Pose(
            static_image_mode=False,
            model_complexity=config.POSE_MODEL_COMPLEXITY,
            min_detection_confidence=config.POSE_MIN_DETECTION_CONF,
            min_tracking_confidence=config.POSE_MIN_TRACKING_CONF,
        )

    def estimate(
        self, frame: np.ndarray
    ) -> Optional[Dict[str, Tuple[float, float]]]:
        """Run pose estimation on a BGR frame.

        Returns
        -------
        dict or None
            ``{name: (x_px, y_px)}`` in pixel coords, or *None* when no
            body is detected.
        """
        h, w = frame.shape[:2]
        rgb = frame[:, :, ::-1]  # BGR → RGB (zero-copy view)
        results = self._pose.process(rgb)

        if results.pose_landmarks is None:
            return None

        landmarks: Dict[str, Tuple[float, float]] = {}
        for name, idx in _LANDMARK_MAP.items():
            lm = results.pose_landmarks.landmark[idx]
            if lm.visibility < config.POSE_MIN_DETECTION_CONF:
                continue
            landmarks[name] = (lm.x * w, lm.y * h)

        # Need at least shoulders + hips to define a torso region
        required = {"left_shoulder", "right_shoulder", "left_hip", "right_hip"}
        if not required.issubset(landmarks.keys()):
            return None

        return landmarks

    def close(self) -> None:
        self._pose.close()
