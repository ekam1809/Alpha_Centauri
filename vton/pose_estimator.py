"""MediaPipe Pose wrapper that returns pixel-coordinate landmarks for
the upper-body joints needed by the virtual try-on pipeline.

Uses the MediaPipe Tasks ``PoseLandmarker`` API (mediapipe >= 0.10.10).
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import mediapipe as mp
import numpy as np

from . import config

_BaseOptions = mp.tasks.BaseOptions
_PoseLandmarker = mp.tasks.vision.PoseLandmarker
_PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
_RunningMode = mp.tasks.vision.RunningMode
_PoseLandmark = mp.tasks.vision.PoseLandmark

_LANDMARK_MAP: Dict[str, int] = {
    "nose":            _PoseLandmark.NOSE,
    "left_ear":        _PoseLandmark.LEFT_EAR,
    "right_ear":       _PoseLandmark.RIGHT_EAR,
    "left_shoulder":   _PoseLandmark.LEFT_SHOULDER,
    "right_shoulder":  _PoseLandmark.RIGHT_SHOULDER,
    "left_elbow":      _PoseLandmark.LEFT_ELBOW,
    "right_elbow":     _PoseLandmark.RIGHT_ELBOW,
    "left_hip":        _PoseLandmark.LEFT_HIP,
    "right_hip":       _PoseLandmark.RIGHT_HIP,
}

# Minimum visibility/presence to accept a landmark
_VIS_THRESH = 0.3


class PoseEstimator:
    """Thin wrapper around MediaPipe PoseLandmarker (Tasks API) that yields
    a dict of ``{landmark_name: (x_px, y_px)}`` for each frame.
    """

    def __init__(self) -> None:
        options = _PoseLandmarkerOptions(
            base_options=_BaseOptions(
                model_asset_path=config.POSE_MODEL_PATH,
            ),
            running_mode=_RunningMode.IMAGE,
            num_poses=1,
            min_pose_detection_confidence=config.POSE_MIN_DETECTION_CONF,
            min_pose_presence_confidence=0.3,
            min_tracking_confidence=config.POSE_MIN_TRACKING_CONF,
        )
        self._landmarker = _PoseLandmarker.create_from_options(options)

    def estimate(
        self, frame: np.ndarray
    ) -> Optional[Dict[str, Tuple[float, float]]]:
        """Run pose estimation on a BGR frame.

        Returns
        -------
        dict or None
            ``{name: (x_px, y_px)}`` in pixel coords, or *None* when no
            body is detected.  Hip landmarks are synthesised from shoulders
            when they are not visible (e.g. seated user).
        """
        h, w = frame.shape[:2]
        rgb = np.ascontiguousarray(frame[:, :, ::-1])
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        result = self._landmarker.detect(mp_image)

        if not result.pose_landmarks:
            return None

        pose_lm = result.pose_landmarks[0]

        landmarks: Dict[str, Tuple[float, float]] = {}
        for name, idx in _LANDMARK_MAP.items():
            lm = pose_lm[idx]
            vis = max(lm.visibility, lm.presence)
            if vis < _VIS_THRESH:
                continue
            landmarks[name] = (lm.x * w, lm.y * h)

        # Must have both shoulders at minimum
        if "left_shoulder" not in landmarks or "right_shoulder" not in landmarks:
            return None

        # Synthesise hips from shoulders when not visible (seated users)
        ls = np.array(landmarks["left_shoulder"])
        rs = np.array(landmarks["right_shoulder"])
        torso_est = np.linalg.norm(ls - rs) * 1.2  # rough torso length

        if "left_hip" not in landmarks:
            landmarks["left_hip"] = (ls[0], ls[1] + torso_est)
        if "right_hip" not in landmarks:
            landmarks["right_hip"] = (rs[0], rs[1] + torso_est)

        return landmarks

    def close(self) -> None:
        self._landmarker.close()
