"""Per-joint Kalman filter with a constant-velocity state model.

State vector:  x = [px, py, vx, vy]^T
Transition:    F = [[1, 0, dt, 0 ],
                    [0, 1, 0,  dt],
                    [0, 0, 1,  0 ],
                    [0, 0, 0,  1 ]]
Measurement:   H = [[1, 0, 0, 0],
                    [0, 1, 0, 0]]

Process noise Q is derived from piece-wise constant white-noise
acceleration with standard deviation ``config.PROCESS_NOISE_STD``.
Measurement noise R is isotropic with std ``config.MEASUREMENT_NOISE_STD``.

Pure NumPy — no filterpy or scipy dependency.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

from . import config


class JointKalmanFilter:
    """4-D constant-velocity Kalman filter for a single 2-D joint."""

    def __init__(self, dt: float = config.KALMAN_DT) -> None:
        self.dt = dt

        # State vector [px, py, vx, vy]
        self.x = np.zeros(4, dtype=np.float64)

        # State covariance — start with high uncertainty
        self.P = np.eye(4, dtype=np.float64) * 500.0

        # Transition matrix (constant velocity)
        self.F = np.array(
            [[1, 0, dt, 0],
             [0, 1, 0, dt],
             [0, 0, 1,  0],
             [0, 0, 0,  1]],
            dtype=np.float64,
        )

        # Measurement matrix — we observe position only
        self.H = np.array(
            [[1, 0, 0, 0],
             [0, 1, 0, 0]],
            dtype=np.float64,
        )

        # Process noise: direct position-uncertainty model.
        # sigma_pos = expected position change per frame (pixels).
        # This gives Q[0,0] = sigma_pos^2, yielding a meaningful
        # steady-state Kalman gain of sigma_pos^2 / (sigma_pos^2 + R).
        sigma_pos = config.PROCESS_NOISE_STD
        self.Q = np.diag([
            sigma_pos ** 2,
            sigma_pos ** 2,
            (sigma_pos / dt) ** 2,
            (sigma_pos / dt) ** 2,
        ]).astype(np.float64)

        # Measurement noise (isotropic)
        r = config.MEASUREMENT_NOISE_STD ** 2
        self.R = np.diag([r, r]).astype(np.float64)

        self._initialised = False

    # ── public API ──────────────────────────────────────────────────

    def predict(self) -> None:
        """Time-update (predict) step."""
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

    def update(self, z: np.ndarray) -> None:
        """Measurement-update (correct) step.

        Parameters
        ----------
        z : array-like, shape (2,)
            Observed (x, y) position in pixels.
        """
        z = np.asarray(z, dtype=np.float64)

        if not self._initialised:
            self.x[:2] = z
            self._initialised = True
            return

        y = z - self.H @ self.x                       # innovation
        S = self.H @ self.P @ self.H.T + self.R       # innovation covariance
        K = self.P @ self.H.T @ np.linalg.inv(S)      # Kalman gain
        self.x = self.x + K @ y
        I_KH = np.eye(4) - K @ self.H
        # Joseph form for numerical stability
        self.P = I_KH @ self.P @ I_KH.T + K @ self.R @ K.T

    def get_position(self) -> Tuple[float, float]:
        """Return filtered (x, y) position."""
        return float(self.x[0]), float(self.x[1])


class PoseSmoother:
    """Manages one ``JointKalmanFilter`` per landmark name."""

    def __init__(self) -> None:
        self._filters: Dict[str, JointKalmanFilter] = {}

    def smooth(
        self, landmarks: Dict[str, Tuple[float, float]]
    ) -> Dict[str, Tuple[float, float]]:
        """Apply predict → update for every joint and return smoothed positions.

        Parameters
        ----------
        landmarks : dict
            ``{name: (x_px, y_px)}`` from ``PoseEstimator.estimate``.

        Returns
        -------
        dict
            Same structure with jitter-smoothed coordinates.
        """
        smoothed: Dict[str, Tuple[float, float]] = {}

        for name, (x, y) in landmarks.items():
            if name not in self._filters:
                self._filters[name] = JointKalmanFilter()
            kf = self._filters[name]
            kf.predict()
            kf.update(np.array([x, y]))
            smoothed[name] = kf.get_position()

        return smoothed
