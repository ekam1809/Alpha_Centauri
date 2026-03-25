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

        # Process noise: piece-wise constant acceleration model
        # G = [0.5*dt^2, 0.5*dt^2, dt, dt]^T  (per-axis)
        q = config.PROCESS_NOISE_STD ** 2
        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt3 * dt
        self.Q = q * np.array(
            [[dt4 / 4, 0,       dt3 / 2, 0      ],
             [0,       dt4 / 4, 0,       dt3 / 2],
             [dt3 / 2, 0,       dt2,     0      ],
             [0,       dt3 / 2, 0,       dt2    ]],
            dtype=np.float64,
        )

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
