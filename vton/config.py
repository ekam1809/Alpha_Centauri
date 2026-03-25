"""Central configuration for the Virtual Try-On pipeline.

All tunable hyperparameters live here so they can be adjusted
without touching module internals.
"""

import os

# ── Pipeline ────────────────────────────────────────────────────────
WEBCAM_ID = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
TARGET_FPS = 15

# ── Pose estimation (MediaPipe Tasks API) ───────────────────────────
POSE_MODEL_PATH = os.path.join(
    os.path.dirname(__file__), "assets", "pose_landmarker_lite.task"
)
POSE_MIN_DETECTION_CONF = 0.5
POSE_MIN_TRACKING_CONF = 0.5
POSE_MIN_PRESENCE_CONF = 0.5

# Landmark names we actually use (upper-body garment overlay)
LANDMARK_NAMES = [
    "nose",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_hip",
    "right_hip",
]

# ── Kalman filter ───────────────────────────────────────────────────
KALMAN_DT = 1.0 / TARGET_FPS      # time-step between frames
PROCESS_NOISE_STD = 1e-2           # standard-dev of acceleration noise
MEASUREMENT_NOISE_STD = 5.0        # standard-dev of measurement noise (px)

# ── Thin-Plate Spline warping ──────────────────────────────────────
TPS_LAMBDA = 1e-3                  # bending-energy regularisation weight
COARSE_GRID_SIZE = (32, 24)        # (cols, rows) for coarse TPS eval grid

# Normalised control-point locations on the garment template image
# (x_frac, y_frac) where (0,0)=top-left, (1,1)=bottom-right.
# Order must match the body landmarks they map to.
GARMENT_CONTROL_POINTS = [
    (0.50, 0.00),   # neckline centre   → midpoint(left_shoulder, right_shoulder) raised
    (0.15, 0.08),   # left shoulder      → left_shoulder
    (0.85, 0.08),   # right shoulder     → right_shoulder
    (0.00, 0.25),   # left sleeve tip    → left_elbow
    (1.00, 0.25),   # right sleeve tip   → right_elbow
    (0.15, 0.95),   # waist left         → left_hip
    (0.85, 0.95),   # waist right        → right_hip
    (0.50, 1.00),   # hem centre         → midpoint(left_hip, right_hip)
]

# ── Lighting adaptation ────────────────────────────────────────────
LUM_WEIGHTS = (0.299, 0.587, 0.114)   # ITU-R BT.601 RGB→luminance
GAMMA_CLAMP = (0.4, 2.5)              # min / max allowed gamma
FACE_ROI_EXPAND = 1.5                 # face bbox expansion factor

# ── Blender / masking ──────────────────────────────────────────────
MASK_THRESHOLD = 240                   # grayscale cutoff for white-bg removal
MASK_MORPH_KERNEL = 5                  # morphological-close kernel size
MASK_BLUR_SIGMA = 3                    # Gaussian blur σ for soft mask edges

# ── Garment assets ─────────────────────────────────────────────────
ASSETS_DIR = os.path.join(os.path.dirname(__file__), "assets", "garments")
DEFAULT_GARMENT = os.path.join(ASSETS_DIR, "hrviton_00000_00edited.png")
