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
PROCESS_NOISE_STD = 3.0            # expected position change per frame (px) — sets Kalman gain
MEASUREMENT_NOISE_STD = 8.0        # standard-dev of measurement noise (px)

# ── Thin-Plate Spline warping ──────────────────────────────────────
TPS_LAMBDA = 0.15                  # bending-energy regularisation weight
COARSE_GRID_SIZE = (32, 24)        # (cols, rows) for coarse TPS eval grid

# Normalised control-point locations on the garment template image
# (x_frac, y_frac) where (0,0)=top-left, (1,1)=bottom-right.
# Order must match the body landmarks they map to.
GARMENT_CONTROL_POINTS = [
    (0.50, 0.08),   # neckline centre    → neck_top
    (0.33, 0.12),   # left collar edge   → left collar body
    (0.67, 0.12),   # right collar edge  → right collar body
    (0.20, 0.10),   # left shoulder      → left_shoulder expanded
    (0.80, 0.10),   # right shoulder     → right_shoulder expanded
    (0.10, 0.38),   # left sleeve tip    → left arm (55% to elbow)
    (0.90, 0.38),   # right sleeve tip   → right arm (55% to elbow)
    (0.18, 0.88),   # waist left         → left_hip expanded + drop
    (0.82, 0.88),   # waist right        → right_hip expanded + drop
    (0.50, 0.93),   # hem centre         → hip_mid + drops
]

# ── Lighting adaptation ────────────────────────────────────────────
LUM_WEIGHTS = (0.299, 0.587, 0.114)   # ITU-R BT.601 RGB→luminance
GAMMA_CLAMP = (0.4, 2.5)              # min / max allowed gamma
FACE_ROI_EXPAND = 1.5                 # face bbox expansion factor

# ── Blender / masking ──────────────────────────────────────────────
MASK_THRESHOLD = 240                   # grayscale cutoff for white-bg removal
MASK_MORPH_KERNEL = 11                 # morphological-close kernel size
MASK_BLUR_SIGMA = 3                    # Gaussian blur σ for soft mask edges

# ── Debug ───────────────────────────────────────────────────────────
DEBUG_OVERLAY = False   # press 'd' at runtime to toggle

# ── Garment assets ─────────────────────────────────────────────────
ASSETS_DIR = os.path.join(os.path.dirname(__file__), "assets", "garments")
DEFAULT_GARMENT = os.path.join(ASSETS_DIR, "hrviton_00000_00edited.png")
