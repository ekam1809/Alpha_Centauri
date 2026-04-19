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
# If True, warp uses a crop around (mask foreground ∪ template control points)
# so transparent margins do not shrink the garment on the body. Toggle at runtime with 'c'.
WARP_OPAQUE_CROP = False
# Garment colour warp: False = BORDER_REPLICATE (avoids milky white rectangle from
# constant white fill in affine/remap, per debug). True = legacy white border.
WARP_WHITE_GARMENT_BORDER = False

# Normalised control-point locations on the garment template image
# (x_frac, y_frac) where (0,0)=top-left, (1,1)=bottom-right.
# Order must match _body_target_points in tps_warper.py (neck → hem).
#
# flatlay — HRVITON-style wide flat lay on ~384×512.
GARMENT_CONTROL_POINTS = [
    (0.50, 0.08),   # neckline centre    → neck_top
    (0.33, 0.12),   # left collar edge   → left collar body
    (0.67, 0.12),   # right collar edge  → right collar body
    (0.20, 0.10),   # left shoulder      → left_shoulder expanded
    (0.80, 0.10),   # right shoulder     → right_shoulder expanded
    (0.10, 0.27),   # left sleeve tip    → left arm (40% to elbow)
    (0.90, 0.27),   # right sleeve tip   → right arm (40% to elbow)
    (0.18, 0.88),   # waist left         → left_hip expanded + drop
    (0.82, 0.88),   # waist right        → right_hip expanded + drop
    (0.50, 0.93),   # hem centre         → hip_mid + drops
]

# catalog — centred packshot / less horizontal spread.
GARMENT_CONTROL_POINTS_CATALOG = [
    (0.4948, 0.2207),   # neck
    (0.3984, 0.2285),   # L-collar
    (0.5938, 0.2305),   # R-collar
    (0.2760, 0.2695),   # L-shldr
    (0.7083, 0.2676),   # R-shldr
    (0.1771, 0.4531),   # L-slv
    (0.8151, 0.4590),   # R-slv
    (0.2891, 0.7637),   # L-hip
    (0.7083, 0.7637),   # R-hip
    (0.4870, 0.7793),   # hem
]

# Active preset: "flatlay" | "catalog" (set on garment load + ``t`` in main).
GARMENT_PRESET = "flatlay"

# If basename contains any of these (lower-cased), auto-select catalog preset.
GARMENT_CATALOG_NAME_MARKERS = (
    "louis-vuitton",
    "louis_vuitton",
)
# Path contains a ``catalog`` path segment → catalog preset (e.g. garments/catalog/shirt.png).
GARMENT_CATALOG_DIR_NAME = "catalog"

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
