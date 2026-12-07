> Copy of the CMPUT 414 (Winter 2026) team repository [harshman7/Alpha_Centauri](https://github.com/harshman7/Alpha_Centauri), kept with its full history.
> Team: [@harshman7](https://github.com/harshman7), [@avreet-14](https://github.com/avreet-14) and me ([@ekam1809](https://github.com/ekam1809)).

# Virtual Try-On (CPU Real-Time)

A real-time "Virtual Mirror" that overlays garment images onto a live webcam feed, running entirely on CPU — no GPU required.

## Pipeline

```
Webcam → Pose Estimation → Kalman Smoothing → TPS Warp → Lighting Adaptation → Alpha Blend → Display
```

| Stage | Description |
|---|---|
| **Pose Estimation** | MediaPipe Pose detects 2D body landmarks (shoulders, hips, elbows, etc.) |
| **Kalman Smoothing** | Per-joint Kalman filters with a constant-velocity model remove frame-to-frame jitter |
| **TPS Warping** | Thin-Plate Spline warp with affine pre-alignment fits the garment to the user's body |
| **Lighting Adaptation** | Gamma correction matches garment brightness to scene illumination via face ROI luminance |
| **Alpha Blending** | Soft-mask compositing overlays the warped garment onto the webcam frame |

## Project Structure

```
vton/
├── main.py               # Webcam loop — wires all modules together
├── pose_estimator.py     # MediaPipe wrapper → landmark dict per frame
├── kalman_smoother.py    # Per-joint Kalman filter (state: [x, y, vx, vy])
├── tps_warper.py         # Affine pre-alignment + TPS kernel solve + cv2.remap
├── lighting_adapter.py   # Face ROI luminance sampling + gamma correction
├── blender.py            # White-bg mask generation + alpha compositing
├── evaluator.py          # FPS tracker + SSIM computation
├── config.py             # All tunable hyperparameters
└── assets/
    └── garments/         # 20 garment PNGs (flat-lay T-shirts)
requirements.txt
```

## Setup

```bash
# Clone the repo
git clone <repo-url>
cd Alpha_Centauri

# Create a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate   # macOS/Linux
# .venv\Scripts\activate    # Windows

# Install dependencies
pip install -r requirements.txt
```

## Usage

```bash
python -m vton
```

**Phone / Continuity Camera / second webcam:** list indices, then pick one:

```bash
python -m vton --list-cameras
python -m vton --camera 1
# or: VTON_WEBCAM_ID=1 python -m vton
```

### Controls

| Key | Action |
|-----|--------|
| `q` | Quit |
| `n` | Next garment |
| `p` | Previous garment |
| `s` | Save screenshot |

## Configuration

All tunable parameters live in `vton/config.py`:

| Parameter | Default | Description |
|---|---|---|
| `POSE_MODEL_COMPLEXITY` | `1` | MediaPipe model (0 = lite/fast, 1 = full) |
| `PROCESS_NOISE_STD` | `0.01` | Kalman filter process noise |
| `MEASUREMENT_NOISE_STD` | `5.0` | Kalman filter measurement noise (px) |
| `TPS_LAMBDA` | `0.001` | TPS bending-energy regularisation |
| `COARSE_GRID_SIZE` | `(32, 24)` | Coarse TPS eval grid (cols, rows) |
| `GAMMA_CLAMP` | `(0.4, 2.5)` | Allowed gamma correction range |
| `MASK_THRESHOLD` | `240` | Grayscale cutoff for white-bg removal |
| `WEBCAM_ID` | `0` | Default camera index; overridden by `--camera` or `VTON_WEBCAM_ID` |

## Evaluation

- **FPS** — rolling average displayed on screen (target >= 15 FPS on CPU)
- **SSIM** — `evaluator.compute_ssim()` compares composite frames against references
- **User study** — 5-10 participants, Likert scale for realism + temporal stability

## Tech Stack

- **MediaPipe** — pose landmark detection
- **OpenCV + NumPy** — image processing, warping, blending
- **SciPy** — available as TPS fallback if needed
- **scikit-image** — SSIM metric

## License

This project is for academic/research use.
