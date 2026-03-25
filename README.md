# Virtual Try-On (CPU Real-Time)

A real-time "Virtual Mirror" that overlays garment images onto a live webcam feed, running entirely on CPU — no GPU required.

## Pipeline

```
Webcam → Pose → Selfie Segmentation → Kalman → TPS (6 anchors; hem row blended toward live silhouette) → Lighting → Blend → Display
```

| Stage | Description |
|---|---|
| **Pose Estimation** | MediaPipe Pose detects 2D body landmarks (shoulders, hips, elbows, etc.) |
| **Selfie Segmentation** | MediaPipe Image Segmenter produces a person mask; a torso ROI crops out legs |
| **Kalman Smoothing** | Per-joint Kalman filters with a constant-velocity model remove frame-to-frame jitter |
| **TPS Warping** | Affine pre-align + TPS on 6 pose anchors; segmentation refines hem centre toward live hem (median + EMA; avoids TPS folding from dense hem pairs) |
| **Lighting Adaptation** | Gamma correction matches garment brightness to scene illumination via face ROI luminance |
| **Alpha Blending** | Soft-mask compositing overlays the warped garment onto the webcam frame |

## Project Structure

```
vton/
├── main.py               # Webcam loop — wires all modules together
├── pose_estimator.py     # MediaPipe wrapper → landmark dict per frame
├── person_segmenter.py   # MediaPipe selfie segmentation → person mask
├── learned_segmenter.py # Optional PyTorch U-Net (see training/)
├── models/unet_person.py
├── silhouette.py        # Torso ROI, hem sampling, hem-centre blend into TPS dst
├── kalman_smoother.py    # Per-joint Kalman filter (state: [x, y, vx, vy])
├── tps_warper.py         # Affine pre-alignment + TPS kernel solve + cv2.remap
├── lighting_adapter.py   # Face ROI luminance sampling + gamma correction
├── blender.py            # White-bg mask generation + alpha compositing
├── evaluator.py          # FPS tracker + SSIM computation
├── config.py             # All tunable hyperparameters
└── assets/
    ├── garments/         # Garment PNGs (flat-lay T-shirts)
    ├── pose_landmarker_lite.task
    ├── selfie_segmenter.tflite
    └── person_unet.pt     # after training (optional)
requirements.txt
requirements-ml.txt
training/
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

# Optional: learned person segmentation (GPU train, GPU/CPU inference)
# pip install -r requirements-ml.txt
# See training/README.md
```

## Usage

```bash
python -m vton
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
| `USE_SILHOUETTE` | `True` | Blend hem-centre TPS target toward segmented hem |
| `SILHOUETTE_HEM_SAMPLES` | `12` | Samples along hem for median position |
| `SILHOUETTE_HEM_BLEND` | `0.42` | How much to trust silhouette vs pose hem |
| `SILHOUETTE_EMA` | `0.38` | Temporal smoothing of hem samples |

Set `USE_SILHOUETTE = False` in `config.py` to fall back to pose-only TPS.

### Learned segmenter (GPU training)

1. `pip install -r requirements-ml.txt`
2. `python training/pseudo_label.py --images_dir ... --out_dir training/data/seg --copy_images`
3. `python training/train_segmenter.py --data_root training/data/seg`
4. Set `SEGMENTER_BACKEND = "learned"` in `vton/config.py` (or export `VTON_SEGMENTER=learned`).

Weights path: `vton/assets/person_unet.pt`. Device: `LEARNED_SEG_DEVICE` or `VTON_DEVICE=cuda`.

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
