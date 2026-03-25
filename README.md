# Virtual Try-On (Real-Time Webcam)

A real-time “virtual mirror” that overlays flat-lay garment images on a live webcam feed. The **default** pipeline runs on **CPU** (MediaPipe pose + selfie segmentation). **Optional** learned segmentation uses **PyTorch** (GPU recommended for training; inference can use CPU or CUDA).

## Pipeline

```
Webcam → Pose → Person mask → Kalman → TPS (6 anchors; hem blended toward live silhouette) → Lighting → Blend → Display
```

| Stage | Description |
|---|---|
| **Pose estimation** | MediaPipe Tasks **PoseLandmarker** (lite `.task` model) yields 2D landmarks (shoulders, hips, elbows, etc.). |
| **Person segmentation** | Default: MediaPipe **selfie** TFLite mask. Optional: **segmentation-models-pytorch** U-Net trained on pseudo-labels (`training/`). |
| **Kalman smoothing** | Per-joint filters (constant-velocity) reduce jitter. |
| **TPS warping** | Affine pre-align + thin-plate spline on six anchors; silhouette can refine **hem centre** toward the live mask (median + EMA). |
| **Lighting** | Gamma from face-ROI luminance to match scene brightness. |
| **Blend** | Soft mask + alpha composite of the warped garment. |

## Project structure

```
vton/
├── main.py                 # Webcam loop
├── pose_estimator.py       # MediaPipe PoseLandmarker wrapper
├── person_segmenter.py     # MediaPipe selfie TFLite → mask
├── learned_segmenter.py    # Optional smp U-Net inference
├── smp_unet.py             # segmentation-models-pytorch factory + preprocessing
├── models/unet_person.py   # Legacy checkpoint loader only
├── silhouette.py           # Torso ROI, hem sampling, hem-centre TPS hint
├── kalman_smoother.py
├── tps_warper.py
├── lighting_adapter.py
├── blender.py
├── evaluator.py
├── config.py
└── assets/
    ├── garments/
    ├── pose_landmarker_lite.task
    ├── selfie_segmenter.tflite
    └── person_unet.pt       # optional; after training
requirements.txt            # runtime (CPU)
requirements-ml.txt         # PyTorch + smp (optional)
training/                   # pseudo-label + train segmenter
```

## Setup

```bash
git clone <repo-url>
cd Alpha_Centauri

python -m venv .venv
source .venv/bin/activate          # macOS/Linux
# .venv\Scripts\activate           # Windows

pip install -r requirements.txt

# Optional: train / run learned segmenter
# pip install -r requirements-ml.txt
```

Downloaded task models live under `vton/assets/` (see `config.py` for paths).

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
| `d` | Toggle debug overlay (TPS anchors, bboxes, silhouette stats) |

## Configuration

Main knobs are in `vton/config.py`. Environment overrides:

| Variable | Effect |
|----------|--------|
| `VTON_SEGMENTER` | `mediapipe` or `learned` (same idea as `SEGMENTER_BACKEND`) |
| `VTON_DEVICE` | `auto`, `cuda`, or `cpu` — used for learned segmenter when `LEARNED_SEG_DEVICE` reads it |
| `VTON_SMP_ENCODER` | Encoder name (e.g. `resnet34`) when it must match a checkpoint without embedded `encoder_name` |

### Selected `config.py` parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `FRAME_WIDTH` / `FRAME_HEIGHT` | `640` / `480` | Capture / processing size |
| `TARGET_FPS` | `15` | Target loop rate; drives Kalman `KALMAN_DT` |
| `POSE_MIN_DETECTION_CONF` | `0.5` | Pose detection confidence (Tasks API) |
| `PROCESS_NOISE_STD` | `3.0` | Kalman process noise (px-scale prior) |
| `MEASUREMENT_NOISE_STD` | `8.0` | Kalman measurement noise (px) |
| `TPS_LAMBDA` | `0.10` | TPS bending-energy regularisation |
| `COARSE_GRID_SIZE` | `(32, 24)` | Coarse grid for TPS remap (cols, rows) |
| `GAMMA_CLAMP` | `(0.4, 2.5)` | Min / max gamma |
| `MASK_THRESHOLD` | `240` | White-background garment mask threshold |
| `SEGMENTER_BACKEND` | `mediapipe` | `mediapipe` or `learned` |
| `USE_SILHOUETTE` | `True` | Use mask to steer hem-centre TPS target |
| `SILHOUETTE_HEM_BLEND` | `0.42` | Blend silhouette vs pose for hem |
| `SILHOUETTE_EMA` | `0.38` | Temporal EMA on hem samples |
| `LEARNED_SMP_ENCODER` | `resnet34` | smp encoder; must match training `--encoder` when needed |

Set `USE_SILHOUETTE = False` for pose-only hem (no silhouette refinement).

### Learned segmenter (optional)

1. `pip install -r requirements-ml.txt`
2. `python training/pseudo_label.py --images_dir ... --out_dir training/data/seg --copy_images`
3. `python training/train_segmenter.py --data_root training/data/seg --encoder resnet34`
4. Set `SEGMENTER_BACKEND = "learned"` or `export VTON_SEGMENTER=learned`.
5. Ensure `LEARNED_SMP_ENCODER` / `VTON_SMP_ENCODER` matches `--encoder` if your checkpoint omits `encoder_name`.

Weights default to `vton/assets/person_unet.pt`. Details: `training/README.md`.

## Evaluation

- **FPS** — rolling on-screen average (target ≥ 15 on CPU for default stack).
- **SSIM** — `evaluator.compute_ssim()` when you supply reference frames.

## Tech stack

- **MediaPipe Tasks** — pose; image segmenter (selfie).
- **OpenCV + NumPy** — warping, blending, preprocessing.
- **SciPy** — optional TPS-related utilities.
- **scikit-image** — SSIM.
- **PyTorch + segmentation-models-pytorch** — optional learned mask (see `requirements-ml.txt`).

## License

This project is for academic/research use.
