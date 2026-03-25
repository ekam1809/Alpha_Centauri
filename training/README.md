# Training the learned person segmenter

The demo can use either **MediaPipe selfie** (default, TFLite) or a small **PyTorch U-Net** you train on your GPU.

## 1. Install ML dependencies

```bash
pip install -r requirements-ml.txt
```

## 2. Build a dataset (pseudo-labels)

Collect diverse **RGB photos** with people (webcam grabs, COCO-style data, etc.), then run:

```bash
python training/pseudo_label.py --images_dir /path/to/photos --out_dir training/data/seg --copy_images
```

This writes:

- `training/data/seg/images/` — copies or symlinks of inputs
- `training/data/seg/masks/` — binary masks from MediaPipe selfie (teacher)

You can replace any masks by hand if needed (same basename `.png` under `masks/`).

## 3. Train on GPU

```bash
python training/train_segmenter.py \
  --data_root training/data/seg \
  --epochs 40 \
  --batch_size 8 \
  --out vton/assets/person_unet.pt
```

Weights are saved to `vton/assets/person_unet.pt` by default.

## 4. Run the demo with the learned model

In `vton/config.py` set:

```python
SEGMENTER_BACKEND = "learned"
LEARNED_SEG_DEVICE = "auto"   # or "cuda" / "cpu"
```

Then:

```bash
python -m vton
```

The student model distills the teacher; with enough varied data it can generalize a bit beyond raw MediaPipe. For best results, add hundreds–thousands of frames.
