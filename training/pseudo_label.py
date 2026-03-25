#!/usr/bin/env python3
"""Create training masks from RGB images using MediaPipe selfie (teacher).

Usage:
    python training/pseudo_label.py --images_dir path/to/photos --out_dir data/seg

Writes ``out_dir/masks/*.png`` (0 / 255) and copies or symlinks images to ``out_dir/images/``.
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images_dir", type=Path, required=True)
    ap.add_argument("--out_dir", type=Path, default=ROOT / "training" / "data" / "seg")
    ap.add_argument("--copy_images", action="store_true", help="Copy images into out/images")
    args = ap.parse_args()

    import cv2
    import numpy as np

    from vton.person_segmenter import PersonSegmenter

    img_dir = args.out_dir / "images"
    msk_dir = args.out_dir / "masks"
    img_dir.mkdir(parents=True, exist_ok=True)
    msk_dir.mkdir(parents=True, exist_ok=True)

    seg = PersonSegmenter()
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    paths = sorted(p for p in args.images_dir.rglob("*") if p.suffix.lower() in exts)

    if not paths:
        print(f"No images under {args.images_dir}")
        sys.exit(1)

    safe = re.compile(r"[^a-zA-Z0-9._-]+")

    for i, src in enumerate(paths):
        stem = safe.sub("_", src.stem)[:120]
        out_name = f"{stem}_{i:05d}{src.suffix.lower()}"
        dst_img = img_dir / out_name

        if args.copy_images:
            shutil.copy2(src, dst_img)
        else:
            try:
                dst_img.symlink_to(src.resolve())
            except OSError:
                shutil.copy2(src, dst_img)

        bgr = cv2.imread(str(dst_img if args.copy_images else src))
        if bgr is None:
            print(f"Skip (unreadable): {src}")
            continue
        m = seg.segment(bgr)
        mask_u8 = (m >= 0.5).astype(np.uint8) * 255
        cv2.imwrite(str(msk_dir / (Path(out_name).stem + ".png")), mask_u8)

        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(paths)} …")

    seg.close()
    print(f"Done.  {len(paths)} pairs → {args.out_dir}")


if __name__ == "__main__":
    main()
