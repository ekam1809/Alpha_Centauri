"""Resize garment images to the canonical HRVITON canvas (384×512) without distortion.

Uniform scale fits the image inside the target rectangle; remaining area is
**transparent** (alpha 0) by default so the VTON mask uses true alpha like cut-out
assets. Use ``--white-margins`` for opaque white padding. Output is BGRA PNG.

Usage::

    python -m vton.normalize_garment path/to/shirt.png -o path/to/shirt_384x512.png
    python -m vton.normalize_garment a.png b.png --output-dir ./out
"""

from __future__ import annotations

import argparse
import os
import sys

import cv2
import numpy as np

# Matches typical ``hrviton_*_00edited.png`` assets in this repo.
DEFAULT_WIDTH = 384
DEFAULT_HEIGHT = 512


def _to_bgra(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.ndim == 3 and img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
    if img.ndim == 3 and img.shape[2] == 4:
        return img
    raise ValueError(f"Unsupported image shape: {img.shape}")


def normalize_garment_canvas(
    img: np.ndarray,
    target_w: int = DEFAULT_WIDTH,
    target_h: int = DEFAULT_HEIGHT,
    *,
    transparent_margins: bool = True,
) -> np.ndarray:
    """Return *img* scaled uniformly and centered on a ``target_w``×``target_h`` BGRA canvas.

    If *transparent_margins* is True, padding is (0,0,0,0); else opaque white (255,255,255,255).
    """
    if target_w <= 0 or target_h <= 0:
        raise ValueError("target width and height must be positive")

    img = _to_bgra(img)
    h, w = img.shape[:2]
    if h == 0 or w == 0:
        raise ValueError("empty image")

    scale = min(target_w / w, target_h / h)
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(img, (nw, nh), interpolation=interp)

    if transparent_margins:
        canvas = np.zeros((target_h, target_w, 4), dtype=np.uint8)
    else:
        canvas = np.full((target_h, target_w, 4), (255, 255, 255, 255), dtype=np.uint8)
    x0 = (target_w - nw) // 2
    y0 = (target_h - nh) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return canvas


def _load(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return img


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        description=(
            f"Fit garment image(s) inside {DEFAULT_WIDTH}×{DEFAULT_HEIGHT} (default) "
            "with uniform scale; transparent letterbox by default (BGRA PNG)."
        ),
    )
    p.add_argument(
        "inputs",
        nargs="+",
        help="Input image path(s)",
    )
    p.add_argument(
        "-o", "--output",
        help="Output path (exactly one input required)",
    )
    p.add_argument(
        "--output-dir",
        metavar="DIR",
        help="Write outputs here; filenames derived from inputs",
    )
    p.add_argument(
        "--width",
        type=int,
        default=DEFAULT_WIDTH,
        help=f"Canvas width (default {DEFAULT_WIDTH})",
    )
    p.add_argument(
        "--height",
        type=int,
        default=DEFAULT_HEIGHT,
        help=f"Canvas height (default {DEFAULT_HEIGHT})",
    )
    p.add_argument(
        "--suffix",
        default="_384x512",
        help='Append to stem when using --output-dir (default "_384x512")',
    )
    p.add_argument(
        "--white-margins",
        action="store_true",
        help="Fill letterbox with opaque white instead of transparent",
    )
    args = p.parse_args(argv)

    if args.output and len(args.inputs) != 1:
        print("error: -o/--output requires exactly one input file", file=sys.stderr)
        sys.exit(2)
    if args.output and args.output_dir:
        print("error: use either -o or --output-dir, not both", file=sys.stderr)
        sys.exit(2)
    if not args.output and not args.output_dir:
        print("error: specify -o for one file or --output-dir for batch", file=sys.stderr)
        sys.exit(2)

    tw, th = args.width, args.height

    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)

    for path in args.inputs:
        try:
            raw = _load(path)
            out_img = normalize_garment_canvas(
                raw, tw, th, transparent_margins=not args.white_margins
            )
        except (FileNotFoundError, ValueError) as e:
            print(f"[ERROR] {path}: {e}", file=sys.stderr)
            sys.exit(1)

        if args.output:
            out_path = args.output
        else:
            base = os.path.basename(path)
            stem, _ext = os.path.splitext(base)
            out_name = f"{stem}{args.suffix}.png"
            out_path = os.path.join(args.output_dir, out_name)

        if not cv2.imwrite(out_path, out_img):
            print(f"[ERROR] failed to write {out_path}", file=sys.stderr)
            sys.exit(1)
        print(out_path)


if __name__ == "__main__":
    main()
