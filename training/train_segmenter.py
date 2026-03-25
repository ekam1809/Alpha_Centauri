#!/usr/bin/env python3
"""Train a U-Net (segmentation-models-pytorch) on image/mask pairs.

Uses an ImageNet-pretrained encoder (default: ResNet34). Same data layout as before:
``data_root/images/`` + ``data_root/masks/*.png``.

Examples:
    pip install -r requirements-ml.txt
    python training/pseudo_label.py --images_dir ~/Pictures/calib --out_dir training/data/seg
    python training/train_segmenter.py --data_root training/data/seg --epochs 30 --encoder resnet34
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


class SegFolderDataset(Dataset):
    def __init__(
        self,
        root: Path,
        names: list[str],
        img_size: int,
        preprocess,
    ) -> None:
        self.root = root
        self.names = names
        self.img_size = img_size
        self.preprocess = preprocess

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        name = self.names[idx]
        img_path = self.root / "images" / name
        stem = Path(name).stem
        mpath = self.root / "masks" / f"{stem}.png"
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            raise FileNotFoundError(img_path)
        mask = cv2.imread(str(mpath), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(mpath)

        bgr = cv2.resize(bgr, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)
        rgb = bgr[:, :, ::-1].astype(np.float32)
        x_np = self.preprocess(rgb)
        x = torch.from_numpy(x_np.transpose(2, 0, 1).astype(np.float32))
        y = (mask > 127).astype(np.float32)
        y = torch.from_numpy(y[None, ...])
        return x, y


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", type=Path, default=ROOT / "training" / "data" / "seg")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--img_size", type=int, default=256)
    ap.add_argument("--val_frac", type=float, default=0.1)
    ap.add_argument(
        "--encoder",
        type=str,
        default="resnet34",
        help="smp encoder, e.g. resnet34, mobilenet_v2, efficientnet-b0",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=ROOT / "vton" / "assets" / "person_unet.pt",
    )
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available — using CPU (slow).")
        args.device = "cpu"

    imgs = sorted((args.data_root / "images").glob("*"))
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    names = [p.name for p in imgs if p.suffix.lower() in exts]
    if len(names) < 4:
        print(f"Need at least 4 images in {args.data_root / 'images'}")
        sys.exit(1)

    random.seed(42)
    random.shuffle(names)
    n_val = max(1, int(len(names) * args.val_frac))
    val_names = names[:n_val]
    train_names = names[n_val:]

    from vton.smp_unet import build_unet, get_preprocessing_fn

    preprocess = get_preprocessing_fn(args.encoder, pretrained="imagenet")

    train_ds = SegFolderDataset(args.data_root, train_names, args.img_size, preprocess)
    val_ds = SegFolderDataset(args.data_root, val_names, args.img_size, preprocess)
    train_ld = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_ld = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = build_unet(args.encoder, encoder_weights="imagenet").to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))
    loss_fn = nn.BCEWithLogitsLoss()

    best_val = float("inf")
    args.out.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(args.epochs):
        model.train()
        tr_loss = 0.0
        for x, y in train_ld:
            x = x.to(args.device)
            y = y.to(args.device)
            opt.zero_grad()
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            opt.step()
            tr_loss += loss.item() * x.size(0)
        tr_loss /= len(train_ds)

        model.eval()
        va_loss = 0.0
        with torch.no_grad():
            for x, y in val_ld:
                x = x.to(args.device)
                y = y.to(args.device)
                logits = model(x)
                va_loss += loss_fn(logits, y).item() * x.size(0)
        va_loss /= len(val_ds)
        sched.step()

        print(f"epoch {epoch + 1:03d}/{args.epochs}  train {tr_loss:.4f}  val {va_loss:.4f}")

        if va_loss < best_val:
            best_val = va_loss
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "encoder_name": args.encoder,
                },
                args.out,
            )
            print(f"  saved -> {args.out}")

    print("Training finished.")


if __name__ == "__main__":
    main()
