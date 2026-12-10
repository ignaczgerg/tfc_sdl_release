#!/usr/bin/env python3
"""Run the trained U-Net over the train/val/test images and cache (image, mask) tensors.

The classifier (train_classifier.py) reads these cached tensors.
"""

import os
import argparse
from pathlib import Path
from collections import deque
import hashlib

import pandas as pd
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm
import segmentation_models_pytorch as smp

from config import CACHE_PATH


def main(csv_files, unet_ckpt, cache_dir=CACHE_PATH, sample_dir=None):
    # where to cache the preprocessed tensors
    CACHE_DIR = Path(cache_dir)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    # optional: where to dump the last 100 sample PNGs for a visual check
    SAMPLE_DIR = Path(sample_dir) if sample_dir else None
    if SAMPLE_DIR:
        SAMPLE_DIR.mkdir(parents=True, exist_ok=True)

    # 1) load U-Net on GPU if requested
    device    = torch.device("cpu")
    seg_model = None
    if unet_ckpt:
        device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        seg_model = smp.Unet(
            encoder_name='resnet34', encoder_weights=None,
            in_channels=1, classes=2, activation=None
        ).to(device).eval()
        seg_model.load_state_dict(torch.load(unet_ckpt, map_location='cpu'))

    last_samples = deque(maxlen=100)

    # 2) loop over each split CSV (train/val/test) with tqdm
    for csv_path in tqdm(csv_files, desc="CSV splits", unit="file"):
        df = pd.read_csv(csv_path, header=None, names=["path","cls"])
        # inner loop with its own tqdm
        for img_path, _cls in tqdm(df.itertuples(index=False),
                                   desc=f"Caching {Path(csv_path).name}",
                                   total=len(df), unit="img"):
            # 3) build a unique cache key + skip if already done
            key        = hashlib.md5(img_path.encode()).hexdigest()
            cache_file = CACHE_DIR / f"{key}.pt"
            if cache_file.exists():
                continue

            # 4) load the image (the crop box covers the full frame)
            with Image.open(img_path) as im:
                gray_pil = im.convert("L")
            w, h     = gray_pil.size
            crop_box = (0, 0, w, h)
            gray_pil = gray_pil.crop(crop_box)
            gray_np  = np.array(gray_pil, dtype=np.uint8)

            # 5) run the U-Net (if provided) to get two masks
            if seg_model:
                inp    = (
                    torch.from_numpy(gray_np)
                         .unsqueeze(0).unsqueeze(0)
                         .to(device).float()
                         / 255.0
                )
                with torch.no_grad():
                    logits = seg_model(inp)         # (1,2,H,W)
                    probs  = torch.sigmoid(logits)[0]  # (2,H,W)
                liq_np  = (probs[0].cpu().numpy() > 0.5).astype(np.uint8)
                film_np = (probs[1].cpu().numpy() > 0.5).astype(np.uint8)
            else:
                liq_np  = np.zeros_like(gray_np, dtype=np.uint8)
                film_np = np.zeros_like(gray_np, dtype=np.uint8)

            # 6) convert to tensors and cache as .pt
            img_t  = torch.from_numpy(gray_np).unsqueeze(0).float() / 255.0   # (1,H,W)
            mask_t = torch.from_numpy(
                np.stack([liq_np, film_np], axis=0)
            ).float()                                                       # (2,H,W)
            torch.save((img_t, mask_t), cache_file)

            # 7) record for the final 100‐sample dump
            last_samples.append((key, gray_np, liq_np, film_np))

    # 8) write out last 100 raw PNGs for quick visual QA
    for key, gray_np, liq_np, film_np in (last_samples if SAMPLE_DIR else []):
        Image.fromarray(gray_np).save(SAMPLE_DIR/f"{key}_gray.png")
        Image.fromarray(liq_np * 255).save(SAMPLE_DIR/f"{key}_liquid.png")
        Image.fromarray(film_np * 255).save(SAMPLE_DIR/f"{key}_film.png")

    print(f"Done. Cached tensors in {CACHE_DIR}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Cache images + 2-channel masks for train/val/test splits"
    )
    p.add_argument(
        '--csvs', nargs='+', required=True,
        help="Paths to your train/val/test CSVs (each row: image_path,class)"
    )
    p.add_argument(
        '--unet_ckpt', default=None,
        help="Path to unet_best.pth (omit to skip segmentation / just cache raw crops)"
    )
    p.add_argument('--cache_dir', default=CACHE_PATH, help="Where the tensors are written")
    p.add_argument('--sample_dir', default=None, help="Optional folder for 100 sample PNGs")
    args = p.parse_args()
    main(args.csvs, args.unet_ckpt, args.cache_dir, args.sample_dir)
