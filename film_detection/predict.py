#!/usr/bin/env python3
"""Decide whether a film formed in a reaction from the images of its vial.

Every image in the folder is segmented with the U-Net (liquid + film masks) and
classified with the mask-guided ResNet-50. The reaction counts as film-positive when
the fraction of film-positive images exceeds --threshold.

Example
-------
python predict.py \
    --image-dir ../examples/vial_images \
    --unet-ckpt ../weights/film_unet_resnet34.pth \
    --classifier-ckpt ../weights/film_classifier_resnet50.pt

Several folders can be given at once; the result is printed and, with --out, written
to a CSV (folder, n_images, n_film_positive, film_ratio, outcome).

Two pre-processing modes are available (--preprocessing):
  closed-loop  image and masks are cropped to the segmented region and resized to
               1920x1200 with utils.parse_image, as in the closed-loop campaign (default)
  training     full frame and raw U-Net masks, as written by cache_masks.py for
               training the classifier
"""
from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

import numpy as np
import segmentation_models_pytorch as smp
import torch
from PIL import Image

from config import num_classes, target_size
from model import PretrainedModel
from utils import parse_image

FILM_CLASS = 1  # class index of "film formed"


def load_models(unet_ckpt: str | None, classifier_ckpt: str, device: torch.device):
    """Load the U-Net (segmentation) and the ResNet-50 classifier weights."""
    seg_model = None
    if unet_ckpt and Path(unet_ckpt).is_file():
        seg_model = smp.Unet(
            encoder_name="resnet34",
            encoder_weights=None,
            in_channels=1,
            classes=2,
            activation=None,
        )
        seg_model.load_state_dict(torch.load(unet_ckpt, map_location="cpu"))
        seg_model = seg_model.to(device).eval()

    cls_model = PretrainedModel(num_classes=num_classes, target_size=target_size,
                                pretrained_path=None).to(device)
    state = torch.load(classifier_ckpt, map_location=device)
    cls_model.load_state_dict(state["model_state_dict"])
    return seg_model, cls_model.eval()


def full_frame_tensors(path, seg_model, device):
    """Full image + raw U-Net masks, identical to the tensors cached for training."""
    with Image.open(path) as im:
        gray_np = np.array(im.convert("L"), dtype=np.uint8)
    img_t = torch.from_numpy(gray_np).unsqueeze(0).float() / 255.0          # (1,H,W)
    if seg_model is None:
        return img_t, torch.zeros((2, *gray_np.shape), dtype=torch.float32)
    with torch.no_grad():
        probs = torch.sigmoid(seg_model(img_t.unsqueeze(0).to(device)))[0]  # (2,H,W)
    return img_t, (probs > 0.5).float().cpu()


def predict_folder(img_folder, seg_model, cls_model, device, margin=0, save_masks=False,
                   use_cache=False, preprocessing="closed-loop"):
    """Return (n_images, n_film_positive, per-image predictions) for one folder."""
    film_count, total, per_image = 0, 0, []
    for fname in sorted(os.listdir(img_folder)):
        if not fname.lower().endswith((".tiff", ".tif", ".png")) or fname.endswith("_mask.png"):
            continue
        path = str(Path(img_folder, fname))
        if preprocessing == "training":
            img_t, mask_t = full_frame_tensors(path, seg_model, device)
        else:
            img_t, mask_t = parse_image(
                path,
                target_size,
                force_reprocess=not use_cache,
                seg_model=seg_model,
                use_roi=seg_model is not None,
                margin=margin,
                device=device,
            )
            if not use_cache:  # parse_image caches its tensors next to the image
                cache = f"{path}_{target_size[0]}x{target_size[1]}.pt"
                if os.path.exists(cache):
                    os.remove(cache)

        if save_masks:
            # mask_t is (2, H, W): mask_t[0] = liquid, mask_t[1] = film (as fed to the classifier)
            liq_np = (mask_t[0].cpu().numpy() * 255).astype("uint8")
            film_np = (mask_t[1].cpu().numpy() * 255).astype("uint8")
            Image.fromarray(liq_np).save(Path(img_folder) / f"{Path(fname).stem}_liquid_mask.png")
            Image.fromarray(film_np).save(Path(img_folder) / f"{Path(fname).stem}_film_mask.png")

        x = img_t.unsqueeze(0).to(device)
        m = mask_t.unsqueeze(0).to(device)
        with torch.no_grad():
            pred = int(cls_model((x, m)).argmax(dim=1).item())

        film_count += int(pred == FILM_CLASS)
        total += 1
        per_image.append((fname, pred))
        label = "film-positive" if pred == FILM_CLASS else "film-negative"
        print(f"    {fname}: {label} | class {pred}")
    return total, film_count, per_image


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--image-dir", nargs="+", required=True, help="folder(s) with vial images")
    p.add_argument("--unet-ckpt", default="../weights/film_unet_resnet34.pth")
    p.add_argument("--classifier-ckpt", default="../weights/film_classifier_resnet50.pt")
    p.add_argument("--threshold", type=float, default=0.5,
                   help="fraction of film-positive images above which the reaction is positive")
    p.add_argument("--preprocessing", choices=["closed-loop", "training"], default="closed-loop",
                   help="input preparation, see the module docstring")
    p.add_argument("--margin", type=int, default=0, help="margin passed to parse_image")
    p.add_argument("--save-masks", action="store_true",
                   help="write the liquid/film masks as PNG next to each image")
    p.add_argument("--use-cache", action="store_true",
                   help="reuse and keep the pre-processed tensors next to the images")
    p.add_argument("--out", default=None, help="optional CSV for the per-folder results")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    device = torch.device(args.device)
    seg_model, cls_model = load_models(args.unet_ckpt, args.classifier_ckpt, device)
    if seg_model is None:
        print("[warning] no U-Net checkpoint found - running the classifier with empty masks")

    results = []
    for folder in args.image_dir:
        print(f"[{folder}]")
        total, film_count, _ = predict_folder(folder, seg_model, cls_model, device,
                                              args.margin, args.save_masks, args.use_cache,
                                              args.preprocessing)
        if total == 0:
            print("  no images found")
            continue
        ratio = film_count / total
        outcome = 1 if ratio > args.threshold else 0
        print(f"  film-positive {film_count}/{total} (ratio {ratio:.2f}) -> outcome = {outcome}")
        results.append((folder, total, film_count, ratio, outcome))

    if args.out:
        with open(args.out, "w", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["folder", "n_images", "n_film_positive", "film_ratio", "outcome"])
            writer.writerows(results)
        print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
