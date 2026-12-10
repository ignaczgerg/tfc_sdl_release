import os
import argparse
from glob import glob

import torch
from PIL import Image
import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import torchvision.transforms as T

def find_all_mask_csvs(parent_dir):
    csvs = []
    for root, _, files in os.walk(parent_dir):
        if 'masked_images.csv' in files:
            csvs.append(os.path.join(root, 'masked_images.csv'))
    return csvs

def load_manual_paths(base_dir):
    records = []
    for csv in find_all_mask_csvs(base_dir):
        df = pd.read_csv(csv, header=None, names=['image','film','liq'])
        records.extend(df['image'].dropna().tolist())
    return set(records)

def main():
    p = argparse.ArgumentParser(
        description="Run inference on ALL unlabeled .tiff under base_dir"
    )
    p.add_argument('--base_dir',   required=True, help="root folder of your images + CSVs")
    p.add_argument('--checkpoint', required=True, help="path to unet_best.pth")
    p.add_argument('--threshold',  type=float, default=0.5, help="sigmoid threshold")
    args = p.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = smp.Unet(
        encoder_name='resnet34',
        encoder_weights=None,  
        in_channels=1,
        classes=2,
        activation=None
    )
    state = torch.load(args.checkpoint, map_location='cpu')
    model.load_state_dict(state)
    model = model.to(device).eval()

    manual = load_manual_paths(args.base_dir)

    to_tensor = T.ToTensor()

    for root, _, files in os.walk(args.base_dir):
        for f in files:
            if not f.lower().endswith('.tiff'):
                continue
            img_path = os.path.join(root, f)
            if img_path in manual:
                continue

            pil  = Image.open(img_path).convert('L')
            w, h    = pil.size

            crop_box = (0, 0, w, h)
            pil  = pil.crop(crop_box)
            
            x    = to_tensor(pil).unsqueeze(0).to(device)  # (1,1,H,W)
            with torch.no_grad():
                logits = model(x)
                probs  = torch.sigmoid(logits)[0].cpu().numpy()  # (2,H,W)

            pred_liq  = (probs[0] > args.threshold).astype(np.uint8) * 255
            pred_film = (probs[1] > args.threshold).astype(np.uint8) * 255

            base, _ = os.path.splitext(img_path)
            Image.fromarray(pred_film).save(base + '_film_mask.png')
            Image.fromarray(pred_liq ).save(base + '_liquid_mask.png')

            print(f"[+] wrote masks for {img_path}")

if __name__ == "__main__":
    main()
