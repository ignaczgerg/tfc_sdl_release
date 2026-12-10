import os
import pandas as pd
import numpy as np
from PIL import Image
from PIL import ImageStat, ImageFilter
import numpy as np
import torch 
from torch import utils 
from torch.utils import data
from torch.utils.data import Dataset, DataLoader
from glob import glob
import hashlib
from multiprocessing import Pool
from config import NUMBER_IMAGES_PER_EXPERIMENT
from pathlib import Path

import torch.nn.functional as F

def hard_crop_with_unet(gray_np, seg_model, device, margin=6):
    """
    gray_np : (H, W) uint8 image **already bottom-cropped exactly as during
              U-Net training**.
    Returns the cropped uint8 array (still grayscale); falls back to the full
    frame if the mask is empty.
    """
    with torch.no_grad():
        # create and move to device in one go
        inp = (
            torch.tensor(gray_np, dtype=torch.float32)
                 .unsqueeze(0).unsqueeze(0)
                 .to(device)
                 / 255.0
        )
        logits = seg_model(inp)   # now both input & weights are on GPU
        mask_union = (torch.sigmoid(logits)[0] > 0.5)[0]

    ys, xs = torch.where(mask_union)
    if xs.numel() == 0:      # empty mask -> no crop
        return gray_np

    y0, y1 = ys.min().item(), ys.max().item()
    x0, x1 = xs.min().item(), xs.max().item()
    y0 = max(y0 - margin, 0); y1 = min(y1 + margin, gray_np.shape[0]-1)
    x0 = max(x0 - margin, 0); x1 = min(x1 + margin, gray_np.shape[1]-1)
    return gray_np[y0:y1+1, x0:x1+1]


def convert_key(key):
    if key.startswith("backbone."):
        key = key[len("backbone."):]
    tokens = key.split(".")
    mapping = {"0": "conv1", "1": "bn1", "4": "layer1", "5": "layer2", "6": "layer3", "7": "layer4"}
    if tokens[0] in mapping:
        tokens[0] = mapping[tokens[0]]
    return ".".join(tokens)

def compute_brightness(image: Image.Image) -> float:
    """Mean pixel value of grayscale image."""
    return ImageStat.Stat(image.convert("L")).mean[0]


def score_and_select_images(folder_path: str, n: int) -> list[str]:
    """
    Pick the n brightest TIFFs in folder_path.
    No longer computes sharpness, no separate Pool.
    n: number of images to select
    """
    paths = sorted(glob(os.path.join(folder_path, "*.tiff")))
    # read brightness of each
    data = []
    for p in paths:
        try:
            with Image.open(p) as img:
                br = compute_brightness(img)
            data.append((p, br))
        except:
            continue

    # if fewer than n, just return all
    if len(data) <= n:
        return [p for p,_ in data]

    # sort by brightness descending, take top n
    data.sort(key=lambda x: x[1], reverse=True)
    start_index = len(data) // 4  # Start from the upper quarter
    data = data[start_index:]
    if len(data) <= n:
        return [p for p,_ in data]
    
    return [p for p,_ in data[:n]]


class ImageLabelDataset(Dataset):
    def __init__(self, df, target_size, mode='train',
                 reprocess=False, seg_model=None, use_roi=False,
                 roi_margin=1, device='cpu'):
        df = df.dropna(subset=["class"])
        df["class"] = df["class"].astype(int)
        self.df = df.reset_index(drop=True)
        self.target_size = target_size
        self.mode = mode
        self.reprocess = reprocess
        self.seg_model, self.use_roi = seg_model, use_roi
        self.roi_margin, self.device = roi_margin, device


    def __len__(self):
        return len(self.df)


    def __getitem__(self, idx):
        row   = self.df.iloc[idx]
        label = int(row["class"])

        # make sure the name exists even if parse_image crashes
        mask_tensor = None
        img_tensor, mask_tensor = parse_image(
            row["full_path"],
            self.target_size,
            force_reprocess=self.reprocess,
            seg_model=self.seg_model,
            use_roi=self.use_roi,
            margin=self.roi_margin,
            device=self.device
        )

        # ------------------------------------------------------------------ #
        # If anything went wrong, fall back to an empty image / mask
        # ------------------------------------------------------------------ #
        if img_tensor is None:
            img_tensor = torch.zeros(
                (1, self.target_size[1], self.target_size[0]),
                dtype=torch.float32
            )
        if mask_tensor is None:
            mask_tensor = torch.zeros_like(img_tensor)

        return (img_tensor, mask_tensor), label




def find_all_csvs(parent_dir):
    """
    Recursively finds all 'location_and_class.csv' files within the given parent directory.
    Returns a list of CSV file paths.
    """
    csv_files = []
    for root, dirs, files in os.walk(parent_dir):
        if "location_and_class.csv" in files:
            csv_files.append(os.path.join(root, "location_and_class.csv"))
    print(f'Found {len(csv_files)} CSV files.')
    return csv_files


def load_and_merge_csvs(parent_dir, old_base=None, new_base=None, no_score=False):
    """Merge all location_and_class.csv files below parent_dir.

    If the CSVs were written on another machine, `old_base`/`new_base` rewrite the
    leading part of the stored image paths.
    """
    csv_files = find_all_csvs(parent_dir)
    all_rows = []

    for csv_file in csv_files:
        df = pd.read_csv(csv_file, sep=',', header=None, names=["path", "class"])
        print(f'Loaded {csv_file} with len: {len(df)}')

        if old_base and new_base:
            df["path"] = df["path"].str.replace(old_base, new_base, regex=False)
        df["full_path"] = df["path"]

        for _, row in df.iterrows():
            try:
                label = int(row["class"])
            except:
                continue
            if no_score:
                all_rows.append({"full_path": row["full_path"], "class": label})
            else:
                folder = os.path.dirname(row["full_path"])
                selected_images = score_and_select_images(folder, NUMBER_IMAGES_PER_EXPERIMENT)
                for img_path in selected_images:
                    all_rows.append({"full_path": img_path, "class": label})

    merged_df = pd.DataFrame(all_rows)
    # merged_df = merged_df.dropna(subset=["class"])
    print(f"Expanded DataFrame shape: {merged_df.shape}")
    return merged_df

# optional folder for the resized mask PNGs written by parse_image (for visual checks)
MASK_PNG_DIR = os.environ.get("FILM_MASK_PNG_DIR")

def parse_image(image_path, target_size=(1920, 1200), force_reprocess=False,
                seg_model=None, use_roi=False, margin=1, device='cpu'):
    """
    Load the image, optionally run the 2-channel U-Net (liquid, film),
    hard-crop to the mask bounding box + margin, resize image and masks via PIL,
    optionally write the two mask PNGs into FILM_MASK_PNG_DIR, then cache and return
    (img_tensor, mask_tensor) where mask_tensor is 2xHxW.
    The tensors are cached next to the image as <image>_<W>x<H>.pt.
    """
    # 1) build cache path
    suffix      = f"_{target_size[0]}x{target_size[1]}.pt"
    tensor_path = f"{image_path}{suffix}"

    if not force_reprocess and os.path.exists(tensor_path):
        return torch.load(tensor_path)

    # 2) open via PIL (the crop box covers the full frame)
    with Image.open(image_path) as im:
        gray_pil = im.convert("L")
    w0, h0    = gray_pil.size
    crop_box  = (0, 0, w0, h0)
    gray_pil  = gray_pil.crop(crop_box)

    # 3) to np for ROI / hard-crop
    gray_np = np.array(gray_pil, dtype=np.uint8)

    # 4) run U-Net & get two-channel masks
    if use_roi and seg_model is not None:
        inp    = (torch.from_numpy(gray_np)
                       .unsqueeze(0).unsqueeze(0)
                       .to(device).float() / 255.0)
        with torch.no_grad():
            logits = seg_model(inp)             # (1,2,Hc,Wc)
            probs  = torch.sigmoid(logits)[0]   # (2,Hc,Wc)
        liq_np  = (probs[0].cpu().numpy() > 0.5).astype(np.uint8) * 255
        film_np = (probs[1].cpu().numpy() > 0.5).astype(np.uint8) * 255
        gray_hc = hard_crop_with_unet(gray_np, seg_model, device, margin)
        liq_hc  = hard_crop_with_unet(liq_np,   seg_model, device, margin)
        film_hc = hard_crop_with_unet(film_np,  seg_model, device, margin)
    else:
        gray_hc  = gray_np
        liq_hc   = np.zeros_like(gray_np, dtype=np.uint8)
        film_hc  = np.zeros_like(gray_np, dtype=np.uint8)

    # 5) back to PIL + resize
    target_w, target_h = target_size
    gray_rs = Image.fromarray(gray_hc).resize(
        (target_w, target_h), resample=Image.BILINEAR
    )
    liq_rs  = Image.fromarray(liq_hc).resize(
        (target_w, target_h), resample=Image.NEAREST
    )
    film_rs = Image.fromarray(film_hc).resize(
        (target_w, target_h), resample=Image.NEAREST
    )

    # 6) optionally write out the two mask PNGs
    #    use a hash of the path + size to avoid collisions
    if MASK_PNG_DIR:
        png_dir = Path(MASK_PNG_DIR)
        png_dir.mkdir(parents=True, exist_ok=True)
        key     = hashlib.md5(image_path.encode()).hexdigest()
        name_sz = f"{key}_{target_w}x{target_h}"
        liq_rs.save(str(png_dir / f"{name_sz}_liquid.png"))
        film_rs.save(str(png_dir / f"{name_sz}_film.png"))

    # 7) convert to tensors & cache
    img_arr  = np.array(gray_rs, dtype=np.float32)
    mask_arr = np.stack([
        np.array(liq_rs,  dtype=np.float32),
        np.array(film_rs, dtype=np.float32)
    ], axis=0) / 255.0

    img_t  = torch.from_numpy(img_arr ).unsqueeze(0)  # (1,H,W) in [0,255]
    img_t /= 255.0
    mask_t = torch.from_numpy(mask_arr)              # (2,H,W) in {0,1}

    torch.save((img_t, mask_t), tensor_path)
    return img_t, mask_t

