"""Train the U-Net (ResNet-34 encoder) that segments the liquid and film regions."""
import os
import argparse
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torchvision.transforms as T
from torchvision.transforms import GaussianBlur, ColorJitter
import numpy as np

try:
    import segmentation_models_pytorch as smp
except ImportError:
    raise ImportError("Please install segmentation_models_pytorch to use this script.")


def find_all_mask_csvs(parent_dir):
    csv_files = []
    for root, dirs, files in os.walk(parent_dir):
        if 'masked_images.csv' in files:
            csv_files.append(os.path.join(root, 'masked_images.csv'))
    print(f'Found {len(csv_files)} masked CSV files.')
    return csv_files


def load_and_merge_masks(base_dir):
    records = []
    for csv_path in find_all_mask_csvs(base_dir):
        df = pd.read_csv(csv_path, header=None, names=['image','film_mask','liquid_mask'])
        df = df.dropna(subset=['image'])
        for _, row in df.iterrows():
            records.append({
                'image': row['image'],
                'film_mask': row['film_mask'] if pd.notna(row['film_mask']) else None,
                'liquid_mask': row['liquid_mask'] if pd.notna(row['liquid_mask']) else None,
            })
    merged = pd.DataFrame(records)
    print(f"Merged mask DataFrame shape: {merged.shape}")
    return merged


class FilmLiquidDataset(Dataset):
    def __init__(self, df, crop_bottom_px=0):
        self.df = df.reset_index(drop=True)
        self.crop_bottom_px = crop_bottom_px

        self.img_aug = T.Compose([
            ColorJitter(brightness=0.2),
            GaussianBlur(kernel_size=5, sigma=(0.1, 1.0)),
        ])
        self.to_tensor = T.ToTensor()

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_pil = Image.open(row['image']).convert('L')
        w, h    = img_pil.size

        if row['film_mask'] and os.path.exists(row['film_mask']):
            film_pil = Image.open(row['film_mask']).convert('L')
        else:
            film_pil = Image.new('L', (w, h), 0)
        film_pil = film_pil.resize((w, h), resample=Image.NEAREST)

        if row['liquid_mask'] and os.path.exists(row['liquid_mask']):
            liq_pil = Image.open(row['liquid_mask']).convert('L')
        else:
            liq_pil = Image.new('L', (w, h), 0)
        liq_pil = liq_pil.resize((w, h), resample=Image.NEAREST)

        crop_box = (0, 0, w, h - self.crop_bottom_px)
        img_pil  = img_pil.crop(crop_box)
        film_pil = film_pil.crop(crop_box)
        liq_pil  = liq_pil.crop(crop_box)

        img_pil = self.img_aug(img_pil)
        img_t   = self.to_tensor(img_pil)   

        film_t  = self.to_tensor(film_pil)  
        liq_t   = self.to_tensor(liq_pil)   

        film_bin = (film_t > 0).float()
        liq_bin  = (liq_t  > 0).float()
        mask     = torch.cat([liq_bin, film_bin], dim=0) 

        return img_t, mask


def dice_score(pred, target, smooth=1e-6):
    intersection = (pred * target).sum()
    union        = pred.sum() + target.sum()
    return (2 * intersection + smooth) / (union + smooth)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--base_dir',    required=True)
    p.add_argument('--epochs',      type=int, default=20)
    p.add_argument('--batch_size',  type=int, default=2)
    p.add_argument('--lr',          type=float, default=1e-3)
    p.add_argument('--val_split',   type=float, default=0.2)
    p.add_argument('--out_dir',     default='runs/unet', help='where unet_best.pth is written')
    p.add_argument('--wandb', action='store_true', help='log to Weights & Biases')
    p.add_argument('--wandb_project', default='film-liquid-segmentation')
    args = p.parse_args()

    df = load_and_merge_masks(args.base_dir).sample(frac=1, random_state=42)
    n_val = int(len(df) * args.val_split)
    df_val, df_train = df[:n_val], df[n_val:]

    # oversample film-positive images
    film_pos = df_train['film_mask'].notna().astype(float).replace(0, 0.1)
    inv_w = (1.0 / film_pos).tolist()
    sampler = WeightedRandomSampler(weights=inv_w, num_samples=len(inv_w), replacement=True)

    train_ds = FilmLiquidDataset(df_train)
    val_ds   = FilmLiquidDataset(df_val)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler,
                              num_workers=4, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False,
                              num_workers=4, pin_memory=True)

    run_dir = args.out_dir
    os.makedirs(run_dir, exist_ok=True)
    if args.wandb:
        import wandb
        wandb.init(project=args.wandb_project, config={
            'epochs': args.epochs,
            'batch_size': args.batch_size,
            'lr': args.lr,
            'val_split': args.val_split,
        })

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = smp.Unet(encoder_name='resnet34', encoder_weights='imagenet',
                     in_channels=1, classes=2, activation=None).to(device)
    if args.wandb:
        wandb.watch(model, log='all')

    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    best_d = 0.0
    for epoch in range(1, args.epochs+1):
        # ---- train ----
        model.train()
        tl, n = 0.0, 0
        for x, m in train_loader:
            x, m = x.to(device), m.to(device)
            o    = model(x)
            loss = criterion(o, m)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            tl += loss.item() * x.size(0)
            n  += x.size(0)
        train_loss = tl / n

        # ---- validate ----
        model.eval()
        vl, dices = 0.0, []
        with torch.no_grad():
            for x, m in val_loader:
                x, m = x.to(device), m.to(device)
                o    = model(x)
                vl  += criterion(o, m).item() * x.size(0)
                p    = (torch.sigmoid(o) > 0.5).float()
                dices.append(dice_score(p[:,0], m[:,0]).item())  # liquid
                dices.append(dice_score(p[:,1], m[:,1]).item())  # film
        val_loss   = vl / len(val_ds)
        dice_liq   = np.mean(dices[::2])
        dice_film  = np.mean(dices[1::2])
        mean_dice  = np.mean(dices)

        metrics = {
            'epoch': epoch,
            'train_loss': train_loss,
            'val_loss': val_loss,
            'dice_liquid': dice_liq,
            'dice_film': dice_film,
            'dice_mean': mean_dice
        }
        print(metrics)
        if args.wandb:
            wandb.log(metrics)

        # save best checkpoint
        if mean_dice > best_d:
            best_d = mean_dice
            ckpt = os.path.join(run_dir, 'unet_best.pth')
            torch.save(model.state_dict(), ckpt)
            if args.wandb:
                wandb.log({'best_mean_dice': best_d})

        # --- per-epoch final visualizations (optional) ---
        viz_dir = os.path.join(run_dir, 'val_visuals')
        os.makedirs(viz_dir, exist_ok=True)
        if epoch == (args.epochs-1):
            with torch.no_grad():
                for idx in range(20):
                    img_vis, m_vis = val_ds[idx]
                    o_vis = model(img_vis.unsqueeze(0).to(device))
                    p_vis = (torch.sigmoid(o_vis) > 0.5).float().cpu()[0]  # (2,H,W)
                    gt    = m_vis                                        # (2,H,W)
                    gray  = (img_vis.squeeze(0).cpu().numpy()*255).astype(np.uint8)

                    # build RGB overlays
                    gt_rgb = np.stack([gray]*3, axis=-1)
                    pr_rgb = gt_rgb.copy()
                    gt_rgb[gt[0]==1] = [0,255,0]
                    gt_rgb[gt[1]==1] = [255,0,0]
                    pr_rgb[p_vis[0]==1] = [0,255,0]
                    pr_rgb[p_vis[1]==1] = [255,0,0]

                    Image.fromarray(gt_rgb).save(os.path.join(viz_dir, f'ep{epoch}_s{idx}_gt.png'))
                    Image.fromarray(pr_rgb).save(os.path.join(viz_dir, f'ep{epoch}_s{idx}_pd.png'))

    if args.wandb:
        wandb.finish()
