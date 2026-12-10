#!/usr/bin/env python3
"""Train the mask-guided ResNet-50 film classifier on cached (image, mask) tensors.

Expects data/train.csv, data/val.csv and data/test.csv (see build_manifest.py and
split_manifest.py) and the tensors written by cache_masks.py.
"""
import os
import pandas as pd
import numpy as np
from PIL import Image
from PIL import ImageStat, ImageFilter
import datetime
import json
import random

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.models as models
from collections import OrderedDict
import argparse
from glob import glob
import torch._dynamo
torch._dynamo.config.suppress_errors = True
from multiprocessing import Pool
from sklearn.model_selection import train_test_split

from utils import (
    compute_brightness, convert_key, score_and_select_images,
    ImageLabelDataset, find_all_csvs, load_and_merge_csvs, parse_image
)
from config import (
    base_dir, target_size, batch_size, num_classes,
    epochs, validation_split, pretrained_path, binary_classes,
    NUMBER_IMAGES_PER_EXPERIMENT, CACHE_PATH
)
from model import PretrainedModel
from dataset import VialDataset

print("imports finished")

parser = argparse.ArgumentParser(description="Run ResNet training for vial images")
parser.add_argument(
    '--wandb', type=lambda x: x.lower() == 'true', default=False,
    help="Enable Weights & Biases logging (True/False); log in beforehand with `wandb login`"
)
parser.add_argument(
    '--refresh', action='store_true',
    help="Force refresh of merged image-label dataset"
)
parser.add_argument(
    '--reprocess', action='store_true',
    help="Force reprocessing of image tensors even if .pt exists"
)
parser.add_argument(
    '--no_score', action='store_true',
    help="Skip image scoring and use original paths from CSVs"
)
parser.add_argument(
    '--ternary_classes', action='store_true',
    help="Keep only classes 0, 1 and 3"
)
parser.add_argument(
    '--include_folders', type=str, default=None,
    help="Comma-separated list of folder names (e.g. 2025_03_20_17_44_42_652) to include"
)
args = parser.parse_args()

if args.ternary_classes:
    print("[!] Running in ternary mode: remapping 3→2, num_classes=3")
    num_classes = 3
else:
    num_classes = num_classes  # from config


use_wandb = args.wandb

if use_wandb:
    import wandb
    print("wandb imported")

seed = 8
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

num_gpus = torch.cuda.device_count()
print(f"Number of GPUs available: {num_gpus}")

run_params = {
    "base_dir": base_dir,
    "target_size": (1920, 1200),
    "batch_size": batch_size,
    "num_classes": num_classes,
    "epochs": epochs,
    "validation_split": validation_split,
    "pretrained_path": pretrained_path,
    "lr_base": 5e-5,
    "lr_new": 5e-5,
    "weight_decay": 1e-6
}

run_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
run_dir = os.path.join("runs", run_id)
os.makedirs(run_dir, exist_ok=True)

checkpoint_dir = os.path.join(run_dir, "checkpoints")
os.makedirs(checkpoint_dir, exist_ok=True)

with open(os.path.join(run_dir, "run_params.json"), "w") as f:
    json.dump(run_params, f, indent=4)

if use_wandb:
    wandb.init(project="film-detection", config=run_params, dir=run_dir)
    wandb.run.name = (
        f"bs{batch_size}_ep{epochs}_{target_size[0]}x{target_size[1]}_"
        f"binary_class_{binary_classes}"
    )
    wandb.run.save()

# ---- DataLoaders ----
train_loader = DataLoader(
    VialDataset(
        "data/train.csv",
        mode="train",
        target_size=target_size,
        cache_dir=CACHE_PATH
    ),
    batch_size=batch_size, shuffle=True, num_workers=8, pin_memory=True
)

val_loader = DataLoader(
    VialDataset(
        "data/val.csv",
        mode="val",
        target_size=target_size,
        cache_dir=CACHE_PATH
    ),
    batch_size=batch_size, shuffle=False, num_workers=8, pin_memory=True
)

test_loader = DataLoader(
    VialDataset(
        "data/test.csv",
        mode="test",
        target_size=target_size,
        cache_dir=CACHE_PATH
    ),
    batch_size=batch_size, shuffle=False, num_workers=8, pin_memory=True
)

print("Initialized model...")
model = PretrainedModel(
    num_classes=num_classes,
    target_size=target_size,
    roi_weight=0.5
).to(device)

if torch.cuda.is_available():
    print("Skipping torch.compile() on older GPU—running in eager mode")

if torch.cuda.device_count() > 1:
    model = nn.DataParallel(model, device_ids=list(range(torch.cuda.device_count())))

criterion = nn.CrossEntropyLoss()

new_params = [
    p for n, p in model.named_parameters()
    if p.requires_grad and "fc" in n
]
base_params = [
    p for n, p in model.named_parameters()
    if p.requires_grad and "fc" not in n
]

optimizer = optim.AdamW([
    {'params': base_params, 'lr': 1e-4},
    {'params': new_params,  'lr': 1e-4}
], weight_decay=1e-5)

start_epoch = 0
checkpoint_path = os.path.join(checkpoint_dir, "latest.pt")
if os.path.exists(checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    start_epoch = checkpoint['epoch']
    print(f"Resumed from checkpoint at epoch {start_epoch}")

best_val_acc = 0.0

print("Started training...")
for epoch in range(start_epoch, epochs):
    model.train()
    running_loss = 0.0
    correct_train = 0
    total_train = 0

    for (imgs, masks), labels in train_loader:
        imgs, masks, labels = (
            imgs.to(device), masks.to(device), labels.to(device)
        )
        if args.ternary_classes:
            labels[labels == 3] = 2


        optimizer.zero_grad()
        outputs = model((imgs, masks))

        if labels.min() < 0 or labels.max() >= num_classes:
            print(
                f"[INVALID LABEL] labels: {labels}, "
                f"expected: 0 <= label < {num_classes}"
            )
            continue

        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * imgs.size(0)
        _, preds = torch.max(outputs, 1)
        total_train += labels.size(0)
        correct_train += (preds == labels).sum().item()

    train_loss = running_loss / total_train
    train_acc = correct_train / total_train

    for i in range(num_gpus):
        mem = torch.cuda.memory_allocated(i) / (1024 ** 2)
        print(f"GPU {i} memory allocated: {mem:.2f} MB")

    # ---- Validation ----
    model.eval()
    val_loss = 0.0
    correct_val = 0
    total_val = 0

    class_correct = {i: 0 for i in range(num_classes)}
    class_total   = {i: 0 for i in range(num_classes)}

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for (imgs, masks), labels in val_loader:
            imgs, masks, labels = (
                imgs.to(device), masks.to(device), labels.to(device)
            )
            if args.ternary_classes:
                labels[labels == 3] = 2
            outputs = model((imgs, masks))
            _, preds = torch.max(outputs, 1)

            val_loss += criterion(outputs, labels).item() * labels.size(0)
            correct_val += (preds == labels).sum().item()
            total_val += labels.size(0)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

            for label, pred in zip(labels, preds):
                label = label.item()
                pred = pred.item()
                class_total[label] += 1
                if label == pred:
                    class_correct[label] += 1

    if use_wandb:
        for class_idx in range(num_classes):
            if class_total[class_idx] > 0:
                acc = class_correct[class_idx] / class_total[class_idx]
                wandb.log({f"val_acc_class_{class_idx}": acc}, step=epoch)

        cm = wandb.plot.confusion_matrix(
            y_true=all_labels,
            preds=all_preds,
            class_names=[str(i) for i in range(num_classes)]
        )
        wandb.log({"confusion_matrix": cm}, step=epoch)

    # ---- Checkpoint ----
    torch.save({
        'epoch': epoch + 1,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': val_loss
    }, checkpoint_path)

    if total_val > 0:
        val_loss /= total_val
        val_acc = correct_val / total_val
    else:
        val_loss = 0.0
        val_acc = 0.0
        print("Warning: No validation samples were processed.")

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save({
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': val_loss
        }, os.path.join(checkpoint_dir, "best.pt"))

    print(
        f"Epoch {epoch+1}/{epochs}, "
        f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.3f}, "
        f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.3f}"
    )
    if use_wandb:
        wandb.log({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc
        })

# ---- Test ----
model.eval()
correct_test, total_test = 0, 0
with torch.no_grad():
    for (imgs, masks), labels in test_loader:
        imgs, masks, labels = (
            imgs.to(device), masks.to(device), labels.to(device)
        )
        if args.ternary_classes:
            labels[labels == 3] = 2
        preds = torch.argmax(model((imgs, masks)), 1)
        total_test   += labels.size(0)
        correct_test += (preds == labels).sum().item()

test_acc = correct_test / total_test
print(f"[TEST] Accuracy on held-out test set: {test_acc:.3%}")

if use_wandb:
    wandb.finish()
