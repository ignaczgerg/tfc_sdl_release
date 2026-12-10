import os
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

from config import pretrained_path as default_pretrained_path
from config import target_size
from utils import convert_key


class AttentionFusion(nn.Module):
    """
    Learns a single-channel attention map from 3 input channels:
      1 grayscale + 2 mask channels (liquid + film).
    """
    def __init__(self, in_channels: int = 3):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 8, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(8, 1,       kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B,3,H,W)
        x = F.relu(self.conv1(x))           # (B,8,H,W)
        x = torch.sigmoid(self.conv2(x))    # (B,1,H,W)
        return x


class PretrainedModel(nn.Module):
    """
    ResNet50 classifier guided by a 2-channel mask attention.
    Expects inputs:
      img:  (B,1,H,W)
      mask: (B,2,H,W)

    `pretrained_path` points to the RadImageNet ResNet-50 weights used to initialise
    the backbone before training. Pass `pretrained_path=None` when a trained
    checkpoint is loaded afterwards (inference), so the backbone file is not needed.
    """
    def __init__(
        self,
        num_classes: int,
        target_size=target_size,
        pretrained_path: str | None = default_pretrained_path,
        roi_weight: float = 0.5
    ):
        super().__init__()
        self.roi_weight = roi_weight

        # --- load backbone ---
        self.base_model = models.resnet50(weights=None)
        if pretrained_path is not None:
            if not os.path.isfile(pretrained_path):
                raise FileNotFoundError(
                    f"RadImageNet backbone not found at {pretrained_path!r}. Download "
                    "ResNet50.pt from the RadImageNet project, or pass pretrained_path=None "
                    "when loading a trained checkpoint.")
            sd = torch.load(pretrained_path, map_location="cpu")
            new_sd = OrderedDict({convert_key(k): v for k, v in sd.items()})
            self.base_model.load_state_dict(new_sd, strict=False)

        # freeze early layers
        for p in self.base_model.parameters(): p.requires_grad = False
        for p in self.base_model.layer3.parameters(): p.requires_grad = True
        for p in self.base_model.layer4.parameters(): p.requires_grad = True

        # replace classifier
        in_feat = self.base_model.fc.in_features
        self.base_model.fc = nn.Linear(in_feat, num_classes)

        # attention head over (1 + 2) channels
        self.attn_fusion = AttentionFusion(in_channels=3)

    def forward(self, x_tuple):
        img, mask = x_tuple                        # img: (B,1,H,W), mask: (B,2,H,W)
        mask_scaled = self.roi_weight * mask       # (B,2,H,W)
        fusion_in   = torch.cat([img, mask_scaled], dim=1)  # (B,3,H,W)

        attn = self.attn_fusion(fusion_in)         # (B,1,H,W)

        # blend: attend to image vs. sum of both mask channels
        combined = mask_scaled.sum(1, keepdim=True)       # (B,1,H,W)
        blended  = attn * img + (1-attn) * combined       # (B,1,H,W)

        rgb = blended.repeat(1,3,1,1)               # (B,3,H,W)
        return self.base_model(rgb)
