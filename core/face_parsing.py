"""Game-agnostic BiSeNet Face Parsing (CelebAMask-HQ 19 classes) for F2P structural loss.

Implements the standard ResNet-18 BiSeNet architecture compatible with the widely
used `79999_iter.pth` CelebAMask-HQ checkpoint, exposing:
  - Differentiable soft semantic probability maps (B, 19, H, W)
  - Differentiable multi-scale facial structure features (for perceptual/content loss)
  - Occlusion-aware valid-face mask (automatically excludes eyeglasses, hair, hat, cloth)

Strictly game-agnostic: contains zero game-specific logic or parameters.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BISENET_WEIGHTS = PROJECT_ROOT / "models" / "pretrained" / "bisenet" / "79999_iter.pth"

# CelebAMask-HQ 19-class semantic labels
PARSING_CLASSES: tuple[str, ...] = (
    "background",  # 0
    "skin",        # 1
    "l_brow",      # 2
    "r_brow",      # 3
    "l_eye",       # 4
    "r_eye",       # 5
    "eye_g",       # 6 (eyeglasses)
    "l_ear",       # 7
    "r_ear",       # 8
    "ear_r",       # 9
    "nose",        # 10
    "mouth",       # 11 (inner mouth)
    "u_lip",       # 12
    "l_lip",       # 13
    "neck",        # 14
    "neck_l",      # 15
    "cloth",       # 16
    "hair",        # 17
    "hat",         # 18
)

# Core facial organ classes invariant across Real-Photo <-> 3D Game Render
CORE_ORGAN_INDICES: tuple[int, ...] = (1, 2, 3, 4, 5, 10, 11, 12, 13)
# Occluder classes on real photos that should not penalize a clean game face
OCCLUDER_INDICES: tuple[int, ...] = (6, 16, 17, 18)


def _conv3x3(in_planes: int, out_planes: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False)


class _BasicBlock(nn.Module):
    def __init__(self, in_chan: int, out_chan: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = _conv3x3(in_chan, out_chan, stride)
        self.bn1 = nn.BatchNorm2d(out_chan)
        self.conv2 = _conv3x3(out_chan, out_chan)
        self.bn2 = nn.BatchNorm2d(out_chan)
        self.relu = nn.ReLU(inplace=True)
        self.downsample: Optional[nn.Sequential] = None
        if in_chan != out_chan or stride != 1:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_chan, out_chan, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_chan),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.conv1(x)
        residual = F.relu(self.bn1(residual))
        residual = self.conv2(residual)
        residual = self.bn2(residual)
        shortcut = x if self.downsample is None else self.downsample(x)
        return self.relu(shortcut + residual)


def _create_layer_basic(in_chan: int, out_chan: int, bnum: int, stride: int = 1) -> nn.Sequential:
    layers = [_BasicBlock(in_chan, out_chan, stride=stride)]
    for _ in range(bnum - 1):
        layers.append(_BasicBlock(out_chan, out_chan, stride=1))
    return nn.Sequential(*layers)


class _Resnet18(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = _create_layer_basic(64, 64, bnum=2, stride=1)
        self.layer2 = _create_layer_basic(64, 128, bnum=2, stride=2)
        self.layer3 = _create_layer_basic(128, 256, bnum=2, stride=2)
        self.layer4 = _create_layer_basic(256, 512, bnum=2, stride=2)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)
        x = self.layer1(x)
        feat8 = self.layer2(x)
        feat16 = self.layer3(feat8)
        feat32 = self.layer4(feat16)
        return feat8, feat16, feat32


class _ConvBNReLU(nn.Module):
    def __init__(
        self,
        in_chan: int,
        out_chan: int,
        ks: int = 3,
        stride: int = 1,
        padding: int = 1,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_chan, out_chan, kernel_size=ks, stride=stride, padding=padding, bias=False
        )
        self.bn = nn.BatchNorm2d(out_chan)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.bn(self.conv(x)))


class _BiSeNetOutput(nn.Module):
    def __init__(self, in_chan: int, mid_chan: int, n_classes: int) -> None:
        super().__init__()
        self.conv = _ConvBNReLU(in_chan, mid_chan, ks=3, stride=1, padding=1)
        self.conv_out = nn.Conv2d(mid_chan, n_classes, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv_out(self.conv(x))


class _AttentionRefinementModule(nn.Module):
    def __init__(self, in_chan: int, out_chan: int) -> None:
        super().__init__()
        self.conv = _ConvBNReLU(in_chan, out_chan, ks=3, stride=1, padding=1)
        self.conv_atten = nn.Conv2d(out_chan, out_chan, kernel_size=1, bias=False)
        self.bn_atten = nn.BatchNorm2d(out_chan)
        self.sigmoid_atten = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.conv(x)
        atten = F.avg_pool2d(feat, feat.size()[2:])
        atten = self.sigmoid_atten(self.bn_atten(self.conv_atten(atten)))
        return feat * atten


class _ContextPath(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.resnet = _Resnet18()
        self.arm16 = _AttentionRefinementModule(256, 128)
        self.arm32 = _AttentionRefinementModule(512, 128)
        self.conv_head32 = _ConvBNReLU(128, 128, ks=3, stride=1, padding=1)
        self.conv_head16 = _ConvBNReLU(128, 128, ks=3, stride=1, padding=1)
        self.conv_avg = _ConvBNReLU(512, 128, ks=1, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feat8, feat16, feat32 = self.resnet(x)
        h8, w8 = feat8.size()[2:]
        h16, w16 = feat16.size()[2:]
        h32, w32 = feat32.size()[2:]

        avg = F.avg_pool2d(feat32, feat32.size()[2:])
        avg = self.conv_avg(avg)
        avg_up = F.interpolate(avg, (h32, w32), mode="nearest")

        feat32_arm = self.arm32(feat32)
        feat32_sum = feat32_arm + avg_up
        feat32_up = F.interpolate(feat32_sum, (h16, w16), mode="nearest")
        feat32_up = self.conv_head32(feat32_up)

        feat16_arm = self.arm16(feat16)
        feat16_sum = feat16_arm + feat32_up
        feat16_up = F.interpolate(feat16_sum, (h8, w8), mode="nearest")
        feat16_up = self.conv_head16(feat16_up)

        return feat8, feat16_up, feat32_up


class _FeatureFusionModule(nn.Module):
    def __init__(self, in_chan: int, out_chan: int) -> None:
        super().__init__()
        self.convblk = _ConvBNReLU(in_chan, out_chan, ks=1, stride=1, padding=0)
        self.conv1 = nn.Conv2d(out_chan, out_chan // 4, kernel_size=1, stride=1, padding=0, bias=False)
        self.conv2 = nn.Conv2d(out_chan // 4, out_chan, kernel_size=1, stride=1, padding=0, bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, fsp: torch.Tensor, fcp: torch.Tensor) -> torch.Tensor:
        fcat = torch.cat([fsp, fcp], dim=1)
        feat = self.convblk(fcat)
        atten = F.avg_pool2d(feat, feat.size()[2:])
        atten = self.relu(self.conv1(atten))
        atten = self.sigmoid(self.conv2(atten))
        return feat * atten + feat


class BiSeNet(nn.Module):
    """Standard CelebAMask-HQ 19-class BiSeNet (ResNet-18 backbone)."""

    def __init__(self, n_classes: int = 19) -> None:
        super().__init__()
        self.cp = _ContextPath()
        self.ffm = _FeatureFusionModule(256, 256)
        self.conv_out = _BiSeNetOutput(256, 256, n_classes)
        self.conv_out16 = _BiSeNetOutput(128, 64, n_classes)
        self.conv_out32 = _BiSeNetOutput(128, 64, n_classes)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (logits [B, 19, H, W], fused_semantic_feat [B, 256, H/8, W/8])."""
        h, w = x.size()[2:]
        feat_res8, feat_cp8, _ = self.cp(x)
        feat_fuse = self.ffm(feat_res8, feat_cp8)
        logits = self.conv_out(feat_fuse)
        logits = F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=True)
        return logits, feat_fuse


class FaceParsingModel(nn.Module):
    """Frozen, differentiable wrapper around BiSeNet for F2P semantic structure loss.

    Accepts RGB float tensors in `[0, 1]` of shape `(B, 3, H, W)` (automatically
    resized to 512x512 or 256x256 with ImageNet normalization).
    """

    def __init__(
        self,
        weights_path: Optional[Path | str] = None,
        parse_size: int = 256,
        device: Optional[torch.device | str] = None,
    ) -> None:
        super().__init__()
        self.weights_path = Path(weights_path) if weights_path else DEFAULT_BISENET_WEIGHTS
        self.parse_size = parse_size
        self.net = BiSeNet(n_classes=19)
        if not self.weights_path.exists():
            raise FileNotFoundError(
                f"BiSeNet weights not found at '{self.weights_path}'. "
                "Download 79999_iter.pth from huggingface.co/vivym/face-parsing-bisenet."
            )
        state = torch.load(self.weights_path, map_location="cpu", weights_only=True)
        self.net.load_state_dict(state, strict=True)
        self.net.eval()
        for p in self.net.parameters():
            p.requires_grad_(False)

        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        # Per-class weights emphasizing eyebrows, eyes, nose, and lips over broad skin
        organ_w = torch.zeros(19, dtype=torch.float32)
        organ_w[1] = 0.6   # skin / face contour
        organ_w[2] = 2.0   # l_brow
        organ_w[3] = 2.0   # r_brow
        organ_w[4] = 2.5   # l_eye
        organ_w[5] = 2.5   # r_eye
        organ_w[10] = 2.0  # nose
        organ_w[11] = 1.0  # inner mouth
        organ_w[12] = 2.0  # u_lip
        organ_w[13] = 2.0  # l_lip
        self.register_buffer("organ_weights", organ_w.view(1, 19, 1, 1))

        if device is not None:
            self.to(device)

    def forward(self, img_01: torch.Tensor) -> dict[str, torch.Tensor]:
        """Run differentiable face parsing on `(B, 3, H, W)` RGB tensor in `[0, 1]`."""
        x = img_01
        if x.shape[-2:] != (self.parse_size, self.parse_size):
            x = F.interpolate(x, size=(self.parse_size, self.parse_size), mode="bilinear", align_corners=False)
        x = (x - self.mean) / self.std
        logits, feat = self.net(x)
        probs = F.softmax(logits, dim=1)
        return {"logits": logits, "probs": probs, "feat": feat}

    @torch.no_grad()
    def parse_rgb_numpy(self, rgb: np.ndarray) -> dict[str, torch.Tensor]:
        """Convenience helper for a single `HxWx3` uint8 RGB image."""
        dev = self.mean.device
        t = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float().to(dev) / 255.0
        return self.forward(t)

    def compute_organ_loss(
        self,
        pred_out: dict[str, torch.Tensor],
        target_probs: torch.Tensor,
        target_feat: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Occlusion-aware facial structure loss per batch element -> shape `(B,)`.

        Uses:
          1. Weighted soft-Dice / L1 on the 9 core facial organ probability maps
             (excluding pixels where target has eyeglasses/hair/hat/cloth).
          2. Cosine distance on normalized BiSeNet fused semantic features.
        """
        pred_probs = pred_out["probs"]  # (B, 19, H, W)
        # Valid spatial mask: ignore target occluders (glasses, hair, hat, cloth)
        occ = target_probs[:, list(OCCLUDER_INDICES), :, :].sum(dim=1, keepdim=True)  # (B, 1, H, W)
        valid_mask = (1.0 - occ).clamp(0.0, 1.0)

        # Restrict to core facial organs
        organ_idx = list(CORE_ORGAN_INDICES)
        p_org = pred_probs[:, organ_idx, :, :] * valid_mask
        t_org = target_probs[:, organ_idx, :, :] * valid_mask
        w = self.organ_weights[:, organ_idx, :, :]  # (1, 9, 1, 1)

        # Soft Dice loss per organ (scale-invariant to small organs like eyes/lips/brows!)
        inter = (p_org * t_org).sum(dim=(2, 3))
        denom = p_org.sum(dim=(2, 3)) + t_org.sum(dim=(2, 3)) + 1e-4
        dice_per_cls = 1.0 - (2.0 * inter + 1e-4) / denom  # (B, 9)
        w_flat = w.view(1, -1)
        dice_loss = (dice_per_cls * w_flat).sum(dim=1) / w_flat.sum()

        # Soft L1 pixel alignment on organs
        l1_loss = ((p_org - t_org).abs() * w).sum(dim=(1, 2, 3)) / (
            valid_mask.sum(dim=(1, 2, 3)).clamp_min(1.0) * w.sum()
        )

        total = dice_loss + 2.0 * l1_loss

        if target_feat is not None:
            pf = F.normalize(pred_out["feat"], dim=1)
            tf = F.normalize(target_feat, dim=1)
            valid_ds = F.interpolate(valid_mask, size=pf.shape[-2:], mode="bilinear", align_corners=False)
            feat_cos = (pf * tf).sum(dim=1, keepdim=True)
            feat_loss = ((1.0 - feat_cos) * valid_ds).sum(dim=(1, 2, 3)) / valid_ds.sum(dim=(1, 2, 3)).clamp_min(1.0)
            total = total + 0.5 * feat_loss

        return total
