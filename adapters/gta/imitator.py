"""Lightweight Image-Level Differentiable Imitator for GTA V (F2P Route A).

Maps GTA HeadBlend + 20 FaceFeatures -> pixel-aligned 256x256 RGB studio portrait.
Explicitly mirrors GTA V's HeadBlend physics (separate mother/father shape & skin
embeddings blended by shape_mix and skin_mix) and uses FiLM-modulated residual
upsampling blocks (bilinear + Conv3x3, zero checkerboard artifacts) so fine local
sliders (eyes, brows, nose, lips, jaw) modulate every spatial resolution cleanly.

Fits comfortably on RTX 4060 8GB (~6.5M params, ~2.5 GB VRAM at batch=32 FP16).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from adapters.gta.config import NUM_FACE_FEATURES, NUM_FATHERS, NUM_MOTHERS


class _FiLMResUpBlock(nn.Module):
    """Bilinear 2x upsample + Conv3x3 + GroupNorm + FiLM(z) + SiLU residual block."""

    def __init__(self, in_ch: int, out_ch: int, z_dim: int, groups: int = 8) -> None:
        super().__init__()
        g = min(groups, out_ch)
        while out_ch % g != 0 and g > 1:
            g -= 1
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.norm1 = nn.GroupNorm(g, out_ch)
        self.film1 = nn.Linear(z_dim, out_ch * 2)

        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(g, out_ch)
        self.film2 = nn.Linear(z_dim, out_ch * 2)

        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

        # Initialize FiLM near identity (scale=0 -> 1+scale=1, shift=0) for stable training
        nn.init.zeros_(self.film1.weight)
        nn.init.zeros_(self.film1.bias)
        nn.init.zeros_(self.film2.weight)
        nn.init.zeros_(self.film2.bias)

    def _apply_film(self, h: torch.Tensor, z: torch.Tensor, film: nn.Linear) -> torch.Tensor:
        gamma_beta = film(z).unsqueeze(-1).unsqueeze(-1)
        gamma, beta = gamma_beta.chunk(2, dim=1)
        return h * (1.0 + gamma) + beta

    def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        x_up = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
        h = self.conv1(x_up)
        h = self._apply_film(self.norm1(h), z, self.film1)
        h = F.silu(h, inplace=True)
        h = self.conv2(h)
        h = self._apply_film(self.norm2(h), z, self.film2)
        h = F.silu(h, inplace=True)
        return h + self.skip(x_up)


class GTAFaceImitator(nn.Module):
    """Differentiable neural renderer: GTA params -> (B, 3, 256, 256) RGB in [0, 1]."""

    def __init__(self, z_dim: int = 256, base_ch: int = 32) -> None:
        super().__init__()
        self.z_dim = z_dim
        self.base_ch = base_ch

        # Physics-aligned HeadBlend embeddings:
        # shape_mix = 0.0 -> 100% mother, 1.0 -> 100% father
        self.mother_shape = nn.Linear(NUM_MOTHERS, 128, bias=False)
        self.father_shape = nn.Linear(NUM_FATHERS, 128, bias=False)
        self.mother_skin = nn.Linear(NUM_MOTHERS, 64, bias=False)
        self.father_skin = nn.Linear(NUM_FATHERS, 64, bias=False)

        in_dim = 128 + 64 + 2 + NUM_FACE_FEATURES
        self.style_mlp = nn.Sequential(
            nn.Linear(in_dim, z_dim),
            nn.LayerNorm(z_dim),
            nn.SiLU(inplace=True),
            nn.Linear(z_dim, z_dim),
            nn.LayerNorm(z_dim),
            nn.SiLU(inplace=True),
        )

        # Learned 4x4 spatial canvas modulated by z
        c4 = base_ch * 12  # 384 when base_ch=32
        self.fc_init = nn.Linear(z_dim, c4 * 4 * 4)

        self.up8 = _FiLMResUpBlock(c4, base_ch * 10, z_dim)       # 4 -> 8   (320)
        self.up16 = _FiLMResUpBlock(base_ch * 10, base_ch * 8, z_dim)  # 8 -> 16  (256)
        self.up32 = _FiLMResUpBlock(base_ch * 8, base_ch * 6, z_dim)   # 16 -> 32 (192)
        self.up64 = _FiLMResUpBlock(base_ch * 6, base_ch * 4, z_dim)   # 32 -> 64 (128)
        self.up128 = _FiLMResUpBlock(base_ch * 4, base_ch * 2, z_dim)  # 64 -> 128 (64)
        self.up256 = _FiLMResUpBlock(base_ch * 2, base_ch, z_dim)      # 128 -> 256 (32)

        self.to_rgb = nn.Sequential(
            nn.Conv2d(base_ch, base_ch, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(base_ch, 3, kernel_size=3, padding=1),
        )

    def encode_params(
        self,
        mother_probs: torch.Tensor,
        father_probs: torch.Tensor,
        shape_mix: torch.Tensor,
        skin_mix: torch.Tensor,
        face_features: torch.Tensor,
    ) -> torch.Tensor:
        sm = shape_mix.unsqueeze(-1)
        sk = skin_mix.unsqueeze(-1)
        shape_vec = (1.0 - sm) * self.mother_shape(mother_probs) + sm * self.father_shape(father_probs)
        skin_vec = (1.0 - sk) * self.mother_skin(mother_probs) + sk * self.father_skin(father_probs)
        raw = torch.cat([shape_vec, skin_vec, sm, sk, face_features], dim=-1)
        return self.style_mlp(raw)

    def forward(
        self,
        mother_probs: torch.Tensor,
        father_probs: torch.Tensor,
        shape_mix: torch.Tensor,
        skin_mix: torch.Tensor,
        face_features: torch.Tensor,
    ) -> torch.Tensor:
        z = self.encode_params(mother_probs, father_probs, shape_mix, skin_mix, face_features)
        b = z.shape[0]
        h = self.fc_init(z).view(b, -1, 4, 4)
        h = self.up8(h, z)
        h = self.up16(h, z)
        h = self.up32(h, z)
        h = self.up64(h, z)
        h = self.up128(h, z)
        h = self.up256(h, z)
        return torch.sigmoid(self.to_rgb(h))
