"""GTA adapter MLP regressor, mix-weighted parent loss, and forward surrogate hook."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from adapters.gta.config import NUM_FACE_FEATURES, NUM_FATHERS, NUM_MOTHERS


class ResidualMLPBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.25) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class GTAFaceRegressor(nn.Module):
    """Inverse model G(734-d features) -> GTA head blend & 20 face features."""

    def __init__(
        self,
        input_dim: int = 734,
        hidden_dim: int = 384,
        num_blocks: int = 2,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_blocks = num_blocks
        self.dropout = dropout

        self.in_proj = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
        )
        self.blocks = nn.ModuleList(
            [ResidualMLPBlock(hidden_dim, dropout=dropout) for _ in range(num_blocks)]
        )
        self.out_norm = nn.Sequential(nn.LayerNorm(hidden_dim), nn.GELU())

        # Regression heads
        self.face_features_head = nn.Linear(hidden_dim, NUM_FACE_FEATURES)
        self.shape_mix_head = nn.Linear(hidden_dim, 1)
        self.skin_mix_head = nn.Linear(hidden_dim, 1)

        # Classification heads (official GTAO 22 mothers / 24 fathers)
        self.mother_head = nn.Linear(hidden_dim, NUM_MOTHERS)
        self.father_head = nn.Linear(hidden_dim, NUM_FATHERS)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.in_proj(x)
        for blk in self.blocks:
            h = blk(h)
        h = self.out_norm(h)

        return {
            "face_features": torch.tanh(self.face_features_head(h)),
            "shape_mix": torch.sigmoid(self.shape_mix_head(h)).squeeze(-1),
            "skin_mix": torch.sigmoid(self.skin_mix_head(h)).squeeze(-1),
            "mother_logits": self.mother_head(h),
            "father_logits": self.father_head(h),
        }


class GTAForwardSurrogate(nn.Module):
    """Forward surrogate F(GTA params) -> 734-d features for Stage-2 Cycle Loss."""

    def __init__(self, output_dim: int = 734, hidden_dim: int = 384) -> None:
        super().__init__()
        # Accepts soft probabilities (from G during Cycle Loss) or one-hot vectors (during F training)
        in_dim = NUM_MOTHERS + NUM_FATHERS + 2 + NUM_FACE_FEATURES
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            ResidualMLPBlock(hidden_dim, dropout=0.1),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(
        self,
        mother_probs: torch.Tensor,
        father_probs: torch.Tensor,
        shape_mix: torch.Tensor,
        skin_mix: torch.Tensor,
        face_features: torch.Tensor,
    ) -> torch.Tensor:
        inp = torch.cat(
            [
                mother_probs,
                father_probs,
                shape_mix.unsqueeze(-1),
                skin_mix.unsqueeze(-1),
                face_features,
            ],
            dim=-1,
        )
        return self.net(inp)


def compute_gta_loss(
    preds: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    w_features: float = 2.0,
    w_shape_mix: float = 1.0,
    w_skin_mix: float = 1.0,
    w_parents: float = 0.5,
    min_parent_weight: float = 0.05,
    surrogate: Optional[GTAForwardSurrogate] = None,
    cycle_weight: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute supervised regression + mix-weighted parent CE loss (+ optional Cycle Loss).

    Parent weighting follows GTA V / FiveM convention:
      shape_mix = 0.0 -> 100% mother, shape_mix = 1.0 -> 100% father (same for skin_mix).
    When a parent's share approaches 0, its CE loss is down-weighted to avoid noisy gradients.
    """
    feat_loss = F.smooth_l1_loss(preds["face_features"], batch["face_features"], beta=0.15)
    shape_loss = F.smooth_l1_loss(preds["shape_mix"], batch["shape_mix"], beta=0.1)
    skin_loss = F.smooth_l1_loss(preds["skin_mix"], batch["skin_mix"], beta=0.1)

    # Effective share of each parent in the rendered face
    father_share = 0.5 * (batch["shape_mix"] + batch["skin_mix"])
    mother_share = 1.0 - father_share

    mother_w = torch.clamp(mother_share, min=min_parent_weight)
    father_w = torch.clamp(father_share, min=min_parent_weight)
    mother_w = mother_w / mother_w.mean().clamp_min(1e-5)
    father_w = father_w / father_w.mean().clamp_min(1e-5)

    mother_ce = F.cross_entropy(preds["mother_logits"], batch["mother"], reduction="none")
    father_ce = F.cross_entropy(preds["father_logits"], batch["father"], reduction="none")
    mother_loss = (mother_ce * mother_w).mean()
    father_loss = (father_ce * father_w).mean()
    parent_loss = 0.5 * (mother_loss + father_loss)

    total = (
        w_features * feat_loss
        + w_shape_mix * shape_loss
        + w_skin_mix * skin_loss
        + w_parents * parent_loss
    )

    cycle_val = 0.0
    if surrogate is not None and cycle_weight > 0.0:
        pred_feat_vec = surrogate(
            F.softmax(preds["mother_logits"], dim=-1),
            F.softmax(preds["father_logits"], dim=-1),
            preds["shape_mix"],
            preds["skin_mix"],
            preds["face_features"],
        )
        cycle_loss = (1.0 - F.cosine_similarity(pred_feat_vec, batch["x"], dim=-1)).mean()
        total = total + cycle_weight * cycle_loss
        cycle_val = float(cycle_loss.item())

    parts = {
        "total": float(total.item()),
        "features": float(feat_loss.item()),
        "shape_mix": float(shape_loss.item()),
        "skin_mix": float(skin_loss.item()),
        "mother_ce": float(mother_loss.item()),
        "father_ce": float(father_loss.item()),
        "cycle": cycle_val,
    }
    return total, parts
