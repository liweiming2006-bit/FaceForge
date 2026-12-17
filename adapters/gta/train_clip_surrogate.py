"""Train a cross-domain GTA Forward Surrogate: GTA params -> (Centered CLIP 512d, Geom Ratios 18d, ArcFace 512d).

Why Centered CLIP + Frontal Geometry Ratios?
  - Subtracting the mean GTA studio CLIP embedding strips shared GTA rendering
    style and isolates cross-domain ethnicity, age, and facial structure.
  - Predicting the 18 canonical MediaPipe ratios explicitly lets the optimizer
    align facial proportions without being fooled by real-to-GTA texture gaps.

Usage:
    uv run python -m adapters.gta.train_clip_surrogate --gender male
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from adapters.gta.config import (
    FATHER_ID_TO_IDX,
    MOTHER_ID_TO_IDX,
    NUM_FACE_FEATURES,
    NUM_FATHERS,
    NUM_MOTHERS,
)
from adapters.gta.model import ResidualMLPBlock


class GTACrossDomainSurrogate(nn.Module):
    """Maps GTA params (68-d) -> centered CLIP (512-d), canonical ratios (18-d), and ArcFace (512-d)."""

    def __init__(self, hidden_dim: int = 512, dropout: float = 0.1) -> None:
        super().__init__()
        in_dim = NUM_MOTHERS + NUM_FATHERS + 2 + NUM_FACE_FEATURES
        self.hidden_dim = hidden_dim
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            ResidualMLPBlock(hidden_dim, dropout=dropout),
            ResidualMLPBlock(hidden_dim, dropout=dropout),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.clip_head = nn.Linear(hidden_dim, 512)
        self.ratio_head = nn.Linear(hidden_dim, 18)
        self.arcface_head = nn.Linear(hidden_dim, 512)

    def forward(
        self,
        mother_probs: torch.Tensor,
        father_probs: torch.Tensor,
        shape_mix: torch.Tensor,
        skin_mix: torch.Tensor,
        face_features: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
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
        h = self.trunk(inp)
        return {
            "clip_centered": F.normalize(self.clip_head(h), dim=-1),
            "ratios_norm": self.ratio_head(h),
            "arcface": F.normalize(self.arcface_head(h), dim=-1),
        }


def _load_aligned_dataset(gender: str) -> dict[str, Any]:
    feat_path = PROJECT_ROOT / "models" / "cache" / f"gta_{gender}_features.npz"
    clip_path = PROJECT_ROOT / "models" / "cache" / f"gta_{gender}_clip.npz"
    raw_dir = PROJECT_ROOT / "datasets" / "gta" / "raw" / gender

    with np.load(feat_path, allow_pickle=True) as feat_npz:
        geom_isotropic = bool("geom_isotropic" in feat_npz.files and bool(feat_npz["geom_isotropic"]))
        feat_sids = feat_npz["sample_ids"].copy()
        feat_arcs = feat_npz["arcface_embeddings"].copy()
        feat_geoms = feat_npz["geom_descriptors"].copy()
    with np.load(clip_path, allow_pickle=True) as clip_npz:
        clip_map = {
            str(sid): emb.astype(np.float32)
            for sid, emb in zip(clip_npz["sample_ids"], clip_npz["clip_embeddings"])
        }

    m_idxs, f_idxs, s_mix, sk_mix, f_feats = [], [], [], [], []
    clips, ratios, arcs = [], [], []

    for sid_raw, arc, geom in zip(feat_sids, feat_arcs, feat_geoms):
        sid = str(sid_raw)
        if sid not in clip_map:
            continue
        jp = raw_dir / f"{sid}.json"
        if not jp.exists():
            continue
        meta = json.loads(jp.read_text(encoding="utf-8"))
        mid = int(meta["mother"])
        fid = int(meta["father"])
        if mid not in MOTHER_ID_TO_IDX or fid not in FATHER_ID_TO_IDX:
            continue

        m_idxs.append(MOTHER_ID_TO_IDX[mid])
        f_idxs.append(FATHER_ID_TO_IDX[fid])
        s_mix.append(float(meta["shape_mix"]))
        sk_mix.append(float(meta["skin_mix"]))
        f_feats.append([float(v) for v in meta["face_features"]])

        clips.append(clip_map[sid])
        ratios.append(geom[-18:].astype(np.float32))
        a = arc.astype(np.float32)
        a_n = float(np.linalg.norm(a))
        arcs.append(a / a_n if a_n > 1e-8 else a)

    clips_arr = np.stack(clips, axis=0)
    clip_mean = clips_arr.mean(axis=0, keepdims=True).astype(np.float32)
    clips_centered = clips_arr - clip_mean
    clips_centered /= np.maximum(np.linalg.norm(clips_centered, axis=1, keepdims=True), 1e-8)

    ratios_arr = np.stack(ratios, axis=0)
    ratio_mean = ratios_arr.mean(axis=0).astype(np.float32)
    ratio_std = np.maximum(ratios_arr.std(axis=0), 1e-4).astype(np.float32)
    ratios_norm = (ratios_arr - ratio_mean[None, :]) / ratio_std[None, :]

    return {
        "mother_idx": np.array(m_idxs, dtype=np.int64),
        "father_idx": np.array(f_idxs, dtype=np.int64),
        "shape_mix": np.array(s_mix, dtype=np.float32),
        "skin_mix": np.array(sk_mix, dtype=np.float32),
        "face_features": np.array(f_feats, dtype=np.float32),
        "clip_centered": clips_centered.astype(np.float32),
        "clip_mean": clip_mean.squeeze(0).astype(np.float32),
        "ratios_norm": ratios_norm.astype(np.float32),
        "ratio_mean": ratio_mean,
        "ratio_std": ratio_std,
        "ratios_isotropic": geom_isotropic,
        "arcface": np.stack(arcs, axis=0).astype(np.float32),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Train cross-domain GTA Forward Surrogate (CLIP + Ratios + ArcFace).")
    parser.add_argument("--gender", choices=["male", "female"], default="male")
    parser.add_argument("--epochs", type=int, default=140)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = _load_aligned_dataset(args.gender)
    n = len(data["mother_idx"])
    perm = np.random.default_rng(args.seed).permutation(n)
    n_val = max(1, int(n * 0.15))
    val_idx, train_idx = perm[:n_val], perm[n_val:]

    def _make_loader(idxs: np.ndarray, shuffle: bool) -> DataLoader:
        ds = TensorDataset(
            torch.from_numpy(data["mother_idx"][idxs]),
            torch.from_numpy(data["father_idx"][idxs]),
            torch.from_numpy(data["shape_mix"][idxs]),
            torch.from_numpy(data["skin_mix"][idxs]),
            torch.from_numpy(data["face_features"][idxs]),
            torch.from_numpy(data["clip_centered"][idxs]),
            torch.from_numpy(data["ratios_norm"][idxs]),
            torch.from_numpy(data["arcface"][idxs]),
        )
        return DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle)

    train_loader = _make_loader(train_idx, True)
    val_loader = _make_loader(val_idx, False)

    model = GTACrossDomainSurrogate(hidden_dim=args.hidden_dim, dropout=0.1).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)

    best_val = float("inf")
    best_state = None
    best_metrics: dict[str, float] = {}
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        for m_i, f_i, sm, sk, ff, y_clip, y_rat, y_arc in train_loader:
            m_oh = F.one_hot(m_i.to(device), NUM_MOTHERS).float()
            f_oh = F.one_hot(f_i.to(device), NUM_FATHERS).float()
            out = model(m_oh, f_oh, sm.to(device), sk.to(device), ff.to(device))

            loss_clip = (1.0 - F.cosine_similarity(out["clip_centered"], y_clip.to(device), dim=-1)).mean()
            loss_rat = F.smooth_l1_loss(out["ratios_norm"], y_rat.to(device), beta=0.25)
            loss_arc = (1.0 - F.cosine_similarity(out["arcface"], y_arc.to(device), dim=-1)).mean()
            loss = 2.0 * loss_clip + 0.5 * loss_rat + 1.0 * loss_arc

            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        v_clip_cos, v_arc_cos, v_rat_l1, v_tot, nb = 0.0, 0.0, 0.0, 0.0, 0
        with torch.no_grad():
            for m_i, f_i, sm, sk, ff, y_clip, y_rat, y_arc in val_loader:
                m_oh = F.one_hot(m_i.to(device), NUM_MOTHERS).float()
                f_oh = F.one_hot(f_i.to(device), NUM_FATHERS).float()
                out = model(m_oh, f_oh, sm.to(device), sk.to(device), ff.to(device))
                cc = F.cosine_similarity(out["clip_centered"], y_clip.to(device), dim=-1).mean()
                ac = F.cosine_similarity(out["arcface"], y_arc.to(device), dim=-1).mean()
                rl = F.smooth_l1_loss(out["ratios_norm"], y_rat.to(device), beta=0.25)
                tot = 2.0 * (1.0 - cc) + 0.5 * rl + 1.0 * (1.0 - ac)
                v_clip_cos += float(cc.item())
                v_arc_cos += float(ac.item())
                v_rat_l1 += float(rl.item())
                v_tot += float(tot.item())
                nb += 1

        v_tot /= max(nb, 1)
        if v_tot < best_val:
            best_val = v_tot
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_metrics = {
                "val_loss": round(v_tot, 5),
                "val_clip_centered_cos": round(v_clip_cos / max(nb, 1), 4),
                "val_ratio_smooth_l1": round(v_rat_l1 / max(nb, 1), 4),
                "val_arcface_cos": round(v_arc_cos / max(nb, 1), 4),
                "best_epoch": epoch,
            }

        if epoch % 20 == 0 or epoch == args.epochs:
            print(
                f"Epoch {epoch:3d}/{args.epochs} | val_loss={v_tot:.4f} | "
                f"clip_cos={v_clip_cos/nb:.4f} | ratio_l1={v_rat_l1/nb:.4f} | arc_cos={v_arc_cos/nb:.4f}"
            )

    out_path = args.out or (PROJECT_ROOT / "models" / f"gta_v4_{args.gender}_clip_surrogate.pt")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "gender": args.gender,
            "hidden_dim": args.hidden_dim,
            "state_dict": best_state,
            "clip_mean": data["clip_mean"],
            "ratio_mean": data["ratio_mean"],
            "ratio_std": data["ratio_std"],
            "ratios_isotropic": bool(data["ratios_isotropic"]),
            "metrics": best_metrics,
        },
        out_path,
    )
    print(f"\n[Done] Trained in {time.time() - t0:.1f}s -> {out_path}")
    print("Best validation metrics:", best_metrics)
    return 0


if __name__ == "__main__":
    sys.exit(main())
