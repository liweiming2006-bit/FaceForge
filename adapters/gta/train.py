"""Train and evaluate the v1 GTA adapter MLP on cached 734-d core/ features.

Usage:
    uv run python -m adapters.gta.train --gender male
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from adapters.gta.config import FACE_FEATURE_NAMES, NUM_FATHERS, NUM_MOTHERS
from adapters.gta.dataset import load_gta_splits
from adapters.gta.model import GTAFaceRegressor, GTAForwardSurrogate, compute_gta_loss

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def _r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if ss_tot < 1e-8:
        return 0.0
    return 1.0 - ss_res / ss_tot


@torch.no_grad()
def evaluate(model: GTAFaceRegressor, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    all_feat_true, all_feat_pred = [], []
    all_shape_true, all_shape_pred = [], []
    all_skin_true, all_skin_pred = [], []
    all_m_true, all_m_logits = [], []
    all_f_true, all_f_logits = [], []
    total_loss = 0.0
    n_batches = 0

    for batch in loader:
        batch_dev = {k: v.to(device) for k, v in batch.items()}
        preds = model(batch_dev["x"])
        loss, _ = compute_gta_loss(preds, batch_dev)
        total_loss += float(loss.item())
        n_batches += 1

        all_feat_true.append(batch["face_features"].numpy())
        all_feat_pred.append(preds["face_features"].cpu().numpy())
        all_shape_true.append(batch["shape_mix"].numpy())
        all_shape_pred.append(preds["shape_mix"].cpu().numpy())
        all_skin_true.append(batch["skin_mix"].numpy())
        all_skin_pred.append(preds["skin_mix"].cpu().numpy())
        all_m_true.append(batch["mother"].numpy())
        all_m_logits.append(preds["mother_logits"].cpu().numpy())
        all_f_true.append(batch["father"].numpy())
        all_f_logits.append(preds["father_logits"].cpu().numpy())

    feat_true = np.concatenate(all_feat_true, axis=0)
    feat_pred = np.concatenate(all_feat_pred, axis=0)
    shape_true = np.concatenate(all_shape_true, axis=0)
    shape_pred = np.concatenate(all_shape_pred, axis=0)
    skin_true = np.concatenate(all_skin_true, axis=0)
    skin_pred = np.concatenate(all_skin_pred, axis=0)
    m_true = np.concatenate(all_m_true, axis=0)
    m_logits = np.concatenate(all_m_logits, axis=0)
    f_true = np.concatenate(all_f_true, axis=0)
    f_logits = np.concatenate(all_f_logits, axis=0)

    per_feat_mae = np.abs(feat_true - feat_pred).mean(axis=0)
    per_feat_r2 = [
        _r2_score(feat_true[:, i], feat_pred[:, i]) for i in range(feat_true.shape[1])
    ]

    def _topk_acc(logits: np.ndarray, targets: np.ndarray, k: int, mask: np.ndarray | None = None) -> float:
        if mask is not None:
            logits = logits[mask]
            targets = targets[mask]
        if len(targets) == 0:
            return 0.0
        topk = np.argsort(-logits, axis=1)[:, :k]
        hits = np.any(topk == targets[:, None], axis=1)
        return float(hits.mean())

    father_share = 0.5 * (shape_true + skin_true)
    mother_share = 1.0 - father_share
    dom_mother = mother_share >= 0.6
    dom_father = father_share >= 0.6

    return {
        "val_loss": round(total_loss / max(1, n_batches), 5),
        "n_val": int(len(shape_true)),
        "face_features_mae": round(float(per_feat_mae.mean()), 4),
        "face_features_rmse": round(float(np.sqrt(np.mean((feat_true - feat_pred) ** 2))), 4),
        "face_features_mean_r2": round(float(np.mean(per_feat_r2)), 4),
        "shape_mix_mae": round(float(np.abs(shape_true - shape_pred).mean()), 4),
        "shape_mix_r2": round(_r2_score(shape_true, shape_pred), 4),
        "skin_mix_mae": round(float(np.abs(skin_true - skin_pred).mean()), 4),
        "skin_mix_r2": round(_r2_score(skin_true, skin_pred), 4),
        "mother_top1": round(_topk_acc(m_logits, m_true, 1), 4),
        "mother_top3": round(_topk_acc(m_logits, m_true, 3), 4),
        "mother_dom60_top1": round(_topk_acc(m_logits, m_true, 1, dom_mother), 4),
        "mother_dom60_top3": round(_topk_acc(m_logits, m_true, 3, dom_mother), 4),
        "father_top1": round(_topk_acc(f_logits, f_true, 1), 4),
        "father_top3": round(_topk_acc(f_logits, f_true, 3), 4),
        "father_dom60_top1": round(_topk_acc(f_logits, f_true, 1, dom_father), 4),
        "father_dom60_top3": round(_topk_acc(f_logits, f_true, 3, dom_father), 4),
        "per_feature_mae": {
            FACE_FEATURE_NAMES[i]: round(float(per_feat_mae[i]), 4)
            for i in range(len(FACE_FEATURE_NAMES))
        },
        "per_feature_r2": {
            FACE_FEATURE_NAMES[i]: round(float(per_feat_r2[i]), 4)
            for i in range(len(FACE_FEATURE_NAMES))
        },
    }


def train_forward_surrogate(
    train_loader: DataLoader,
    val_loader: DataLoader,
    output_dim: int,
    hidden_dim: int,
    epochs: int,
    device: torch.device,
) -> tuple[GTAForwardSurrogate, float]:
    """Train forward surrogate F(GTA params) -> feature vector and return (frozen_model, val_cos)."""
    surrogate = GTAForwardSurrogate(output_dim=output_dim, hidden_dim=hidden_dim).to(device)
    opt = torch.optim.AdamW(surrogate.parameters(), lr=2e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    best_cos = -1.0
    best_state = None
    for epoch in range(1, epochs + 1):
        surrogate.train()
        for batch in train_loader:
            b = {k: v.to(device) for k, v in batch.items()}
            m_oh = torch.nn.functional.one_hot(b["mother"], NUM_MOTHERS).float()
            f_oh = torch.nn.functional.one_hot(b["father"], NUM_FATHERS).float()
            pred_x = surrogate(m_oh, f_oh, b["shape_mix"], b["skin_mix"], b["face_features"])
            l1 = torch.nn.functional.smooth_l1_loss(pred_x, b["x"], beta=0.2)
            cos = (1.0 - torch.nn.functional.cosine_similarity(pred_x, b["x"], dim=-1)).mean()
            loss = l1 + 0.5 * cos
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()

        if epoch == 1 or epoch % 20 == 0 or epoch == epochs:
            surrogate.eval()
            cos_vals = []
            with torch.no_grad():
                for batch in val_loader:
                    b = {k: v.to(device) for k, v in batch.items()}
                    m_oh = torch.nn.functional.one_hot(b["mother"], NUM_MOTHERS).float()
                    f_oh = torch.nn.functional.one_hot(b["father"], NUM_FATHERS).float()
                    pred_x = surrogate(m_oh, f_oh, b["shape_mix"], b["skin_mix"], b["face_features"])
                    cos_vals.append(torch.nn.functional.cosine_similarity(pred_x, b["x"], dim=-1).cpu().numpy())
            val_cos = float(np.concatenate(cos_vals).mean())
            if val_cos > best_cos:
                best_cos = val_cos
                best_state = {k: v.detach().cpu().clone() for k, v in surrogate.state_dict().items()}
            print(f"[Surrogate] Epoch {epoch:3d}/{epochs} | val_cos={val_cos:.4f}")

    if best_state is not None:
        surrogate.load_state_dict(best_state)
    surrogate.eval()
    for p in surrogate.parameters():
        p.requires_grad_(False)
    return surrogate, round(best_cos, 4)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train v1 GTA face parameter adapter MLP.")
    parser.add_argument("--gender", choices=["male", "female"], default="male")
    parser.add_argument("--features", type=Path, default=None, help="Path to cached .npz features")
    parser.add_argument("--raw-dir", type=Path, default=None, help="Path to datasets/gta/raw/<gender>")
    parser.add_argument("--out-dir", type=Path, default=None, help="Directory to save checkpoint & metrics")
    parser.add_argument("--epochs", type=int, default=160)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--weight-decay", type=float, default=2e-2)
    parser.add_argument("--hidden-dim", type=int, default=384)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-skin", action="store_true", help="Exclude Lab skin color features (for A/B ablation)")
    parser.add_argument("--cycle-weight", type=float, default=0.0, help="Enable Forward Surrogate Cycle Loss weight")
    parser.add_argument("--surrogate-epochs", type=int, default=120, help="Epochs to pretrain forward surrogate F")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    features_npz = args.features or (PROJECT_ROOT / "models" / "cache" / f"gta_{args.gender}_features.npz")
    raw_dir = args.raw_dir or (PROJECT_ROOT / "datasets" / "gta" / "raw" / args.gender)
    out_dir = args.out_dir or (PROJECT_ROOT / "models" / f"gta_v1_{args.gender}")
    out_dir.mkdir(parents=True, exist_ok=True)

    train_ds, val_ds, stats = load_gta_splits(
        features_npz=features_npz,
        raw_dir=raw_dir,
        val_ratio=args.val_ratio,
        seed=args.seed,
        use_skin=not args.no_skin,
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[GTA Train] device={device}, train={len(train_ds)}, val={len(val_ds)}, input_dim={train_ds.input_dim}")

    surrogate = None
    surrogate_val_cos = None
    if args.cycle_weight > 0.0:
        print(f"[GTA Train] Pretraining Forward Surrogate F (epochs={args.surrogate_epochs}, cycle_weight={args.cycle_weight})...")
        surrogate, surrogate_val_cos = train_forward_surrogate(
            train_loader=train_loader,
            val_loader=val_loader,
            output_dim=train_ds.input_dim,
            hidden_dim=args.hidden_dim,
            epochs=args.surrogate_epochs,
            device=device,
        )
        torch.save(surrogate.state_dict(), out_dir / "surrogate.pt")
        print(f"[GTA Train] Surrogate ready (val_cos={surrogate_val_cos:.4f})")

    model = GTAFaceRegressor(
        input_dim=train_ds.input_dim,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

    best_val_loss = float("inf")
    best_metrics: dict = {}
    best_epoch = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss_sum = 0.0
        n_batches = 0
        for batch in train_loader:
            batch_dev = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            preds = model(batch_dev["x"])
            loss, _ = compute_gta_loss(
                preds,
                batch_dev,
                surrogate=surrogate,
                cycle_weight=args.cycle_weight,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            train_loss_sum += float(loss.item())
            n_batches += 1
        scheduler.step()

        metrics = evaluate(model, val_loader, device)
        if metrics["val_loss"] < best_val_loss:
            best_val_loss = metrics["val_loss"]
            best_metrics = metrics
            best_epoch = epoch
            torch.save(
                {
                    "gender": args.gender,
                    "input_dim": train_ds.input_dim,
                    "hidden_dim": args.hidden_dim,
                    "dropout": args.dropout,
                    "model_state_dict": model.state_dict(),
                    "geom_mean": stats.geom_mean,
                    "geom_std": stats.geom_std,
                    "skin_mean": stats.skin_mean,
                    "skin_std": stats.skin_std,
                    "game_arcface_mean": train_ds.arcface.mean(axis=0).astype(np.float32),
                    "best_epoch": best_epoch,
                    "val_metrics": best_metrics,
                },
                out_dir / "best.pt",
            )

        if epoch == 1 or epoch % 20 == 0 or epoch == args.epochs:
            print(
                f"Epoch {epoch:3d}/{args.epochs} | train_loss={train_loss_sum / max(1, n_batches):.4f} "
                f"| val_loss={metrics['val_loss']:.4f} | feat_MAE={metrics['face_features_mae']:.4f} "
                f"| shape_MAE={metrics['shape_mix_mae']:.4f} | skin_MAE={metrics['skin_mix_mae']:.4f} "
                f"| M_top3={metrics['mother_dom60_top3']:.2f} F_top3={metrics['father_dom60_top3']:.2f}"
            )

    summary = {
        "gender": args.gender,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "best_epoch": best_epoch,
        "cycle_weight": args.cycle_weight,
        "surrogate_val_cos": surrogate_val_cos,
        "metrics": best_metrics,
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"\n=== Best Model (epoch {best_epoch}) saved to {out_dir / 'best.pt'} ===")
    print(json.dumps({k: v for k, v in best_metrics.items() if not k.startswith("per_feature")}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
