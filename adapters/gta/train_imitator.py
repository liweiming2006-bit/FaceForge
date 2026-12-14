"""Train lightweight Image-Level GTAFaceImitator (params -> 256x256 aligned face).

Designed for RTX 4060 8GB (FP16 AMP, ~2.5 GB VRAM at batch_size=32).
Combines:
  - Pixel L1 reconstruction loss
  - Image gradient (Sobel/finite-diff) sharpness loss
  - Frozen BiSeNet Face Parsing semantic loss (ensures razor-sharp eyes, brows, nose, lips)

Usage:
    uv run python -m adapters.gta.train_imitator --gender male --epochs 60
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from adapters.gta.config import (
    FATHER_ID_TO_IDX,
    MOTHER_ID_TO_IDX,
    NUM_FATHERS,
    NUM_MOTHERS,
)
from adapters.gta.imitator import GTAFaceImitator
from core.face_parsing import FaceParsingModel


class _GTAImitatorDataset(Dataset):
    def __init__(self, records: list[dict], preload_ram: bool = True) -> None:
        self.records = records
        self.preload_ram = preload_ram
        self.images: list[np.ndarray] | None = None
        if preload_ram:
            imgs = []
            for r in records:
                bgr = cv2.imread(str(r["crop_path"]))
                imgs.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            self.images = imgs

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        r = self.records[idx]
        if self.images is not None:
            rgb = self.images[idx]
        else:
            bgr = cv2.imread(str(r["crop_path"]))
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        img_t = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
        return {
            "mother_idx": torch.tensor(r["mother_idx"], dtype=torch.long),
            "father_idx": torch.tensor(r["father_idx"], dtype=torch.long),
            "shape_mix": torch.tensor(r["shape_mix"], dtype=torch.float32),
            "skin_mix": torch.tensor(r["skin_mix"], dtype=torch.float32),
            "face_features": torch.tensor(r["face_features"], dtype=torch.float32),
            "image": img_t,
        }


def _grad_l1_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    dx_p = pred[:, :, :, 1:] - pred[:, :, :, :-1]
    dx_t = target[:, :, :, 1:] - target[:, :, :, :-1]
    dy_p = pred[:, :, 1:, :] - pred[:, :, :-1, :]
    dy_t = target[:, :, 1:, :] - target[:, :, :-1, :]
    return 0.5 * (F.l1_loss(dx_p, dx_t) + F.l1_loss(dy_p, dy_t))


@torch.no_grad()
def _save_val_grid(
    model: GTAFaceImitator,
    val_loader: DataLoader,
    device: torch.device,
    out_path: Path,
    max_samples: int = 8,
) -> None:
    model.eval()
    batch = next(iter(val_loader))
    n = min(max_samples, batch["image"].shape[0])
    m_oh = F.one_hot(batch["mother_idx"][:n].to(device), NUM_MOTHERS).float()
    f_oh = F.one_hot(batch["father_idx"][:n].to(device), NUM_FATHERS).float()
    sm = batch["shape_mix"][:n].to(device)
    sk = batch["skin_mix"][:n].to(device)
    ff = batch["face_features"][:n].to(device)
    gt = batch["image"][:n].to(device)

    with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
        pred = model(m_oh, f_oh, sm, sk, ff)

    gt_np = (gt.float().clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)
    pr_np = (pred.float().clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)
    top_row = np.concatenate([gt_np[i] for i in range(n)], axis=1)
    bot_row = np.concatenate([pr_np[i] for i in range(n)], axis=1)
    grid = np.concatenate([top_row, bot_row], axis=0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))


def _load_records(gender: str, size: int = 256) -> list[dict]:
    raw_dir = PROJECT_ROOT / "datasets" / "gta" / "raw" / gender
    crop_dir = PROJECT_ROOT / "datasets" / "gta" / f"crops_{size}" / gender
    if not crop_dir.exists():
        raise FileNotFoundError(
            f"Crop directory '{crop_dir}' not found. Run `scripts/prepare_imitator_crops.py --gender {gender}` first."
        )

    records: list[dict] = []
    for jp in sorted(raw_dir.glob("*.json")):
        cp = crop_dir / f"{jp.stem}.jpg"
        if not cp.exists():
            continue
        meta = json.loads(jp.read_text(encoding="utf-8"))
        mid = int(meta["mother"])
        fid = int(meta["father"])
        if mid not in MOTHER_ID_TO_IDX or fid not in FATHER_ID_TO_IDX:
            continue
        records.append(
            {
                "id": jp.stem,
                "crop_path": cp,
                "mother_idx": MOTHER_ID_TO_IDX[mid],
                "father_idx": FATHER_ID_TO_IDX[fid],
                "shape_mix": float(meta["shape_mix"]),
                "skin_mix": float(meta["skin_mix"]),
                "face_features": [float(v) for v in meta["face_features"]],
            }
        )
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description="Train lightweight GTAFaceImitator (params -> 256x256).")
    parser.add_argument("--gender", choices=["male", "female"], default="male")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--z-dim", type=int, default=256)
    parser.add_argument("--base-ch", type=int, default=24)
    parser.add_argument("--parse-weight", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-preload", action="store_true", help="Stream crops from disk instead of RAM")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    records = _load_records(args.gender, size=256)
    n = len(records)
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(n)
    n_val = max(32, int(n * 0.08))
    val_recs = [records[i] for i in perm[:n_val]]
    train_recs = [records[i] for i in perm[n_val:]]

    # Auto-disable full RAM preload if > 12,000 images (~2.3GB raw uint8)
    preload = (not args.no_preload) and (n <= 12000)
    print(f"[Imitator] gender={args.gender} total={n} train={len(train_recs)} val={len(val_recs)} preload_ram={preload}")

    train_ds = _GTAImitatorDataset(train_recs, preload_ram=preload)
    val_ds = _GTAImitatorDataset(val_recs, preload_ram=True)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=True)

    model = GTAFaceImitator(z_dim=args.z_dim, base_ch=args.base_ch).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Imitator] Model params: {n_params / 1e6:.2f}M")

    parser_net = FaceParsingModel(parse_size=256, device=device) if args.parse_weight > 0 else None

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=2e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    out_path = args.out or (PROJECT_ROOT / "models" / f"gta_f2p_{args.gender}_imitator.pt")
    vis_path = out_path.with_name(out_path.stem + "_val.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    best_val = float("inf")
    best_state = None
    best_metrics: dict[str, float] = {}
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_l1, tr_parse, nb, nb_p = 0.0, 0.0, 0, 0
        for step_idx, batch in enumerate(train_loader):
            m_oh = F.one_hot(batch["mother_idx"].to(device, non_blocking=True), NUM_MOTHERS).float()
            f_oh = F.one_hot(batch["father_idx"].to(device, non_blocking=True), NUM_FATHERS).float()
            sm = batch["shape_mix"].to(device, non_blocking=True)
            sk = batch["skin_mix"].to(device, non_blocking=True)
            ff = batch["face_features"].to(device, non_blocking=True)
            gt = batch["image"].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                pred = model(m_oh, f_oh, sm, sk, ff)
                loss_l1 = F.l1_loss(pred, gt)
                loss_grad = _grad_l1_loss(pred, gt)
                loss = loss_l1 + 0.35 * loss_grad

                # Apply BiSeNet semantic supervision on 1/4 of batches (half sub-batch) for ~4x faster training
                if parser_net is not None and (step_idx % 4 == 0):
                    sub = min(8, pred.shape[0])
                    with torch.no_grad():
                        gt_parse = parser_net(gt[:sub])
                    pr_parse = parser_net(pred[:sub])
                    loss_p = parser_net.compute_organ_loss(pr_parse, gt_parse["probs"], gt_parse["feat"]).mean()
                    loss = loss + args.parse_weight * loss_p
                    tr_parse += float(loss_p.item())
                    nb_p += 1

            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

            tr_l1 += float(loss_l1.item())
            nb += 1
        sched.step()

        model.eval()
        v_l1, v_psnr, v_nb = 0.0, 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                m_oh = F.one_hot(batch["mother_idx"].to(device), NUM_MOTHERS).float()
                f_oh = F.one_hot(batch["father_idx"].to(device), NUM_FATHERS).float()
                sm = batch["shape_mix"].to(device)
                sk = batch["skin_mix"].to(device)
                ff = batch["face_features"].to(device)
                gt = batch["image"].to(device)
                with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                    pred = model(m_oh, f_oh, sm, sk, ff)
                pred_f = pred.float()
                l1 = float(F.l1_loss(pred_f, gt).item())
                mse = float(F.mse_loss(pred_f, gt).item())
                psnr = -10.0 * np.log10(max(mse, 1e-8))
                v_l1 += l1
                v_psnr += psnr
                v_nb += 1

        v_l1 /= max(v_nb, 1)
        v_psnr /= max(v_nb, 1)
        if v_l1 < best_val:
            best_val = v_l1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_metrics = {
                "val_l1": round(v_l1, 5),
                "val_psnr": round(v_psnr, 2),
                "best_epoch": epoch,
                "train_samples": len(train_recs),
            }

        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            vram = torch.cuda.max_memory_allocated() / 1e6 if device.type == "cuda" else 0.0
            print(
                f"Epoch {epoch:3d}/{args.epochs} | tr_l1={tr_l1/nb:.4f} tr_parse={tr_parse/max(nb_p,1):.4f} "
                f"| val_l1={v_l1:.4f} val_psnr={v_psnr:.2f}dB | {time.time()-t0:.0f}s | VRAM={vram:.0f}MB",
                flush=True,
            )
            if epoch % 10 == 0 or epoch == args.epochs:
                _save_val_grid(model, val_loader, device, vis_path)

    torch.save(
        {
            "gender": args.gender,
            "z_dim": args.z_dim,
            "base_ch": args.base_ch,
            "state_dict": best_state,
            "metrics": best_metrics,
        },
        out_path,
    )
    print(f"\n[Done] Trained Imitator in {time.time() - t0:.1f}s -> {out_path}")
    print("Best validation metrics:", best_metrics)
    print(f"Saved GT-vs-Pred validation grid -> {vis_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
