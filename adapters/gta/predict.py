"""Predict GTA Online & FiveM face parameters from any input photo.

Usage:
    uv run python -m adapters.gta.predict --image datasets/gta/raw/male/000001.webp --checkpoint models/gta_v1_male/best.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from adapters.gta.config import IDX_TO_FATHER_ID, IDX_TO_MOTHER_ID
from adapters.gta.model import GTAFaceRegressor
from adapters.gta.ui_mapping import format_gtao_card
from core.extractor import FaceFeatureExtractor


def predict_photo(
    image_path: Path | str,
    checkpoint_path: Path | str,
    domain_shift_npz: Optional[Path | str] = None,
    use_gpu: bool = True,
) -> dict:
    device = torch.device("cuda" if (use_gpu and torch.cuda.is_available()) else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    extractor = FaceFeatureExtractor(use_gpu=use_gpu)
    try:
        feats = extractor.extract_from_path(image_path)
    finally:
        extractor.close()

    if feats.arcface_embedding is None or feats.geom_descriptor is None:
        raise RuntimeError(f"Failed to detect face/landmarks in '{image_path}'")

    arcface = feats.arcface_embedding.astype(np.float32)
    geom = feats.geom_descriptor.astype(np.float32)

    # Optional zero-annotation domain alignment hook (mu_real -> mu_game)
    if domain_shift_npz is not None:
        shift = np.load(domain_shift_npz)
        if "mu_real" in shift and "mu_game" in shift:
            arcface = arcface - shift["mu_real"].astype(np.float32) + shift["mu_game"].astype(np.float32)
            norm = float(np.linalg.norm(arcface))
            if norm > 0:
                arcface = arcface / norm

    geom_mean = ckpt["geom_mean"].astype(np.float32)
    geom_std = np.maximum(ckpt["geom_std"].astype(np.float32), 1e-5)
    geom_norm = (geom - geom_mean) / geom_std
    parts = [arcface, geom_norm]
    if ckpt.get("skin_mean") is not None and feats.skin_descriptor is not None:
        skin_mean = ckpt["skin_mean"].astype(np.float32)
        skin_std = np.maximum(ckpt["skin_std"].astype(np.float32), 1e-5)
        parts.append((feats.skin_descriptor.astype(np.float32) - skin_mean) / skin_std)
    x = np.concatenate(parts, axis=0).astype(np.float32)

    model = GTAFaceRegressor(
        input_dim=int(ckpt["input_dim"]),
        hidden_dim=int(ckpt["hidden_dim"]),
        dropout=float(ckpt.get("dropout", 0.25)),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    with torch.no_grad():
        preds = model(torch.from_numpy(x).unsqueeze(0).to(device))

    mother_idx = int(torch.argmax(preds["mother_logits"][0]).item())
    father_idx = int(torch.argmax(preds["father_logits"][0]).item())

    return {
        "gender": ckpt.get("gender", "male"),
        "mother": IDX_TO_MOTHER_ID[mother_idx],
        "father": IDX_TO_FATHER_ID[father_idx],
        "shape_mix": round(float(preds["shape_mix"][0].item()), 4),
        "skin_mix": round(float(preds["skin_mix"][0].item()), 4),
        "face_features": [round(float(v), 4) for v in preds["face_features"][0].cpu().tolist()],
        "det_score": round(float(feats.det_score), 4),
    }


DEFAULT_FIVEM_APPLY_PATH = (
    Path(__file__).resolve().parent.parent.parent
    / "fivem-server-data"
    / "resources"
    / "[local]"
    / "faceforge_collector"
    / "output"
    / "apply.json"
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Predict GTA face parameters from a photo.")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--domain-shift", type=Path, default=None, help="Optional .npz with mu_real & mu_game")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to save FiveM raw JSON")
    parser.add_argument(
        "--send-to-fivem",
        action="store_true",
        help="Also write prediction to faceforge_collector/output/apply.json for in-game /ff_apply preview",
    )
    args = parser.parse_args()

    result = predict_photo(args.image, args.checkpoint, domain_shift_npz=args.domain_shift)
    print(format_gtao_card(result))
    print("\n--- FiveM Raw Parameters (JSON) ---")
    print(json.dumps(result, indent=2, ensure_ascii=False))

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.send_to_fivem:
        DEFAULT_FIVEM_APPLY_PATH.parent.mkdir(parents=True, exist_ok=True)
        DEFAULT_FIVEM_APPLY_PATH.write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(f"\n[FaceForge] Saved to {DEFAULT_FIVEM_APPLY_PATH}")
        print("[FaceForge] In FiveM, press F8 and run: ff_apply")
    return 0


if __name__ == "__main__":
    sys.exit(main())
