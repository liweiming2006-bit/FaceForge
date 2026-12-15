"""Predict GTA Online & FiveM face + appearance parameters from any input photo.

Usage:
    uv run python -m adapters.gta.predict --image datasets/eval/male/02_leonardo.jpg --checkpoint models/gta_v2_male_cycle/best.pt --send-to-fivem
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from adapters.gta.appearance_mapping import map_appearance_to_gta
from adapters.gta.config import IDX_TO_FATHER_ID, IDX_TO_MOTHER_ID
from adapters.gta.model import GTAFaceRegressor
from adapters.gta.optimizer import optimize_gta_face
from adapters.gta.ui_mapping import format_gtao_card
from core.appearance import extract_face_appearance
from core.clip_extractor import FaceCLIPExtractor
from core.extractor import FaceFeatureExtractor, load_image_rgb


def _l2_norm(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-8 else v


def predict_photo(
    image_path: Path | str,
    checkpoint_path: Path | str,
    domain_shift_npz: Optional[Path | str] = None,
    use_gpu: bool = True,
    mode: str = "f2p",
    with_appearance: bool = True,
    use_flip_tta: bool = True,
) -> dict:
    device = torch.device("cuda" if (use_gpu and torch.cuda.is_available()) else "cpu")
    ckpt_path = Path(checkpoint_path)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    gender = str(ckpt.get("gender", "male"))

    rgb = load_image_rgb(image_path)
    extractor = FaceFeatureExtractor(use_gpu=use_gpu)
    try:
        feats = extractor.extract_from_rgb(rgb)
        feats_flip = extractor.extract_from_rgb(rgb[:, ::-1, :].copy()) if use_flip_tta else None
    finally:
        extractor.close()

    if feats.arcface_embedding is None or feats.geom_descriptor is None or feats.landmarks_3d is None:
        raise RuntimeError(f"Failed to detect face/landmarks in '{image_path}'")

    arcface = _l2_norm(feats.arcface_embedding.astype(np.float32))
    if feats_flip is not None and feats_flip.arcface_embedding is not None:
        arcface = _l2_norm(arcface + _l2_norm(feats_flip.arcface_embedding.astype(np.float32)))

    appearance = extract_face_appearance(rgb, feats.landmarks_3d)

    surrogate_path = ckpt_path.parent / "surrogate.pt"
    models_root = Path(__file__).resolve().parent.parent.parent / "models"
    v4_clip_path = models_root / f"gta_v4_{gender}_clip_surrogate.pt"
    f2p_imitator_path = models_root / f"gta_f2p_{gender}_imitator.pt"
    if mode == "f2p" and f2p_imitator_path.exists() and v4_clip_path.exists():
        from adapters.gta.f2p_optimizer import F2POptimizer

        clip_ext = FaceCLIPExtractor(use_gpu=use_gpu)
        target_clip = clip_ext.extract_from_rgb(rgb, feats.landmarks_3d, use_flip_tta=use_flip_tta)
        ratios = feats.geom_descriptor[-18:].astype(np.float32)
        if feats_flip is not None and feats_flip.geom_descriptor is not None:
            ratios = 0.5 * (ratios + feats_flip.geom_descriptor[-18:].astype(np.float32))
        f2p_opt = F2POptimizer(gender=gender, use_gpu=use_gpu)
        result = f2p_opt.optimize(
            target_rgb=rgb,
            target_landmarks_3d=feats.landmarks_3d,
            target_arcface=arcface,
            target_clip=target_clip,
            appearance=appearance,
            target_ratios=ratios,
        )
        result["det_score"] = round(float(feats.det_score), 4)
    elif mode in ("optimize", "f2p") and (v4_clip_path.exists() or surrogate_path.exists()):
        target_clip = None
        if v4_clip_path.exists():
            clip_ext = FaceCLIPExtractor(use_gpu=use_gpu)
            target_clip = clip_ext.extract_from_rgb(rgb, feats.landmarks_3d, use_flip_tta=use_flip_tta)

        ratios = feats.geom_descriptor[-18:].astype(np.float32)
        if feats_flip is not None and feats_flip.geom_descriptor is not None:
            ratios = 0.5 * (ratios + feats_flip.geom_descriptor[-18:].astype(np.float32))

        result = optimize_gta_face(
            target_arcface=arcface,
            appearance=appearance,
            checkpoint_path=ckpt_path,
            surrogate_path=surrogate_path,
            use_gpu=use_gpu,
            target_clip=target_clip,
            target_ratios=ratios,
            clip_surrogate_path=v4_clip_path,
        )
        result["det_score"] = round(float(feats.det_score), 4)
    else:
        geom = feats.geom_descriptor.astype(np.float32)
        if domain_shift_npz is not None:
            shift = np.load(domain_shift_npz)
            if "mu_real" in shift and "mu_game" in shift:
                arcface = _l2_norm(
                    arcface - shift["mu_real"].astype(np.float32) + shift["mu_game"].astype(np.float32)
                )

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

        result = {
            "gender": gender,
            "mother": IDX_TO_MOTHER_ID[mother_idx],
            "father": IDX_TO_FATHER_ID[father_idx],
            "shape_mix": round(float(preds["shape_mix"][0].item()), 4),
            "skin_mix": round(float(preds["skin_mix"][0].item()), 4),
            "face_features": [round(float(v), 4) for v in preds["face_features"][0].cpu().tolist()],
            "det_score": round(float(feats.det_score), 4),
            "mode": "mlp",
        }

    if with_appearance:
        atlas_idx_path = models_root / "cache" / f"gta_{gender}_appearance_atlas.npz"
        region_sig = None
        if atlas_idx_path.exists():
            from core.appearance_regions import AppearanceRegionExtractor

            reg_ext = AppearanceRegionExtractor(use_gpu=use_gpu)
            region_sig = reg_ext.extract(rgb, feats.landmarks_3d)
        result["appearance"] = map_appearance_to_gta(appearance, gender=gender, region_sig=region_sig)

    return result


DEFAULT_FIVEM_OUTPUT_DIR = (
    Path(__file__).resolve().parent.parent.parent
    / "fivem-server-data"
    / "resources"
    / "[local]"
    / "faceforge_collector"
    / "output"
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Predict GTA face & appearance parameters from a photo.")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--mode", choices=["f2p", "optimize", "mlp"], default="f2p")
    parser.add_argument("--no-appearance", action="store_true", help="Omit recommended hair/beard/eyebrow/eye/ageing")
    parser.add_argument("--no-flip-tta", action="store_true", help="Disable Horizontal Flip TTA")
    parser.add_argument("--domain-shift", type=Path, default=None, help="Optional .npz with mu_real & mu_game (mlp mode)")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to save FiveM raw JSON")
    parser.add_argument(
        "--send-to-fivem",
        action="store_true",
        help="Also write prediction to faceforge_collector/output/<fivem-name> for in-game /ff_apply preview",
    )
    parser.add_argument("--fivem-name", type=str, default="apply.json", help="Filename under faceforge_collector/output/")
    args = parser.parse_args()

    result = predict_photo(
        args.image,
        args.checkpoint,
        domain_shift_npz=args.domain_shift,
        mode=args.mode,
        with_appearance=not args.no_appearance,
        use_flip_tta=not args.no_flip_tta,
    )
    print(format_gtao_card(result))
    print("\n--- FiveM Raw Parameters (JSON) ---")
    print(json.dumps(result, indent=2, ensure_ascii=False))

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.send_to_fivem:
        target_path = DEFAULT_FIVEM_OUTPUT_DIR / args.fivem_name
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\n[FaceForge] Saved to {target_path}")
        print(f"[FaceForge] In FiveM, press F8 and run: ff_apply {args.fivem_name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
