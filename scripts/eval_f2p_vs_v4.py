"""Side-by-side real FiveM A/B evaluation: v5 F2P Imitator (BiSeNet + CLIP) vs v4.1 MLP Surrogate.

Follows faceforge-eval-loop protocol:
  - Evaluates real FiveM renders on Centered CLIP, Frontal Ratio Error, BiSeNet Parsing Loss, and ArcFace.
  - Saves side-by-side comparison grid `datasets/eval/f2p_vs_v4_comparison.png`.

Usage:
    uv run python scripts/eval_f2p_vs_v4.py --offline
    uv run python scripts/eval_f2p_vs_v4.py
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

os.environ.setdefault("HF_HUB_OFFLINE", "1")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from adapters.gta.appearance_mapping import map_appearance_to_gta
from adapters.gta.f2p_optimizer import F2POptimizer
from adapters.gta.optimizer import _FRONTAL_RATIO_MASK, optimize_gta_face
from core.appearance import extract_face_appearance
from core.clip_extractor import FaceCLIPExtractor, crop_aligned_face_tight
from core.extractor import FaceFeatureExtractor, load_image_rgb
from scripts.probe_gta_ceiling import FiveMBridge, _make_render_item


def _l2_norm(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-8 else v


def _panel(bgr: np.ndarray, title: str, target_h: int = 320) -> np.ndarray:
    h, w = bgr.shape[:2]
    if w > h * 1.15:
        x0 = (w - h) // 2
        bgr = bgr[:, x0 : x0 + h]
    resized = cv2.resize(bgr, (target_h, target_h), interpolation=cv2.INTER_AREA)
    canvas = np.full((target_h + 56, target_h, 3), 24, dtype=np.uint8)
    canvas[56:, :] = resized
    for li, line in enumerate(title.split("\n")[:2]):
        cv2.putText(
            canvas,
            line,
            (8, 22 + li * 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.47,
            (235, 235, 235),
            1,
            cv2.LINE_AA,
        )
    return canvas


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true", help="Print predictions without calling FiveM bridge")
    parser.add_argument("--steps", type=int, default=100, help="F2P optimization steps")
    parser.add_argument("--parse-weight", type=float, default=1.0, help="BiSeNet parsing loss weight")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "datasets" / "eval" / "f2p_vs_v4_comparison.png")
    args = parser.parse_args()

    eval_dir = PROJECT_ROOT / "datasets" / "eval" / "male"
    images = sorted(eval_dir.glob("*.jpg")) + sorted(eval_dir.glob("*.png"))
    ckpt = PROJECT_ROOT / "models" / "gta_v2_male_cycle" / "best.pt"
    v4_ckpt_path = PROJECT_ROOT / "models" / "gta_v4_male_clip_surrogate.pt"
    v4_ckpt = torch.load(v4_ckpt_path, map_location="cpu", weights_only=False)
    clip_mean = v4_ckpt["clip_mean"].astype(np.float32)
    ratio_mean = v4_ckpt["ratio_mean"].astype(np.float32)
    ratio_std = np.maximum(v4_ckpt["ratio_std"].astype(np.float32), 1e-4)
    ratio_mask = np.array(_FRONTAL_RATIO_MASK, dtype=np.float32)

    bridge = None
    if not args.offline:
        bridge = FiveMBridge()
        bridge.wait_until_ready(30.0)

    ext = FaceFeatureExtractor(use_gpu=True)
    clip_ext = FaceCLIPExtractor(use_gpu=True)
    f2p_opt = F2POptimizer(gender="male", use_gpu=True)

    try:
        items = []
        meta_records = []

        for img_p in images:
            rgb = load_image_rgb(img_p)
            feats = ext.extract_from_rgb(rgb)
            feats_flip = ext.extract_from_rgb(rgb[:, ::-1, :].copy())
            arc = _l2_norm(feats.arcface_embedding.astype(np.float32))
            if feats_flip.arcface_embedding is not None:
                arc = _l2_norm(arc + _l2_norm(feats_flip.arcface_embedding.astype(np.float32)))

            ratios = feats.geom_descriptor[-18:].astype(np.float32)
            if feats_flip.geom_descriptor is not None:
                ratios = 0.5 * (ratios + feats_flip.geom_descriptor[-18:].astype(np.float32))

            clip_emb = clip_ext.extract_from_rgb(rgb, feats.landmarks_3d, use_flip_tta=True)
            app = extract_face_appearance(rgb, feats.landmarks_3d)
            gta_app = map_appearance_to_gta(app, gender="male")

            res_v4 = optimize_gta_face(
                target_arcface=arc,
                appearance=app,
                checkpoint_path=ckpt,
                use_gpu=True,
                target_clip=clip_emb,
                target_ratios=ratios,
                clip_surrogate_path=v4_ckpt_path,
            )

            t0 = time.time()
            res_f2p = f2p_opt.optimize(
                target_rgb=rgb,
                target_landmarks_3d=feats.landmarks_3d,
                target_arcface=arc,
                target_clip=clip_emb,
                appearance=app,
                target_ratios=ratios,
                steps=args.steps,
                parse_weight=args.parse_weight,
            )
            dt = time.time() - t0

            stem = img_p.stem
            items.append(
                _make_render_item(
                    f"{stem}_v4", "male", res_v4["mother"], res_v4["father"],
                    res_v4["shape_mix"], res_v4["skin_mix"], res_v4["face_features"], gta_app,
                )
            )
            items.append(
                _make_render_item(
                    f"{stem}_f2p", "male", res_f2p["mother"], res_f2p["father"],
                    res_f2p["shape_mix"], res_f2p["skin_mix"], res_f2p["face_features"], gta_app,
                )
            )
            meta_records.append((img_p, stem, rgb, feats.landmarks_3d, arc, clip_emb, ratios, app, res_v4, res_f2p))
            print(
                f"[{stem:13s}] skin={app.skin_tone_tier:9s}({app.relative_skin_lightness:.2f}) | "
                f"v4: M={res_v4['mother']:2d} F={res_v4['father']:2d} sm={res_v4['shape_mix']:.2f} (surr={res_v4['surrogate_clip_cos']:.3f}) | "
                f"F2P: M={res_f2p['mother']:2d} F={res_f2p['father']:2d} sm={res_f2p['shape_mix']:.2f} "
                f"(im_clip={res_f2p['imitator_clip_cos']:.3f}, parse={res_f2p['imitator_parse_loss']:.3f}, {dt:.1f}s)"
            )

        if args.offline or bridge is None:
            return 0

        print(f"\nRendering {len(items)} faces in real FiveM engine...")
        paths = bridge.render_batch(items, "male", f"eval_f2p_vs_v4_{int(time.time())}")

        rows = []
        v4_clips, f2p_clips, v4_arcs, f2p_arcs, v4_rats, f2p_rats, v4_parses, f2p_parses = (
            [], [], [], [], [], [], [], []
        )
        print("\n=== REAL FiveM Render Scores (Centered CLIP / ParseLoss / RatioErr / ArcFace) ===")
        for img_p, stem, t_rgb, t_lmk, target_arc, target_clip, target_ratios, app, res_v4, res_f2p in meta_records:
            t_crop = crop_aligned_face_tight(t_rgb, t_lmk, out_size=256)
            with torch.no_grad():
                t_parse = f2p_opt.parser_net.parse_rgb_numpy(t_crop)

            def _eval_render(render_path: Path) -> tuple[float, float, float, float]:
                r_rgb = load_image_rgb(render_path)
                rf = ext.extract_from_rgb(r_rgb)
                if rf.arcface_embedding is None or rf.landmarks_3d is None or rf.geom_descriptor is None:
                    return -1.0, 9.9, 9.9, -1.0
                r_arc = _l2_norm(rf.arcface_embedding.astype(np.float32))
                r_clip = clip_ext.extract_from_rgb(r_rgb, rf.landmarks_3d, use_flip_tta=False)
                r_clip_c = _l2_norm(r_clip - clip_mean)
                r_rat = rf.geom_descriptor[-18:].astype(np.float32)
                rat_err = float(
                    np.sum(np.abs((r_rat - target_ratios) / ratio_std) * ratio_mask) / np.sum(ratio_mask)
                )
                r_crop = crop_aligned_face_tight(r_rgb, rf.landmarks_3d, out_size=256)
                with torch.no_grad():
                    r_parse = f2p_opt.parser_net.parse_rgb_numpy(r_crop)
                    p_loss = float(
                        f2p_opt.parser_net.compute_organ_loss(r_parse, t_parse["probs"], t_parse["feat"]).item()
                    )
                return float(np.dot(r_clip_c, target_clip)), p_loss, rat_err, float(np.dot(r_arc, target_arc))

            p_v4 = paths[f"{stem}_v4"]
            p_f2p = paths[f"{stem}_f2p"]
            c4, pl4, re4, a4 = _eval_render(p_v4)
            c5, pl5, re5, a5 = _eval_render(p_f2p)
            v4_clips.append(c4); f2p_clips.append(c5)
            v4_parses.append(pl4); f2p_parses.append(pl5)
            v4_rats.append(re4); f2p_rats.append(re5)
            v4_arcs.append(a4); f2p_arcs.append(a5)

            print(
                f"  {stem:13s} | v4  (M={res_v4['mother']:2d} F={res_v4['father']:2d}): clip={c4:+.3f} parse={pl4:.3f} rat={re4:.2f} arc={a4:+.3f} "
                f"| F2P (M={res_f2p['mother']:2d} F={res_f2p['father']:2d}): clip={c5:+.3f} parse={pl5:.3f} rat={re5:.2f} arc={a5:+.3f} "
                f"(d_clip={c5 - c4:+.3f})"
            )

            orig_bgr = cv2.imread(str(img_p))
            v4_bgr = cv2.imread(str(p_v4))
            f2p_bgr = cv2.imread(str(p_f2p))
            row = np.concatenate(
                [
                    _panel(orig_bgr, f"{stem}\n({app.skin_tone_tier}, L={app.relative_skin_lightness:.2f})"),
                    _panel(v4_bgr, f"v4.1 (M={res_v4['mother']} F={res_v4['father']})\nclip={c4:.3f} parse={pl4:.3f} arc={a4:.3f}"),
                    _panel(f2p_bgr, f"v5 F2P (M={res_f2p['mother']} F={res_f2p['father']})\nclip={c5:.3f} parse={pl5:.3f} arc={a5:.3f}"),
                ],
                axis=1,
            )
            rows.append(row)

        print(
            f"\nAVERAGE ({len(meta_records)} photos) | "
            f"v4.1: clip={np.mean(v4_clips):+.4f} parse={np.mean(v4_parses):.4f} rat={np.mean(v4_rats):.3f} arc={np.mean(v4_arcs):+.4f} | "
            f"v5 F2P: clip={np.mean(f2p_clips):+.4f} parse={np.mean(f2p_parses):.4f} rat={np.mean(f2p_rats):.3f} arc={np.mean(f2p_arcs):+.4f}"
        )
        grid = np.concatenate(rows, axis=0)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.out), grid)
        print(f"Saved comparison grid -> {args.out}")
        return 0
    finally:
        ext.close()


if __name__ == "__main__":
    sys.exit(main())
