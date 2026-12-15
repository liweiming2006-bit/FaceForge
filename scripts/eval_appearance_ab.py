"""Side-by-side real FiveM A/B evaluation: Visual Atlas Appearance Matching vs Legacy Rules.

Keeps the exact same 10k F2P facial geometry (mother, father, shape_mix, skin_mix,
face_features) on both sides and compares ONLY the appearance layer:
  - Left  (Old Rules): hardcoded 3-hair / 4-beard / 3-brow rules
  - Right (New Atlas): BiSeNet semantic masks + OpenCLIP regional nearest-neighbor matching

Metrics computed on REAL FiveM renders:
  1. Full-Head OpenCLIP cosine (overall visual likeness including hair, beard, brows)
  2. BiSeNet Hair Mask Soft-Dice (hair silhouette & bangs alignment)
  3. BiSeNet Eyebrow Mask Soft-Dice (eyebrow shape alignment)
  4. Inner-Face Centered CLIP (regression guard for core face likeness)

Usage:
    # Fast offline check (prints matched IDs & scores without FiveM)
    .venv\\Scripts\\python.exe scripts\\eval_appearance_ab.py --offline

    # Full real-engine FiveM A/B render & visual comparison grid
    .venv\\Scripts\\python.exe scripts\\eval_appearance_ab.py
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
from adapters.gta.appearance_matcher import GTAAppearanceMatcher
from adapters.gta.f2p_optimizer import F2POptimizer
from core.appearance import extract_face_appearance
from core.appearance_regions import AppearanceRegionExtractor, crop_aligned_head
from core.clip_extractor import FaceCLIPExtractor
from core.extractor import FaceFeatureExtractor, load_image_rgb
from scripts.probe_gta_ceiling import FiveMBridge, _make_render_item


def _l2_norm(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-8 else v


def _soft_dice(a: np.ndarray, b: np.ndarray, smooth: float = 0.5) -> float:
    inter = float(np.sum(a * b))
    denom = float(np.sum(a) + np.sum(b)) + smooth
    return (2.0 * inter + smooth) / denom


def _panel(bgr: np.ndarray, title: str, target_h: int = 320) -> np.ndarray:
    h, w = bgr.shape[:2]
    if w > h * 1.15:
        x0 = (w - h) // 2
        bgr = bgr[:, x0 : x0 + h]
    resized = cv2.resize(bgr, (target_h, target_h), interpolation=cv2.INTER_AREA)
    canvas = np.full((target_h + 62, target_h, 3), 24, dtype=np.uint8)
    canvas[62:, :] = resized
    for li, line in enumerate(title.split("\n")[:3]):
        cv2.putText(
            canvas,
            line,
            (8, 19 + li * 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (235, 235, 235),
            1,
            cv2.LINE_AA,
        )
    return canvas


def main() -> int:
    parser = argparse.ArgumentParser(description="Real FiveM A/B evaluation for Visual Atlas Appearance Matching.")
    parser.add_argument("--offline", action="store_true", help="Print matched IDs without calling FiveM bridge")
    parser.add_argument("--steps", type=int, default=100, help="F2P optimization steps")
    parser.add_argument("--parse-weight", type=float, default=0.5, help="F2P BiSeNet parsing loss weight")
    parser.add_argument(
        "--out",
        type=Path,
        default=PROJECT_ROOT / "datasets" / "eval" / "appearance_ab_14_comparison.png",
    )
    args = parser.parse_args()

    eval_dir = PROJECT_ROOT / "datasets" / "eval" / "male"
    images = sorted(eval_dir.glob("*.jpg")) + sorted(eval_dir.glob("*.png"))
    v4_ckpt_path = PROJECT_ROOT / "models" / "gta_v4_male_clip_surrogate.pt"
    v4_ckpt = torch.load(v4_ckpt_path, map_location="cpu", weights_only=False)
    clip_mean = v4_ckpt["clip_mean"].astype(np.float32)

    bridge = None
    if not args.offline:
        bridge = FiveMBridge(timeout_sec=240.0)
        bridge.wait_until_ready(30.0)

    ext = FaceFeatureExtractor(use_gpu=True)
    clip_ext = FaceCLIPExtractor(use_gpu=True)
    reg_ext = AppearanceRegionExtractor(clip_ext=clip_ext, use_gpu=True)
    matcher = GTAAppearanceMatcher(gender="male")
    f2p_opt = None if args.offline else F2POptimizer(gender="male", use_gpu=True)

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
            sig = reg_ext.extract(rgb, feats.landmarks_3d)

            app_old = map_appearance_to_gta(app, gender="male", use_visual_atlas=False)
            app_new = map_appearance_to_gta(app, gender="male", region_sig=sig, matcher=matcher, use_visual_atlas=True)

            stem = img_p.stem
            print(
                f"[{stem:18s}] "
                f"OLD(h={app_old['hair']['drawable']:2d}, b={app_old['facial_hair']['style']:3d}, eb={app_old['eyebrows']['style']:2d}) -> "
                f"NEW(h={app_new['hair']['drawable']:2d} [{app_new['hair']['name'].split('/')[0].strip()}], "
                f"b={app_new['facial_hair']['style']:3d} [{app_new['facial_hair']['name'].split('/')[0].strip()}], "
                f"eb={app_new['eyebrows']['style']:2d} [{app_new['eyebrows']['name'].split('/')[0].strip()}])"
            )

            if args.offline:
                continue

            assert f2p_opt is not None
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

            items.append(
                _make_render_item(
                    f"{stem}_old", "male", res_f2p["mother"], res_f2p["father"],
                    res_f2p["shape_mix"], res_f2p["skin_mix"], res_f2p["face_features"], app_old,
                )
            )
            items.append(
                _make_render_item(
                    f"{stem}_new", "male", res_f2p["mother"], res_f2p["father"],
                    res_f2p["shape_mix"], res_f2p["skin_mix"], res_f2p["face_features"], app_new,
                )
            )
            meta_records.append((img_p, stem, rgb, feats.landmarks_3d, clip_emb, sig, app_old, app_new, res_f2p))

        if args.offline or bridge is None:
            return 0

        print(f"\nRendering {len(items)} faces (14 Old Rules + 14 Visual Atlas) in real FiveM engine...")
        paths = bridge.render_batch(items, "male", f"eval_app_ab_{int(time.time())}")

        rows = []
        old_hclip, new_hclip = [], []
        old_hdice, new_hdice = [], []
        old_bdice, new_bdice = [], []
        old_iclip, new_iclip = [], []

        print("\n=== REAL FiveM Render Scores (FullHead-CLIP / HairDice / BrowDice / Inner-CLIP) ===")
        for img_p, stem, t_rgb, t_lmk, t_inner_clip, t_sig, app_old, app_new, res_f2p in meta_records:
            t_head_rgb, _ = crop_aligned_head(t_rgb, t_lmk, out_size=224)
            t_full_clip = clip_ext.extract_crops([t_head_rgb], batch_size=1)[0]

            def _eval_render(render_path: Path) -> tuple[float, float, float, float]:
                r_rgb = load_image_rgb(render_path)
                rf = ext.extract_from_rgb(r_rgb)
                if rf.landmarks_3d is None:
                    return -1.0, 0.0, 0.0, -1.0
                r_head_rgb, _ = crop_aligned_head(r_rgb, rf.landmarks_3d, out_size=224)
                r_full_clip = clip_ext.extract_crops([r_head_rgb], batch_size=1)[0]
                hclip = float(np.dot(r_full_clip, t_full_clip))

                r_sig = reg_ext.extract(r_rgb, rf.landmarks_3d)
                hdice = _soft_dice(t_sig.hair_mask, r_sig.hair_mask, smooth=0.5)
                bdice = _soft_dice(t_sig.brow_mask, r_sig.brow_mask, smooth=0.25)

                r_ic = clip_ext.extract_from_rgb(r_rgb, rf.landmarks_3d, use_flip_tta=False)
                r_ic_c = _l2_norm(r_ic - clip_mean)
                iclip = float(np.dot(r_ic_c, t_inner_clip))
                return hclip, hdice, bdice, iclip

            p_old = paths[f"{stem}_old"]
            p_new = paths[f"{stem}_new"]
            hc0, hd0, bd0, ic0 = _eval_render(p_old)
            hc1, hd1, bd1, ic1 = _eval_render(p_new)

            old_hclip.append(hc0); new_hclip.append(hc1)
            old_hdice.append(hd0); new_hdice.append(hd1)
            old_bdice.append(bd0); new_bdice.append(bd1)
            old_iclip.append(ic0); new_iclip.append(ic1)

            print(
                f"  {stem:18s} | OLD: hCLIP={hc0:.3f} hDice={hd0:.3f} bDice={bd0:.3f} iCLIP={ic0:+.3f} "
                f"| NEW: hCLIP={hc1:.3f} hDice={hd1:.3f} bDice={bd1:.3f} iCLIP={ic1:+.3f} "
                f"(d_hCLIP={hc1 - hc0:+.3f}, d_hDice={hd1 - hd0:+.3f})"
            )

            orig_bgr = cv2.imread(str(img_p))
            old_bgr = cv2.imread(str(p_old))
            new_bgr = cv2.imread(str(p_new))
            row = np.concatenate(
                [
                    _panel(orig_bgr, f"{stem}\nM={res_f2p['mother']} F={res_f2p['father']} sm={res_f2p['shape_mix']:.2f}"),
                    _panel(
                        old_bgr,
                        f"Old Rules (h={app_old['hair']['drawable']} b={app_old['facial_hair']['style']} eb={app_old['eyebrows']['style']})\n"
                        f"hCLIP={hc0:.3f} hDice={hd0:.3f}\nbDice={bd0:.3f} iCLIP={ic0:+.3f}",
                    ),
                    _panel(
                        new_bgr,
                        f"New Atlas (h={app_new['hair']['drawable']} b={app_new['facial_hair']['style']} eb={app_new['eyebrows']['style']})\n"
                        f"hCLIP={hc1:.3f} hDice={hd1:.3f}\nbDice={bd1:.3f} iCLIP={ic1:+.3f}",
                    ),
                ],
                axis=1,
            )
            rows.append(row)

        print(
            f"\nAVERAGE ({len(meta_records)} photos) | "
            f"OLD Rules: hCLIP={np.mean(old_hclip):.4f} hDice={np.mean(old_hdice):.4f} bDice={np.mean(old_bdice):.4f} iCLIP={np.mean(old_iclip):+.4f} | "
            f"NEW Atlas: hCLIP={np.mean(new_hclip):.4f} hDice={np.mean(new_hdice):.4f} bDice={np.mean(new_bdice):.4f} iCLIP={np.mean(new_iclip):+.4f}"
        )
        grid = np.concatenate(rows, axis=0)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.out), grid)
        print(f"Saved A/B comparison grid -> {args.out}")
        return 0
    finally:
        ext.close()


if __name__ == "__main__":
    sys.exit(main())
