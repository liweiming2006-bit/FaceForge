"""Side-by-side real FiveM evaluation: Route A v4 (Centered CLIP + Ratios) vs v3 Baseline.

Usage:
    uv run python scripts/eval_v4_vs_v3.py
"""

from __future__ import annotations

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
from adapters.gta.optimizer import optimize_gta_face
from adapters.gta.predict import DEFAULT_FIVEM_OUTPUT_DIR
from core.appearance import extract_face_appearance
from core.clip_extractor import FaceCLIPExtractor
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
        h, w = bgr.shape[:2]
    resized = cv2.resize(bgr, (target_h, target_h), interpolation=cv2.INTER_AREA)
    canvas = np.full((target_h + 54, target_h, 3), 24, dtype=np.uint8)
    canvas[54:, :] = resized
    for li, line in enumerate(title.split("\n")[:2]):
        cv2.putText(
            canvas,
            line,
            (8, 21 + li * 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (235, 235, 235),
            1,
            cv2.LINE_AA,
        )
    return canvas


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true", help="Print predictions without calling FiveM bridge")
    args = parser.parse_args()

    eval_dir = PROJECT_ROOT / "datasets" / "eval" / "male"
    images = sorted(eval_dir.glob("*.jpg")) + sorted(eval_dir.glob("*.png"))
    ckpt = PROJECT_ROOT / "models" / "gta_v2_male_cycle" / "best.pt"
    v4_ckpt_path = PROJECT_ROOT / "models" / "gta_v4_male_clip_surrogate.pt"
    v4_ckpt = torch.load(v4_ckpt_path, map_location="cpu", weights_only=False)
    clip_mean = v4_ckpt["clip_mean"].astype(np.float32)

    bridge = None
    if not args.offline:
        bridge = FiveMBridge()
        bridge.wait_until_ready(30.0)

    ext = FaceFeatureExtractor(use_gpu=True)
    clip_ext = FaceCLIPExtractor(use_gpu=True)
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

            # v3 legacy (force non-existent v4 path)
            res_v3 = optimize_gta_face(
                target_arcface=arc,
                appearance=app,
                checkpoint_path=ckpt,
                use_gpu=True,
                target_clip=None,
            )
            # v4 Route A (Centered CLIP + Frontal Ratios + 528 parents)
            res_v4 = optimize_gta_face(
                target_arcface=arc,
                appearance=app,
                checkpoint_path=ckpt,
                use_gpu=True,
                target_clip=clip_emb,
                target_ratios=ratios,
                clip_surrogate_path=v4_ckpt_path,
            )

            stem = img_p.stem
            items.append(
                _make_render_item(
                    f"{stem}_v3", "male", res_v3["mother"], res_v3["father"],
                    res_v3["shape_mix"], res_v3["skin_mix"], res_v3["face_features"], gta_app,
                )
            )
            items.append(
                _make_render_item(
                    f"{stem}_v4", "male", res_v4["mother"], res_v4["father"],
                    res_v4["shape_mix"], res_v4["skin_mix"], res_v4["face_features"], gta_app,
                )
            )
            meta_records.append((img_p, stem, arc, clip_emb, app, res_v3, res_v4))
            print(
                f"[{stem:13s}] skin={app.skin_tone_tier:9s}({app.relative_skin_lightness:.2f}) | "
                f"v3: M={res_v3['mother']:2d} F={res_v3['father']:2d} sm={res_v3['shape_mix']:.2f} | "
                f"v4: M={res_v4['mother']:2d} F={res_v4['father']:2d} sm={res_v4['shape_mix']:.2f} "
                f"(pairs={res_v4['searched_parent_pairs']}, surr_clip={res_v4['surrogate_clip_cos']:.3f})"
            )

        if args.offline or bridge is None:
            return 0

        print(f"\nRendering {len(items)} faces in real FiveM engine...")
        paths = bridge.render_batch(items, "male", f"eval_v4_vs_v3_{int(time.time())}")

        rows = []
        v3_clips, v4_clips, v3_arcs, v4_arcs = [], [], [], []
        print("\n=== REAL FiveM Render Scores (Centered CLIP / ArcFace) ===")
        for img_p, stem, target_arc, target_clip, app, res_v3, res_v4 in meta_records:
            def _eval_render(render_path: Path) -> tuple[float, float]:
                r_rgb = load_image_rgb(render_path)
                rf = ext.extract_from_rgb(r_rgb)
                if rf.arcface_embedding is None or rf.landmarks_3d is None:
                    return -1.0, -1.0
                r_arc = _l2_norm(rf.arcface_embedding.astype(np.float32))
                r_clip = clip_ext.extract_from_rgb(r_rgb, rf.landmarks_3d, use_flip_tta=False)
                r_clip_c = _l2_norm(r_clip - clip_mean)
                return float(np.dot(r_clip_c, target_clip)), float(np.dot(r_arc, target_arc))

            p_v3 = paths[f"{stem}_v3"]
            p_v4 = paths[f"{stem}_v4"]
            c3, a3 = _eval_render(p_v3)
            c4, a4 = _eval_render(p_v4)
            v3_clips.append(c3); v4_clips.append(c4)
            v3_arcs.append(a3); v4_arcs.append(a4)

            print(
                f"  {stem:13s} | v3 (M={res_v3['mother']:2d} F={res_v3['father']:2d}): clip={c3:+.3f} arc={a3:+.3f} "
                f"| v4 (M={res_v4['mother']:2d} F={res_v4['father']:2d}): clip={c4:+.3f} arc={a4:+.3f} "
                f"(delta_clip={c4 - c3:+.3f})"
            )

            orig_bgr = cv2.imread(str(img_p))
            v3_bgr = cv2.imread(str(p_v3))
            v4_bgr = cv2.imread(str(p_v4))
            row = np.concatenate(
                [
                    _panel(orig_bgr, f"{stem}\n({app.skin_tone_tier}, L={app.relative_skin_lightness:.2f})"),
                    _panel(v3_bgr, f"v3 (M={res_v3['mother']} F={res_v3['father']})\nclip={c3:.3f} arc={a3:.3f}"),
                    _panel(v4_bgr, f"v4 RouteA (M={res_v4['mother']} F={res_v4['father']})\nclip={c4:.3f} arc={a4:.3f}"),
                ],
                axis=1,
            )
            rows.append(row)

        print(
            f"\nAVERAGE (6 photos) | v3: clip={np.mean(v3_clips):+.4f}, arc={np.mean(v3_arcs):+.4f} "
            f"| v4: clip={np.mean(v4_clips):+.4f}, arc={np.mean(v4_arcs):+.4f}"
        )
        grid = np.concatenate(rows, axis=0)
        out_grid = PROJECT_ROOT / "datasets" / "eval" / "v4_vs_v3_comparison.png"
        cv2.imwrite(str(out_grid), grid)
        print(f"Saved 6x3 comparison grid -> {out_grid}")
        return 0
    finally:
        ext.close()


if __name__ == "__main__":
    sys.exit(main())
