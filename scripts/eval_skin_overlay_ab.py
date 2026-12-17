"""Side-by-side real FiveM A/B evaluation: Direction 4 Low-Opacity Skin Overlays (6/7/9).

Keeps the exact same v5.1 F2P facial geometry + Direction-1 Visual Atlas appearance on both
sides and toggles ONLY the 3 low-opacity skin texture overlays:
  - Left  (No Skin Overlays): complexion=255, sun_damage=255, moles_freckles=255
  - Right (With Skin Overlays): low-opacity [0.15..0.35] overlays 6 / 7 / 9

Usage:
    # Fast offline calibration check (~12s, no FiveM required)
    .venv\\Scripts\\python.exe -u scripts\\eval_skin_overlay_ab.py --offline

    # Full real-engine FiveM A/B render & visual comparison grid
    .venv\\Scripts\\python.exe -u scripts\\eval_skin_overlay_ab.py
"""

from __future__ import annotations

import argparse
import json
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
from core.appearance_regions import AppearanceRegionExtractor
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
    canvas = np.full((target_h + 62, target_h, 3), 24, dtype=np.uint8)
    canvas[62:, :] = resized
    for li, line in enumerate(title.split("\n")[:3]):
        cv2.putText(
            canvas,
            line,
            (8, 19 + li * 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            (235, 235, 235),
            1,
            cv2.LINE_AA,
        )
    return canvas


def _fmt_ov(ov: dict) -> str:
    st = int(ov.get("style", 255))
    op = float(ov.get("opacity", 0.0))
    if st == 255 or op <= 0.0:
        return "off"
    return f"{st}@{int(round(op * 100))}%"


def main() -> int:
    parser = argparse.ArgumentParser(description="Offline check & real FiveM A/B eval for Direction-4 skin overlays.")
    parser.add_argument("--offline", action="store_true", help="Inspect skin scores & mapped overlays without FiveM")
    parser.add_argument("--steps", type=int, default=80, help="F2P v5.1 optimization steps")
    parser.add_argument(
        "--geom-cache",
        type=Path,
        default=PROJECT_ROOT / "datasets" / "eval" / "v51_male_geom_cache.json",
        help="Optional JSON cache of v5.1 facial geometry for rapid skin-overlay re-renders",
    )
    parser.add_argument("--rebuild-geom", action="store_true", help="Ignore existing geom cache and re-run v5.1 F2P")
    parser.add_argument(
        "--out",
        type=Path,
        default=PROJECT_ROOT / "datasets" / "eval" / "skin_overlay_ab_14_comparison.png",
    )
    args = parser.parse_args()

    eval_dir = PROJECT_ROOT / "datasets" / "eval" / "male"
    images = sorted(eval_dir.glob("*.jpg")) + sorted(eval_dir.glob("*.png"))

    bridge = None
    if not args.offline:
        bridge = FiveMBridge(timeout_sec=240.0)
        bridge.wait_until_ready(30.0)

    ext = FaceFeatureExtractor(use_gpu=True)
    v4_ckpt = torch.load(PROJECT_ROOT / "models" / "gta_v4_male_clip_surrogate.pt", map_location="cpu", weights_only=False)
    clip_mean = v4_ckpt["clip_mean"].astype(np.float32)

    geom_cache: dict[str, dict] = {}
    if not args.offline and not args.rebuild_geom and args.geom_cache.exists():
        geom_cache = json.loads(args.geom_cache.read_text(encoding="utf-8"))

    try:
        # Phase 1: Extract target features + Visual Atlas appearances, then release reg_ext/clip_ext VRAM
        clip_ext = None if args.offline else FaceCLIPExtractor(use_gpu=True)
        reg_ext = None if args.offline else AppearanceRegionExtractor(clip_ext=clip_ext, use_gpu=True)
        matcher = None if args.offline else GTAAppearanceMatcher(gender="male")

        stage_records = []
        print(
            f"{'Photo':18s} | {'tier':>9s} {'age':>4s} {'red':>4s} {'rgh':>4s} {'spt':>4s} | "
            f"{'complexion(6)':>14s} {'sun_dmg(7)':>11s} {'moles(9)':>10s}"
        )
        print("-" * 92)

        for img_p in images:
            stem = img_p.stem
            rgb = load_image_rgb(img_p)
            feats = ext.extract_from_rgb(rgb)
            if feats.arcface_embedding is None or feats.landmarks_3d is None or feats.geom_descriptor is None:
                raise RuntimeError(f"Feature extraction failed for {img_p}")

            app = extract_face_appearance(rgb, feats.landmarks_3d)
            app_on_preview = map_appearance_to_gta(app, gender="male", use_visual_atlas=False, use_skin_overlays=True)

            print(
                f"{stem:18s} | {app.skin_tone_tier:>9s} {app.ageing_score:4.2f} "
                f"{app.skin_redness_score:4.2f} {app.skin_roughness_score:4.2f} {app.skin_spot_score:4.2f} | "
                f"{_fmt_ov(app_on_preview['complexion']):>14s} "
                f"{_fmt_ov(app_on_preview['sun_damage']):>11s} "
                f"{_fmt_ov(app_on_preview['moles_freckles']):>10s}"
            )

            if args.offline:
                continue

            assert clip_ext is not None and reg_ext is not None and matcher is not None
            feats_flip = ext.extract_from_rgb(rgb[:, ::-1, :].copy())
            arc = _l2_norm(feats.arcface_embedding.astype(np.float32))
            if feats_flip.arcface_embedding is not None:
                arc = _l2_norm(arc + _l2_norm(feats_flip.arcface_embedding.astype(np.float32)))
            ratios = feats.geom_descriptor[-18:].astype(np.float32)
            if feats_flip.geom_descriptor is not None:
                ratios = 0.5 * (ratios + feats_flip.geom_descriptor[-18:].astype(np.float32))
            clip_emb = clip_ext.extract_from_rgb(rgb, feats.landmarks_3d, use_flip_tta=True)
            sig = reg_ext.extract(rgb, feats.landmarks_3d)

            gta_off = map_appearance_to_gta(
                app, gender="male", region_sig=sig, matcher=matcher, use_visual_atlas=True, use_skin_overlays=False
            )
            gta_on = map_appearance_to_gta(
                app, gender="male", region_sig=sig, matcher=matcher, use_visual_atlas=True, use_skin_overlays=True
            )
            stage_records.append((img_p, stem, rgb, feats.landmarks_3d, arc, ratios, clip_emb, app, gta_off, gta_on))

        if args.offline or bridge is None:
            return 0

        # Free reg_ext & clip_ext before loading F2POptimizer so VRAM stays well below 8GB alongside FiveM
        del reg_ext, clip_ext, matcher
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Phase 2: Run v5.1 F2P optimization only for photos not yet in geom_cache (incremental save)
        f2p_opt: F2POptimizer | None = None
        need_opt = any(rec[1] not in geom_cache for rec in stage_records)
        if need_opt:
            f2p_opt = F2POptimizer(gender="male", use_gpu=True)

        items = []
        meta_records = []
        for idx, (img_p, stem, rgb, lmk, arc, ratios, clip_emb, app, gta_off, gta_on) in enumerate(stage_records, 1):
            if stem in geom_cache:
                res_v51 = geom_cache[stem]
                print(f"  [{idx:2d}/{len(stage_records)}] {stem:18s} loaded cached v5.1 geom (M={res_v51['mother']} F={res_v51['father']})")
            else:
                assert f2p_opt is not None
                t0 = time.time()
                res_v51 = f2p_opt.optimize(
                    target_rgb=rgb,
                    target_landmarks_3d=lmk,
                    target_arcface=arc,
                    target_clip=clip_emb,
                    appearance=app,
                    target_ratios=ratios,
                    steps=args.steps,
                )
                geom_cache[stem] = res_v51
                args.geom_cache.parent.mkdir(parents=True, exist_ok=True)
                args.geom_cache.write_text(json.dumps(geom_cache, indent=2, ensure_ascii=False), encoding="utf-8")
                print(
                    f"  [{idx:2d}/{len(stage_records)}] {stem:18s} v5.1 M={res_v51['mother']:2d} F={res_v51['father']:2d} "
                    f"({time.time() - t0:.1f}s)"
                )

            items.append(
                _make_render_item(
                    f"{stem}_off", "male", res_v51["mother"], res_v51["father"],
                    res_v51["shape_mix"], res_v51["skin_mix"], res_v51["face_features"], gta_off,
                )
            )
            items.append(
                _make_render_item(
                    f"{stem}_on", "male", res_v51["mother"], res_v51["father"],
                    res_v51["shape_mix"], res_v51["skin_mix"], res_v51["face_features"], gta_on,
                )
            )
            meta_records.append((img_p, stem, rgb, lmk, arc, clip_emb, app, gta_off, gta_on, res_v51))

        print(f"\nRendering {len(items)} faces (14 Skin-OFF + 14 Skin-ON, identical v5.1 + Visual Atlas) in real FiveM...")
        paths = bridge.render_batch(items, "male", f"eval_skin_ab_{int(time.time())}")

        if f2p_opt is None:
            from core.face_parsing import FaceParsingModel

            eval_clip_ext = FaceCLIPExtractor(use_gpu=True)
            parser_net = FaceParsingModel(parse_size=256, device="cuda" if torch.cuda.is_available() else "cpu")
        else:
            eval_clip_ext = f2p_opt.clip_ext
            parser_net = f2p_opt.parser_net

        rows = []
        off_clips, on_clips, off_parses, on_parses, off_arcs, on_arcs = [], [], [], [], [], []
        print("\n=== REAL FiveM Render Scores (Centered CLIP / ParseLoss / ArcFace) ===")
        for img_p, stem, t_rgb, t_lmk, t_arc, t_clip, app, gta_off, gta_on, res_v51 in meta_records:
            t_crop = crop_aligned_face_tight(t_rgb, t_lmk, out_size=256)
            with torch.no_grad():
                t_parse = parser_net.parse_rgb_numpy(t_crop)

            def _eval(render_path: Path) -> tuple[float, float, float]:
                r_rgb = load_image_rgb(render_path)
                rf = ext.extract_from_rgb(r_rgb)
                if rf.arcface_embedding is None or rf.landmarks_3d is None:
                    return -1.0, 9.9, -1.0
                r_arc = _l2_norm(rf.arcface_embedding.astype(np.float32))
                r_clip = eval_clip_ext.extract_from_rgb(r_rgb, rf.landmarks_3d, use_flip_tta=False)
                r_clip_c = _l2_norm(r_clip - clip_mean)
                r_crop = crop_aligned_face_tight(r_rgb, rf.landmarks_3d, out_size=256)
                with torch.no_grad():
                    r_parse = parser_net.parse_rgb_numpy(r_crop)
                    p_loss = float(parser_net.compute_organ_loss(r_parse, t_parse["probs"], t_parse["feat"]).item())
                return float(np.dot(r_clip_c, t_clip)), p_loss, float(np.dot(r_arc, t_arc))

            p0, p1 = paths[f"{stem}_off"], paths[f"{stem}_on"]
            c0, pl0, a0 = _eval(p0)
            c1, pl1, a1 = _eval(p1)
            off_clips.append(c0); on_clips.append(c1)
            off_parses.append(pl0); on_parses.append(pl1)
            off_arcs.append(a0); on_arcs.append(a1)

            ov_tag = (
                f"cx={_fmt_ov(gta_on['complexion'])} "
                f"sd={_fmt_ov(gta_on['sun_damage'])} "
                f"mf={_fmt_ov(gta_on['moles_freckles'])}"
            )
            print(
                f"  {stem:18s} | OFF: clip={c0:+.3f} parse={pl0:.3f} arc={a0:+.3f} | "
                f"ON: clip={c1:+.3f} parse={pl1:.3f} arc={a1:+.3f} (d_clip={c1 - c0:+.3f}) | {ov_tag}"
            )

            orig_bgr = cv2.imread(str(img_p))
            b0 = cv2.imread(str(p0))
            b1 = cv2.imread(str(p1))
            row = np.concatenate(
                [
                    _panel(orig_bgr, f"{stem}\nred={app.skin_redness_score:.2f} rgh={app.skin_roughness_score:.2f}\nspt={app.skin_spot_score:.2f} age={app.ageing_score:.2f}"),
                    _panel(b0, f"v5.1 Skin OFF\nclip={c0:+.3f} parse={pl0:.3f}\narc={a0:+.3f}"),
                    _panel(b1, f"v5.1 Skin ON\n{ov_tag}\nclip={c1:+.3f} parse={pl1:.3f} arc={a1:+.3f}"),
                ],
                axis=1,
            )
            rows.append(row)

        print(
            f"\nAVERAGE ({len(meta_records)} photos) | "
            f"Skin OFF: clip={np.mean(off_clips):+.4f} parse={np.mean(off_parses):.4f} arc={np.mean(off_arcs):+.4f} | "
            f"Skin ON:  clip={np.mean(on_clips):+.4f} parse={np.mean(on_parses):.4f} arc={np.mean(on_arcs):+.4f} "
            f"(d_clip={np.mean(on_clips) - np.mean(off_clips):+.4f})"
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
