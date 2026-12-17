"""Offline diagnostic & real FiveM A/B evaluation: v5.0 F2P vs v5.1 F2P (Explicit Ratios + Organ ROI).

Keeps the exact same Direction-1 Visual Atlas appearance (hair, beard, eyebrows, eye color, ageing)
on both sides so the A/B isolates ONLY the Stage-2 facial geometry/parsing upgrade:
  - Baseline (v5.0 F2P): roi_weight=0.0, ratio_weight=0.0, stage1_ratio_weight=0.0
  - Candidate (v5.1 F2P): tuned (roi_weight, ratio_weight, stage1_ratio_weight)

Modes:
  1. Offline sweep & OOD diagnostics (no FiveM needed):
       .venv\\Scripts\\python.exe scripts\\eval_f2p_v51_ab.py --offline --sweep
  2. Offline single-config comparison (v5.0 vs v5.1):
       .venv\\Scripts\\python.exe scripts\\eval_f2p_v51_ab.py --offline --roi-weight 0.5 --ratio-weight 0.35
  3. Full real-engine FiveM A/B render & visual comparison grid:
       .venv\\Scripts\\python.exe scripts\\eval_f2p_v51_ab.py --roi-weight 0.5 --ratio-weight 0.35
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
from adapters.gta.optimizer import _FRONTAL_RATIO_MASK, _load_isotropic_ratio_stats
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
            0.44,
            (235, 235, 235),
            1,
            cv2.LINE_AA,
        )
    return canvas


def _summarize_ood(results: list[dict], baseline: list[dict]) -> dict[str, float | int]:
    sm_vals = [r["shape_mix"] for r in results]
    chin_lows = [r["face_features"][15] for r in results]
    nose_twists = [abs(r["face_features"][5]) for r in results]
    mean_abs_f = float(np.mean([np.mean(np.abs(r["face_features"])) for r in results]))
    max_abs_f = float(np.max([np.max(np.abs(r["face_features"])) for r in results]))
    parent_diff = sum(
        1 for r, b in zip(results, baseline) if (r["mother"] != b["mother"] or r["father"] != b["father"])
    )
    father_diff = sum(1 for r, b in zip(results, baseline) if r["father"] != b["father"])
    return {
        "min_sm": min(sm_vals),
        "min_chin_low": min(chin_lows),
        "max_nose_twist": max(nose_twists),
        "mean_abs_f": mean_abs_f,
        "max_abs_f": max_abs_f,
        "parent_diff": parent_diff,
        "father_diff": father_diff,
    }


def _extract_eval_inputs(
    images: list[Path],
    ext: FaceFeatureExtractor,
    clip_ext: FaceCLIPExtractor,
    reg_ext: AppearanceRegionExtractor | None,
    matcher: GTAAppearanceMatcher | None,
) -> list[dict]:
    records: list[dict] = []
    for img_p in images:
        rgb = load_image_rgb(img_p)
        feats = ext.extract_from_rgb(rgb)
        feats_flip = ext.extract_from_rgb(rgb[:, ::-1, :].copy())
        if feats.arcface_embedding is None or feats.landmarks_3d is None or feats.geom_descriptor is None:
            raise RuntimeError(f"Feature extraction failed for {img_p}")

        arc = _l2_norm(feats.arcface_embedding.astype(np.float32))
        if feats_flip.arcface_embedding is not None:
            arc = _l2_norm(arc + _l2_norm(feats_flip.arcface_embedding.astype(np.float32)))

        ratios = feats.geom_descriptor[-18:].astype(np.float32)
        if feats_flip.geom_descriptor is not None:
            ratios = 0.5 * (ratios + feats_flip.geom_descriptor[-18:].astype(np.float32))

        clip_emb = clip_ext.extract_from_rgb(rgb, feats.landmarks_3d, use_flip_tta=True)
        app = extract_face_appearance(rgb, feats.landmarks_3d)

        gta_app = None
        if reg_ext is not None and matcher is not None:
            sig = reg_ext.extract(rgb, feats.landmarks_3d)
            gta_app = map_appearance_to_gta(app, gender="male", region_sig=sig, matcher=matcher, use_visual_atlas=True)

        records.append(
            {
                "path": img_p,
                "stem": img_p.stem,
                "rgb": rgb,
                "landmarks_3d": feats.landmarks_3d,
                "arc": arc,
                "clip": clip_emb,
                "ratios": ratios,
                "app": app,
                "gta_app": gta_app,
            }
        )
    return records


def _run_config(
    f2p_opt: F2POptimizer,
    records: list[dict],
    steps: int,
    parse_weight: float,
    roi_weight: float,
    ratio_weight: float,
    stage1_ratio_weight: float,
    select_ratio_weight: float | None = None,
) -> tuple[list[dict], list[float], float]:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    results: list[dict] = []
    times: list[float] = []
    for rec in records:
        t0 = time.time()
        res = f2p_opt.optimize(
            target_rgb=rec["rgb"],
            target_landmarks_3d=rec["landmarks_3d"],
            target_arcface=rec["arc"],
            target_clip=rec["clip"],
            appearance=rec["app"],
            target_ratios=rec["ratios"],
            steps=steps,
            parse_weight=parse_weight,
            roi_weight=roi_weight,
            ratio_weight=ratio_weight,
            select_ratio_weight=select_ratio_weight,
            stage1_ratio_weight=stage1_ratio_weight,
        )
        times.append(time.time() - t0)
        results.append(res)
    peak_gb = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if torch.cuda.is_available() else 0.0
    return results, times, peak_gb


def main() -> int:
    parser = argparse.ArgumentParser(description="Offline sweep & real FiveM A/B eval for v5.1 F2P vs v5.0 F2P.")
    parser.add_argument("--offline", action="store_true", help="Run offline diagnostics without calling FiveM bridge")
    parser.add_argument("--sweep", action="store_true", help="Sweep candidate (roi_weight, ratio_weight, stage1_ratio_weight) offline")
    parser.add_argument("--steps", type=int, default=80, help="Stage-2 optimization steps (matches predict.py default=80)")
    parser.add_argument("--parse-weight", type=float, default=0.35, help="Candidate BiSeNet base parse weight (v5.0 baseline fixed at 0.50)")
    parser.add_argument("--roi-weight", type=float, default=0.40, help="Candidate local ROI parse weight")
    parser.add_argument("--ratio-weight", type=float, default=0.18, help="Candidate Stage-2 16-d frontal ratio gradient weight")
    parser.add_argument("--select-ratio-weight", type=float, default=0.05, help="Candidate parent-selection ratio tie-breaker weight")
    parser.add_argument("--stage1-ratio-weight", type=float, default=0.0, help="Candidate Stage-1 screening ratio weight")
    parser.add_argument(
        "--out",
        type=Path,
        default=PROJECT_ROOT / "datasets" / "eval" / "f2p_v51_ab_14_comparison.png",
    )
    args = parser.parse_args()

    eval_dir = PROJECT_ROOT / "datasets" / "eval" / "male"
    images = sorted(eval_dir.glob("*.jpg")) + sorted(eval_dir.glob("*.png"))
    v4_ckpt_path = PROJECT_ROOT / "models" / "gta_v4_male_clip_surrogate.pt"
    v4_ckpt = torch.load(v4_ckpt_path, map_location="cpu", weights_only=False)
    clip_mean = v4_ckpt["clip_mean"].astype(np.float32)
    _, ratio_std = _load_isotropic_ratio_stats(v4_ckpt)
    ratio_mask = np.array(_FRONTAL_RATIO_MASK, dtype=np.float32)

    bridge = None
    if not args.offline:
        bridge = FiveMBridge(timeout_sec=240.0)
        bridge.wait_until_ready(30.0)

    ext = FaceFeatureExtractor(use_gpu=True)
    clip_ext = FaceCLIPExtractor(use_gpu=True)
    f2p_opt = F2POptimizer(gender="male", use_gpu=True)
    reg_ext = None if args.offline else AppearanceRegionExtractor(clip_ext=clip_ext, use_gpu=True)
    matcher = None if args.offline else GTAAppearanceMatcher(gender="male")

    try:
        print(f"Extracting target features for {len(images)} eval photos...")
        records = _extract_eval_inputs(images, ext, clip_ext, reg_ext, matcher)

        # Always run exact untouched v5.0 baseline first (parse=0.50, roi=0, ratio=0, s1_ratio=0)
        base_res, base_times, base_vram = _run_config(
            f2p_opt, records, args.steps, 0.50, 0.0, 0.0, 0.0, select_ratio_weight=0.0
        )

        # Print per-photo ROI occlusion visibility weights (diagnostic for glasses/bangs gating)
        print("\n=== Per-Photo Local ROI Occlusion Visibility Weights (vis_weight in [0, 1]) ===")
        for rec, r in zip(records, base_res):
            vw = r["roi_vis_weights"]
            print(
                f"  {rec['stem']:18s} | l_brow={vw['l_brow']:.2f} r_brow={vw['r_brow']:.2f} "
                f"l_eye={vw['l_eye']:.2f} r_eye={vw['r_eye']:.2f} nose={vw['nose']:.2f} mouth={vw['mouth']:.2f}"
            )

        if args.offline and args.sweep:
            sweep_cfgs = [
                ("v5.0 baseline", 0.0, 0.0, 0.0),
                ("roi_only (0.5, 0.0, s1=0)", 0.5, 0.0, 0.0),
                ("rat_only (0.0, 0.30, s1=0)", 0.0, 0.30, 0.0),
                ("v5.1 (roi=0.4, rat=0.25, s1=0)", 0.4, 0.25, 0.0),
                ("v5.1 (roi=0.5, rat=0.35, s1=0)", 0.5, 0.35, 0.0),
                ("v5.1 (roi=0.5, rat=0.35, s1=0.15)", 0.5, 0.35, 0.15),
                ("v5.1 (roi=0.6, rat=0.45, s1=0.15)", 0.6, 0.45, 0.15),
            ]
            print(
                "\n=== Offline Sweep Summary (14 photos, steps=%d, parse_w=%.2f) ==="
                % (args.steps, args.parse_weight)
            )
            print(
                f"{'Config':34s} | {'im_clip':>7s} {'parse':>6s} {'roi':>6s} {'s_rat':>6s} | "
                f"{'minSM':>5s} {'minCh':>6s} {'maxTw':>5s} {'|f|':>5s} {'dP/dF':>5s} | {'s/img':>5s} {'VRAM':>5s}"
            )
            print("-" * 116)
            for label, rw, ratw, s1w in sweep_cfgs:
                if rw == 0.0 and ratw == 0.0 and s1w == 0.0:
                    res_list, t_list, vram = base_res, base_times, base_vram
                else:
                    res_list, t_list, vram = _run_config(
                        f2p_opt,
                        records,
                        args.steps,
                        args.parse_weight,
                        rw,
                        ratw,
                        s1w,
                        select_ratio_weight=args.select_ratio_weight,
                    )
                ood = _summarize_ood(res_list, base_res)
                print(
                    f"{label:34s} | "
                    f"{np.mean([r['imitator_clip_cos'] for r in res_list]):+7.4f} "
                    f"{np.mean([r['imitator_parse_loss'] for r in res_list]):6.4f} "
                    f"{np.mean([r['imitator_roi_loss'] for r in res_list]):6.4f} "
                    f"{np.mean([r['surrogate_ratio_err'] for r in res_list]):6.4f} | "
                    f"{ood['min_sm']:5.2f} {ood['min_chin_low']:+6.2f} {ood['max_nose_twist']:5.2f} "
                    f"{ood['mean_abs_f']:5.3f} {ood['parent_diff']:2d}/{ood['father_diff']:<2d} | "
                    f"{np.mean(t_list):5.2f} {vram:4.2f}G"
                )
            return 0

        # Single candidate config vs v5.0 baseline
        cand_res, cand_times, cand_vram = _run_config(
            f2p_opt,
            records,
            args.steps,
            args.parse_weight,
            args.roi_weight,
            args.ratio_weight,
            args.stage1_ratio_weight,
            select_ratio_weight=args.select_ratio_weight,
        )

        print(
            f"\n=== Offline Comparison: v5.0 vs v5.1 (p={args.parse_weight}, roi={args.roi_weight}, rat={args.ratio_weight}, sel_rat={args.select_ratio_weight}, s1_rat={args.stage1_ratio_weight}) ==="
        )
        for rec, r0, r1, t0, t1 in zip(records, base_res, cand_res, base_times, cand_times):
            p_flag = "*" if (r0["mother"] != r1["mother"] or r0["father"] != r1["father"]) else " "
            print(
                f"  {rec['stem']:18s}{p_flag} | "
                f"v5.0 M={r0['mother']:2d} F={r0['father']:2d} sm={r0['shape_mix']:.2f} "
                f"(clip={r0['imitator_clip_cos']:+.3f} parse={r0['imitator_parse_loss']:.3f} roi={r0['imitator_roi_loss']:.3f} s_rat={r0['surrogate_ratio_err']:.3f}) | "
                f"v5.1 M={r1['mother']:2d} F={r1['father']:2d} sm={r1['shape_mix']:.2f} "
                f"(clip={r1['imitator_clip_cos']:+.3f} parse={r1['imitator_parse_loss']:.3f} roi={r1['imitator_roi_loss']:.3f} s_rat={r1['surrogate_ratio_err']:.3f}) "
                f"[{t0:.1f}s/{t1:.1f}s]"
            )

        ood0 = _summarize_ood(base_res, base_res)
        ood1 = _summarize_ood(cand_res, base_res)
        print(
            f"\nOFFLINE AVG | "
            f"v5.0: clip={np.mean([r['imitator_clip_cos'] for r in base_res]):+.4f} "
            f"parse={np.mean([r['imitator_parse_loss'] for r in base_res]):.4f} "
            f"roi={np.mean([r['imitator_roi_loss'] for r in base_res]):.4f} "
            f"s_rat={np.mean([r['surrogate_ratio_err'] for r in base_res]):.4f} "
            f"({np.mean(base_times):.2f}s/img, {base_vram:.2f}GB) | "
            f"v5.1: clip={np.mean([r['imitator_clip_cos'] for r in cand_res]):+.4f} "
            f"parse={np.mean([r['imitator_parse_loss'] for r in cand_res]):.4f} "
            f"roi={np.mean([r['imitator_roi_loss'] for r in cand_res]):.4f} "
            f"s_rat={np.mean([r['surrogate_ratio_err'] for r in cand_res]):.4f} "
            f"({np.mean(cand_times):.2f}s/img, {cand_vram:.2f}GB)"
        )
        print(
            f"OOD GUARD   | "
            f"v5.0: min_sm={ood0['min_sm']:.2f} min_chin_low={ood0['min_chin_low']:+.2f} max_twist={ood0['max_nose_twist']:.2f} mean|f|={ood0['mean_abs_f']:.3f} | "
            f"v5.1: min_sm={ood1['min_sm']:.2f} min_chin_low={ood1['min_chin_low']:+.2f} max_twist={ood1['max_nose_twist']:.2f} mean|f|={ood1['mean_abs_f']:.3f} "
            f"(dParent={ood1['parent_diff']}/14, dFather={ood1['father_diff']}/14)"
        )

        if args.offline or bridge is None:
            return 0

        items = []
        for rec, r0, r1 in zip(records, base_res, cand_res):
            stem = rec["stem"]
            gta_app = rec["gta_app"]
            items.append(
                _make_render_item(
                    f"{stem}_v50", "male", r0["mother"], r0["father"],
                    r0["shape_mix"], r0["skin_mix"], r0["face_features"], gta_app,
                )
            )
            items.append(
                _make_render_item(
                    f"{stem}_v51", "male", r1["mother"], r1["father"],
                    r1["shape_mix"], r1["skin_mix"], r1["face_features"], gta_app,
                )
            )

        print(f"\nRendering {len(items)} faces (14 v5.0 + 14 v5.1, identical Visual Atlas appearance) in real FiveM...")
        paths = bridge.render_batch(items, "male", f"eval_f2p_v51_{int(time.time())}")

        rows = []
        m0 = {"clip": [], "parse": [], "roi": [], "rat": [], "arc": []}
        m1 = {"clip": [], "parse": [], "roi": [], "rat": [], "arc": []}

        print("\n=== REAL FiveM Render Scores (Centered CLIP / ParseLoss / ROI-Parse / RatioErr / ArcFace) ===")
        for rec, r0, r1 in zip(records, base_res, cand_res):
            stem = rec["stem"]
            t_crop = crop_aligned_face_tight(rec["rgb"], rec["landmarks_3d"], out_size=256)
            with torch.no_grad():
                t_parse = f2p_opt.parser_net.parse_rgb_numpy(t_crop)
                t_roi_bundle = f2p_opt.parser_net.build_organ_roi_bundle(t_parse["probs"])

            def _eval_render(render_path: Path) -> tuple[float, float, float, float, float, float]:
                r_rgb = load_image_rgb(render_path)
                rf = ext.extract_from_rgb(r_rgb)
                if rf.arcface_embedding is None or rf.landmarks_3d is None or rf.geom_descriptor is None:
                    return -1.0, 9.9, 9.9, 9.9, -1.0, 0.0
                r_arc = _l2_norm(rf.arcface_embedding.astype(np.float32))
                r_clip = clip_ext.extract_from_rgb(r_rgb, rf.landmarks_3d, use_flip_tta=False)
                r_clip_c = _l2_norm(r_clip - clip_mean)
                r_rat = rf.geom_descriptor[-18:].astype(np.float32)
                rat_err = float(
                    np.sum(np.abs((r_rat - rec["ratios"]) / ratio_std) * ratio_mask) / np.sum(ratio_mask)
                )
                eye_open = 0.5 * float(r_rat[5] + r_rat[6])
                r_crop = crop_aligned_face_tight(r_rgb, rf.landmarks_3d, out_size=256)
                with torch.no_grad():
                    r_parse = f2p_opt.parser_net.parse_rgb_numpy(r_crop)
                    p_loss = float(
                        f2p_opt.parser_net.compute_organ_loss(
                            r_parse, t_parse["probs"], t_parse["feat"], roi_weight=0.0, roi_bundle=t_roi_bundle
                        ).item()
                    )
                    roi_loss = float(
                        f2p_opt.parser_net.compute_roi_organ_loss(
                            r_parse, t_parse["probs"], t_parse["feat"], roi_bundle=t_roi_bundle
                        ).item()
                    )
                return (
                    float(np.dot(r_clip_c, rec["clip"])),
                    p_loss,
                    roi_loss,
                    rat_err,
                    float(np.dot(r_arc, rec["arc"])),
                    eye_open,
                )

            p0 = paths[f"{stem}_v50"]
            p1 = paths[f"{stem}_v51"]
            c0, pl0, rl0, re0, a0, eo0 = _eval_render(p0)
            c1, pl1, rl1, re1, a1, eo1 = _eval_render(p1)

            for k, v0, v1 in [("clip", c0, c1), ("parse", pl0, pl1), ("roi", rl0, rl1), ("rat", re0, re1), ("arc", a0, a1)]:
                m0[k].append(v0)
                m1[k].append(v1)

            blink_note = ""
            if eo0 < 0.065:
                blink_note += " [WARN:v5.0_blink?]"
            if eo1 < 0.065:
                blink_note += " [WARN:v5.1_blink?]"

            print(
                f"  {stem:18s} | "
                f"v5.0 (M={r0['mother']:2d} F={r0['father']:2d}): clip={c0:+.3f} parse={pl0:.3f} roi={rl0:.3f} rat={re0:.2f} arc={a0:+.3f} | "
                f"v5.1 (M={r1['mother']:2d} F={r1['father']:2d}): clip={c1:+.3f} parse={pl1:.3f} roi={rl1:.3f} rat={re1:.2f} arc={a1:+.3f} "
                f"(d_clip={c1 - c0:+.3f}, d_rat={re1 - re0:+.2f}, d_parse={pl1 - pl0:+.3f}){blink_note}"
            )

            orig_bgr = cv2.imread(str(rec["path"]))
            b0 = cv2.imread(str(p0))
            b1 = cv2.imread(str(p1))
            row = np.concatenate(
                [
                    _panel(orig_bgr, f"{stem}\n({rec['app'].skin_tone_tier}, L={rec['app'].relative_skin_lightness:.2f})"),
                    _panel(
                        b0,
                        f"v5.0 F2P (M={r0['mother']} F={r0['father']} sm={r0['shape_mix']:.2f})\n"
                        f"clip={c0:+.3f} parse={pl0:.3f}\nroi={rl0:.3f} rat={re0:.2f} arc={a0:+.3f}",
                    ),
                    _panel(
                        b1,
                        f"v5.1 F2P (M={r1['mother']} F={r1['father']} sm={r1['shape_mix']:.2f})\n"
                        f"clip={c1:+.3f} parse={pl1:.3f}\nroi={rl1:.3f} rat={re1:.2f} arc={a1:+.3f}",
                    ),
                ],
                axis=1,
            )
            rows.append(row)

        print(
            f"\nAVERAGE ({len(records)} photos) | "
            f"v5.0 F2P: clip={np.mean(m0['clip']):+.4f} parse={np.mean(m0['parse']):.4f} "
            f"roi={np.mean(m0['roi']):.4f} rat={np.mean(m0['rat']):.3f} arc={np.mean(m0['arc']):+.4f} | "
            f"v5.1 F2P: clip={np.mean(m1['clip']):+.4f} parse={np.mean(m1['parse']):.4f} "
            f"roi={np.mean(m1['roi']):.4f} rat={np.mean(m1['rat']):.3f} arc={np.mean(m1['arc']):+.4f}"
        )
        print(
            f"DELTA (v5.1 - v5.0) | "
            f"d_clip={np.mean(m1['clip']) - np.mean(m0['clip']):+.4f} | "
            f"d_parse={np.mean(m1['parse']) - np.mean(m0['parse']):+.4f} | "
            f"d_roi={np.mean(m1['roi']) - np.mean(m0['roi']):+.4f} | "
            f"d_rat={np.mean(m1['rat']) - np.mean(m0['rat']):+.4f} | "
            f"d_arc={np.mean(m1['arc']) - np.mean(m0['arc']):+.4f}"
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
