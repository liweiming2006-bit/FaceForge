"""True-Engine Black-Box Ceiling Probe for FaceForge (GTA V Enhanced / FiveM).

Bypasses proxy/surrogate errors by driving the real FiveM renderer in batch
pipelined mode via `ff_bridge`, directly evaluating real rendered screenshots
against the target photo:
  Stage 0: Render and score the current v3 baseline (`predict.py --mode optimize`).
  Stage 1: Screen 528 skin-feasible parent pairs with surrogate + pure-parent rank,
           then render Top-N candidate pairs in the REAL FiveM engine to find the
           true best parents.
  Stage 2: Run diagonal evolutionary search (Sep-CEM / ES) over the 15 front-view
           active continuous parameters (shape_mix, skin_mix + 13 frontal features)
           directly on real FiveM renders.

Usage:
    1. In FiveM F8 console:
         restart faceforge_collector
         ff_bridge male
       (Close F8 console!)
    2. In terminal:
         uv run python scripts/probe_gta_ceiling.py --image datasets/eval/male/02_leonardo.jpg
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from adapters.gta.appearance_mapping import map_appearance_to_gta
from adapters.gta.config import (
    FACE_FEATURE_NAMES,
    FATHER_ID_TO_IDX,
    FATHER_IDS,
    MOTHER_ID_TO_IDX,
    MOTHER_IDS,
    NUM_FACE_FEATURES,
    NUM_FATHERS,
    NUM_MOTHERS,
)
from adapters.gta.model import GTAForwardSurrogate
from adapters.gta.optimizer import (
    _LEGACY_GTA_STUDIO_H_OVER_W,
    _VERTICAL_RATIO_INDICES,
    _load_parent_profiles,
    _target_gta_lightness,
)
from adapters.gta.predict import DEFAULT_FIVEM_OUTPUT_DIR, predict_photo
from core.appearance import FaceAppearance, extract_face_appearance
from core.extractor import FaceFeatureExtractor, load_image_rgb

BRIDGE_DIR = DEFAULT_FIVEM_OUTPUT_DIR / "bridge"
BRIDGE_REQ_PATH = BRIDGE_DIR / "request.json"
BRIDGE_READY_PATH = BRIDGE_DIR / "ready.json"

# 13 frontal high-SNR GTA face features (exclude Z-depth weak axes, crooked nose twist=5, chin_hole=18, neck=19)
ACTIVE_FEATURE_INDICES: tuple[int, ...] = (0, 1, 4, 6, 8, 9, 10, 11, 12, 13, 14, 15, 17)

# Frontal-reliable subset of the 18 MediaPipe canonical ratios (indices into the last 18 dims of geom_descriptor):
# 0:nose_w, 1:nose_l, 3/4:eye_w, 5/6:eye_open, 7:eye_space, 8/9:brow_h,
# 10:mouth_w, 11:upper_lip, 12:lower_lip, 13:philtrum, 14:cheek_w, 15:jaw_w, 16:chin_h
# (Excludes 2:nose_protrusion_z and 17:forehead_to_chin_h which is sensitive to hairline/bangs)
FRONTAL_RATIO_INDICES: tuple[int, ...] = (0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16)


def _l2_norm(v: np.ndarray, axis: int = -1) -> np.ndarray:
    n = np.linalg.norm(v, axis=axis, keepdims=True)
    return v / np.maximum(n, 1e-8)


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


class FiveMBridge:
    """File-based batch render client for FiveM `ff_bridge`."""

    def __init__(self, bridge_dir: Path = BRIDGE_DIR, timeout_sec: float = 180.0) -> None:
        self.bridge_dir = bridge_dir
        self.req_path = bridge_dir / "request.json"
        self.ready_path = bridge_dir / "ready.json"
        self.timeout_sec = timeout_sec

    def wait_until_ready(self, wait_sec: float = 60.0) -> dict[str, Any]:
        if not self.ready_path.exists():
            print(
                f"[Bridge] Waiting for FiveM bridge ({self.ready_path})...\n"
                "         In FiveM F8 console, run:\n"
                "           restart faceforge_collector\n"
                "           ff_bridge male\n"
                "         Then close F8!"
            )
        deadline = time.time() + wait_sec
        while time.time() < deadline:
            if self.ready_path.exists():
                try:
                    info = json.loads(self.ready_path.read_text(encoding="utf-8"))
                    if info.get("ready"):
                        return info
                except Exception:
                    pass
            time.sleep(0.25)
        raise TimeoutError(
            f"FiveM bridge not ready after {wait_sec:.0f}s. Run `ff_bridge male` in FiveM F8 first."
        )

    def render_batch(
        self,
        items: list[dict[str, Any]],
        gender: str,
        batch_id: str,
    ) -> dict[str, Path]:
        batch_dir = self.bridge_dir / batch_id
        done_path = batch_dir / "done.json"
        if done_path.exists():
            done_path.unlink()

        payload = {
            "batch_id": batch_id,
            "gender": gender,
            "items": items,
        }
        _write_json_atomic(self.req_path, payload)

        deadline = time.time() + max(self.timeout_sec, len(items) * 4.0 + 30.0)
        while time.time() < deadline:
            if done_path.exists():
                try:
                    summary = json.loads(done_path.read_text(encoding="utf-8"))
                    if summary.get("batch_id") == batch_id:
                        break
                except Exception:
                    pass
            time.sleep(0.15)
        else:
            raise TimeoutError(f"Bridge batch '{batch_id}' timed out after waiting for {done_path}")

        paths: dict[str, Path] = {}
        for item in items:
            iid = str(item["id"])
            img_path = batch_dir / f"{iid}.webp"
            if img_path.exists():
                paths[iid] = img_path
        return paths


class TrueEngineScorer:
    """Evaluates real FiveM rendered face screenshots against the target photo."""

    def __init__(
        self,
        target_rgb: np.ndarray,
        extractor: FaceFeatureExtractor,
        gender: str = "male",
        objective: str = "hybrid",
        use_appearance: bool = True,
    ) -> None:
        self.extractor = extractor
        self.gender = gender
        self.objective = objective
        self.use_appearance = use_appearance

        feats = extractor.extract_from_rgb(target_rgb)
        feats_flip = extractor.extract_from_rgb(target_rgb[:, ::-1, :].copy())
        if feats.arcface_embedding is None or feats.geom_descriptor is None or feats.landmarks_3d is None:
            raise RuntimeError("Failed to detect face/landmarks in target image")

        arc = _l2_norm(feats.arcface_embedding.astype(np.float32))
        if feats_flip.arcface_embedding is not None:
            arc = _l2_norm(arc + _l2_norm(feats_flip.arcface_embedding.astype(np.float32)))
        self.target_arcface = arc

        ratios = feats.geom_descriptor[-18:].astype(np.float32)
        if feats_flip.geom_descriptor is not None:
            ratios = 0.5 * (ratios + feats_flip.geom_descriptor[-18:].astype(np.float32))
        self.target_ratios = ratios

        self.appearance: FaceAppearance = extract_face_appearance(target_rgb, feats.landmarks_3d)
        self.target_gta_l = _target_gta_lightness(self.appearance)
        self.gta_appearance: Optional[dict[str, Any]] = (
            map_appearance_to_gta(self.appearance, gender=gender) if use_appearance else None
        )

        # Load game-domain ratio std for scale-invariant frontal geometry error
        cache_path = PROJECT_ROOT / "models" / "cache" / f"gta_{gender}_features.npz"
        if cache_path.exists():
            npz = np.load(cache_path, allow_pickle=True)
            game_ratios = npz["geom_descriptors"][:, -18:].astype(np.float32)
            r_std = np.maximum(game_ratios.std(axis=0), 1e-3).copy()
            if not ("geom_isotropic" in npz.files and bool(npz["geom_isotropic"])):
                for v_idx in _VERTICAL_RATIO_INDICES:
                    r_std[v_idx] *= _LEGACY_GTA_STUDIO_H_OVER_W
            self.ratio_std = r_std
        else:
            self.ratio_std = np.ones(18, dtype=np.float32) * 0.05

    def score_image(self, image_path: Path, face_features: list[float]) -> dict[str, float]:
        rgb = load_image_rgb(image_path)
        feats = self.extractor.extract_from_rgb(rgb)
        if feats.arcface_embedding is None or feats.geom_descriptor is None or feats.landmarks_3d is None:
            return {
                "score": -9.99,
                "arcface_cos": -1.0,
                "ratio_err": 10.0,
                "skin_err": 1.0,
                "render_L": 0.0,
                "valid": 0.0,
            }

        arc = _l2_norm(feats.arcface_embedding.astype(np.float32))
        arc_cos = float(np.dot(arc, self.target_arcface))

        render_ratios = feats.geom_descriptor[-18:].astype(np.float32)
        idx = list(FRONTAL_RATIO_INDICES)
        ratio_diff = np.abs(render_ratios[idx] - self.target_ratios[idx]) / self.ratio_std[idx]
        ratio_err = float(np.mean(np.clip(ratio_diff, 0.0, 5.0)))

        # Penalize accidental mid-blink frames captured by FiveM (isotropic eye_open / IOD drops sharply during blink)
        render_eye_open = 0.5 * float(render_ratios[5] + render_ratios[6])
        blink_penalty = 0.25 if render_eye_open < 0.055 else 0.0

        # Illumination-consistent cheek median Lab L directly from the studio render
        render_app = extract_face_appearance(rgb, feats.landmarks_3d)
        render_l = float(render_app.cheek_lab_median[0])
        skin_err = float((render_l - self.target_gta_l) ** 2)

        feat_arr = np.asarray(face_features, dtype=np.float32)
        feat_l2 = float(np.mean(feat_arr ** 2))

        if self.objective == "arcface":
            score = arc_cos - 1.2 * skin_err - 0.015 * feat_l2 - blink_penalty
        else:
            # Hybrid: identity + frontal geometry proportions + skin lightness + mild naturalness reg
            score = arc_cos - 0.045 * ratio_err - 1.2 * skin_err - 0.015 * feat_l2 - blink_penalty

        return {
            "score": round(score, 5),
            "arcface_cos": round(arc_cos, 5),
            "ratio_err": round(ratio_err, 5),
            "skin_err": round(skin_err, 5),
            "render_L": round(render_l, 4),
            "valid": 1.0,
        }


def _screen_all_528_parents(
    target_arcface: np.ndarray,
    target_gta_l: float,
    checkpoint_path: Path,
    gender: str,
    num_candidates: int = 20,
    use_gpu: bool = True,
) -> list[dict[str, Any]]:
    """Screen all 528 (mother, father) pairs without hard single-parent skin pruning."""
    device = torch.device("cuda" if (use_gpu and torch.cuda.is_available()) else "cpu")
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    surr_path = checkpoint_path.parent / "surrogate.pt"
    par_path = PROJECT_ROOT / "models" / "cache" / f"gta_parents_{gender}_features.npz"

    surrogate = GTAForwardSurrogate(
        output_dim=int(ckpt["input_dim"]),
        hidden_dim=int(ckpt["hidden_dim"]),
    ).to(device)
    surrogate.load_state_dict(torch.load(surr_path, map_location=device, weights_only=True))
    surrogate.eval()
    for p in surrogate.parameters():
        p.requires_grad_(False)

    f_arc, f_l, m_arc, m_l = _load_parent_profiles(par_path)

    # Skin-feasible pair filter: target_L only needs to be reachable by blending (mother, father)
    # (allows a bone-structure-accurate parent of slightly different skin tone paired with a matching mate!)
    margin = 0.045
    all_pairs: list[tuple[int, int]] = []
    for mid in MOTHER_IDS:
        if mid not in m_l:
            continue
        for fid in FATHER_IDS:
            if fid not in f_l:
                continue
            lo = min(m_l[mid], f_l[fid]) - margin
            hi = max(m_l[mid], f_l[fid]) + margin
            if lo <= target_gta_l <= hi:
                all_pairs.append((mid, fid))

    if len(all_pairs) < 20:
        all_pairs = [(mid, fid) for mid in MOTHER_IDS if mid in m_l for fid in FATHER_IDS if fid in f_l]

    n = len(all_pairs)
    m_oh = F.one_hot(
        torch.tensor([MOTHER_ID_TO_IDX[m] for m, _ in all_pairs], device=device, dtype=torch.long),
        NUM_MOTHERS,
    ).float()
    f_oh = F.one_hot(
        torch.tensor([FATHER_ID_TO_IDX[f] for _, f in all_pairs], device=device, dtype=torch.long),
        NUM_FATHERS,
    ).float()
    m_l_t = torch.tensor([m_l[m] for m, _ in all_pairs], device=device, dtype=torch.float32)
    f_l_t = torch.tensor([f_l[f] for _, f in all_pairs], device=device, dtype=torch.float32)
    t_l_t = torch.full((n,), target_gta_l, device=device, dtype=torch.float32)
    t_arc = torch.from_numpy(target_arcface.astype(np.float32)).to(device).unsqueeze(0).expand(n, -1)

    shape_min, shape_max = (0.45, 0.98) if gender == "male" else (0.02, 0.55)
    raw_shape = torch.zeros(n, device=device, requires_grad=True)
    raw_skin = torch.zeros(n, device=device, requires_grad=True)
    zero_feats = torch.zeros((n, NUM_FACE_FEATURES), device=device)

    opt = torch.optim.Adam([raw_shape, raw_skin], lr=0.08)
    for _ in range(120):
        opt.zero_grad()
        shape_mix = shape_min + (shape_max - shape_min) * torch.sigmoid(raw_shape)
        skin_mix = torch.sigmoid(raw_skin)
        pred_x = surrogate(m_oh, f_oh, shape_mix, skin_mix, zero_feats)
        cos_sim = F.cosine_similarity(pred_x[:, :512], t_arc, dim=-1)
        pred_l = (1.0 - skin_mix) * m_l_t + skin_mix * f_l_t
        loss = (1.0 - cos_sim) + 2.5 * (pred_l - t_l_t) ** 2
        loss.sum().backward()
        opt.step()

    with torch.no_grad():
        shape_mix = shape_min + (shape_max - shape_min) * torch.sigmoid(raw_shape)
        skin_mix = torch.sigmoid(raw_skin)
        pred_x = surrogate(m_oh, f_oh, shape_mix, skin_mix, zero_feats)
        cos_sim = F.cosine_similarity(pred_x[:, :512], t_arc, dim=-1)
        pred_l = (1.0 - skin_mix) * m_l_t + skin_mix * f_l_t
        rank_score = (cos_sim - 2.5 * (pred_l - t_l_t) ** 2).cpu().numpy()
        shape_np = shape_mix.cpu().numpy()
        skin_np = skin_mix.cpu().numpy()

    selected: list[dict[str, Any]] = []
    seen_pairs: set[tuple[int, int]] = set()
    father_counts: dict[int, int] = {}

    # 1. Diverse Top surrogate-ranked pairs (at most 2 per father so we explore broad bone structures)
    for idx in np.argsort(-rank_score):
        mid, fid = all_pairs[int(idx)]
        if father_counts.get(fid, 0) >= 2:
            continue
        seen_pairs.add((mid, fid))
        father_counts[fid] = father_counts.get(fid, 0) + 1
        selected.append(
            {
                "mother": mid,
                "father": fid,
                "shape_mix": round(float(shape_np[idx]), 4),
                "skin_mix": round(float(skin_np[idx]), 4),
                "face_features": [0.0] * NUM_FACE_FEATURES,
                "source": "surrogate_528",
            }
        )
        if len(selected) >= max(8, num_candidates - 6):
            break

    # 2. Pure-parent direct ArcFace top fathers (guards against surrogate blind spots)
    ranked_fathers = sorted(
        [fid for fid in FATHER_IDS if fid in f_arc],
        key=lambda fid: float(np.dot(f_arc[fid], target_arcface)),
        reverse=True,
    )
    for fid in ranked_fathers:
        if len(selected) >= num_candidates:
            break
        # Pick the mother whose skin lightness best complements fid to hit target_gta_l
        best_mid = min(
            [mid for mid in MOTHER_IDS if mid in m_l],
            key=lambda mid: abs(m_l[mid] - target_gta_l),
        )
        if (best_mid, fid) in seen_pairs:
            continue
        denom = f_l[fid] - m_l[best_mid]
        if abs(denom) > 1e-4:
            init_skin = float(np.clip((target_gta_l - m_l[best_mid]) / denom, 0.05, 0.95))
        else:
            init_skin = 0.5
        seen_pairs.add((best_mid, fid))
        selected.append(
            {
                "mother": best_mid,
                "father": fid,
                "shape_mix": 0.80 if gender == "male" else 0.20,
                "skin_mix": round(init_skin, 4),
                "face_features": [0.0] * NUM_FACE_FEATURES,
                "source": "pure_parent_arc",
            }
        )

    return selected[:num_candidates]


def _make_render_item(
    item_id: str,
    gender: str,
    mother: int,
    father: int,
    shape_mix: float,
    skin_mix: float,
    face_features: list[float],
    appearance: Optional[dict[str, Any]],
) -> dict[str, Any]:
    item: dict[str, Any] = {
        "id": item_id,
        "gender": gender,
        "mother": int(mother),
        "father": int(father),
        "shape_mix": round(float(shape_mix), 4),
        "skin_mix": round(float(skin_mix), 4),
        "face_features": [round(float(v), 4) for v in face_features],
    }
    if appearance is not None:
        item["appearance"] = appearance
    return item


def _vec_to_params(vec: np.ndarray, gender: str) -> tuple[float, float, list[float]]:
    shape_min, shape_max = (0.35, 1.0) if gender == "male" else (0.0, 0.65)
    shape_mix = float(np.clip(vec[0], shape_min, shape_max))
    skin_mix = float(np.clip(vec[1], 0.0, 1.0))
    feats = [0.0] * NUM_FACE_FEATURES
    for k, feat_idx in enumerate(ACTIVE_FEATURE_INDICES):
        feats[feat_idx] = float(np.clip(vec[2 + k], -0.95, 0.95))
    return shape_mix, skin_mix, feats


def _params_to_vec(shape_mix: float, skin_mix: float, face_features: list[float]) -> np.ndarray:
    vec = np.zeros(2 + len(ACTIVE_FEATURE_INDICES), dtype=np.float32)
    vec[0] = float(shape_mix)
    vec[1] = float(skin_mix)
    for k, feat_idx in enumerate(ACTIVE_FEATURE_INDICES):
        vec[2 + k] = float(face_features[feat_idx])
    return vec


def _make_comparison_strip(panels: list[tuple[str, Path]], out_path: Path) -> None:
    """Create a labeled side-by-side comparison PNG."""
    target_h = 440
    rendered_panels = []
    for title, img_path in panels:
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        h, w = bgr.shape[:2]
        # Center-crop wide 768x480 FiveM renders to 1:1 face framing for fair side-by-side comparison
        if w > h * 1.15:
            x0 = (w - h) // 2
            bgr = bgr[:, x0 : x0 + h]
            h, w = bgr.shape[:2]
        new_w = max(120, int(round(w * (target_h / h))))
        resized = cv2.resize(bgr, (new_w, target_h), interpolation=cv2.INTER_AREA)

        canvas = np.full((target_h + 64, new_w, 3), 24, dtype=np.uint8)
        canvas[64:, :] = resized
        lines = title.split("\n")
        for li, line in enumerate(lines[:2]):
            cv2.putText(
                canvas,
                line,
                (10, 24 + li * 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (235, 235, 235),
                1,
                cv2.LINE_AA,
            )
        rendered_panels.append(canvas)

    if not rendered_panels:
        return
    strip = np.concatenate(rendered_panels, axis=1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), strip)


def main() -> int:
    parser = argparse.ArgumentParser(description="Probe true GTA V likeness ceiling via FiveM black-box optimization.")
    parser.add_argument("--image", type=Path, required=True, help="Target portrait photo")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT / "models" / "gta_v2_male_cycle" / "best.pt",
    )
    parser.add_argument("--gender", choices=["male", "female"], default="male")
    parser.add_argument("--objective", choices=["hybrid", "arcface"], default="hybrid")
    parser.add_argument("--bare", action="store_true", help="Disable appearance layer (bald/no-beard pure head mesh)")
    parser.add_argument("--parent-cands", type=int, default=20, help="Stage 1 real-engine parent pairs to render")
    parser.add_argument("--generations", type=int, default=12, help="Stage 2 ES generations")
    parser.add_argument("--popsize", type=int, default=12, help="Stage 2 candidates per generation")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-gpu", action="store_true")
    args = parser.parse_args()

    use_gpu = not args.no_gpu
    use_appearance = not args.bare
    rng = np.random.default_rng(args.seed)

    run_tag = f"{args.image.stem}_{int(time.time())}"
    out_dir = PROJECT_ROOT / "datasets" / "eval" / "ceiling" / args.image.stem
    out_dir.mkdir(parents=True, exist_ok=True)

    bridge = FiveMBridge()
    bridge.wait_until_ready(wait_sec=90.0)
    print(f"[Ceiling] FiveM bridge ready. Target={args.image} objective={args.objective} appearance={use_appearance}")

    target_rgb = load_image_rgb(args.image)
    extractor = FaceFeatureExtractor(use_gpu=use_gpu)
    try:
        scorer = TrueEngineScorer(
            target_rgb=target_rgb,
            extractor=extractor,
            gender=args.gender,
            objective=args.objective,
            use_appearance=use_appearance,
        )
        print(
            f"[Ceiling] Target skin_tier={scorer.appearance.skin_tone_tier} "
            f"rel_L={scorer.appearance.relative_skin_lightness:.3f} -> target_gta_L={scorer.target_gta_l:.3f}"
        )

        # ------------------------------------------------------------------
        # Stage 0: Evaluate current v3 baseline in the real FiveM engine
        # ------------------------------------------------------------------
        v3_pred = predict_photo(
            args.image,
            args.checkpoint,
            use_gpu=use_gpu,
            mode="optimize",
            with_appearance=use_appearance,
            use_flip_tta=True,
        )
        v3_item = _make_render_item(
            item_id="v3_base",
            gender=args.gender,
            mother=v3_pred["mother"],
            father=v3_pred["father"],
            shape_mix=v3_pred["shape_mix"],
            skin_mix=v3_pred["skin_mix"],
            face_features=v3_pred["face_features"],
            appearance=scorer.gta_appearance,
        )
        print("\n=== Stage 0: Rendering v3 Baseline in FiveM ===")
        s0_paths = bridge.render_batch([v3_item], args.gender, f"{run_tag}_s0")
        v3_img = s0_paths["v3_base"]
        v3_metrics = scorer.score_image(v3_img, v3_pred["face_features"])
        print(
            f"[v3 Baseline] mother={v3_pred['mother']} father={v3_pred['father']} "
            f"shape={v3_pred['shape_mix']:.2f} skin={v3_pred['skin_mix']:.2f} | "
            f"TRUE score={v3_metrics['score']:.4f} arc_cos={v3_metrics['arcface_cos']:.4f} "
            f"ratio_err={v3_metrics['ratio_err']:.3f} L={v3_metrics['render_L']:.3f} "
            f"(surrogate_cos was {v3_pred.get('surrogate_arcface_cos')})"
        )

        # ------------------------------------------------------------------
        # Stage 1: Real-Engine Parent Pair Tournament (all 528 -> Top N -> Real Render)
        # ------------------------------------------------------------------
        print(f"\n=== Stage 1: Screening 528 pairs -> Real-Engine Rendering Top-{args.parent_cands} ===")
        parent_cands = _screen_all_528_parents(
            target_arcface=scorer.target_arcface,
            target_gta_l=scorer.target_gta_l,
            checkpoint_path=args.checkpoint,
            gender=args.gender,
            num_candidates=args.parent_cands,
            use_gpu=use_gpu,
        )
        # Always include v3 baseline's parent pair (with zero features) for fair comparison
        if not any(c["mother"] == v3_pred["mother"] and c["father"] == v3_pred["father"] for c in parent_cands):
            parent_cands.append(
                {
                    "mother": v3_pred["mother"],
                    "father": v3_pred["father"],
                    "shape_mix": v3_pred["shape_mix"],
                    "skin_mix": v3_pred["skin_mix"],
                    "face_features": [0.0] * NUM_FACE_FEATURES,
                    "source": "v3_pair",
                }
            )

        s1_items = [
            _make_render_item(
                item_id=f"p_{i:02d}",
                gender=args.gender,
                mother=c["mother"],
                father=c["father"],
                shape_mix=c["shape_mix"],
                skin_mix=c["skin_mix"],
                face_features=c["face_features"],
                appearance=scorer.gta_appearance,
            )
            for i, c in enumerate(parent_cands)
        ]
        s1_paths = bridge.render_batch(s1_items, args.gender, f"{run_tag}_s1")

        s1_results = []
        for i, c in enumerate(parent_cands):
            iid = f"p_{i:02d}"
            img_p = s1_paths.get(iid)
            if img_p is None:
                continue
            m = scorer.score_image(img_p, c["face_features"])
            s1_results.append({**c, **m, "image_path": str(img_p)})

        s1_results.sort(key=lambda r: r["score"], reverse=True)
        print("Top-8 Parent Pairs in REAL FiveM Engine:")
        for rank, r in enumerate(s1_results[:8], 1):
            print(
                f"  #{rank}: M={r['mother']:2d} F={r['father']:2d} shape={r['shape_mix']:.2f} "
                f"skin={r['skin_mix']:.2f} ({r['source']:15s}) -> "
                f"score={r['score']:.4f} arc_cos={r['arcface_cos']:.4f} ratio_err={r['ratio_err']:.3f} L={r['render_L']:.3f}"
            )

        best_s1 = s1_results[0]
        best_mid = int(best_s1["mother"])
        best_fid = int(best_s1["father"])

        # ------------------------------------------------------------------
        # Stage 2: Real-Engine Black-Box Optimization (Elitist Diagonal ES / CEM)
        # ------------------------------------------------------------------
        print(
            f"\n=== Stage 2: Real-Engine ES on M={best_mid}, F={best_fid} "
            f"({args.generations} gens x {args.popsize} = {args.generations * args.popsize} renders) ==="
        )
        dim = 2 + len(ACTIVE_FEATURE_INDICES)
        mean = _params_to_vec(best_s1["shape_mix"], best_s1["skin_mix"], best_s1["face_features"])
        # Initial exploration std: tighter on mixes, broad on the 13 frontal features
        std = np.full(dim, 0.38, dtype=np.float32)
        std[0] = 0.14  # shape_mix
        std[1] = 0.16  # skin_mix

        global_best = {
            "mother": best_mid,
            "father": best_fid,
            "shape_mix": best_s1["shape_mix"],
            "skin_mix": best_s1["skin_mix"],
            "face_features": list(best_s1["face_features"]),
            "metrics": {k: best_s1[k] for k in ("score", "arcface_cos", "ratio_err", "skin_err", "render_L")},
            "image_path": best_s1["image_path"],
            "gen": 0,
        }
        history = []
        n_elite = max(3, args.popsize // 3)

        for gen in range(1, args.generations + 1):
            # Antithetic sampling + current mean in slot 0 for stability
            cand_vecs: list[np.ndarray] = [mean.copy()]
            while len(cand_vecs) < args.popsize:
                eps = rng.standard_normal(dim).astype(np.float32)
                cand_vecs.append(mean + std * eps)
                if len(cand_vecs) < args.popsize:
                    cand_vecs.append(mean - std * eps)

            gen_items = []
            gen_decoded = []
            for j, v in enumerate(cand_vecs):
                sm, sk, ff = _vec_to_params(v, args.gender)
                gen_decoded.append((_params_to_vec(sm, sk, ff), sm, sk, ff))
                gen_items.append(
                    _make_render_item(
                        item_id=f"g{gen:02d}_{j:02d}",
                        gender=args.gender,
                        mother=best_mid,
                        father=best_fid,
                        shape_mix=sm,
                        skin_mix=sk,
                        face_features=ff,
                        appearance=scorer.gta_appearance,
                    )
                )

            gen_paths = bridge.render_batch(gen_items, args.gender, f"{run_tag}_g{gen:02d}")

            scored = []
            for j, (clamped_v, sm, sk, ff) in enumerate(gen_decoded):
                iid = f"g{gen:02d}_{j:02d}"
                img_p = gen_paths.get(iid)
                if img_p is None:
                    continue
                m = scorer.score_image(img_p, ff)
                scored.append((m["score"], clamped_v, sm, sk, ff, m, img_p))

            scored.sort(key=lambda t: t[0], reverse=True)
            if not scored:
                print(f"  [Gen {gen:02d}] WARNING: no valid renders.")
                continue

            top_score, _, top_sm, top_sk, top_ff, top_m, top_img = scored[0]
            if top_score > global_best["metrics"]["score"]:
                global_best = {
                    "mother": best_mid,
                    "father": best_fid,
                    "shape_mix": round(top_sm, 4),
                    "skin_mix": round(top_sk, 4),
                    "face_features": [round(float(x), 4) for x in top_ff],
                    "metrics": {k: top_m[k] for k in ("score", "arcface_cos", "ratio_err", "skin_err", "render_L")},
                    "image_path": str(top_img),
                    "gen": gen,
                }

            # Weighted CEM update over elite set (smoothly anneal std)
            elites = np.stack([t[1] for t in scored[:n_elite]], axis=0)
            weights = np.log(n_elite + 0.5) - np.log(np.arange(1, n_elite + 1, dtype=np.float32))
            weights = weights / weights.sum()
            new_mean = np.sum(elites * weights[:, None], axis=0)
            elite_std = np.sqrt(np.sum(weights[:, None] * ((elites - new_mean[None, :]) ** 2), axis=0))

            mean = 0.35 * mean + 0.65 * new_mean
            std = np.clip(0.55 * (std * 0.90) + 0.45 * elite_std, 0.03, 0.45)

            history.append(
                {
                    "gen": gen,
                    "gen_best_score": top_score,
                    "gen_best_arc_cos": top_m["arcface_cos"],
                    "gen_best_ratio_err": top_m["ratio_err"],
                    "global_best_score": global_best["metrics"]["score"],
                    "global_best_arc_cos": global_best["metrics"]["arcface_cos"],
                }
            )
            print(
                f"  [Gen {gen:02d}/{args.generations}] gen_best={top_score:.4f} (arc={top_m['arcface_cos']:.4f}, "
                f"ratio={top_m['ratio_err']:.3f}) | GLOBAL={global_best['metrics']['score']:.4f} "
                f"(arc={global_best['metrics']['arcface_cos']:.4f}, best@g{global_best['gen']})"
            )

        # ------------------------------------------------------------------
        # Save outputs, comparison strip & apply JSON
        # ------------------------------------------------------------------
        best_payload = {
            "gender": args.gender,
            "mother": global_best["mother"],
            "father": global_best["father"],
            "shape_mix": global_best["shape_mix"],
            "skin_mix": global_best["skin_mix"],
            "face_features": global_best["face_features"],
            "mode": f"true_engine_ceiling_{args.objective}",
        }
        if scorer.gta_appearance is not None:
            best_payload["appearance"] = scorer.gta_appearance

        best_json_path = out_dir / "best_params.json"
        _write_json_atomic(best_json_path, best_payload)
        fivem_apply_path = DEFAULT_FIVEM_OUTPUT_DIR / "ceiling_best.json"
        _write_json_atomic(fivem_apply_path, best_payload)

        strip_path = out_dir / "comparison.png"
        _make_comparison_strip(
            [
                (f"Target: {args.image.name}\n(Real Photo)", args.image),
                (
                    f"v3 Baseline (M={v3_pred['mother']} F={v3_pred['father']})\n"
                    f"arc={v3_metrics['arcface_cos']:.3f} rat={v3_metrics['ratio_err']:.2f}",
                    v3_img,
                ),
                (
                    f"S1 Best Parent (M={best_mid} F={best_fid})\n"
                    f"arc={best_s1['arcface_cos']:.3f} rat={best_s1['ratio_err']:.2f}",
                    Path(best_s1["image_path"]),
                ),
                (
                    f"S2 Ceiling g{global_best['gen']} (M={best_mid} F={best_fid})\n"
                    f"arc={global_best['metrics']['arcface_cos']:.3f} rat={global_best['metrics']['ratio_err']:.2f}",
                    Path(global_best["image_path"]),
                ),
            ],
            strip_path,
        )

        report = {
            "target_image": str(args.image),
            "objective": args.objective,
            "use_appearance": use_appearance,
            "v3_baseline": {"params": v3_pred, "true_metrics": v3_metrics, "image_path": str(v3_img)},
            "stage1_top5": s1_results[:5],
            "stage2_best": global_best,
            "history": history,
            "comparison_strip": str(strip_path),
        }
        report_path = out_dir / "report.json"
        _write_json_atomic(report_path, report)

        print("\n=== Ceiling Probe Summary ===")
        print(
            f"  v3 Baseline : M={v3_pred['mother']:2d} F={v3_pred['father']:2d} | "
            f"TRUE arc_cos={v3_metrics['arcface_cos']:.4f} | ratio_err={v3_metrics['ratio_err']:.3f} | "
            f"score={v3_metrics['score']:.4f}"
        )
        print(
            f"  Stage 1 Best: M={best_mid:2d} F={best_fid:2d} | "
            f"TRUE arc_cos={best_s1['arcface_cos']:.4f} | ratio_err={best_s1['ratio_err']:.3f} | "
            f"score={best_s1['score']:.4f}"
        )
        print(
            f"  Stage 2 Best: M={best_mid:2d} F={best_fid:2d} | "
            f"TRUE arc_cos={global_best['metrics']['arcface_cos']:.4f} | "
            f"ratio_err={global_best['metrics']['ratio_err']:.3f} | "
            f"score={global_best['metrics']['score']:.4f}"
        )
        print(f"\nComparison image : {strip_path}")
        print(f"Report JSON      : {report_path}")
        print(f"FiveM preview    : press F8 -> ff_apply ceiling_best.json")
        return 0
    finally:
        extractor.close()


if __name__ == "__main__":
    sys.exit(main())
