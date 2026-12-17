"""Forward Surrogate Optimization for real-photo -> GTA face parameters.

Supports two surrogate backends:
  - Route A (preferred, v4): Cross-domain `GTACrossDomainSurrogate` optimizing
    all skin-feasible pairs among all 528 (mother, father) combinations in a
    single GPU batch using:
      1. Centered OpenCLIP tight-face-crop cosine similarity (cross-domain
         ethnicity, age, and global facial structure — immune to Real->GTA
         texture collapse that breaks standalone ArcFace on East Asian faces).
      2. Frontal MediaPipe canonical geometric ratios (eye/brow/nose/lip/jaw
         proportions).
      3. Illumination-robust cheek skin lightness alignment (paired blending:
         only requires target_L to lie within [min(m_L, f_L), max(m_L, f_L)]).
      4. Mild ArcFace auxiliary signal + naturalness regularization.
  - Legacy fallback (v3): ArcFace-only `GTAForwardSurrogate`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from adapters.gta.config import (
    FATHER_ID_TO_IDX,
    FATHER_IDS,
    MOTHER_ID_TO_IDX,
    MOTHER_IDS,
    NUM_FACE_FEATURES,
    NUM_FATHERS,
    NUM_MOTHERS,
)
from adapters.gta.model import GTAForwardSurrogate
from adapters.gta.train_clip_surrogate import GTACrossDomainSurrogate
from core.appearance import FaceAppearance

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# Front-view weak/noisy GTA features (Z-depth + asymmetric nose twist + chin hole + neck)
_WEAK_FEATURE_INDICES = (2, 3, 5, 7, 16, 18, 19)

# Frontal-reliable subset of the 18 MediaPipe canonical ratios (excludes Z protrusion=2 & hairline-sensitive total_h=17)
_FRONTAL_RATIO_MASK = [1.0] * 18
_FRONTAL_RATIO_MASK[2] = 0.0
_FRONTAL_RATIO_MASK[17] = 0.0

# Indices among the 18 MediaPipe canonical ratios that measure vertical (Y-axis) distances.
# Legacy 768x480 GTA studio caches extracted ratios in raw [0,1] coords before isotropic
# (H/W) aspect-ratio correction; multiplying vertical stats by 480/768=0.625 converts
# legacy checkpoint stats to exact isotropic space while leaving z-scores invariant.
_VERTICAL_RATIO_INDICES = (1, 5, 6, 8, 9, 11, 12, 13, 16, 17)
_LEGACY_GTA_STUDIO_H_OVER_W = 480.0 / 768.0


def _load_isotropic_ratio_stats(ckpt: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return `(ratio_mean, ratio_std)` in aspect-ratio-invariant isotropic space."""
    ratio_mean = ckpt["ratio_mean"].astype(np.float32).copy()
    ratio_std = np.maximum(ckpt["ratio_std"].astype(np.float32), 1e-4).copy()
    if not bool(ckpt.get("ratios_isotropic", False)):
        for idx in _VERTICAL_RATIO_INDICES:
            ratio_mean[idx] *= _LEGACY_GTA_STUDIO_H_OVER_W
            ratio_std[idx] *= _LEGACY_GTA_STUDIO_H_OVER_W
    return ratio_mean, ratio_std

# Skin lightness bounds [min_L, max_L] in GTA studio Lab space for legacy v3 fallback
_TIER_PARENT_L_RANGE: dict[str, tuple[float, float]] = {
    "very_fair": (0.56, 0.75),
    "fair": (0.54, 0.75),
    "medium": (0.48, 0.70),
    "tan": (0.45, 0.62),
    "dark": (0.35, 0.52),
}


def _l2_norm(v: np.ndarray, axis: int = -1) -> np.ndarray:
    n = np.linalg.norm(v, axis=axis, keepdims=True)
    return v / np.maximum(n, 1e-8)


def _target_gta_lightness(appearance: FaceAppearance) -> float:
    """Map illumination-normalized relative skin lightness [0.50..0.96] -> GTA studio L [0.40..0.65]."""
    rel = float(appearance.relative_skin_lightness)
    t = np.clip((rel - 0.50) / (0.96 - 0.50), 0.0, 1.0)
    return float(0.40 + t * (0.65 - 0.40))


def _load_parent_profiles(
    parents_npz_path: Path,
) -> tuple[dict[int, np.ndarray], dict[int, float], dict[int, np.ndarray], dict[int, float]]:
    """Return (father_arc, father_L, mother_arc, mother_L) dicts keyed by GTA parent ID."""
    npz = np.load(parents_npz_path, allow_pickle=True)
    ids = [str(s) for s in npz["sample_ids"]]
    arcs = _l2_norm(npz["arcface_embeddings"].astype(np.float32))
    skins = npz["skin_descriptors"].astype(np.float32)

    f_arc: dict[int, np.ndarray] = {}
    f_l: dict[int, float] = {}
    m_arc: dict[int, np.ndarray] = {}
    m_l: dict[int, float] = {}

    for sid, arc, sk in zip(ids, arcs, skins):
        global_l = float(sk[15])
        if sid.startswith("father_"):
            fid = int(sid.split("_")[1])
            f_arc[fid] = arc
            f_l[fid] = global_l
        elif sid.startswith("mother_"):
            mid = int(sid.split("_")[1])
            m_arc[mid] = arc
            m_l[mid] = global_l

    return f_arc, f_l, m_arc, m_l


def _optimize_cross_domain_v4(
    target_arcface: np.ndarray,
    target_clip: np.ndarray,
    target_ratios: Optional[np.ndarray],
    appearance: FaceAppearance,
    clip_surrogate_path: Path,
    par_path: Path,
    gender: str,
    device: torch.device,
    steps: int = 240,
) -> dict:
    """Route A optimizer: batched search across all skin-feasible pairs among all 528 parents."""
    ckpt = torch.load(clip_surrogate_path, map_location="cpu", weights_only=False)
    model = GTACrossDomainSurrogate(hidden_dim=int(ckpt.get("hidden_dim", 512)), dropout=0.0).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    _, f_l, _, m_l = _load_parent_profiles(par_path)
    target_l = _target_gta_lightness(appearance)

    # All skin-feasible (mother, father) pairs from the full 22 x 24 = 528 space
    margin = 0.045
    cand_pairs: list[tuple[int, int]] = []
    for mid in MOTHER_IDS:
        if mid not in m_l:
            continue
        for fid in FATHER_IDS:
            if fid not in f_l:
                continue
            lo = min(m_l[mid], f_l[fid]) - margin
            hi = max(m_l[mid], f_l[fid]) + margin
            if lo <= target_l <= hi:
                cand_pairs.append((mid, fid))

    if len(cand_pairs) < 20:
        cand_pairs = [(mid, fid) for mid in MOTHER_IDS if mid in m_l for fid in FATHER_IDS if fid in f_l]

    n_cand = len(cand_pairs)
    m_oh = F.one_hot(
        torch.tensor([MOTHER_ID_TO_IDX[m] for m, _ in cand_pairs], device=device, dtype=torch.long),
        NUM_MOTHERS,
    ).float()
    f_oh = F.one_hot(
        torch.tensor([FATHER_ID_TO_IDX[f] for _, f in cand_pairs], device=device, dtype=torch.long),
        NUM_FATHERS,
    ).float()
    m_l_t = torch.tensor([m_l[m] for m, _ in cand_pairs], device=device, dtype=torch.float32)
    f_l_t = torch.tensor([f_l[f] for _, f in cand_pairs], device=device, dtype=torch.float32)
    target_l_t = torch.full((n_cand,), target_l, device=device, dtype=torch.float32)

    # Target CLIP embedding (normalized) & ArcFace
    t_clip = torch.from_numpy(_l2_norm(target_clip.astype(np.float32))).to(device).unsqueeze(0).expand(n_cand, -1)
    t_arc = torch.from_numpy(_l2_norm(target_arcface.astype(np.float32))).to(device).unsqueeze(0).expand(n_cand, -1)

    ratio_mean, ratio_std = _load_isotropic_ratio_stats(ckpt)
    ratio_mask = torch.tensor(_FRONTAL_RATIO_MASK, device=device, dtype=torch.float32).unsqueeze(0)
    if target_ratios is not None:
        # Clamp extreme real-vs-GTA skull outliers to [-2.2, 2.2] std so ratios guide shape without distorting
        tr_norm = np.clip((target_ratios.astype(np.float32) - ratio_mean) / ratio_std, -2.2, 2.2)
        t_rat = torch.from_numpy(tr_norm).to(device).unsqueeze(0).expand(n_cand, -1)
    else:
        t_rat = None

    if gender == "male":
        shape_min, shape_max = 0.45, 0.96
    else:
        shape_min, shape_max = 0.04, 0.55

    feat_max = torch.full((1, NUM_FACE_FEATURES), 0.58, device=device, dtype=torch.float32)
    for w_idx in _WEAK_FEATURE_INDICES:
        feat_max[0, w_idx] = 0.12
    feat_max[0, 5] = 0.06  # nose_bone_twist

    reg_weights = torch.full((1, NUM_FACE_FEATURES), 0.35, device=device, dtype=torch.float32)
    for w_idx in _WEAK_FEATURE_INDICES:
        reg_weights[0, w_idx] = 1.20

    raw_shape = torch.zeros(n_cand, device=device, requires_grad=True)
    raw_skin = torch.zeros(n_cand, device=device, requires_grad=True)
    raw_feats = torch.zeros((n_cand, NUM_FACE_FEATURES), device=device, requires_grad=True)

    opt = torch.optim.Adam([raw_shape, raw_skin, raw_feats], lr=0.04)

    for _ in range(steps):
        opt.zero_grad()
        shape_mix = shape_min + (shape_max - shape_min) * torch.sigmoid(raw_shape)
        skin_mix = 0.05 + 0.90 * torch.sigmoid(raw_skin)
        feats = feat_max * torch.tanh(raw_feats)

        out = model(m_oh, f_oh, shape_mix, skin_mix, feats)
        clip_cos = F.cosine_similarity(out["clip_centered"], t_clip, dim=-1)
        arc_cos = F.cosine_similarity(out["arcface"], t_arc, dim=-1)

        if t_rat is not None:
            rat_err = (F.smooth_l1_loss(out["ratios_norm"], t_rat, reduction="none", beta=0.5) * ratio_mask).sum(
                dim=-1
            ) / ratio_mask.sum()
        else:
            rat_err = torch.zeros(n_cand, device=device)

        pred_l = (1.0 - skin_mix) * m_l_t + skin_mix * f_l_t
        skin_loss = 3.0 * (pred_l - target_l_t) ** 2
        mix_coh = 0.35 * (skin_mix - shape_mix) ** 2
        feat_reg = (reg_weights * (feats ** 2)).mean(dim=-1)

        # Primary cross-domain objective: Centered CLIP + frontal geometry ratios + mild ArcFace + skin
        loss = (1.0 - clip_cos) * 1.8 + 0.30 * rat_err + 0.25 * (1.0 - arc_cos) + skin_loss + mix_coh + feat_reg
        loss.sum().backward()
        opt.step()

    with torch.no_grad():
        shape_mix = shape_min + (shape_max - shape_min) * torch.sigmoid(raw_shape)
        skin_mix = 0.05 + 0.90 * torch.sigmoid(raw_skin)
        feats = feat_max * torch.tanh(raw_feats)

        out = model(m_oh, f_oh, shape_mix, skin_mix, feats)
        clip_cos = F.cosine_similarity(out["clip_centered"], t_clip, dim=-1)
        arc_cos = F.cosine_similarity(out["arcface"], t_arc, dim=-1)
        if t_rat is not None:
            rat_err = (F.smooth_l1_loss(out["ratios_norm"], t_rat, reduction="none", beta=0.5) * ratio_mask).sum(
                dim=-1
            ) / ratio_mask.sum()
        else:
            rat_err = torch.zeros(n_cand, device=device)
        pred_l = (1.0 - skin_mix) * m_l_t + skin_mix * f_l_t
        skin_loss = 3.0 * (pred_l - target_l_t) ** 2
        mix_coh = 0.35 * (skin_mix - shape_mix) ** 2
        feat_reg = (reg_weights * (feats ** 2)).mean(dim=-1)

        total_score = 1.8 * clip_cos + 0.25 * arc_cos - 0.30 * rat_err - skin_loss - mix_coh - feat_reg
        best_i = int(torch.argmax(total_score).item())
        best_mid, best_fid = cand_pairs[best_i]

    return {
        "gender": gender,
        "mother": best_mid,
        "father": best_fid,
        "shape_mix": round(float(shape_mix[best_i].item()), 4),
        "skin_mix": round(float(skin_mix[best_i].item()), 4),
        "face_features": [round(float(v), 4) for v in feats[best_i].cpu().tolist()],
        "surrogate_clip_cos": round(float(clip_cos[best_i].item()), 4),
        "surrogate_arcface_cos": round(float(arc_cos[best_i].item()), 4),
        "surrogate_ratio_err": round(float(rat_err[best_i].item()), 4),
        "target_gta_L": round(target_l, 4),
        "predicted_gta_L": round(float(pred_l[best_i].item()), 4),
        "searched_parent_pairs": n_cand,
        "mode": "surrogate_opt_v4_clip",
    }


def optimize_gta_face(
    target_arcface: np.ndarray,
    appearance: FaceAppearance,
    checkpoint_path: Path | str,
    surrogate_path: Optional[Path | str] = None,
    parents_cache_path: Optional[Path | str] = None,
    samples_cache_path: Optional[Path | str] = None,
    raw_dir: Optional[Path | str] = None,
    use_gpu: bool = True,
    steps: int = 300,
    top_k_parents: int = 4,
    target_clip: Optional[np.ndarray] = None,
    target_ratios: Optional[np.ndarray] = None,
    clip_surrogate_path: Optional[Path | str] = None,
) -> dict:
    """Find optimal GTA HeadBlend + 20 FaceFeatures via Forward Surrogate optimization."""
    device = torch.device("cuda" if (use_gpu and torch.cuda.is_available()) else "cpu")
    ckpt_path = Path(checkpoint_path)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    gender = str(ckpt.get("gender", "male"))

    par_path = Path(parents_cache_path) if parents_cache_path else (
        PROJECT_ROOT / "models" / "cache" / f"gta_parents_{gender}_features.npz"
    )
    if not par_path.exists():
        raise FileNotFoundError(f"Pure-parent feature cache not found at '{par_path}'")

    # Prefer Route A cross-domain CLIP + Geometry surrogate when available
    v4_path = (
        Path(clip_surrogate_path)
        if clip_surrogate_path is not None
        else (PROJECT_ROOT / "models" / f"gta_v4_{gender}_clip_surrogate.pt")
    )
    if target_clip is not None and v4_path.exists():
        return _optimize_cross_domain_v4(
            target_arcface=target_arcface,
            target_clip=target_clip,
            target_ratios=target_ratios,
            appearance=appearance,
            clip_surrogate_path=v4_path,
            par_path=par_path,
            gender=gender,
            device=device,
            steps=min(steps, 240),
        )

    # Legacy v3 fallback (ArcFace-only surrogate)
    surr_path = Path(surrogate_path) if surrogate_path else (ckpt_path.parent / "surrogate.pt")
    if not surr_path.exists():
        raise FileNotFoundError(f"Forward surrogate weights not found at '{surr_path}'")

    surrogate = GTAForwardSurrogate(
        output_dim=int(ckpt["input_dim"]),
        hidden_dim=int(ckpt["hidden_dim"]),
    ).to(device)
    surrogate.load_state_dict(torch.load(surr_path, map_location=device, weights_only=True))
    surrogate.eval()
    for p in surrogate.parameters():
        p.requires_grad_(False)

    f_arc, f_l, m_arc, m_l = _load_parent_profiles(par_path)
    arc_target = _l2_norm(target_arcface.astype(np.float32))
    target_l = _target_gta_lightness(appearance)
    lo_l, hi_l = _TIER_PARENT_L_RANGE.get(appearance.skin_tone_tier, (0.45, 0.72))

    eligible_fathers = [fid for fid in FATHER_IDS if fid in f_l and lo_l <= f_l[fid] <= hi_l]
    eligible_mothers = [mid for mid in MOTHER_IDS if mid in m_l and lo_l <= m_l[mid] <= hi_l]
    if not eligible_fathers:
        eligible_fathers = [fid for fid in FATHER_IDS if fid in f_l]
    if not eligible_mothers:
        eligible_mothers = [mid for mid in MOTHER_IDS if mid in m_l]

    eligible_fathers.sort(key=lambda fid: float(f_arc[fid] @ arc_target), reverse=True)
    eligible_mothers.sort(key=lambda mid: float(m_arc[mid] @ arc_target), reverse=True)

    cand_pairs: list[tuple[int, int]] = []
    for fid in eligible_fathers[:top_k_parents]:
        for mid in eligible_mothers[:top_k_parents]:
            cand_pairs.append((mid, fid))

    samp_path = Path(samples_cache_path) if samples_cache_path else (
        PROJECT_ROOT / "models" / "cache" / f"gta_{gender}_features.npz"
    )
    raw_path = Path(raw_dir) if raw_dir else (PROJECT_ROOT / "datasets" / "gta" / "raw" / gender)
    if samp_path.exists() and raw_path.exists():
        samp_npz = np.load(samp_path, allow_pickle=True)
        s_ids = [str(s) for s in samp_npz["sample_ids"]]
        s_arc = _l2_norm(samp_npz["arcface_embeddings"].astype(np.float32))
        s_sims = s_arc @ arc_target
        added = 0
        for idx in np.argsort(-s_sims)[:80]:
            jp = raw_path / f"{s_ids[idx]}.json"
            if not jp.exists():
                continue
            meta = json.loads(jp.read_text(encoding="utf-8"))
            mid, fid = int(meta["mother"]), int(meta["father"])
            if mid in eligible_mothers and fid in eligible_fathers:
                if (mid, fid) not in cand_pairs:
                    cand_pairs.append((mid, fid))
                    added += 1
                    if added >= 4:
                        break

    n_cand = len(cand_pairs)
    m_indices = torch.tensor([MOTHER_ID_TO_IDX[m] for m, _ in cand_pairs], device=device, dtype=torch.long)
    f_indices = torch.tensor([FATHER_ID_TO_IDX[f] for _, f in cand_pairs], device=device, dtype=torch.long)
    m_oh = F.one_hot(m_indices, NUM_MOTHERS).float()
    f_oh = F.one_hot(f_indices, NUM_FATHERS).float()

    m_l_t = torch.tensor([m_l[m] for m, _ in cand_pairs], device=device, dtype=torch.float32)
    f_l_t = torch.tensor([f_l[f] for _, f in cand_pairs], device=device, dtype=torch.float32)
    target_l_t = torch.full((n_cand,), target_l, device=device, dtype=torch.float32)

    t_arc = torch.from_numpy(arc_target).to(device).unsqueeze(0).expand(n_cand, -1)

    if gender == "male":
        shape_min, shape_max = 0.45, 0.95
    else:
        shape_min, shape_max = 0.05, 0.55

    feat_max = torch.full((1, NUM_FACE_FEATURES), 0.72, device=device, dtype=torch.float32)
    for w_idx in _WEAK_FEATURE_INDICES:
        feat_max[0, w_idx] = 0.30
    feat_max[0, 5] = 0.12

    reg_weights = torch.full((1, NUM_FACE_FEATURES), 0.06, device=device, dtype=torch.float32)
    for w_idx in _WEAK_FEATURE_INDICES:
        reg_weights[0, w_idx] = 0.40

    raw_shape = torch.zeros(n_cand, device=device, requires_grad=True)
    raw_skin = torch.zeros(n_cand, device=device, requires_grad=True)
    raw_feats = torch.zeros((n_cand, NUM_FACE_FEATURES), device=device, requires_grad=True)

    opt = torch.optim.Adam([raw_shape, raw_skin, raw_feats], lr=0.05)

    for _ in range(steps):
        opt.zero_grad()
        shape_mix = shape_min + (shape_max - shape_min) * torch.sigmoid(raw_shape)
        skin_mix = 0.10 + 0.80 * torch.sigmoid(raw_skin)
        feats = feat_max * torch.tanh(raw_feats)

        pred_x = surrogate(m_oh, f_oh, shape_mix, skin_mix, feats)
        pred_arc = pred_x[:, :512]
        cos_sim = F.cosine_similarity(pred_arc, t_arc, dim=-1)

        pred_l = (1.0 - skin_mix) * m_l_t + skin_mix * f_l_t
        skin_loss = 2.0 * (pred_l - target_l_t) ** 2
        feat_reg = (reg_weights * (feats ** 2)).mean(dim=-1)

        per_cand_loss = (1.0 - cos_sim) + skin_loss + feat_reg
        per_cand_loss.sum().backward()
        opt.step()

    with torch.no_grad():
        shape_mix = shape_min + (shape_max - shape_min) * torch.sigmoid(raw_shape)
        skin_mix = 0.10 + 0.80 * torch.sigmoid(raw_skin)
        feats = feat_max * torch.tanh(raw_feats)
        pred_x = surrogate(m_oh, f_oh, shape_mix, skin_mix, feats)
        cos_sim = F.cosine_similarity(pred_x[:, :512], t_arc, dim=-1)
        pred_l = (1.0 - skin_mix) * m_l_t + skin_mix * f_l_t
        skin_loss = 2.0 * (pred_l - target_l_t) ** 2
        feat_reg = (reg_weights * (feats ** 2)).mean(dim=-1)
        total_score = cos_sim - skin_loss - feat_reg

        best_i = int(torch.argmax(total_score).item())
        best_mid, best_fid = cand_pairs[best_i]

    return {
        "gender": gender,
        "mother": best_mid,
        "father": best_fid,
        "shape_mix": round(float(shape_mix[best_i].item()), 4),
        "skin_mix": round(float(skin_mix[best_i].item()), 4),
        "face_features": [round(float(v), 4) for v in feats[best_i].cpu().tolist()],
        "surrogate_arcface_cos": round(float(cos_sim[best_i].item()), 4),
        "target_gta_L": round(target_l, 4),
        "predicted_gta_L": round(float(pred_l[best_i].item()), 4),
        "mode": "surrogate_opt",
    }
