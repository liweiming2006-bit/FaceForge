"""NetEase Fuxi F2P Image-Level Optimizer for GTA V (Imitator + BiSeNet + Centered CLIP).

Two-stage GPU optimization on RTX 4060 8GB (~4-6 seconds per photo):
  Stage 1 (Fast 528-pair screening, ~0.2s):
    Uses the lightweight v4 MLP surrogate to screen all skin-feasible (mother, father)
    pairs and pick a diverse Top-K shortlist (default K=12, capped at max 2 per father).
  Stage 2 (Differentiable Image-Level F2P optimization, ~4s):
    Backpropagates through frozen `GTAFaceImitator (params -> 256x256)` directly into:
      1. Frozen `OpenCLIP ViT-B-16` (Centered CLIP cosine similarity — ethnicity, age, vibe)
      2. Frozen `BiSeNet Face Parsing` (occlusion-aware 9-organ Dice + L1 + semantic feature
         loss — exact eye/brow/nose/lip/jawline shapes, automatically masking glasses & hair)
      3. Skin lightness alignment + naturalness regularization on weak/extreme sliders.
"""

from __future__ import annotations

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
from adapters.gta.imitator import GTAFaceImitator
from adapters.gta.optimizer import (
    _FRONTAL_RATIO_MASK,
    _WEAK_FEATURE_INDICES,
    _l2_norm,
    _load_isotropic_ratio_stats,
    _load_parent_profiles,
    _target_gta_lightness,
)
from adapters.gta.train_clip_surrogate import GTACrossDomainSurrogate
from core.appearance import FaceAppearance
from core.clip_extractor import FaceCLIPExtractor, crop_aligned_face_tight
from core.face_parsing import ORGAN_ROI_SPECS, FaceParsingModel

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def _screen_diverse_parents(
    target_arcface: np.ndarray,
    target_clip: np.ndarray,
    target_ratios: Optional[np.ndarray],
    target_l: float,
    m_l: dict[int, float],
    f_l: dict[int, float],
    clip_surrogate_ckpt: dict,
    gender: str,
    device: torch.device,
    top_k: int = 12,
    max_per_father: int = 2,
    v4_surrogate: Optional[GTACrossDomainSurrogate] = None,
    stage1_ratio_weight: float = 0.0,
) -> list[tuple[int, int, float, float]]:
    """Fast screening across all skin-feasible pairs among 528 -> diverse Top-K (m, f, sm, sk)."""
    if v4_surrogate is not None:
        model = v4_surrogate
    else:
        model = GTACrossDomainSurrogate(
            hidden_dim=int(clip_surrogate_ckpt.get("hidden_dim", 512)), dropout=0.0
        ).to(device)
        model.load_state_dict(clip_surrogate_ckpt["state_dict"])
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)

    margin = 0.045
    cand_pairs = [
        (mid, fid)
        for mid in MOTHER_IDS
        if mid in m_l
        for fid in FATHER_IDS
        if fid in f_l and (min(m_l[mid], f_l[fid]) - margin <= target_l <= max(m_l[mid], f_l[fid]) + margin)
    ]
    if len(cand_pairs) < 20:
        cand_pairs = [(mid, fid) for mid in MOTHER_IDS if mid in m_l for fid in FATHER_IDS if fid in f_l]

    n_cand = len(cand_pairs)
    m_oh = F.one_hot(
        torch.tensor([MOTHER_ID_TO_IDX[m] for m, _ in cand_pairs], device=device), NUM_MOTHERS
    ).float()
    f_oh = F.one_hot(
        torch.tensor([FATHER_ID_TO_IDX[f] for _, f in cand_pairs], device=device), NUM_FATHERS
    ).float()
    m_l_t = torch.tensor([m_l[m] for m, _ in cand_pairs], device=device, dtype=torch.float32)
    f_l_t = torch.tensor([f_l[f] for _, f in cand_pairs], device=device, dtype=torch.float32)
    target_l_t = torch.full((n_cand,), target_l, device=device, dtype=torch.float32)

    t_clip = torch.from_numpy(_l2_norm(target_clip.astype(np.float32))).to(device).unsqueeze(0).expand(n_cand, -1)
    t_arc = torch.from_numpy(_l2_norm(target_arcface.astype(np.float32))).to(device).unsqueeze(0).expand(n_cand, -1)

    t_rat: Optional[torch.Tensor] = None
    ratio_mask: Optional[torch.Tensor] = None
    if target_ratios is not None and stage1_ratio_weight > 0.0:
        r_mean, r_std = _load_isotropic_ratio_stats(clip_surrogate_ckpt)
        tr_norm = np.clip((target_ratios.astype(np.float32) - r_mean) / r_std, -2.2, 2.2)
        t_rat = torch.from_numpy(tr_norm).to(device).unsqueeze(0).expand(n_cand, -1)
        ratio_mask = torch.tensor(_FRONTAL_RATIO_MASK, device=device, dtype=torch.float32).unsqueeze(0)

    shape_min, shape_max = (0.45, 0.96) if gender == "male" else (0.04, 0.55)
    raw_shape = torch.zeros(n_cand, device=device, requires_grad=True)
    raw_skin = torch.zeros(n_cand, device=device, requires_grad=True)
    zero_feats = torch.zeros((n_cand, NUM_FACE_FEATURES), device=device)

    opt = torch.optim.Adam([raw_shape, raw_skin], lr=0.08)
    for _ in range(60):
        opt.zero_grad()
        sm = shape_min + (shape_max - shape_min) * torch.sigmoid(raw_shape)
        sk = 0.05 + 0.90 * torch.sigmoid(raw_skin)
        out = model(m_oh, f_oh, sm, sk, zero_feats)
        cc = F.cosine_similarity(out["clip_centered"], t_clip, dim=-1)
        ac = F.cosine_similarity(out["arcface"], t_arc, dim=-1)
        pred_l = (1.0 - sk) * m_l_t + sk * f_l_t
        mix_coh = 0.35 * (sk - sm) ** 2
        loss = 1.8 * (1.0 - cc) + 0.25 * (1.0 - ac) + 3.0 * (pred_l - target_l_t) ** 2 + mix_coh
        if t_rat is not None and ratio_mask is not None:
            rat_err = (
                F.smooth_l1_loss(out["ratios_norm"], t_rat, reduction="none", beta=0.5) * ratio_mask
            ).sum(dim=-1) / ratio_mask.sum()
            loss = loss + stage1_ratio_weight * rat_err
        loss.sum().backward()
        opt.step()

    with torch.no_grad():
        sm = shape_min + (shape_max - shape_min) * torch.sigmoid(raw_shape)
        sk = 0.05 + 0.90 * torch.sigmoid(raw_skin)
        out = model(m_oh, f_oh, sm, sk, zero_feats)
        cc = F.cosine_similarity(out["clip_centered"], t_clip, dim=-1)
        ac = F.cosine_similarity(out["arcface"], t_arc, dim=-1)
        pred_l = (1.0 - sk) * m_l_t + sk * f_l_t
        mix_coh = 0.35 * (sk - sm) ** 2
        score = 1.8 * cc + 0.25 * ac - 3.0 * (pred_l - target_l_t) ** 2 - mix_coh
        if t_rat is not None and ratio_mask is not None:
            rat_err = (
                F.smooth_l1_loss(out["ratios_norm"], t_rat, reduction="none", beta=0.5) * ratio_mask
            ).sum(dim=-1) / ratio_mask.sum()
            score = score - stage1_ratio_weight * rat_err
        order = torch.argsort(score, descending=True).cpu().tolist()

    selected: list[tuple[int, int, float, float]] = []
    father_counts: dict[int, int] = {}
    for idx in order:
        mid, fid = cand_pairs[idx]
        if father_counts.get(fid, 0) >= max_per_father:
            continue
        father_counts[fid] = father_counts.get(fid, 0) + 1
        selected.append((mid, fid, float(sm[idx].item()), float(sk[idx].item())))
        if len(selected) >= top_k:
            break
    return selected


class F2POptimizer:
    """Reusable GPU holder for Imitator + BiSeNet + OpenCLIP to avoid reloading per photo."""

    def __init__(
        self,
        gender: str = "male",
        imitator_path: Optional[Path | str] = None,
        clip_surrogate_path: Optional[Path | str] = None,
        parents_cache_path: Optional[Path | str] = None,
        use_gpu: bool = True,
    ) -> None:
        self.gender = gender
        self.device = torch.device("cuda" if (use_gpu and torch.cuda.is_available()) else "cpu")

        im_path = Path(imitator_path) if imitator_path else (PROJECT_ROOT / "models" / f"gta_f2p_{gender}_imitator.pt")
        v4_path = Path(clip_surrogate_path) if clip_surrogate_path else (PROJECT_ROOT / "models" / f"gta_v4_{gender}_clip_surrogate.pt")
        par_path = Path(parents_cache_path) if parents_cache_path else (PROJECT_ROOT / "models" / "cache" / f"gta_parents_{gender}_features.npz")

        im_ckpt = torch.load(im_path, map_location="cpu", weights_only=False)
        self.imitator = GTAFaceImitator(
            z_dim=int(im_ckpt.get("z_dim", 256)),
            base_ch=int(im_ckpt.get("base_ch", 32)),
        ).to(self.device)
        self.imitator.load_state_dict(im_ckpt["state_dict"])
        self.imitator.eval()
        for p in self.imitator.parameters():
            p.requires_grad_(False)

        self.v4_ckpt = torch.load(v4_path, map_location="cpu", weights_only=False)
        self.v4_surrogate = GTACrossDomainSurrogate(
            hidden_dim=int(self.v4_ckpt.get("hidden_dim", 512)), dropout=0.0
        ).to(self.device)
        self.v4_surrogate.load_state_dict(self.v4_ckpt["state_dict"])
        self.v4_surrogate.eval()
        for p in self.v4_surrogate.parameters():
            p.requires_grad_(False)

        self.clip_mean = torch.from_numpy(self.v4_ckpt["clip_mean"].astype(np.float32)).to(self.device).unsqueeze(0)
        self.ratio_mean, self.ratio_std = _load_isotropic_ratio_stats(self.v4_ckpt)
        self.ratio_mask = torch.tensor(_FRONTAL_RATIO_MASK, device=self.device, dtype=torch.float32).unsqueeze(0)

        _, self.f_l, _, self.m_l = _load_parent_profiles(par_path)

        self.parser_net = FaceParsingModel(parse_size=256, device=self.device)
        self.clip_ext = FaceCLIPExtractor(use_gpu=(self.device.type == "cuda"))

    def optimize(
        self,
        target_rgb: np.ndarray,
        target_landmarks_3d: np.ndarray,
        target_arcface: np.ndarray,
        target_clip: np.ndarray,
        appearance: FaceAppearance,
        target_ratios: Optional[np.ndarray] = None,
        top_k: int = 8,
        steps: int = 80,
        lr: float = 0.05,
        clip_weight: float = 1.8,
        parse_weight: float = 0.35,
        roi_weight: float = 0.40,
        ratio_weight: float = 0.18,
        select_ratio_weight: Optional[float] = 0.05,
        stage1_ratio_weight: float = 0.0,
    ) -> dict:
        """Optimize GTA params via differentiable Imitator + BiSeNet(ROI) + Centered CLIP + 16-d Ratios."""
        target_l = _target_gta_lightness(appearance)
        shortlist = _screen_diverse_parents(
            target_arcface=target_arcface,
            target_clip=target_clip,
            target_ratios=target_ratios,
            target_l=target_l,
            m_l=self.m_l,
            f_l=self.f_l,
            clip_surrogate_ckpt=self.v4_ckpt,
            gender=self.gender,
            device=self.device,
            top_k=top_k,
            max_per_father=1,
            v4_surrogate=self.v4_surrogate,
            stage1_ratio_weight=stage1_ratio_weight,
        )

        # Target 256x256 aligned crop, BiSeNet parsing reference, and precomputed local organ ROI bundle
        crop_256 = crop_aligned_face_tight(target_rgb, target_landmarks_3d, out_size=256)
        with torch.no_grad():
            t_parse = self.parser_net.parse_rgb_numpy(crop_256)
            t_probs = t_parse["probs"]  # (1, 19, 256, 256)
            t_feat = t_parse["feat"]    # (1, 256, 32, 32)
            roi_bundle = self.parser_net.build_organ_roi_bundle(t_probs)

        k = len(shortlist)
        m_oh = F.one_hot(
            torch.tensor([MOTHER_ID_TO_IDX[m] for m, _, _, _ in shortlist], device=self.device), NUM_MOTHERS
        ).float()
        f_oh = F.one_hot(
            torch.tensor([FATHER_ID_TO_IDX[f] for _, f, _, _ in shortlist], device=self.device), NUM_FATHERS
        ).float()
        m_l_t = torch.tensor([self.m_l[m] for m, _, _, _ in shortlist], device=self.device, dtype=torch.float32)
        f_l_t = torch.tensor([self.f_l[f] for _, f, _, _ in shortlist], device=self.device, dtype=torch.float32)
        target_l_t = torch.full((k,), target_l, device=self.device, dtype=torch.float32)

        t_clip_t = torch.from_numpy(_l2_norm(target_clip.astype(np.float32))).to(self.device).unsqueeze(0).expand(k, -1)
        t_probs_k = t_probs.expand(k, -1, -1, -1)
        t_feat_k = t_feat.expand(k, -1, -1, -1)

        if target_ratios is not None:
            tr_norm = np.clip((target_ratios.astype(np.float32) - self.ratio_mean) / self.ratio_std, -2.2, 2.2)
            t_rat: Optional[torch.Tensor] = torch.from_numpy(tr_norm).to(self.device).unsqueeze(0).expand(k, -1)
        else:
            t_rat = None

        shape_min, shape_max = (0.45, 0.96) if self.gender == "male" else (0.04, 0.55)

        # Initialize shape/skin from Stage-1 screening
        init_sm = torch.tensor(
            [np.clip((sm - shape_min) / (shape_max - shape_min), 0.05, 0.95) for _, _, sm, _ in shortlist],
            device=self.device,
            dtype=torch.float32,
        )
        init_sk = torch.tensor(
            [np.clip((sk - 0.05) / 0.90, 0.05, 0.95) for _, _, _, sk in shortlist],
            device=self.device,
            dtype=torch.float32,
        )
        raw_shape = torch.logit(init_sm).clone().detach().requires_grad_(True)
        raw_skin = torch.logit(init_sk).clone().detach().requires_grad_(True)
        raw_feats = torch.zeros((k, NUM_FACE_FEATURES), device=self.device, requires_grad=True)

        feat_max = torch.full((1, NUM_FACE_FEATURES), 0.60, device=self.device, dtype=torch.float32)
        for w_idx in _WEAK_FEATURE_INDICES:
            feat_max[0, w_idx] = 0.12
        feat_max[0, 5] = 0.06  # nose_bone_twist

        reg_weights = torch.full((1, NUM_FACE_FEATURES), 0.25, device=self.device, dtype=torch.float32)
        for w_idx in _WEAK_FEATURE_INDICES:
            reg_weights[0, w_idx] = 1.00

        opt = torch.optim.Adam([raw_shape, raw_skin, raw_feats], lr=lr)
        use_bf16_amp = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        amp_dtype = torch.bfloat16 if use_bf16_amp else torch.float32

        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            sm = shape_min + (shape_max - shape_min) * torch.sigmoid(raw_shape)
            sk = 0.05 + 0.90 * torch.sigmoid(raw_skin)
            feats = feat_max * torch.tanh(raw_feats)

            with torch.amp.autocast(device_type=self.device.type, dtype=amp_dtype, enabled=use_bf16_amp):
                pred_img = self.imitator(m_oh, f_oh, sm, sk, feats)
                # 1. Centered OpenCLIP loss (differentiable)
                pred_clip = self.clip_ext.encode_tensor(pred_img)
                pred_clip_c = F.normalize(pred_clip - self.clip_mean, dim=-1)
                clip_cos = F.cosine_similarity(pred_clip_c, t_clip_t, dim=-1)

                # 2. BiSeNet Face Parsing occlusion-aware organ loss + local ROI loss (differentiable)
                pred_parse = self.parser_net(pred_img)
                parse_loss = self.parser_net.compute_organ_loss(
                    pred_parse, t_probs_k, t_feat_k, roi_weight=roi_weight, roi_bundle=roi_bundle
                )

            # 3. Explicit 16-dim frontal geometric ratio constraint via frozen 10k v4 surrogate (FP32)
            if t_rat is not None and ratio_weight > 0.0:
                surr_out = self.v4_surrogate(m_oh, f_oh, sm, sk, feats)
                rat_err = (
                    F.smooth_l1_loss(surr_out["ratios_norm"], t_rat, reduction="none", beta=0.5) * self.ratio_mask
                ).sum(dim=-1) / self.ratio_mask.sum()
            else:
                rat_err = torch.zeros(k, device=self.device, dtype=torch.float32)

            pred_l = (1.0 - sk) * m_l_t + sk * f_l_t
            skin_loss = 3.0 * (pred_l - target_l_t) ** 2
            mix_coh = 0.35 * (sk - sm) ** 2
            feat_reg = (reg_weights * (feats ** 2)).mean(dim=-1)

            loss = (
                clip_weight * (1.0 - clip_cos)
                + parse_weight * parse_loss
                + ratio_weight * rat_err
                + skin_loss
                + mix_coh
                + feat_reg
            )
            loss.sum().backward()
            opt.step()

        with torch.no_grad():
            sm = shape_min + (shape_max - shape_min) * torch.sigmoid(raw_shape)
            sk = 0.05 + 0.90 * torch.sigmoid(raw_skin)
            feats = feat_max * torch.tanh(raw_feats)
            with torch.amp.autocast(device_type=self.device.type, dtype=amp_dtype, enabled=use_bf16_amp):
                pred_img = self.imitator(m_oh, f_oh, sm, sk, feats)
                pred_clip = self.clip_ext.encode_tensor(pred_img)
                pred_clip_c = F.normalize(pred_clip - self.clip_mean, dim=-1)
                clip_cos = F.cosine_similarity(pred_clip_c, t_clip_t, dim=-1)
                pred_parse = self.parser_net(pred_img)
                base_parse_loss = self.parser_net.compute_organ_loss(
                    pred_parse, t_probs_k, t_feat_k, roi_weight=0.0, roi_bundle=roi_bundle
                )
                roi_parse_loss = self.parser_net.compute_roi_organ_loss(
                    pred_parse, t_probs_k, t_feat_k, roi_bundle=roi_bundle
                )

            if t_rat is not None:
                surr_out = self.v4_surrogate(m_oh, f_oh, sm, sk, feats)
                rat_err = (
                    F.smooth_l1_loss(surr_out["ratios_norm"], t_rat, reduction="none", beta=0.5) * self.ratio_mask
                ).sum(dim=-1) / self.ratio_mask.sum()
            else:
                rat_err = torch.zeros(k, device=self.device, dtype=torch.float32)

            combined_parse_loss = base_parse_loss + float(roi_weight) * roi_parse_loss
            pred_l = (1.0 - sk) * m_l_t + sk * f_l_t
            skin_loss = 3.0 * (pred_l - target_l_t) ** 2
            mix_coh = 0.35 * (sk - sm) ** 2
            feat_reg = (reg_weights * (feats ** 2)).mean(dim=-1)
            eff_sel_rat = float(ratio_weight if select_ratio_weight is None else min(ratio_weight, select_ratio_weight))
            total_score = (
                clip_weight * clip_cos
                - parse_weight * combined_parse_loss
                - eff_sel_rat * rat_err
                - skin_loss
                - mix_coh
                - feat_reg
            )

            finite_mask = torch.isfinite(total_score)
            if not bool(finite_mask.any().item()):
                raise RuntimeError("F2POptimizer produced non-finite scores for all candidates")
            if not bool(finite_mask.all().item()):
                n_bad = int((~finite_mask).sum().item())
                print(f"[F2POptimizer][WARN] {n_bad}/{k} candidates produced non-finite scores; ignoring them.")
            safe_score = torch.where(finite_mask, total_score, torch.full_like(total_score, -1e9))
            best_i = int(torch.argmax(safe_score).item())
            best_mid, best_fid, _, _ = shortlist[best_i]

        vis_w = roi_bundle["vis_weights"][0].cpu().tolist()
        roi_vis_dict = {spec[0]: round(float(vis_w[i]), 3) for i, spec in enumerate(ORGAN_ROI_SPECS)}

        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        return {
            "gender": self.gender,
            "mother": best_mid,
            "father": best_fid,
            "shape_mix": round(float(sm[best_i].item()), 4),
            "skin_mix": round(float(sk[best_i].item()), 4),
            "face_features": [round(float(v), 4) for v in feats[best_i].cpu().tolist()],
            "imitator_clip_cos": round(float(clip_cos[best_i].item()), 4),
            "imitator_parse_loss": round(float(base_parse_loss[best_i].item()), 4),
            "imitator_roi_loss": round(float(roi_parse_loss[best_i].item()), 4),
            "surrogate_ratio_err": round(float(rat_err[best_i].item()), 4),
            "roi_vis_weights": roi_vis_dict,
            "target_gta_L": round(target_l, 4),
            "predicted_gta_L": round(float(pred_l[best_i].item()), 4),
            "screened_parents": k,
            "mode": "f2p_imitator_v5_1"
            if (roi_weight > 0.0 or ratio_weight > 0.0 or stage1_ratio_weight > 0.0)
            else "f2p_imitator_v5",
        }
