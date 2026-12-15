"""GTA-specific visual appearance matcher powered by captured FiveM atlas + core/ regions.

Strictly GTA-specific: holds GTA Online hairstyle/beard/eyebrow names, curated clean
candidate filters, and atlas nearest-neighbor matching against
`models/cache/gta_{gender}_appearance_atlas.npz`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import numpy as np

from core.appearance import FaceAppearance
from core.appearance_regions import AppearanceRegionSignature

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_ATLAS_INDEX_DIR = PROJECT_ROOT / "models" / "cache"

# Official GTA Online Male Beard overlay (overlayId = 1) names
MALE_BEARD_NAMES: dict[int, str] = {
    255: "Clean Shaven / 无胡须",
    0: "Light Stubble / 浅胡茬",
    1: "Balbo / 巴尔博胡",
    2: "Circle Beard / 环状胡",
    3: "Goatee / 山羊胡",
    4: "Chin / 下巴胡",
    5: "Chin Fuzz / 下巴绒胡",
    6: "Pencil Chin Strap / 细络腮",
    7: "Scruffy / 凌乱短胡",
    8: "Musketeer / 火枪手胡",
    9: "Mustache / 八字胡",
    10: "Trimmed Beard / 修剪全胡",
    11: "Stubble / 浓胡茬",
    12: "Thin Circle Beard / 细环胡",
    13: "Horseshoe / 马蹄胡",
    14: "Pencil and Chops / 细鬓胡",
    15: "Chin Strap Beard / 络腮胡",
    16: "Balbo and Sideburns / 巴尔博连鬓",
    17: "Mutton Chops / 羊排鬓胡",
    18: "Scruffy Beard / 凌乱全胡",
    19: "Curly / 卷曲全胡",
    20: "Curly & Deep Stranger / 浓密卷胡",
    21: "Handlebar / 翘尾八字胡",
    22: "Faustic / 浮士德胡",
    23: "Otto & Patch / 奥托胡",
    24: "Otto & Full Stranger / 浓密奥托胡",
    25: "Light Franz / 浅弗朗茨胡",
    26: "The Hampstead / 汉普斯特德胡",
    27: "The Ambrose / 安布罗斯胡",
    28: "Lincoln Curtain / 林肯大胡",
}

# Official GTA Online Eyebrow overlay (overlayId = 2) names
EYEBROW_NAMES: dict[int, str] = {
    0: "Balanced / 匀称",
    1: "Fashion / 时尚",
    2: "Cleopatra / 克娄巴特拉",
    3: "Quizzical / 挑眉",
    4: "Femme / 柔美",
    5: "Seductive / 魅惑",
    6: "Pinched / 紧蹙",
    7: "Chola / 细弯",
    8: "Triomphe / 凯旋",
    9: "Carefree / 随性",
    10: "Curvaceous / 曲线",
    11: "Rodent / 细短",
    12: "Double Tram / 双断眉",
    13: "Thin / 细眉",
    14: "Penciled / 铅笔眉",
    15: "Mother Plucker / 极细眉",
    16: "Straight and Narrow / 平直细眉",
    17: "Natural / 自然",
    18: "Fuzzy / 绒毛眉",
    19: "Unkempt / 蓬松眉",
    20: "Caterpillar / 浓粗眉",
    21: "Regular / 常规",
    22: "Mediterranean / 地中海浓眉",
    23: "Groomed / 修整眉",
    24: "Bushels / 茂密眉",
    25: "Feathered / 羽状眉",
    26: "Prickly / 刚硬眉",
    27: "Monobrow / 一字连眉",
    28: "Winged / 飞扬眉",
    29: "Triple Tram / 三断眉",
    30: "Arched Tram / 弯断眉",
    31: "Cutouts / 缺口眉",
    32: "Fade Away / 渐变眉",
    33: "Solo Tram / 单断眉",
}

# Official GTA Online Base Male Hair (component 2) names (0..22; 23 is NVG/empty slot; 24+ are DLC barbershop styles)
MALE_HAIR_NAMES: dict[int, str] = {
    0: "Close Shave / 光头寸头",
    1: "Buzzcut / 平头",
    2: "Faux Hawk / 仿莫西干",
    3: "Hipster / 复古侧分",
    4: "Side Parting / 侧分短发",
    5: "Shorter Cut / 极短发",
    6: "Biker / 机车短发",
    7: "Ponytail / 马尾",
    8: "Cornrows / 脏辫",
    9: "Slicked / 背头",
    10: "Short Brushed / 短梳背头",
    11: "Spikey / 刺猬头",
    12: "Caesar / 凯撒刘海",
    13: "Chopped / 碎发",
    14: "Dreads / 雷鬼辫",
    15: "Long Hair / 长发",
    16: "Shaggy Curls / 蓬松卷发",
    17: "Surfer Dude / 冲浪中分",
    18: "Short Side Part / 短侧分",
    19: "High Slicked Sides / 高渐变背头",
    20: "Long Slicked / 长背头",
    21: "Hipster Youth / 复古青年",
    22: "Mullet / 鲻鱼头",
    72: "Flat Top / 高平头",
    73: "Military Buzz / 军用短寸",
    74: "Messy Spiky / 凌乱刺头",
    75: "Short Afro / 短爆炸头",
    76: "Short Slicked / 短背头",
    77: "Full Bangs / 齐刘海短发",
    78: "Shaggy Mullet / 凌乱中长发",
    79: "Curly Fringe / 短卷发",
    80: "Curtains / 中分碎发",
    81: "Braids / 编发",
    82: "Shoulder Length / 披肩长发",
}

# Curated exclusions for realistic male matching (verified visually on sheet_eyebrow.png, sheet_beard.png & sheet_hair.png):
# - Eyebrows: exclude stylized female/glam arched brows (3..8, 10, 11, 14, 15), unibrow (27), and tram-line scars (12, 29..33)
MALE_EYEBROW_EXCLUDE: set[int] = {3, 4, 5, 6, 7, 8, 10, 11, 12, 14, 15, 27, 29, 30, 31, 32, 33}
# - Beards: exclude novelty/Victorian/costume styles (13..15, 17, 19..28), keeping 16 everyday styles (255, 0..12, 16, 18)
MALE_BEARD_EXCLUDE: set[int] = {13, 14, 15, 17, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28}
# - Hair: exclude NVG helmet slot (23) and duplicate internal variants (37..71 mirror 1..36)
MALE_HAIR_EXCLUDE: set[int] = {23} | set(range(37, 72))
# - Niche hair prior: cornrows/braids/dreads/topknot only win when visual evidence is clearly stronger,
#   preventing them from hijacking normal short/swept hairstyles on tiny area-ratio ties
MALE_HAIR_NICHE_PENALTY: dict[int, float] = {
    7: 0.02,   # Ponytail (looks like slicked-back from front)
    8: 0.06,   # Cornrows
    14: 0.05,  # Dreads
    24: 0.06,  # Cornrows variant
    25: 0.06,  # Cornrows variant
    26: 0.06,  # Cornrows variant
    27: 0.06,  # Cornrows variant
    28: 0.06,  # Cornrows variant
    29: 0.06,  # Cornrows variant
    34: 0.06,  # Shaved topknot
    81: 0.06,  # Braids with side locks
}


def get_hair_name(drawable: int, gender: str = "male") -> str:
    if gender == "male" and drawable in MALE_HAIR_NAMES:
        return MALE_HAIR_NAMES[drawable]
    return f"DLC Hair #{drawable}"


def _soft_dice_batch(query: np.ndarray, bank: np.ndarray, smooth: float = 0.5) -> np.ndarray:
    """Compute soft Dice similarity between query (H, W) and bank (N, H, W)."""
    q = query.reshape(1, -1)
    b = bank.reshape(bank.shape[0], -1)
    inter = (q * b).sum(axis=1)
    denom = q.sum(axis=1) + b.sum(axis=1) + smooth
    return (2.0 * inter + smooth) / denom


def _l1_sim_batch(query: np.ndarray, bank: np.ndarray) -> np.ndarray:
    q = query.reshape(1, -1)
    b = bank.reshape(bank.shape[0], -1)
    return 1.0 - np.abs(q - b).mean(axis=1)


def _center_l2(bank: np.ndarray) -> np.ndarray:
    """Subtract atlas mean vector and L2-normalize to isolate pure style variation from shared studio face."""
    if len(bank) == 0:
        return bank
    centered = bank - bank.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    return (centered / np.maximum(norms, 1e-8)).astype(np.float32)


class GTAAppearanceMatcher:
    """Visual nearest-neighbor matcher for GTA hair, facial hair, and eyebrows."""

    def __init__(
        self,
        gender: str = "male",
        index_path: Optional[Path | str] = None,
    ) -> None:
        self.gender = gender
        self.index_path = (
            Path(index_path)
            if index_path is not None
            else DEFAULT_ATLAS_INDEX_DIR / f"gta_{gender}_appearance_atlas.npz"
        )
        if not self.index_path.exists():
            raise FileNotFoundError(f"GTA appearance atlas index not found: {self.index_path}")

        data = np.load(self.index_path, allow_pickle=False)
        self.hair_ids: np.ndarray = data["hair_ids"].astype(np.int32)
        self.hair_masks: np.ndarray = data["hair_masks"].astype(np.float32)
        self.hair_skin_masks: np.ndarray = data["hair_skin_masks"].astype(np.float32)
        self.hair_clips: np.ndarray = data["hair_clips"].astype(np.float32)
        self.hair_clips_c: np.ndarray = _center_l2(self.hair_clips)
        self.hair_area_ratios: np.ndarray = data["hair_area_ratios"].astype(np.float32)

        # Filter out novelty/Victorian beards at load time for realistic male matching
        raw_beard_ids = data["beard_ids"].astype(np.int32)
        keep_b = np.array([int(i) not in MALE_BEARD_EXCLUDE for i in raw_beard_ids], dtype=bool)
        self.beard_ids: np.ndarray = raw_beard_ids[keep_b]
        self.beard_maps: np.ndarray = data["beard_maps"].astype(np.float32)[keep_b]
        self.beard_clips: np.ndarray = data["beard_clips"].astype(np.float32)[keep_b]
        self.beard_clips_c: np.ndarray = _center_l2(self.beard_clips)
        self.beard_densities: np.ndarray = data["beard_densities"].astype(np.float32)[keep_b]
        self.beard_p90s: np.ndarray = data["beard_p90s"].astype(np.float32)[keep_b]

        self.brow_ids: np.ndarray = data["brow_ids"].astype(np.int32)
        self.brow_masks: np.ndarray = data["brow_masks"].astype(np.float32)
        self.brow_clips: np.ndarray = data["brow_clips"].astype(np.float32)
        self.brow_clips_c: np.ndarray = _center_l2(self.brow_clips)

    def match_hair(self, sig: AppearanceRegionSignature, top_k: int = 3) -> dict[str, Any]:
        # Only fall back if a real hat covers almost all of the hair region
        if sig.hat_ratio > 0.65 and sig.hair_area_ratio < 0.04:
            fallback_id = 4 if self.gender == "male" else 4
            return {
                "drawable": fallback_id,
                "name": get_hair_name(fallback_id, self.gender),
                "score": 0.0,
                "reason": "hat_occluded_fallback",
                "top_k": [],
            }

        mask_dice = _soft_dice_batch(sig.hair_mask, self.hair_masks, smooth=0.5)
        mask_l1 = _l1_sim_batch(sig.hair_mask, self.hair_masks)
        area_sim = np.exp(-1.2 * np.abs(sig.hair_area_ratio - self.hair_area_ratios))
        clip_sim = self.hair_clips_c @ sig.hair_clip

        scores = 0.50 * clip_sim + 0.25 * mask_dice + 0.10 * mask_l1 + 0.15 * area_sim

        if self.gender == "male":
            niche_pen = np.array([MALE_HAIR_NICHE_PENALTY.get(int(i), 0.0) for i in self.hair_ids], dtype=np.float32)
            scores = scores - niche_pen

        # Bald / very-short buzz prior (Close Shave 0 / Buzzcut 1 / Military Buzz 73)
        if sig.hair_area_ratio < 0.28:
            bald_bonus = np.array([0.30 if int(i) == 0 else (0.15 if int(i) in (1, 73) else 0.0) for i in self.hair_ids], dtype=np.float32)
            scores = scores + bald_bonus

        order = np.argsort(-scores)
        best_idx = int(order[0])
        best_id = int(self.hair_ids[best_idx])
        tops = [
            {
                "drawable": int(self.hair_ids[i]),
                "name": get_hair_name(int(self.hair_ids[i]), self.gender),
                "score": round(float(scores[i]), 4),
                "clip": round(float(clip_sim[i]), 4),
                "dice": round(float(mask_dice[i]), 4),
            }
            for i in order[:top_k]
        ]
        return {
            "drawable": best_id,
            "name": get_hair_name(best_id, self.gender),
            "score": round(float(scores[best_idx]), 4),
            "top_k": tops,
        }

    def match_beard(
        self,
        sig: AppearanceRegionSignature,
        appearance: Optional[FaceAppearance] = None,
        top_k: int = 3,
    ) -> dict[str, Any]:
        if self.gender != "male" or len(self.beard_ids) == 0:
            return {"style": 255, "name": "None", "opacity": 0.0, "score": 1.0, "top_k": []}

        # Clean-shaven safety gate to eliminate false-positive beards on smooth faces
        if (
            sig.beard_density < 0.045
            and sig.beard_p90 < 0.15
            and (appearance is None or appearance.facial_hair_style == "none")
        ):
            return {
                "style": 255,
                "name": MALE_BEARD_NAMES[255],
                "opacity": 0.0,
                "score": 1.0,
                "reason": "clean_shaven_gate",
                "top_k": [],
            }

        map_dice = _soft_dice_batch(sig.beard_map, self.beard_maps, smooth=1.5)
        map_l1 = _l1_sim_batch(sig.beard_map, self.beard_maps)
        clip_sim = self.beard_clips_c @ sig.beard_clip

        scores = 0.55 * clip_sim + 0.30 * map_dice + 0.15 * map_l1

        # Mild clean-shaven prior when core/appearance.py also sees no facial hair
        if appearance is not None and appearance.facial_hair_style == "none":
            clean_bonus = np.array([0.12 if int(i) == 255 else 0.0 for i in self.beard_ids], dtype=np.float32)
            scores = scores + clean_bonus

        order = np.argsort(-scores)
        best_idx = int(order[0])
        best_id = int(self.beard_ids[best_idx])

        if best_id == 255:
            opacity = 0.0
        else:
            ref_p90 = max(float(self.beard_p90s[best_idx]), 0.15)
            opacity = round(float(np.clip(sig.beard_p90 / ref_p90, 0.55, 1.0)), 2)

        tops = [
            {
                "style": int(self.beard_ids[i]),
                "name": MALE_BEARD_NAMES.get(int(self.beard_ids[i]), f"Beard #{int(self.beard_ids[i])}"),
                "score": round(float(scores[i]), 4),
                "clip": round(float(clip_sim[i]), 4),
                "dice": round(float(map_dice[i]), 4),
            }
            for i in order[:top_k]
        ]
        return {
            "style": best_id,
            "name": MALE_BEARD_NAMES.get(best_id, f"Beard #{best_id}"),
            "opacity": opacity,
            "score": round(float(scores[best_idx]), 4),
            "top_k": tops,
        }

    def match_eyebrow(
        self,
        sig: AppearanceRegionSignature,
        appearance: Optional[FaceAppearance] = None,
        top_k: int = 3,
    ) -> dict[str, Any]:
        # If eyeglasses frames heavily overlap the eyebrow band, avoid matching frames as thick brows
        if sig.brow_glasses_overlap > 0.28:
            fallback = 0 if (appearance is None or appearance.eyebrow_contrast >= 0.35) else 17
            return {
                "style": fallback,
                "name": EYEBROW_NAMES.get(fallback, f"Eyebrow #{fallback}"),
                "opacity": 0.90,
                "score": 0.0,
                "reason": "glasses_occluded_fallback",
                "top_k": [],
            }

        mask_dice = _soft_dice_batch(sig.brow_mask, self.brow_masks, smooth=0.25)
        mask_l1 = _l1_sim_batch(sig.brow_mask, self.brow_masks)
        clip_sim = self.brow_clips_c @ sig.brow_clip

        scores = 0.50 * clip_sim + 0.35 * mask_dice + 0.15 * mask_l1

        order = np.argsort(-scores)
        best_idx = int(order[0])
        best_id = int(self.brow_ids[best_idx])

        contrast = appearance.eyebrow_contrast if appearance is not None else 0.40
        opacity = round(float(np.clip(0.65 + contrast * 0.85, 0.72, 1.0)), 2)

        tops = [
            {
                "style": int(self.brow_ids[i]),
                "name": EYEBROW_NAMES.get(int(self.brow_ids[i]), f"Eyebrow #{int(self.brow_ids[i])}"),
                "score": round(float(scores[i]), 4),
                "clip": round(float(clip_sim[i]), 4),
                "dice": round(float(mask_dice[i]), 4),
            }
            for i in order[:top_k]
        ]
        return {
            "style": best_id,
            "name": EYEBROW_NAMES.get(best_id, f"Eyebrow #{best_id}"),
            "opacity": opacity,
            "score": round(float(scores[best_idx]), 4),
            "top_k": tops,
        }
