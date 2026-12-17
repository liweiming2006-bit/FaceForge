"""Decoupled mapping from universal core/ FaceAppearance -> GTA Online / FiveM IDs.

All GTA-specific eye colors, hair colors, eyebrow/beard/ageing overlay IDs, and
hairstyle drawables live strictly here so core/ remains 100% game-agnostic.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from core.appearance import FaceAppearance

if TYPE_CHECKING:
    from adapters.gta.appearance_matcher import GTAAppearanceMatcher
    from core.appearance_regions import AppearanceRegionSignature

_MATCHER_CACHE: dict[str, Optional["GTAAppearanceMatcher"]] = {}


def _get_default_matcher(gender: str) -> Optional["GTAAppearanceMatcher"]:
    if gender not in _MATCHER_CACHE:
        from adapters.gta.appearance_matcher import GTAAppearanceMatcher

        try:
            _MATCHER_CACHE[gender] = GTAAppearanceMatcher(gender=gender)
        except FileNotFoundError:
            _MATCHER_CACHE[gender] = None
    return _MATCHER_CACHE[gender]

# Standard GTA V SetPedEyeColor IDs (natural human colors 0..8)
_EYE_COLOR_MAP: dict[str, tuple[int, str]] = {
    "green": (0, "Green"),
    "blue": (2, "Light Blue"),
    "blue_grey": (3, "Ocean Blue"),
    "brown": (4, "Light Brown"),
    "dark_brown": (5, "Dark Brown"),
    "hazel": (6, "Hazel"),
    "grey": (7, "Dark Gray"),
}

# Standard GTA V hair / overlay color palette IDs
_HAIR_COLOR_MAP: dict[str, tuple[int, str]] = {
    "black": (0, "Black"),
    "dark_brown": (1, "Dark Brown"),
    "brown": (2, "Brown"),
    "light_brown": (4, "Light Brown"),
    "blonde": (9, "Blonde"),
    "red": (18, "Auburn / Red"),
    "grey": (26, "Grey"),
    "white": (29, "White / Silver"),
}

# Standard GTA V male facial hair overlay (overlayId = 1)
_MALE_FACIAL_HAIR_MAP: dict[str, tuple[int, str, float]] = {
    "none": (255, "Clean Shaven", 0.0),
    "stubble": (0, "Light Stubble", 0.65),
    "goatee": (1, "Balbo / Goatee", 0.90),
    "mustache": (21, "Natural Mustache", 0.85),
    "full_beard": (10, "Trimmed Full Beard", 0.95),
}

# Standard GTA V ageing overlay (overlayId = 3)
_AGEING_STYLES: tuple[tuple[float, int, str], ...] = (
    (0.28, 255, "None"),
    (0.45, 0, "Crow's Feet"),
    (0.65, 1, "First Signs"),
    (0.82, 2, "Middle Aged"),
    (1.01, 3, "Worry Lines"),
)

# Subtle natural skin texture overlays (capped strictly at 0.15..0.35 opacity):
#   overlayId = 6: Complexion (rosy cheeks / flush)
#   overlayId = 7: Sun Damage (uneven / textured / rugged skin grain)
#   overlayId = 9: Moles & Freckles (occasional / beauty marks / sun kissed)
_SKIN_OVERLAY_OPACITY_MIN = 0.15
_SKIN_OVERLAY_OPACITY_MAX = 0.35


def _map_skin_overlays(appearance: FaceAppearance) -> tuple[dict, dict, dict]:
    """Map universal skin texture scores to conservative low-opacity GTA overlays (6, 7, 9)."""
    red = float(getattr(appearance, "skin_redness_score", 0.0))
    rough = float(getattr(appearance, "skin_roughness_score", 0.0))
    spot = float(getattr(appearance, "skin_spot_score", 0.0))

    # 1. Complexion (overlay 6): skip pink blush on dark skin where GTA rosy overlay looks unnatural
    if appearance.skin_tone_tier == "dark" or red < 0.35:
        complexion = {"style": 255, "name": "None / 无", "opacity": 0.0}
    elif red < 0.65:
        t = (red - 0.35) / 0.30
        complexion = {
            "style": 0,
            "name": "Rosy Cheeks / 红润脸颊",
            "opacity": round(float(_SKIN_OVERLAY_OPACITY_MIN + t * 0.09), 2),
        }
    else:
        t = min(1.0, (red - 0.65) / 0.35)
        complexion = {
            "style": 2,
            "name": "Hot Flush / 自然泛红",
            "opacity": round(float(0.20 + t * 0.10), 2),
        }

    # 2. Sun Damage (overlay 7): natural pore / weathered skin grain
    if rough < 0.25:
        sun_damage = {"style": 255, "name": "None / 无", "opacity": 0.0}
    elif rough < 0.50:
        t = (rough - 0.25) / 0.25
        sun_damage = {
            "style": 0,
            "name": "Uneven / 轻微肤质不均",
            "opacity": round(float(_SKIN_OVERLAY_OPACITY_MIN + t * 0.09), 2),
        }
    elif rough < 0.78:
        t = (rough - 0.50) / 0.28
        sun_damage = {
            "style": 5,
            "name": "Textured / 自然肌理",
            "opacity": round(float(0.20 + t * 0.08), 2),
        }
    else:
        t = min(1.0, (rough - 0.78) / 0.22)
        sun_damage = {
            "style": 7,
            "name": "Rugged / 沧桑风霜",
            "opacity": round(float(0.24 + t * 0.08), 2),
        }

    # 3. Moles & Freckles (overlay 9): localized beauty marks / freckles / age spots
    if spot < 0.30:
        moles_freckles = {"style": 255, "name": "None / 无", "opacity": 0.0}
    elif spot < 0.58:
        t = (spot - 0.30) / 0.28
        moles_freckles = {
            "style": 11,
            "name": "Occasional / 偶发小痣",
            "opacity": round(float(_SKIN_OVERLAY_OPACITY_MIN + t * 0.09), 2),
        }
    elif spot < 0.85:
        t = (spot - 0.58) / 0.27
        moles_freckles = {
            "style": 8,
            "name": "Beauty Marks / 零星浅痣",
            "opacity": round(float(0.20 + t * 0.08), 2),
        }
    else:
        t = min(1.0, (spot - 0.85) / 0.15)
        moles_freckles = {
            "style": 7,
            "name": "Sun Kissed / 日晒淡斑",
            "opacity": round(float(min(_SKIN_OVERLAY_OPACITY_MAX, 0.24 + t * 0.11)), 2),
        }

    return complexion, sun_damage, moles_freckles


def map_appearance_to_gta(
    appearance: FaceAppearance,
    gender: str = "male",
    region_sig: Optional["AppearanceRegionSignature"] = None,
    matcher: Optional["GTAAppearanceMatcher"] = None,
    use_visual_atlas: bool = True,
    use_skin_overlays: bool = True,
) -> dict:
    """Map game-agnostic FaceAppearance (+ optional regional signatures) to GTA Online / FiveM IDs.

    When `region_sig` is supplied and the GTA appearance atlas index exists
    (`models/cache/gta_{gender}_appearance_atlas.npz`), hair drawable, facial hair overlay,
    and eyebrow overlay are matched visually via BiSeNet + OpenCLIP nearest-neighbor search.
    Otherwise gracefully falls back to the legacy rule-based mapping.
    """
    eye_id, eye_name = _EYE_COLOR_MAP.get(appearance.eye_color_category, (5, "Dark Brown"))
    hair_color_id, hair_color_name = _HAIR_COLOR_MAP.get(appearance.hair_color_category, (1, "Dark Brown"))
    brow_color_id, brow_color_name = _HAIR_COLOR_MAP.get(appearance.eyebrow_color_category, (hair_color_id, hair_color_name))
    beard_color_id, beard_color_name = _HAIR_COLOR_MAP.get(appearance.facial_hair_color_category, (hair_color_id, hair_color_name))

    active_matcher = matcher if matcher is not None else (_get_default_matcher(gender) if use_visual_atlas else None)
    used_visual_atlas = False
    atlas_scores: dict[str, float] = {}

    if use_visual_atlas and region_sig is not None and active_matcher is not None:
        used_visual_atlas = True
        hair_m = active_matcher.match_hair(region_sig)
        hair_drawable = int(hair_m["drawable"])
        hair_style_name = str(hair_m["name"])
        atlas_scores["hair"] = float(hair_m["score"])

        beard_m = active_matcher.match_beard(region_sig, appearance=appearance)
        fh_style_id = int(beard_m["style"])
        fh_name = str(beard_m["name"])
        fh_opacity = float(beard_m["opacity"])
        atlas_scores["beard"] = float(beard_m["score"])

        brow_m = active_matcher.match_eyebrow(region_sig, appearance=appearance)
        brow_style = int(brow_m["style"])
        brow_name = str(brow_m["name"])
        brow_opacity = float(brow_m["opacity"])
        atlas_scores["eyebrow"] = float(brow_m["score"])
    else:
        # Legacy rule-based fallback
        # Eyebrows (overlayId = 2): pick natural thickness from eyebrow_contrast
        # Note: style 12 in GTA V has a shaved notch scar; stick to clean natural styles (0/10/1)
        if appearance.eyebrow_contrast >= 0.42:
            brow_style, brow_name, brow_opacity = 0, "Balanced / Thick", 1.0
        elif appearance.eyebrow_contrast >= 0.28:
            brow_style, brow_name, brow_opacity = 10, "Natural / Regular", 0.90
        else:
            brow_style, brow_name, brow_opacity = 1, "Light / Fashion", 0.75

        # Facial hair (overlayId = 1, male only)
        if gender == "male":
            fh_style_id, fh_name, fh_opacity = _MALE_FACIAL_HAIR_MAP.get(
                appearance.facial_hair_style, (255, "Clean Shaven", 0.0)
            )
            if fh_style_id != 255:
                strength = max(appearance.mustache_score, appearance.chin_beard_score, appearance.jaw_beard_score)
                fh_opacity = round(float(max(0.55, min(1.0, strength * 1.4))), 2)
        else:
            fh_style_id, fh_name, fh_opacity = 255, "None", 0.0

        # Hair style recommendation (safe base-game mp_m_freemode_01 / mp_f_freemode_01 drawables)
        if gender == "male":
            if appearance.hair_color_category in ("white", "grey") and appearance.facial_hair_style == "full_beard":
                hair_drawable, hair_style_name = 11, "Slicked Back / Swept"
            elif appearance.has_bangs:
                hair_drawable, hair_style_name = 12, "Short Messy / Bangs"
            else:
                hair_drawable, hair_style_name = 4, "Side Part / Classic Short"
        else:
            hair_drawable, hair_style_name = (2, "Layered Bob") if appearance.has_bangs else (4, "Ponytail / Classic")

    # Ageing (overlayId = 3)
    age_id, age_name, age_opacity = 255, "None", 0.0
    for thresh, aid, aname in _AGEING_STYLES:
        if appearance.ageing_score < thresh:
            age_id, age_name = aid, aname
            break
    if age_id != 255:
        age_opacity = round(float(max(0.25, min(0.85, (appearance.ageing_score - 0.20) * 1.1))), 2)

    if use_skin_overlays:
        complexion, sun_damage, moles_freckles = _map_skin_overlays(appearance)
    else:
        complexion = {"style": 255, "name": "None / 无", "opacity": 0.0}
        sun_damage = {"style": 255, "name": "None / 无", "opacity": 0.0}
        moles_freckles = {"style": 255, "name": "None / 无", "opacity": 0.0}

    return {
        "eye_color": eye_id,
        "eye_color_name": eye_name,
        "eyebrows": {
            "style": brow_style,
            "name": brow_name,
            "opacity": brow_opacity,
            "color": brow_color_id,
            "color_name": brow_color_name,
        },
        "facial_hair": {
            "style": fh_style_id,
            "name": fh_name,
            "opacity": fh_opacity,
            "color": beard_color_id,
            "color_name": beard_color_name,
        },
        "ageing": {
            "style": age_id,
            "name": age_name,
            "opacity": age_opacity,
        },
        "complexion": complexion,
        "sun_damage": sun_damage,
        "moles_freckles": moles_freckles,
        "hair": {
            "drawable": hair_drawable,
            "name": hair_style_name,
            "color": hair_color_id,
            "highlight": hair_color_id,
            "color_name": hair_color_name,
        },
        "detected_attributes": {
            "matching_mode": "atlas_visual" if used_visual_atlas else "rule_fallback",
            "atlas_scores": atlas_scores,
            "skin_tone_tier": appearance.skin_tone_tier,
            "relative_skin_lightness": appearance.relative_skin_lightness,
            "facial_hair_style": appearance.facial_hair_style,
            "ageing_score": appearance.ageing_score,
            "skin_redness_score": float(getattr(appearance, "skin_redness_score", 0.0)),
            "skin_roughness_score": float(getattr(appearance, "skin_roughness_score", 0.0)),
            "skin_spot_score": float(getattr(appearance, "skin_spot_score", 0.0)),
            "has_bangs": appearance.has_bangs,
        },
    }
