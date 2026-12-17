"""Game-agnostic facial appearance attribute extractor.

Extracts universal, non-game-specific visual attributes from an RGB face image
and its MediaPipe 468/478 3D landmarks:
  - Illumination-robust cheek skin tone (trimmed median Lab + relative lightness)
  - Iris / eye color (annulus sampling around landmarks 468..477)
  - Eyebrow thickness / contrast & color
  - Facial hair presence & region pattern (mustache / goatee / stubble / full beard)
  - Skin ageing / wrinkle texture score
  - Hair color & bangs/length hints

Strictly game-agnostic: contains zero game-specific IDs or mapping rules.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np

# MediaPipe FaceMesh 478-point landmark groups
_LEFT_CHEEK = (50, 101, 118, 119, 123, 205, 206)
_RIGHT_CHEEK = (280, 330, 347, 348, 352, 425, 426)
# Strictly interior skin landmarks (inner cheeks + nose bridge, far from hairline/side-hair/beard)
_INNER_SKIN_HIGHLIGHT = (50, 101, 118, 119, 205, 280, 330, 347, 348, 425, 6, 197, 195, 5, 4)
# Mid-cheek safe skin zones (below glasses lower rim 118/119, above jawline beard 212/214)
_MID_CHEEK_L = (50, 101, 205, 123, 187)
_MID_CHEEK_R = (280, 330, 425, 352, 411)
_FOREHEAD = (10, 151, 9, 108, 337)
_LEFT_BROW = (70, 63, 105, 66, 107)
_RIGHT_BROW = (300, 293, 334, 296, 336)
_MUSTACHE = (164, 167, 393, 165, 391)
_CHIN_BEARD = (18, 200, 199, 175, 201, 421)
# Strictly interior lower-cheek / jaw landmarks (away from outer face silhouette shadow!)
_LEFT_JAW_BEARD = (212, 214, 192, 210, 204)
_RIGHT_JAW_BEARD = (432, 434, 416, 430, 424)
_UNDER_EYE_L = (111, 117, 118, 119, 120)
_UNDER_EYE_R = (340, 346, 347, 348, 349)
_LEFT_EYE_CONTOUR = (33, 133, 159, 145)
_RIGHT_EYE_CONTOUR = (362, 263, 386, 374)
_LEFT_IRIS = (468, 469, 470, 471, 472)
_RIGHT_IRIS = (473, 474, 475, 476, 477)


@dataclass
class FaceAppearance:
    """Universal, game-agnostic facial appearance attributes."""

    # Illumination-robust skin tone
    cheek_lab_median: list[float]  # [L in 0..1, a in -1..1, b in -1..1]
    relative_skin_lightness: float  # 0..1 normalized against eye sclera / highlight reference
    skin_tone_tier: str  # "very_fair", "fair", "medium", "tan", "dark"

    # Eyes
    eye_color_rgb: list[int]
    eye_color_category: str  # "dark_brown", "brown", "hazel", "green", "blue_grey", "blue", "grey"

    # Eyebrows
    eyebrow_contrast: float  # 0..1 (higher = thicker/darker relative to skin)
    eyebrow_color_category: str

    # Facial hair
    mustache_score: float  # 0..1
    chin_beard_score: float  # 0..1
    jaw_beard_score: float  # 0..1
    facial_hair_style: str  # "none", "stubble", "mustache", "goatee", "full_beard"
    facial_hair_color_category: str

    # Ageing / skin texture
    ageing_score: float  # 0..1

    # Hair
    hair_color_rgb: list[int]
    hair_color_category: str  # "black", "dark_brown", "brown", "light_brown", "blonde", "red", "grey", "white"
    has_bangs: bool

    # Fine skin texture / pigmentation attributes (0..1, default 0.0 for backward compat)
    skin_redness_score: float = 0.0    # Cheek flush / uneven redness
    skin_roughness_score: float = 0.0  # Band-pass pore / sun-weathering skin grain
    skin_spot_score: float = 0.0       # Localized dark freckles / moles / age spots

    def to_dict(self) -> dict:
        return asdict(self)


def _rgb_to_lab_norm(rgb: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    out = np.empty_like(lab)
    out[:, :, 0] = lab[:, :, 0] / 255.0
    out[:, :, 1] = (lab[:, :, 1] - 128.0) / 128.0
    out[:, :, 2] = (lab[:, :, 2] - 128.0) / 128.0
    return out


def _sample_patch(img: np.ndarray, pts: np.ndarray, indices: tuple[int, ...], radius: int) -> np.ndarray:
    h, w = img.shape[:2]
    cx = float(np.mean(pts[list(indices), 0])) * w
    cy = float(np.mean(pts[list(indices), 1])) * h
    x1 = max(0, int(round(cx)) - radius)
    x2 = min(w, int(round(cx)) + radius + 1)
    y1 = max(0, int(round(cy)) - radius)
    y2 = min(h, int(round(cy)) + radius + 1)
    return img[y1:y2, x1:x2]


def _sample_points_patches(
    img: np.ndarray, pts: np.ndarray, indices: tuple[int, ...], radius: int
) -> np.ndarray:
    h, w = img.shape[:2]
    chunks = []
    for idx in indices:
        cx = int(round(float(pts[idx, 0]) * w))
        cy = int(round(float(pts[idx, 1]) * h))
        x1, x2 = max(0, cx - radius), min(w, cx + radius + 1)
        y1, y2 = max(0, cy - radius), min(h, cy + radius + 1)
        patch = img[y1:y2, x1:x2]
        if patch.size > 0:
            chunks.append(patch.reshape(-1, img.shape[2]))
    if not chunks:
        return np.zeros((1, img.shape[2]), dtype=img.dtype)
    return np.concatenate(chunks, axis=0)


def _trimmed_median_lab(pixels_lab: np.ndarray, trim: float = 0.15) -> np.ndarray:
    if len(pixels_lab) < 5:
        return np.median(pixels_lab, axis=0).astype(np.float32)
    order = np.argsort(pixels_lab[:, 0])
    n = len(order)
    lo = int(n * trim)
    hi = max(lo + 1, int(n * (1.0 - trim)))
    return np.median(pixels_lab[order[lo:hi]], axis=0).astype(np.float32)


def _classify_hair_color(rgb_val: np.ndarray) -> str:
    r, g, b = [float(v) for v in rgb_val]
    hsv = cv2.cvtColor(np.uint8([[[r, g, b]]]), cv2.COLOR_RGB2HSV)[0, 0]
    h, s, v = float(hsv[0]) * 2.0, float(hsv[1]) / 255.0, float(hsv[2]) / 255.0

    if v >= 0.72 and s < 0.20:
        return "white"
    if v >= 0.42 and s < 0.16:
        return "grey"
    if v < 0.22:
        return "black"
    if s < 0.22 and v < 0.42:
        return "dark_brown"
    if 5.0 <= h <= 22.0 and s >= 0.40 and v >= 0.32:
        return "red"
    if 25.0 <= h <= 55.0 and v >= 0.55 and s >= 0.22:
        return "blonde"
    if v >= 0.45:
        return "light_brown"
    if v >= 0.30:
        return "brown"
    return "dark_brown"


def _extract_iris_color(rgb: np.ndarray, pts: np.ndarray) -> tuple[list[int], str]:
    if len(pts) < 478:
        return [60, 45, 35], "dark_brown"

    h, w = rgb.shape[:2]
    ring_pixels = []
    for iris_ids in (_LEFT_IRIS, _RIGHT_IRIS):
        cx = float(pts[iris_ids[0], 0]) * w
        cy = float(pts[iris_ids[0], 1]) * h
        perim = np.array([[pts[i, 0] * w, pts[i, 1] * h] for i in iris_ids[1:]], dtype=np.float32)
        r = float(np.mean(np.linalg.norm(perim - np.array([cx, cy]), axis=1)))
        if r < 2.0:
            continue
        x1, x2 = max(0, int(cx - r)), min(w, int(cx + r) + 1)
        y1, y2 = max(0, int(cy - r)), min(h, int(cy + r) + 1)
        yy, xx = np.mgrid[y1:y2, x1:x2]
        dist = np.hypot(xx - cx, yy - cy)
        mask = (dist >= 0.35 * r) & (dist <= 0.80 * r)
        if np.any(mask):
            ring_pixels.append(rgb[y1:y2, x1:x2][mask])

    if not ring_pixels:
        return [60, 45, 35], "dark_brown"

    px = np.concatenate(ring_pixels, axis=0).astype(np.float32)
    # Remove specular catchlights (top 20% brightness) and darkest 15% pupil bleed
    lum = 0.299 * px[:, 0] + 0.587 * px[:, 1] + 0.114 * px[:, 2]
    order = np.argsort(lum)
    lo, hi = int(len(order) * 0.15), max(1, int(len(order) * 0.80))
    med_rgb = np.median(px[order[lo:hi]], axis=0)
    r_v, g_v, b_v = [float(v) for v in med_rgb]

    hsv = cv2.cvtColor(np.uint8([[[r_v, g_v, b_v]]]), cv2.COLOR_RGB2HSV)[0, 0]
    hue, sat, val = float(hsv[0]) * 2.0, float(hsv[1]) / 255.0, float(hsv[2]) / 255.0

    if val < 0.28:
        cat = "dark_brown"
    elif sat < 0.14 and val >= 0.42:
        cat = "grey"
    elif 185.0 <= hue <= 245.0 and sat >= 0.14:
        cat = "blue" if sat >= 0.28 else "blue_grey"
    elif 85.0 <= hue <= 170.0 and sat >= 0.14:
        cat = "green"
    elif 38.0 <= hue <= 85.0 and val >= 0.32:
        cat = "hazel"
    elif val >= 0.38 and r_v > b_v + 12:
        cat = "brown"
    else:
        cat = "dark_brown"

    return [int(round(r_v)), int(round(g_v)), int(round(b_v))], cat


def _patch_texture(gray: np.ndarray, pts: np.ndarray, indices: tuple[int, ...], radius: int) -> float:
    patch = _sample_patch(gray[:, :, None], pts, indices, radius)[:, :, 0]
    if patch.shape[0] < 5 or patch.shape[1] < 5:
        return 0.0
    lap = cv2.Laplacian(patch.astype(np.float32), cv2.CV_32F, ksize=3)
    return float(np.mean(np.abs(lap)))


def extract_face_appearance(rgb_image: np.ndarray, landmarks_3d: np.ndarray) -> FaceAppearance:
    """Extract universal facial appearance attributes from RGB image + MediaPipe landmarks."""
    h, w = rgb_image.shape[:2]
    pts = np.asarray(landmarks_3d, dtype=np.float32)

    left_xy = np.array([pts[33, 0] * w, pts[33, 1] * h], dtype=np.float32)
    right_xy = np.array([pts[263, 0] * w, pts[263, 1] * h], dtype=np.float32)
    eye_span = max(20.0, float(np.linalg.norm(right_xy - left_xy)))

    # Normalize working resolution for scale-invariant texture measurement
    scale = 120.0 / eye_span
    if abs(scale - 1.0) > 0.15:
        rw = max(64, int(round(w * scale)))
        rh = max(64, int(round(h * scale)))
        work_rgb = cv2.resize(rgb_image, (rw, rh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
    else:
        work_rgb = rgb_image
    work_gray = cv2.cvtColor(work_rgb, cv2.COLOR_RGB2GRAY)
    work_lab = _rgb_to_lab_norm(work_rgb)

    r_cheek = max(5, int(round(120.0 * 0.08)))
    r_small = max(3, int(round(120.0 * 0.045)))

    # 1. Illumination-robust cheek skin tone (immune to bangs & glasses rims)
    cheek_px = np.concatenate(
        [
            _sample_points_patches(work_lab, pts, _LEFT_CHEEK, r_small),
            _sample_points_patches(work_lab, pts, _RIGHT_CHEEK, r_small),
        ],
        axis=0,
    )
    cheek_lab = _trimmed_median_lab(cheek_px, trim=0.15)

    # White reference: sample strictly inside interior face skin (inner cheeks + nose bridge,
    # immune to silver/white hair, bright backgrounds, and beard) combined with eye-contour sclera.
    # Anchor to a standard camera exposure prior (0.80) so flat/glossy lighting never divides
    # skin by itself to saturate rel_skin_l, while relaxing to 0.65 only for genuine low-key
    # cool/pale lighting (low b* chroma + dim sclera, e.g. moody 3D portraits).
    eye_px = np.concatenate(
        [
            _sample_points_patches(work_lab, pts, _LEFT_EYE_CONTOUR, max(2, r_small // 2)),
            _sample_points_patches(work_lab, pts, _RIGHT_EYE_CONTOUR, max(2, r_small // 2)),
        ],
        axis=0,
    )
    sclera_l = float(np.percentile(eye_px[:, 0], 95)) if len(eye_px) > 5 else 0.78
    inner_skin_px = _sample_points_patches(work_lab, pts, _INNER_SKIN_HIGHLIGHT, max(2, r_small // 2))
    face_hi_l = float(np.percentile(inner_skin_px[:, 0], 92)) if len(inner_skin_px) > 5 else 0.78
    base_floor = 0.65 if (cheek_lab[2] < 0.08 and sclera_l < 0.58) else 0.80
    white_ref = max(base_floor, min(0.96, max(sclera_l, 0.95 * face_hi_l)))
    rel_skin_l = float(np.clip(cheek_lab[0] / white_ref, 0.25, 0.98))

    # Map relative lightness + absolute guard into universal skin tier
    if rel_skin_l < 0.60 and cheek_lab[0] < 0.48:
        skin_tier = "dark"
    elif rel_skin_l < 0.72:
        skin_tier = "tan"
    elif rel_skin_l < 0.84:
        skin_tier = "medium"
    elif rel_skin_l < 0.92:
        skin_tier = "fair"
    else:
        skin_tier = "very_fair"

    # 2. Iris / eye color (use full-res RGB for sharp iris detail)
    eye_rgb, eye_cat = _extract_iris_color(rgb_image, pts)

    # 3. Eyebrow contrast & color
    brow_lab = _sample_points_patches(work_lab, pts, _LEFT_BROW + _RIGHT_BROW, max(2, r_small // 2))
    brow_rgb = _sample_points_patches(work_rgb, pts, _LEFT_BROW + _RIGHT_BROW, max(2, r_small // 2))
    # Darkest 40% of eyebrow band corresponds to actual eyebrow hairs
    brow_order = np.argsort(brow_lab[:, 0])
    brow_dark_idx = brow_order[: max(1, int(len(brow_order) * 0.40))]
    brow_l = float(np.median(brow_lab[brow_dark_idx, 0]))
    brow_contrast = float(np.clip((cheek_lab[0] - brow_l) / max(cheek_lab[0], 0.25), 0.0, 1.0))
    brow_color_cat = _classify_hair_color(np.median(brow_rgb[brow_dark_idx], axis=0))

    # 4. Facial hair (luminance contrast + texture energy vs clean cheek)
    cheek_tex = 0.5 * (
        _patch_texture(work_gray, pts, _LEFT_CHEEK, r_cheek)
        + _patch_texture(work_gray, pts, _RIGHT_CHEEK, r_cheek)
    )
    cheek_tex = max(cheek_tex, 2.0)

    def _hair_zone_score(indices: tuple[int, ...]) -> tuple[float, np.ndarray]:
        z_lab = _sample_points_patches(work_lab, pts, indices, r_small)
        z_rgb = _sample_points_patches(work_rgb, pts, indices, r_small)
        z_l = float(np.median(z_lab[:, 0]))
        z_tex = _patch_texture(work_gray, pts, indices, r_small)
        # Dark beard drops L* significantly below clean cheek AND increases texture
        dark_signal = max(0.0, (cheek_lab[0] - z_l) / max(cheek_lab[0], 0.25) - 0.10)
        tex_ratio = z_tex / cheek_tex
        tex_signal = max(0.0, (tex_ratio - 1.60) / 2.5)
        # White/grey beard: low chroma compared to skin + very high texture
        chroma_cheek = float(np.hypot(cheek_lab[1], cheek_lab[2]))
        chroma_z = float(np.hypot(float(np.median(z_lab[:, 1])), float(np.median(z_lab[:, 2]))))
        desat = max(0.0, (chroma_cheek - chroma_z) / max(chroma_cheek, 0.04))
        white_beard_signal = desat * max(0.0, tex_ratio - 1.35) * 0.75
        score = float(np.clip(dark_signal * 1.6 + tex_signal * 0.35 + white_beard_signal, 0.0, 1.0))
        return score, np.median(z_rgb, axis=0)

    must_score, must_rgb = _hair_zone_score(_MUSTACHE)
    chin_score, chin_rgb = _hair_zone_score(_CHIN_BEARD)
    jaw_l_score, jaw_l_rgb = _hair_zone_score(_LEFT_JAW_BEARD)
    jaw_r_score, jaw_r_rgb = _hair_zone_score(_RIGHT_JAW_BEARD)
    jaw_score = 0.5 * (jaw_l_score + jaw_r_score)

    if jaw_score >= 0.30 and chin_score >= 0.30 and must_score >= 0.22:
        fh_style = "full_beard"
        fh_rgb = 0.5 * (chin_rgb + 0.5 * (jaw_l_rgb + jaw_r_rgb))
    elif must_score >= 0.25 and chin_score >= 0.25:
        fh_style = "goatee"
        fh_rgb = 0.5 * (must_rgb + chin_rgb)
    elif must_score >= 0.48 and chin_score < 0.22:
        fh_style = "mustache"
        fh_rgb = must_rgb
    elif max(must_score, chin_score) >= 0.24 and jaw_score >= 0.16:
        fh_style = "stubble"
        fh_rgb = chin_rgb
    else:
        fh_style = "none"
        fh_rgb = brow_rgb[brow_dark_idx].mean(axis=0)

    # 5. Ageing / wrinkle texture score (under-eye + crow's feet relative to smooth cheek)
    under_eye_tex = 0.5 * (
        _patch_texture(work_gray, pts, _UNDER_EYE_L, r_cheek)
        + _patch_texture(work_gray, pts, _UNDER_EYE_R, r_cheek)
    )
    ageing_raw = (under_eye_tex / cheek_tex - 1.05) / 1.5
    ageing_score = float(np.clip(ageing_raw, 0.0, 1.0))

    # 5b. Fine skin texture & pigmentation (strictly mid-cheeks, immune to glasses rims, beard & low-res JPEG noise)
    res_gate = float(np.clip((eye_span - 40.0) / 50.0, 0.0, 1.0))
    safe_skin_lab = np.concatenate(
        [
            _sample_points_patches(work_lab, pts, _MID_CHEEK_L, r_small),
            _sample_points_patches(work_lab, pts, _MID_CHEEK_R, r_small),
        ],
        axis=0,
    )
    a_vals = safe_skin_lab[:, 1]
    b_vals = safe_skin_lab[:, 2]
    a_med = float(np.median(a_vals))
    b_med = float(np.median(b_vals))
    # Relative redness (a* excess over warm yellow b*) + spatial cheek blush variation
    a_excess = max(0.0, a_med - 0.50 * max(b_med, 0.0) - 0.048)
    a_var = float(np.std(a_vals))
    red_raw = (a_excess / 0.075) * 0.70 + max(0.0, (a_var - 0.018) / 0.035) * 0.30
    skin_redness_score = float(np.clip(red_raw, 0.0, 1.0))

    # Band-pass DoG (sigma 0.8 vs 2.6 at eye_span=120px) isolates biological pore/weathering grain
    # while rejecting 1px compression noise and smooth lighting gradients.
    gray_f = work_gray.astype(np.float32)
    dog_map = np.abs(cv2.GaussianBlur(gray_f, (0, 0), 0.8) - cv2.GaussianBlur(gray_f, (0, 0), 2.6))
    dog_px = np.concatenate(
        [
            _sample_points_patches(dog_map[:, :, None], pts, _MID_CHEEK_L, r_small)[:, 0],
            _sample_points_patches(dog_map[:, :, None], pts, _MID_CHEEK_R, r_small)[:, 0],
        ],
        axis=0,
    )
    if len(dog_px) >= 10:
        d_ord = np.sort(dog_px)
        cheek_dog = float(np.mean(d_ord[int(len(d_ord) * 0.10) : max(1, int(len(d_ord) * 0.85))]))
    else:
        cheek_dog = 0.0
    skin_roughness_score = float(np.clip(((cheek_dog - 1.55) / 3.8) * res_gate, 0.0, 1.0))

    # Localized dark spots (freckles / moles / age spots): positive-only local L* dip vs smooth background
    l_chan = work_lab[:, :, 0]
    dark_dip = np.maximum(0.0, cv2.GaussianBlur(l_chan, (0, 0), 3.5) - cv2.GaussianBlur(l_chan, (0, 0), 0.7))
    dip_px = np.concatenate(
        [
            _sample_points_patches(dark_dip[:, :, None], pts, _MID_CHEEK_L, r_small)[:, 0],
            _sample_points_patches(dark_dip[:, :, None], pts, _MID_CHEEK_R, r_small)[:, 0],
        ],
        axis=0,
    )
    if len(dip_px) >= 10:
        spot_frac = float(np.mean(dip_px > 0.030))
        spot_p95 = float(np.percentile(dip_px, 95))
        spot_raw = (
            max(0.0, (spot_frac - 0.045) / 0.22) * 0.65 + max(0.0, (spot_p95 - 0.028) / 0.055) * 0.35
        ) * res_gate
    else:
        spot_raw = 0.0
    skin_spot_score = float(np.clip(spot_raw, 0.0, 1.0))

    # 6. Hair color & bangs detection (sample above forehead landmark 10)
    wh, ww = work_rgb.shape[:2]
    top_x = float(pts[10, 0]) * ww
    top_y = float(pts[10, 1]) * wh
    chin_y = float(pts[152, 1]) * wh
    face_h = max(40.0, chin_y - top_y)

    hy1 = max(0, int(top_y - 0.45 * face_h))
    hy2 = max(hy1 + 4, int(top_y - 0.12 * face_h))
    hx1 = max(0, int(top_x - 0.30 * face_h))
    hx2 = min(ww, int(top_x + 0.30 * face_h))
    hair_patch = work_rgb[hy1:hy2, hx1:hx2]
    if hair_patch.size > 0:
        hair_med_rgb = np.median(hair_patch.reshape(-1, 3), axis=0)
    else:
        hair_med_rgb = np.median(brow_rgb[brow_dark_idx], axis=0)
    hair_cat = _classify_hair_color(hair_med_rgb)

    # Anchor eyebrow & beard color cleanly: warm photo lighting often shifts dark hair toward orange/blonde on tiny skin-mixed patches
    fh_color_cat = _classify_hair_color(fh_rgb)
    if hair_cat in ("black", "dark_brown") and brow_color_cat in ("blonde", "red", "light_brown"):
        brow_color_cat = "dark_brown" if hair_cat == "dark_brown" else "black"
    if hair_cat in ("grey", "white") and fh_style != "none":
        fh_color_cat = hair_cat
    elif hair_cat in ("black", "dark_brown") and fh_color_cat in ("blonde", "red", "light_brown"):
        fh_color_cat = hair_cat

    # Forehead coverage (bangs): if forehead luminance differs strongly from cheek
    fh_lab = _trimmed_median_lab(_sample_points_patches(work_lab, pts, _FOREHEAD, r_small), trim=0.15)
    has_bangs = bool((cheek_lab[0] - fh_lab[0]) > 0.14)

    return FaceAppearance(
        cheek_lab_median=[round(float(v), 4) for v in cheek_lab],
        relative_skin_lightness=round(rel_skin_l, 4),
        skin_tone_tier=skin_tier,
        eye_color_rgb=eye_rgb,
        eye_color_category=eye_cat,
        eyebrow_contrast=round(brow_contrast, 4),
        eyebrow_color_category=brow_color_cat,
        mustache_score=round(must_score, 4),
        chin_beard_score=round(chin_score, 4),
        jaw_beard_score=round(jaw_score, 4),
        facial_hair_style=fh_style,
        facial_hair_color_category=fh_color_cat,
        ageing_score=round(ageing_score, 4),
        hair_color_rgb=[int(round(float(v))) for v in hair_med_rgb],
        hair_color_category=hair_cat,
        has_bangs=has_bangs,
        skin_redness_score=round(skin_redness_score, 4),
        skin_roughness_score=round(skin_roughness_score, 4),
        skin_spot_score=round(skin_spot_score, 4),
    )
