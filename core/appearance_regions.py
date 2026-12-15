"""Game-agnostic regional appearance signature extractor (hair / facial hair / eyebrows).

Combines BiSeNet 19-class semantic parsing masks with neutral-background grayscale
OpenCLIP regional embeddings in canonical landmark-aligned head & face frames.
Strictly game-agnostic: contains zero game-specific IDs, labels, or mapping logic.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
import torch

from core.clip_extractor import FaceCLIPExtractor, crop_aligned_face_tight
from core.face_parsing import FaceParsingModel

# MediaPipe landmark indices for canonical head/face alignment
_LEFT_EYE_OUTER = 33
_LEFT_EYE_INNER = 133
_RIGHT_EYE_INNER = 362
_RIGHT_EYE_OUTER = 263
_NOSE_TIP = 1
_NOSE_BASE = 2
_CHIN_BOTTOM = 152
_FOREHEAD_TOP = 10
_LEFT_CHEEK = (50, 101, 118, 119, 123, 205, 206)
_RIGHT_CHEEK = (280, 330, 347, 348, 352, 425, 426)

# Outer jawline + lower cheek MediaPipe contour for lower-face beard mask
_LOWER_FACE_CONTOUR = (
    234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152,
    377, 400, 378, 379, 365, 397, 288, 361, 323, 454,
)

HEAD_CROP_SIZE = 384
HAIR_MASK_GRID = 32
BEARD_MASK_GRID = 24
BROW_MASK_H = 16
BROW_MASK_W = 48


@dataclass
class AppearanceRegionSignature:
    """Game-agnostic regional visual descriptors for hair, facial hair, and eyebrows."""

    # Hair
    hair_mask: np.ndarray            # (32, 32) float32 in [0, 1]
    hair_skin_mask: np.ndarray       # (32, 32) float32 in [0, 1] (face skin silhouette for alignment/baldness)
    hair_clip: np.ndarray            # (512,) L2-normalized float32
    hair_area_ratio: float           # hair_pixels / skin_pixels
    forehead_hair_ratio: float       # hair probability over forehead zone (bangs indicator)
    hat_ratio: float                 # hat_pixels / skin_pixels
    hair_color_rgb: Optional[list[int]]  # BiSeNet-masked median hair RGB (None if bald/no hair)

    # Facial hair / beard
    beard_map: np.ndarray            # (24, 24) float32 in [0, 1]
    beard_clip: np.ndarray           # (512,) L2-normalized float32
    beard_density: float             # mean beard intensity in lower face
    beard_p90: float                 # 90th percentile beard intensity in lower face

    # Eyebrows
    brow_mask: np.ndarray            # (16, 48) float32 in [0, 1]
    brow_clip: np.ndarray            # (512,) L2-normalized float32
    brow_glasses_overlap: float      # fraction of brow band occluded by eyeglasses


def _l2_norm(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return (v / n if n > 1e-8 else v).astype(np.float32)


def crop_aligned_head(
    rgb_image: np.ndarray,
    landmarks_3d: np.ndarray,
    out_size: int = HEAD_CROP_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate head upright into a canonical full-head frame covering hair + jaw + neck.

    Returns:
        cropped_rgb: (out_size, out_size, 3) uint8
        pts_aligned: (N, 2) float32 pixel coordinates in the cropped_rgb frame
    """
    h, w = rgb_image.shape[:2]
    pts = np.asarray(landmarks_3d, dtype=np.float32)
    pts_px = pts[:, :2] * np.array([w, h], dtype=np.float32)

    left_eye = 0.5 * (pts_px[_LEFT_EYE_OUTER] + pts_px[_LEFT_EYE_INNER])
    right_eye = 0.5 * (pts_px[_RIGHT_EYE_INNER] + pts_px[_RIGHT_EYE_OUTER])
    eye_mid = 0.5 * (left_eye + right_eye)
    chin = pts_px[_CHIN_BOTTOM]

    delta = right_eye - left_eye
    angle_deg = float(np.degrees(np.arctan2(delta[1], delta[0])))
    iod = float(np.linalg.norm(delta))
    eye_to_chin = float(np.linalg.norm(chin - eye_mid))

    # Wide full-head span: ample headroom for tall hairstyles & side margins for long hair
    head_span = max(iod * 4.5, eye_to_chin * 3.15, 64.0)
    scale = out_size / head_span

    mat = cv2.getRotationMatrix2D((float(eye_mid[0]), float(eye_mid[1])), angle_deg, scale)
    mat[0, 2] += (out_size * 0.50) - float(eye_mid[0])
    mat[1, 2] += (out_size * 0.50) - float(eye_mid[1])

    cropped = cv2.warpAffine(
        rgb_image,
        mat,
        (out_size, out_size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )

    ones = np.ones((len(pts_px), 1), dtype=np.float32)
    pts_h = np.concatenate([pts_px, ones], axis=1)
    pts_aligned = (pts_h @ mat.T).astype(np.float32)
    return cropped, pts_aligned


def _to_neutral_gray_rgb(rgb: np.ndarray, fg_mask: np.ndarray, bg_val: float = 140.0) -> np.ndarray:
    """Convert RGB to grayscale-as-RGB and composite foreground over neutral grey background."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    m = np.clip(fg_mask.astype(np.float32), 0.0, 1.0)
    comp = gray * m + bg_val * (1.0 - m)
    comp_u8 = np.clip(np.round(comp), 0, 255).astype(np.uint8)
    return np.stack([comp_u8, comp_u8, comp_u8], axis=-1)


def _pad_to_square(img: np.ndarray, pad_val: int = 140) -> np.ndarray:
    h, w = img.shape[:2]
    if h == w:
        return img
    s = max(h, w)
    out = np.full((s, s, img.shape[2]), pad_val, dtype=img.dtype)
    y0 = (s - h) // 2
    x0 = (s - w) // 2
    out[y0 : y0 + h, x0 : x0 + w] = img
    return out


def _compute_beard_map(
    head_rgb: np.ndarray,
    pts_aligned: np.ndarray,
    probs_head: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Compute canonical lower-face beard density map (24x24) and neutral-bg lower-face crop (224x224)."""
    sz = head_rgb.shape[0]
    nose_base = pts_aligned[_NOSE_BASE]
    chin = pts_aligned[_CHIN_BOTTOM]
    eye_mid_x = 0.5 * (pts_aligned[_LEFT_EYE_OUTER, 0] + pts_aligned[_RIGHT_EYE_OUTER, 0])

    lower_h = max(24.0, float(chin[1] - nose_base[1]))
    cx = float(eye_mid_x)
    y1 = max(0, int(round(float(nose_base[1]) - 0.08 * lower_h)))
    y2 = min(sz, int(round(float(chin[1]) + 0.24 * lower_h)))
    half_w = int(round(0.92 * lower_h))
    x1 = max(0, int(round(cx)) - half_w)
    x2 = min(sz, int(round(cx)) + half_w)

    # Clean cheek Lab & texture reference
    lab = cv2.cvtColor(head_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab_L = lab[:, :, 0] / 255.0
    lab_a = (lab[:, :, 1] - 128.0) / 128.0
    lab_b = (lab[:, :, 2] - 128.0) / 128.0
    chroma = np.hypot(lab_a, lab_b)
    gray = cv2.cvtColor(head_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    lap_abs = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
    local_tex = cv2.GaussianBlur(lap_abs, (9, 9), 0)

    cheek_vals_L, cheek_vals_c, cheek_vals_tex = [], [], []
    r = max(3, int(round(sz * 0.018)))
    for idx in _LEFT_CHEEK + _RIGHT_CHEEK:
        px, py = int(round(pts_aligned[idx, 0])), int(round(pts_aligned[idx, 1]))
        cx1, cx2 = max(0, px - r), min(sz, px + r + 1)
        cy1, cy2 = max(0, py - r), min(sz, py + r + 1)
        if cx2 > cx1 and cy2 > cy1:
            cheek_vals_L.append(lab_L[cy1:cy2, cx1:cx2].ravel())
            cheek_vals_c.append(chroma[cy1:cy2, cx1:cx2].ravel())
            cheek_vals_tex.append(local_tex[cy1:cy2, cx1:cx2].ravel())

    if cheek_vals_L:
        cL = np.concatenate(cheek_vals_L)
        order = np.argsort(cL)
        lo, hi = int(len(order) * 0.15), max(1, int(len(order) * 0.85))
        cheek_L = float(np.median(cL[order[lo:hi]]))
        cheek_c = float(np.median(np.concatenate(cheek_vals_c)[order[lo:hi]]))
        cheek_tex = max(2.0, float(np.median(np.concatenate(cheek_vals_tex)[order[lo:hi]])))
    else:
        cheek_L, cheek_c, cheek_tex = 0.65, 0.12, 3.0

    # Pixel-wise beard intensity: distinguish real facial hair (high texture OR strong darkening)
    # from smooth jawline/under-chin shadows (moderate darkening with low texture).
    rel_dark = np.clip((cheek_L - lab_L) / max(cheek_L, 0.25), 0.0, 1.0)
    tex_ratio = local_tex / cheek_tex
    # Strong darkening alone (dense dark beard) OR moderate darkening backed by hair texture
    strong_dark = np.clip((rel_dark - 0.22) * 2.5, 0.0, 1.0)
    textured_dark = np.clip((rel_dark - 0.08) * 2.2, 0.0, 1.0) * np.clip((tex_ratio - 1.25) / 1.2, 0.0, 1.0)
    # White/grey/light beard: strong texture energy even without darkening
    white_tex = np.clip((tex_ratio - 1.85) / 2.2, 0.0, 1.0) * np.clip(1.0 - np.abs(chroma - cheek_c) * 0.0, 0.0, 1.0)
    desat = np.clip((cheek_c - chroma) / max(cheek_c, 0.03), 0.0, 1.0)
    white_sig = np.maximum(white_tex * 0.55, desat * np.clip((tex_ratio - 1.35) / 1.5, 0.0, 1.0) * 0.85)
    beard_raw = np.clip(np.maximum(strong_dark, textured_dark) + white_sig, 0.0, 1.0)

    # Build lower-face jaw polygon eroded slightly inward to avoid outer jaw-silhouette shadow
    poly = pts_aligned[list(_LOWER_FACE_CONTOUR)].copy()
    jaw_poly_mask = np.zeros((sz, sz), dtype=np.float32)
    cv2.fillPoly(jaw_poly_mask, [np.round(poly).astype(np.int32)], 1.0)
    jaw_poly_mask = cv2.erode(jaw_poly_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))

    # BiSeNet semantic masks (resize from parse_size -> sz)
    skin_p = cv2.resize(probs_head[1], (sz, sz), interpolation=cv2.INTER_LINEAR)
    hair_p = cv2.resize(probs_head[17], (sz, sz), interpolation=cv2.INTER_LINEAR)
    nose_p = cv2.resize(probs_head[10], (sz, sz), interpolation=cv2.INTER_LINEAR)
    mouth_p = cv2.resize(probs_head[11] + probs_head[12] + probs_head[13], (sz, sz), interpolation=cv2.INTER_LINEAR)
    # Dilate mouth & nose masks slightly to suppress lip-edge / nostril shadows
    mouth_dil = cv2.dilate(mouth_p, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    nose_dil = cv2.dilate(nose_p, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))

    valid_beard_zone = jaw_poly_mask * np.clip(skin_p + hair_p, 0.0, 1.0) * (1.0 - np.clip(mouth_dil + nose_dil, 0.0, 1.0))
    beard_clean = beard_raw * valid_beard_zone

    roi_map = beard_clean[y1:y2, x1:x2]
    if roi_map.size == 0:
        beard_grid = np.zeros((BEARD_MASK_GRID, BEARD_MASK_GRID), dtype=np.float32)
    else:
        beard_grid = cv2.resize(roi_map, (BEARD_MASK_GRID, BEARD_MASK_GRID), interpolation=cv2.INTER_AREA).astype(np.float32)

    # Neutral-bg grayscale lower-face crop for CLIP
    fg_lower = jaw_poly_mask * np.clip(skin_p + hair_p + mouth_p + nose_p, 0.0, 1.0)
    gray_lower = _to_neutral_gray_rgb(head_rgb, fg_lower, bg_val=140.0)
    roi_clip = gray_lower[y1:y2, x1:x2]
    if roi_clip.size == 0:
        roi_clip = np.full((224, 224, 3), 140, dtype=np.uint8)
    else:
        roi_clip = cv2.resize(_pad_to_square(roi_clip, 140), (224, 224), interpolation=cv2.INTER_AREA)

    density = float(beard_grid.mean())
    p90 = float(np.percentile(beard_grid, 90))
    return beard_grid, roi_clip, density, p90


class AppearanceRegionExtractor:
    """Game-agnostic regional feature extractor combining BiSeNet + OpenCLIP."""

    def __init__(
        self,
        parser_net: Optional[FaceParsingModel] = None,
        clip_ext: Optional[FaceCLIPExtractor] = None,
        use_gpu: bool = True,
    ) -> None:
        self.device = torch.device("cuda" if (use_gpu and torch.cuda.is_available()) else "cpu")
        self.parser_net = parser_net if parser_net is not None else FaceParsingModel(parse_size=512, device=self.device)
        self.clip_ext = clip_ext if clip_ext is not None else FaceCLIPExtractor(use_gpu=use_gpu)

    @torch.no_grad()
    def extract(self, rgb_image: np.ndarray, landmarks_3d: np.ndarray) -> AppearanceRegionSignature:
        # 1. Canonical full-head crop + BiSeNet parsing
        head_rgb, pts_head = crop_aligned_head(rgb_image, landmarks_3d, out_size=HEAD_CROP_SIZE)
        head_parse = self.parser_net.parse_rgb_numpy(head_rgb)
        probs_head = head_parse["probs"][0].detach().cpu().numpy().astype(np.float32)  # (19, P, P)
        ps = probs_head.shape[1]

        hair_p = probs_head[17]
        skin_p = probs_head[1]
        hat_p = probs_head[18]
        skin_sum = max(float(skin_p.sum()), 100.0)
        hair_area_ratio = float(hair_p.sum() / skin_sum)
        hat_ratio = float(hat_p.sum() / skin_sum)

        # Forehead hair ratio (bangs): sample region between brows and top of forehead
        fh_pt = pts_head[_FOREHEAD_TOP] * (float(ps) / HEAD_CROP_SIZE)
        eye_y = 0.5 * (pts_head[_LEFT_EYE_OUTER, 1] + pts_head[_RIGHT_EYE_OUTER, 1]) * (float(ps) / HEAD_CROP_SIZE)
        fh_span = max(8.0, float(eye_y - fh_pt[1]))
        fy1 = max(0, int(round(float(fh_pt[1]) - 0.15 * fh_span)))
        fy2 = min(ps, int(round(float(eye_y) - 0.30 * fh_span)))
        fx1 = max(0, int(round(float(fh_pt[0]) - 0.70 * fh_span)))
        fx2 = min(ps, int(round(float(fh_pt[0]) + 0.70 * fh_span)))
        forehead_hair_ratio = float(hair_p[fy1:fy2, fx1:fx2].mean()) if (fy2 > fy1 and fx2 > fx1) else 0.0

        # Downsampled hair + skin spatial grids (upper 88% of head frame)
        y_cut = int(round(ps * 0.89))
        x_pad = int(round(ps * 0.05))
        hair_mask = cv2.resize(hair_p[:y_cut, x_pad : ps - x_pad], (HAIR_MASK_GRID, HAIR_MASK_GRID), interpolation=cv2.INTER_AREA).astype(np.float32)
        hair_skin_mask = cv2.resize(skin_p[:y_cut, x_pad : ps - x_pad], (HAIR_MASK_GRID, HAIR_MASK_GRID), interpolation=cv2.INTER_AREA).astype(np.float32)

        # BiSeNet-masked median hair color RGB
        hair_p_full = cv2.resize(hair_p, (HEAD_CROP_SIZE, HEAD_CROP_SIZE), interpolation=cv2.INTER_LINEAR)
        hair_px = head_rgb[hair_p_full > 0.65]
        if len(hair_px) >= 80:
            med_rgb = np.median(hair_px, axis=0)
            hair_color_rgb: Optional[list[int]] = [int(round(float(v))) for v in med_rgb]
        else:
            hair_color_rgb = None

        # Neutral-bg grayscale upper-head crop for Hair OpenCLIP (no flip so parting side is preserved)
        fg_head = np.clip(
            hair_p + skin_p + probs_head[2] + probs_head[3] + probs_head[4] + probs_head[5]
            + probs_head[7] + probs_head[8] + probs_head[10] + probs_head[11] + probs_head[12] + probs_head[13],
            0.0,
            1.0,
        )
        fg_head_full = cv2.resize(fg_head, (HEAD_CROP_SIZE, HEAD_CROP_SIZE), interpolation=cv2.INTER_LINEAR)
        gray_head = _to_neutral_gray_rgb(head_rgb, fg_head_full, bg_val=140.0)
        hy1, hy2 = int(HEAD_CROP_SIZE * 0.02), int(HEAD_CROP_SIZE * 0.86)
        hx1, hx2 = int(HEAD_CROP_SIZE * 0.08), int(HEAD_CROP_SIZE * 0.92)
        hair_clip_img = cv2.resize(gray_head[hy1:hy2, hx1:hx2], (224, 224), interpolation=cv2.INTER_AREA)

        # 2. Lower-face beard map + neutral-bg crop
        beard_map, beard_clip_img, beard_density, beard_p90 = _compute_beard_map(head_rgb, pts_head, probs_head)

        # 3. Canonical tight face crop + BiSeNet eyebrow band
        tight_rgb = crop_aligned_face_tight(rgb_image, landmarks_3d, out_size=256)
        tight_parse = self.parser_net.parse_rgb_numpy(tight_rgb)
        probs_tight = tight_parse["probs"][0].detach().cpu().numpy().astype(np.float32)  # (19, P, P)
        pts_s = probs_tight.shape[1]

        brow_p = np.clip(probs_tight[2] + probs_tight[3], 0.0, 1.0)
        eye_g_p = probs_tight[6]
        # In crop_aligned_face_tight(256), eye_mid is at (0.50, 0.36) -> brows sit at y in [0.14, 0.36]
        by1, by2 = int(pts_s * 0.14), int(pts_s * 0.36)
        bx1, bx2 = int(pts_s * 0.10), int(pts_s * 0.90)
        brow_band_p = brow_p[by1:by2, bx1:bx2]
        brow_mask = cv2.resize(brow_band_p, (BROW_MASK_W, BROW_MASK_H), interpolation=cv2.INTER_AREA).astype(np.float32)
        brow_glasses_overlap = float(eye_g_p[by1:by2, bx1:bx2].mean())

        # Grayscale eyebrow band padded to square for CLIP
        fg_brow = np.clip(probs_tight[1] + brow_p + probs_tight[4] + probs_tight[5], 0.0, 1.0)
        fg_brow_256 = cv2.resize(fg_brow, (256, 256), interpolation=cv2.INTER_LINEAR)
        gray_tight = _to_neutral_gray_rgb(tight_rgb, fg_brow_256, bg_val=140.0)
        brow_roi = gray_tight[int(256 * 0.14) : int(256 * 0.39), int(256 * 0.10) : int(256 * 0.90)]
        brow_clip_img = cv2.resize(_pad_to_square(brow_roi, 140), (224, 224), interpolation=cv2.INTER_AREA)

        # Single batched OpenCLIP pass for all 3 regions (with flip TTA for symmetric beard & brow)
        clip_batch = [
            hair_clip_img,
            beard_clip_img,
            beard_clip_img[:, ::-1, :].copy(),
            brow_clip_img,
            brow_clip_img[:, ::-1, :].copy(),
        ]
        embs = self.clip_ext.extract_crops(clip_batch, batch_size=5)
        hair_clip = _l2_norm(embs[0])
        beard_clip = _l2_norm(embs[1] + embs[2])
        brow_clip = _l2_norm(embs[3] + embs[4])

        return AppearanceRegionSignature(
            hair_mask=hair_mask,
            hair_skin_mask=hair_skin_mask,
            hair_clip=hair_clip,
            hair_area_ratio=round(hair_area_ratio, 4),
            forehead_hair_ratio=round(forehead_hair_ratio, 4),
            hat_ratio=round(hat_ratio, 4),
            hair_color_rgb=hair_color_rgb,
            beard_map=beard_map,
            beard_clip=beard_clip,
            beard_density=round(beard_density, 4),
            beard_p90=round(beard_p90, 4),
            brow_mask=brow_mask,
            brow_clip=brow_clip,
            brow_glasses_overlap=round(brow_glasses_overlap, 4),
        )
