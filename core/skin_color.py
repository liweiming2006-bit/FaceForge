"""Game-agnostic facial skin-region CIE Lab color descriptor extractor.

Samples 5 hair/eye-free facial skin regions guided by MediaPipe landmarks
(forehead, left cheek, right cheek, nose bridge, chin) and computes CIE Lab
mean/std statistics so downstream models can capture absolute skin tone &
brightness that illumination-invariant ArcFace embeddings discard.
"""

from __future__ import annotations

import cv2
import numpy as np

# Landmark anchor groups for 5 clean skin regions (MediaPipe FaceMesh 468/478 topology)
_SKIN_REGIONS: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("forehead", (10, 151, 9, 108, 337)),
    ("left_cheek", (50, 101, 118, 119, 123, 205)),
    ("right_cheek", (280, 330, 347, 348, 352, 425)),
    ("nose_bridge", (6, 197, 195, 5, 4)),
    ("chin", (152, 175, 199, 200, 428)),
)

_LEFT_EYE_OUTER = 33
_RIGHT_EYE_OUTER = 263

SKIN_DESCRIPTOR_DIM = 24  # 5 regions * 3 Lab means + 6 global (mean+std) + 3 contrast/chroma


def extract_skin_lab_descriptor(
    rgb_image: np.ndarray,
    landmarks_3d: np.ndarray,
) -> np.ndarray:
    """Compute a 24-d CIE Lab skin color descriptor from an RGB uint8 image + normalized landmarks."""
    h, w = rgb_image.shape[:2]
    pts = np.asarray(landmarks_3d, dtype=np.float32)

    # Pixel-space inter-ocular width to scale ROI patch radius consistently across crops/resolutions
    left_xy = np.array([pts[_LEFT_EYE_OUTER, 0] * w, pts[_LEFT_EYE_OUTER, 1] * h], dtype=np.float32)
    right_xy = np.array([pts[_RIGHT_EYE_OUTER, 0] * w, pts[_RIGHT_EYE_OUTER, 1] * h], dtype=np.float32)
    eye_span = float(np.linalg.norm(right_xy - left_xy))
    radius = max(3, int(round(eye_span * 0.06)))

    lab_img = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2LAB).astype(np.float32)
    # OpenCV 8-bit Lab ranges: L in [0, 255], a in [0, 255] (128 neutral), b in [0, 255] (128 neutral)
    # Normalize to standard human-interpretable scale: L in [0, 1], a/b in [-1, 1]
    lab_norm = np.empty_like(lab_img)
    lab_norm[:, :, 0] = lab_img[:, :, 0] / 255.0
    lab_norm[:, :, 1] = (lab_img[:, :, 1] - 128.0) / 128.0
    lab_norm[:, :, 2] = (lab_img[:, :, 2] - 128.0) / 128.0

    region_means: list[np.ndarray] = []
    pooled_pixels: list[np.ndarray] = []

    for _, indices in _SKIN_REGIONS:
        cx = float(np.mean(pts[list(indices), 0])) * w
        cy = float(np.mean(pts[list(indices), 1])) * h
        x1 = max(0, int(round(cx)) - radius)
        x2 = min(w, int(round(cx)) + radius + 1)
        y1 = max(0, int(round(cy)) - radius)
        y2 = min(h, int(round(cy)) + radius + 1)

        patch = lab_norm[y1:y2, x1:x2]
        if patch.size == 0:
            region_means.append(np.zeros(3, dtype=np.float32))
        else:
            flat = patch.reshape(-1, 3)
            region_means.append(flat.mean(axis=0).astype(np.float32))
            pooled_pixels.append(flat)

    if pooled_pixels:
        all_px = np.concatenate(pooled_pixels, axis=0)
        global_mean = all_px.mean(axis=0).astype(np.float32)
        global_std = all_px.std(axis=0).astype(np.float32)
    else:
        global_mean = np.zeros(3, dtype=np.float32)
        global_std = np.zeros(3, dtype=np.float32)

    forehead_l = float(region_means[0][0])
    cheeks_l = 0.5 * (float(region_means[1][0]) + float(region_means[2][0]))
    chroma = float(np.hypot(global_mean[1], global_mean[2]))
    hue_angle = float(np.arctan2(global_mean[2], global_mean[1])) / np.pi
    extra = np.array([forehead_l - cheeks_l, chroma, hue_angle], dtype=np.float32)

    desc = np.concatenate(region_means + [global_mean, global_std, extra], axis=0)
    return desc.astype(np.float32, copy=False)
