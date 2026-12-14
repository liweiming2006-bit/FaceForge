"""Game-agnostic cross-domain facial semantic extractor powered by OpenCLIP.

Why tight face-crop CLIP?
  ArcFace is trained for same-domain real-photo identity verification and degrades
  sharply across the Real-Photo -> stylized 3D game-render gap (especially for
  East Asian faces vs Western game head meshes). OpenCLIP ViT-B-16 sees both
  real photographs and 3D game/CG portraits during pretraining, preserving
  ethnicity, age, and global facial structure across rendering styles.

To prevent clothing, hairstyles, and backgrounds from dominating the embedding,
we align and tightly crop the inner face (brows -> chin, temple -> temple) using
MediaPipe landmarks before encoding.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CLIP_CACHE_DIR = PROJECT_ROOT / "models" / "pretrained" / "openclip"
DEFAULT_CLIP_MODEL = "ViT-B-16"
DEFAULT_CLIP_PRETRAINED = "openai"

# MediaPipe landmark anchors for canonical tight face crop
_LEFT_EYE_OUTER = 33
_LEFT_EYE_INNER = 133
_RIGHT_EYE_INNER = 362
_RIGHT_EYE_OUTER = 263
_CHIN_BOTTOM = 152


def crop_aligned_face_tight(
    rgb_image: np.ndarray,
    landmarks_3d: np.ndarray,
    out_size: int = 224,
) -> np.ndarray:
    """Rotate face upright and tightly crop the inner face (minimizes background/hair/clothes)."""
    h, w = rgb_image.shape[:2]
    pts = np.asarray(landmarks_3d, dtype=np.float32)

    left_eye = 0.5 * (pts[_LEFT_EYE_OUTER, :2] + pts[_LEFT_EYE_INNER, :2]) * np.array([w, h], dtype=np.float32)
    right_eye = 0.5 * (pts[_RIGHT_EYE_INNER, :2] + pts[_RIGHT_EYE_OUTER, :2]) * np.array([w, h], dtype=np.float32)
    eye_mid = 0.5 * (left_eye + right_eye)
    chin = pts[_CHIN_BOTTOM, :2] * np.array([w, h], dtype=np.float32)

    delta = right_eye - left_eye
    angle_deg = float(np.degrees(np.arctan2(delta[1], delta[0])))
    iod = float(np.linalg.norm(delta))
    eye_to_chin = float(np.linalg.norm(chin - eye_mid))

    # Tight square box centered slightly below eye line (covers brow -> chin, minimizes hair/collar)
    face_span = max(iod * 2.25, eye_to_chin * 1.55, 32.0)
    scale = out_size / face_span

    # Build affine transform: rotate around eye_mid, scale, place eye_mid at (0.5, 0.36) of output box
    mat = cv2.getRotationMatrix2D((float(eye_mid[0]), float(eye_mid[1])), angle_deg, scale)
    mat[0, 2] += (out_size * 0.50) - float(eye_mid[0])
    mat[1, 2] += (out_size * 0.36) - float(eye_mid[1])

    cropped = cv2.warpAffine(
        rgb_image,
        mat,
        (out_size, out_size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return cropped


class FaceCLIPExtractor:
    """Extracts L2-normalized 512-d OpenCLIP embeddings from tight-cropped faces."""

    def __init__(
        self,
        model_name: str = DEFAULT_CLIP_MODEL,
        pretrained: str = DEFAULT_CLIP_PRETRAINED,
        cache_dir: Optional[Path | str] = None,
        use_gpu: bool = True,
    ) -> None:
        self.model_name = model_name
        self.pretrained = pretrained
        self.cache_dir = Path(cache_dir) if cache_dir is not None else DEFAULT_CLIP_CACHE_DIR
        self.device = torch.device("cuda" if (use_gpu and torch.cuda.is_available()) else "cpu")
        self._model = None
        self._preprocess = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import open_clip

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        model, _, preprocess = open_clip.create_model_and_transforms(
            self.model_name,
            pretrained=self.pretrained,
            cache_dir=str(self.cache_dir),
            device=self.device,
        )
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        self._model = model
        self._preprocess = preprocess
        self._clip_mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=self.device).view(1, 3, 1, 1)
        self._clip_std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=self.device).view(1, 3, 1, 1)

    def encode_tensor(self, img_01: torch.Tensor) -> torch.Tensor:
        """Differentiable OpenCLIP encoding for `(B, 3, H, W)` RGB tensor in `[0, 1]` -> `(B, 512)` L2-normalized."""
        self._ensure_loaded()
        assert self._model is not None
        x = img_01
        if x.shape[-2:] != (224, 224):
            x = torch.nn.functional.interpolate(x, size=(224, 224), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
        x = (x - self._clip_mean.to(x.dtype)) / self._clip_std.to(x.dtype)
        feats = self._model.encode_image(x)
        feats = feats.float()
        return feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-8)

    @torch.no_grad()
    def extract_crops(self, crops_rgb: list[np.ndarray], batch_size: int = 64) -> np.ndarray:
        """Encode a list of HxWx3 RGB tight face crops -> (N, 512) L2-normalized float32."""
        if not crops_rgb:
            return np.zeros((0, 512), dtype=np.float32)
        self._ensure_loaded()
        assert self._model is not None and self._preprocess is not None

        outs: list[np.ndarray] = []
        for i in range(0, len(crops_rgb), batch_size):
            batch_imgs = [self._preprocess(Image.fromarray(c)) for c in crops_rgb[i : i + batch_size]]
            tensor = torch.stack(batch_imgs, dim=0).to(self.device)
            with torch.amp.autocast(device_type=self.device.type, enabled=(self.device.type == "cuda")):
                feats = self._model.encode_image(tensor)
            feats = feats.float()
            feats = feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            outs.append(feats.cpu().numpy().astype(np.float32))
        return np.concatenate(outs, axis=0)

    def extract_from_rgb(
        self,
        rgb_image: np.ndarray,
        landmarks_3d: np.ndarray,
        use_flip_tta: bool = True,
    ) -> np.ndarray:
        """Align, tight-crop, and encode a single RGB image -> (512,) L2-normalized float32."""
        crop = crop_aligned_face_tight(rgb_image, landmarks_3d)
        if use_flip_tta:
            crops = [crop, crop[:, ::-1, :].copy()]
            embs = self.extract_crops(crops, batch_size=2)
            emb = embs[0] + embs[1]
            n = float(np.linalg.norm(emb))
            return (emb / n if n > 1e-8 else emb).astype(np.float32)
        return self.extract_crops([crop], batch_size=1)[0]
