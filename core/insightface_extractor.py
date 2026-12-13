"""InsightFace (ArcFace) identity embedding extractor."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np


@dataclass
class InsightFaceResult:
    embedding: np.ndarray  # (512,) float32, L2-normalized
    bbox: np.ndarray  # (4,) float32 [x1, y1, x2, y2]
    det_score: float
    kps: Optional[np.ndarray] = None  # (5, 2) float32
    pose: Optional[np.ndarray] = None  # (3,) float32


class InsightFaceExtractor:
    """Thin wrapper around InsightFace FaceAnalysis (default: buffalo_l / ArcFace)."""

    def __init__(
        self,
        model_name: str = "buffalo_l",
        model_root: Optional[Path | str] = None,
        det_size: tuple[int, int] = (640, 640),
        use_gpu: bool = True,
        allowed_modules: Optional[list[str]] = None,
    ) -> None:
        self.model_name = model_name
        self.model_root = (
            Path(model_root)
            if model_root is not None
            else Path(__file__).resolve().parent.parent / "models" / "pretrained" / "insightface"
        )
        self.det_size = det_size
        self.use_gpu = use_gpu
        # Default to detection + recognition only to minimize VRAM on 8GB GPUs.
        self.allowed_modules = allowed_modules or ["detection", "recognition"]
        self._app = None
        self._providers: list[str] = []

    @property
    def providers(self) -> list[str]:
        return list(self._providers)

    def _resolve_providers(self) -> list[str]:
        import onnxruntime as ort

        available = ort.get_available_providers()
        if self.use_gpu and "CUDAExecutionProvider" in available:
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
        return ["CPUExecutionProvider"]

    def _ensure_loaded(self) -> None:
        if self._app is not None:
            return
        from insightface.app import FaceAnalysis

        self._providers = self._resolve_providers()
        kwargs: dict = {
            "name": self.model_name,
            "providers": self._providers,
            "allowed_modules": self.allowed_modules,
        }
        if self.model_root is not None:
            self.model_root.mkdir(parents=True, exist_ok=True)
            kwargs["root"] = str(self.model_root)

        app = FaceAnalysis(**kwargs)
        ctx_id = 0 if "CUDAExecutionProvider" in self._providers else -1
        app.prepare(ctx_id=ctx_id, det_size=self.det_size)
        self._app = app

    def extract(self, rgb_image: np.ndarray) -> Optional[InsightFaceResult]:
        """Extract ArcFace embedding for the primary face in an RGB uint8 image."""
        self._ensure_loaded()
        # InsightFace expects BGR uint8 input.
        bgr = rgb_image[:, :, ::-1].copy()
        faces = self._app.get(bgr)
        if not faces:
            return None

        # Pick the primary face by bounding box area weighted by detection score.
        def _score_face(face) -> float:
            x1, y1, x2, y2 = face.bbox
            area = max(0.0, float(x2 - x1)) * max(0.0, float(y2 - y1))
            return area * float(getattr(face, "det_score", 1.0))

        best = max(faces, key=_score_face)
        emb = np.asarray(best.normed_embedding, dtype=np.float32)
        norm = float(np.linalg.norm(emb))
        if norm > 0:
            emb = emb / norm

        pose = getattr(best, "pose", None)
        return InsightFaceResult(
            embedding=emb,
            bbox=np.asarray(best.bbox, dtype=np.float32),
            det_score=float(getattr(best, "det_score", 0.0)),
            kps=np.asarray(best.kps, dtype=np.float32) if getattr(best, "kps", None) is not None else None,
            pose=np.asarray(pose, dtype=np.float32) if pose is not None else None,
        )
