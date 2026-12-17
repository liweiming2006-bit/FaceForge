"""MediaPipe FaceLandmarker 3D landmark & canonical geometric descriptor extractor."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

# Curated 68 structurally salient MediaPipe FaceMesh landmark indices covering:
# silhouette/jaw, chin, eyebrows, eyes, nose bridge/tip/wings, cheekbones, lips.
SALIENT_LANDMARK_INDICES: tuple[int, ...] = (
    # Jawline & chin (17)
    234, 93, 132, 58, 172, 136, 150, 176, 152, 400, 379, 365, 397, 288, 361, 323, 454,
    # Left eyebrow (5) & Right eyebrow (5)
    70, 63, 105, 66, 107,
    336, 296, 334, 293, 300,
    # Nose bridge, tip & alar wings (11)
    168, 6, 197, 195, 5, 4, 1, 98, 97, 326, 327,
    # Left eye (6) & Right eye (6)
    33, 160, 158, 133, 153, 144,
    362, 385, 387, 263, 373, 380,
    # Cheekbones (4)
    116, 123, 345, 352,
    # Outer & inner lips (14)
    61, 40, 37, 0, 267, 270, 291, 321, 314, 17, 84, 91, 13, 14,
)

# Canonical anchor indices for translation/scale normalization
_LEFT_EYE_OUTER = 33
_LEFT_EYE_INNER = 133
_RIGHT_EYE_INNER = 362
_RIGHT_EYE_OUTER = 263
_NOSE_BRIDGE = 168
_NOSE_TIP = 1
_NOSE_LEFT = 98
_NOSE_RIGHT = 327
_MOUTH_LEFT = 61
_MOUTH_RIGHT = 291
_UPPER_LIP_TOP = 0
_UPPER_LIP_BOTTOM = 13
_LOWER_LIP_TOP = 14
_LOWER_LIP_BOTTOM = 17
_CHIN_BOTTOM = 152
_FOREHEAD_TOP = 10
_JAW_LEFT = 172
_JAW_RIGHT = 397
_CHEEK_LEFT = 234
_CHEEK_RIGHT = 454
_LEFT_BROW_MID = 105
_RIGHT_BROW_MID = 334
_LEFT_EYE_TOP = 159
_LEFT_EYE_BOTTOM = 145
_RIGHT_EYE_TOP = 386
_RIGHT_EYE_BOTTOM = 374

DEFAULT_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)


@dataclass
class MediaPipeResult:
    landmarks_3d: np.ndarray  # (478|468, 3) float32 in image-normalized coords
    geom_descriptor: np.ndarray  # (222,) float32 canonicalized coords + facial ratios
    blendshapes: Optional[np.ndarray] = None  # (52,) float32


def compute_canonical_geometry(
    landmarks_3d: np.ndarray,
    image_shape: Optional[tuple[int, int]] = None,
) -> np.ndarray:
    """Build a translation-, scale-, and aspect-ratio-invariant geometric descriptor.

    Returns a 1D float32 vector of length 68*3 + 18 = 222:
      - 68 salient 3D landmarks centered at inter-ocular midpoint and scaled by IOD
      - 18 explicit facial proportion ratios normalized by inter-ocular distance (IOD)

    When `image_shape=(H, W)` is provided, converts MediaPipe's `[0, 1]` normalized
    `(x, y, z)` coordinates to isotropic metric coordinates `(x, y * H / W, z)` before
    roll alignment and distance calculations so portrait vs landscape aspect ratios
    never distort vertical facial proportions.
    """
    pts = np.asarray(landmarks_3d, dtype=np.float32).copy()
    if image_shape is not None and len(image_shape) >= 2:
        h, w = float(image_shape[0]), float(image_shape[1])
        if h > 0.0 and w > 0.0:
            pts[:, 1] *= h / w
    left_eye_center = 0.5 * (pts[_LEFT_EYE_OUTER] + pts[_LEFT_EYE_INNER])
    right_eye_center = 0.5 * (pts[_RIGHT_EYE_OUTER] + pts[_RIGHT_EYE_INNER])
    eye_mid = 0.5 * (left_eye_center + right_eye_center)

    iod = float(np.linalg.norm(right_eye_center[:2] - left_eye_center[:2]))
    scale = max(iod, 1e-5)

    # Rotate 2D plane so the eye line is horizontal (removes small head roll).
    delta = right_eye_center[:2] - left_eye_center[:2]
    angle = -float(np.arctan2(delta[1], delta[0]))
    c, s = float(np.cos(angle)), float(np.sin(angle))
    rot = np.array([[c, -s], [s, c]], dtype=np.float32)

    centered = (pts - eye_mid) / scale
    centered_xy = centered[:, :2] @ rot.T
    canonical = np.concatenate([centered_xy, centered[:, 2:3]], axis=1)

    salient_flat = canonical[list(SALIENT_LANDMARK_INDICES)].ravel()

    def _dist(i: int, j: int) -> float:
        return float(np.linalg.norm(canonical[i, :2] - canonical[j, :2]))

    def _dy(i: int, j: int) -> float:
        return float(canonical[i, 1] - canonical[j, 1])

    ratios = np.array(
        [
            _dist(_NOSE_LEFT, _NOSE_RIGHT),  # nose width / IOD
            _dist(_NOSE_BRIDGE, _NOSE_TIP),  # nose length / IOD
            float(canonical[_NOSE_TIP, 2] - canonical[_NOSE_BRIDGE, 2]),  # nose protrusion
            _dist(_LEFT_EYE_OUTER, _LEFT_EYE_INNER),  # left eye width
            _dist(_RIGHT_EYE_INNER, _RIGHT_EYE_OUTER),  # right eye width
            _dist(_LEFT_EYE_TOP, _LEFT_EYE_BOTTOM),  # left eye openness
            _dist(_RIGHT_EYE_TOP, _RIGHT_EYE_BOTTOM),  # right eye openness
            _dist(_LEFT_EYE_INNER, _RIGHT_EYE_INNER),  # inner eye spacing
            _dy(_LEFT_EYE_TOP, _LEFT_BROW_MID),  # left brow height
            _dy(_RIGHT_EYE_TOP, _RIGHT_BROW_MID),  # right brow height
            _dist(_MOUTH_LEFT, _MOUTH_RIGHT),  # mouth width
            _dist(_UPPER_LIP_TOP, _UPPER_LIP_BOTTOM),  # upper lip thickness
            _dist(_LOWER_LIP_TOP, _LOWER_LIP_BOTTOM),  # lower lip thickness
            _dy(_UPPER_LIP_TOP, _NOSE_TIP),  # philtrum length
            _dist(_CHEEK_LEFT, _CHEEK_RIGHT),  # cheekbone width
            _dist(_JAW_LEFT, _JAW_RIGHT),  # jaw width
            _dy(_CHIN_BOTTOM, _LOWER_LIP_BOTTOM),  # chin height
            _dist(_FOREHEAD_TOP, _CHIN_BOTTOM),  # total face height
        ],
        dtype=np.float32,
    )

    return np.concatenate([salient_flat, ratios], axis=0).astype(np.float32, copy=False)


class MediaPipeLandmarkExtractor:
    """Extracts 3D facial landmarks via MediaPipe Tasks FaceLandmarker (or legacy FaceMesh)."""

    def __init__(
        self,
        model_path: Optional[Path | str] = None,
        output_blendshapes: bool = True,
    ) -> None:
        self.model_path = Path(model_path) if model_path is not None else (
            Path(__file__).resolve().parent.parent / "models" / "pretrained" / "face_landmarker.task"
        )
        self.output_blendshapes = output_blendshapes
        self._mode: Optional[str] = None
        self._landmarker = None

    def _ensure_loaded(self) -> None:
        if self._landmarker is not None:
            return
        import mediapipe as mp

        # Prefer modern MediaPipe Tasks API when model file exists
        if self.model_path.exists():
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision

            options = vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(self.model_path)),
                running_mode=vision.RunningMode.IMAGE,
                num_faces=1,
                output_face_blendshapes=self.output_blendshapes,
                output_facial_transformation_matrixes=False,
            )
            self._landmarker = vision.FaceLandmarker.create_from_options(options)
            self._mode = "tasks"
            return

        # Fallback to legacy mp.solutions.face_mesh if available in installed mediapipe
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
            self._landmarker = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=True,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5,
            )
            self._mode = "legacy"
            return

        raise FileNotFoundError(
            f"MediaPipe FaceLandmarker model not found at '{self.model_path}'. "
            f"Download it from {DEFAULT_LANDMARKER_URL} and save it to '{self.model_path}'."
        )

    def extract(self, rgb_image: np.ndarray) -> Optional[MediaPipeResult]:
        """Extract 3D landmarks and canonical geometric descriptor from an RGB uint8 image."""
        self._ensure_loaded()
        rgb = np.ascontiguousarray(rgb_image, dtype=np.uint8)

        if self._mode == "tasks":
            import mediapipe as mp

            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            res = self._landmarker.detect(mp_img)
            if not res.face_landmarks:
                return None
            lm = res.face_landmarks[0]
            coords = np.array([[p.x, p.y, p.z] for p in lm], dtype=np.float32)
            blendshapes = None
            if res.face_blendshapes:
                blendshapes = np.array(
                    [b.score for b in res.face_blendshapes[0]], dtype=np.float32
                )
            return MediaPipeResult(
                landmarks_3d=coords,
                geom_descriptor=compute_canonical_geometry(coords, image_shape=rgb.shape[:2]),
                blendshapes=blendshapes,
            )

        # Legacy mp.solutions.face_mesh path
        res = self._landmarker.process(rgb)
        if not res.multi_face_landmarks:
            return None
        lm = res.multi_face_landmarks[0].landmark
        coords = np.array([[p.x, p.y, p.z] for p in lm], dtype=np.float32)
        return MediaPipeResult(
            landmarks_3d=coords,
            geom_descriptor=compute_canonical_geometry(coords, image_shape=rgb.shape[:2]),
            blendshapes=None,
        )

    def close(self) -> None:
        if self._landmarker is not None and hasattr(self._landmarker, "close"):
            self._landmarker.close()
            self._landmarker = None
