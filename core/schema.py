"""Data structures for game-agnostic facial features."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class FaceFeatures:
    """Extracted game-agnostic identity and geometry features for a single face."""

    arcface_embedding: Optional[np.ndarray] = None  # shape: (512,), float32, L2-normalized
    landmarks_3d: Optional[np.ndarray] = None  # shape: (478|468, 3), float32
    geom_descriptor: Optional[np.ndarray] = None  # shape: (D,), float32, scale/shift invariant
    skin_descriptor: Optional[np.ndarray] = None  # shape: (24,), float32, CIE Lab skin stats
    blendshapes: Optional[np.ndarray] = None  # shape: (52,), float32
    det_score: float = 0.0
    bbox: Optional[np.ndarray] = None  # shape: (4,), float32 [x1, y1, x2, y2]
    pose: Optional[np.ndarray] = None  # shape: (3,), float32 [pitch, yaw, roll]

    @property
    def has_identity(self) -> bool:
        return self.arcface_embedding is not None

    @property
    def has_geometry(self) -> bool:
        return self.geom_descriptor is not None

    def to_vector(
        self,
        include_identity: bool = True,
        include_geometry: bool = True,
        include_skin: bool = True,
    ) -> np.ndarray:
        """Concatenate requested feature blocks into a flat float32 vector."""
        parts: list[np.ndarray] = []
        if include_identity:
            if self.arcface_embedding is None:
                raise ValueError("arcface_embedding is missing")
            parts.append(self.arcface_embedding.astype(np.float32, copy=False).ravel())
        if include_geometry:
            if self.geom_descriptor is None:
                raise ValueError("geom_descriptor is missing")
            parts.append(self.geom_descriptor.astype(np.float32, copy=False).ravel())
        if include_skin and self.skin_descriptor is not None:
            parts.append(self.skin_descriptor.astype(np.float32, copy=False).ravel())
        if not parts:
            raise ValueError("At least one feature block must be included")
        return np.concatenate(parts, axis=0)
