"""PyTorch Dataset pairing cached core/ features (.npz) with GTA JSON labels."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from adapters.gta.config import FATHER_ID_TO_IDX, MOTHER_ID_TO_IDX


@dataclass
class FeatureStats:
    """Train-split standardization statistics for geometry and optional skin color blocks."""

    geom_mean: np.ndarray  # (D_geom,)
    geom_std: np.ndarray   # (D_geom,)
    skin_mean: Optional[np.ndarray] = None  # (D_skin,)
    skin_std: Optional[np.ndarray] = None   # (D_skin,)

    def normalize_geom(self, geom: np.ndarray) -> np.ndarray:
        return (geom - self.geom_mean) / np.maximum(self.geom_std, 1e-5)

    def normalize_skin(self, skin: np.ndarray) -> np.ndarray:
        if self.skin_mean is None or self.skin_std is None:
            return skin
        return (skin - self.skin_mean) / np.maximum(self.skin_std, 1e-5)


class GTAFaceDataset(Dataset):
    """In-memory dataset of (arcface + normalized geom) -> GTA head blend & 20 face features."""

    def __init__(
        self,
        arcface: np.ndarray,
        geom: np.ndarray,
        mother_idx: np.ndarray,
        father_idx: np.ndarray,
        shape_mix: np.ndarray,
        skin_mix: np.ndarray,
        face_features: np.ndarray,
        sample_ids: list[str],
        stats: FeatureStats,
        skin: Optional[np.ndarray] = None,
    ) -> None:
        self.arcface = arcface.astype(np.float32)
        self.geom = stats.normalize_geom(geom.astype(np.float32))
        parts = [self.arcface, self.geom]
        if skin is not None:
            self.skin = stats.normalize_skin(skin.astype(np.float32))
            parts.append(self.skin)
        else:
            self.skin = None
        self.x = np.concatenate(parts, axis=1).astype(np.float32)
        self.mother_idx = mother_idx.astype(np.int64)
        self.father_idx = father_idx.astype(np.int64)
        self.shape_mix = shape_mix.astype(np.float32)
        self.skin_mix = skin_mix.astype(np.float32)
        self.face_features = face_features.astype(np.float32)
        self.sample_ids = sample_ids
        self.stats = stats

    @property
    def input_dim(self) -> int:
        return int(self.x.shape[1])

    def __len__(self) -> int:
        return len(self.sample_ids)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "x": torch.from_numpy(self.x[idx]),
            "mother": torch.tensor(self.mother_idx[idx], dtype=torch.long),
            "father": torch.tensor(self.father_idx[idx], dtype=torch.long),
            "shape_mix": torch.tensor(self.shape_mix[idx], dtype=torch.float32),
            "skin_mix": torch.tensor(self.skin_mix[idx], dtype=torch.float32),
            "face_features": torch.from_numpy(self.face_features[idx]),
        }


def load_gta_splits(
    features_npz: Path | str,
    raw_dir: Path | str,
    val_ratio: float = 0.15,
    seed: int = 42,
    use_skin: bool = True,
) -> tuple[GTAFaceDataset, GTAFaceDataset, FeatureStats]:
    """Load cached .npz features and pair with raw_dir/*.json, returning (train_ds, val_ds, stats)."""
    npz = np.load(features_npz, allow_pickle=True)
    raw_path = Path(raw_dir)

    sample_ids_raw = [str(s) for s in npz["sample_ids"]]
    arcface_all = npz["arcface_embeddings"].astype(np.float32)
    geom_all = npz["geom_descriptors"].astype(np.float32)
    skin_all = (
        npz["skin_descriptors"].astype(np.float32)
        if (use_skin and "skin_descriptors" in npz)
        else None
    )

    valid_indices: list[int] = []
    mother_list: list[int] = []
    father_list: list[int] = []
    shape_list: list[float] = []
    skin_list: list[float] = []
    feat_list: list[list[float]] = []
    kept_ids: list[str] = []

    for i, sid in enumerate(sample_ids_raw):
        jp = raw_path / f"{sid}.json"
        if not jp.exists():
            continue
        rec = json.loads(jp.read_text(encoding="utf-8"))
        m_id = int(rec["mother"])
        f_id = int(rec["father"])
        if m_id not in MOTHER_ID_TO_IDX or f_id not in FATHER_ID_TO_IDX:
            continue
        valid_indices.append(i)
        mother_list.append(MOTHER_ID_TO_IDX[m_id])
        father_list.append(FATHER_ID_TO_IDX[f_id])
        shape_list.append(float(rec["shape_mix"]))
        skin_list.append(float(rec["skin_mix"]))
        feat_list.append([float(v) for v in rec["face_features"]])
        kept_ids.append(sid)

    idx_arr = np.array(valid_indices, dtype=np.int64)
    arcface = arcface_all[idx_arr]
    geom = geom_all[idx_arr]
    skin = skin_all[idx_arr] if skin_all is not None else None
    mother_idx = np.array(mother_list, dtype=np.int64)
    father_idx = np.array(father_list, dtype=np.int64)
    shape_mix = np.array(shape_list, dtype=np.float32)
    skin_mix = np.array(skin_list, dtype=np.float32)
    face_features = np.array(feat_list, dtype=np.float32)

    n = len(kept_ids)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_val = max(1, int(round(n * val_ratio)))
    val_perm = perm[:n_val]
    train_perm = perm[n_val:]

    # Compute normalization stats strictly on the training split
    stats = FeatureStats(
        geom_mean=geom[train_perm].mean(axis=0).astype(np.float32),
        geom_std=geom[train_perm].std(axis=0).astype(np.float32),
        skin_mean=skin[train_perm].mean(axis=0).astype(np.float32) if skin is not None else None,
        skin_std=skin[train_perm].std(axis=0).astype(np.float32) if skin is not None else None,
    )

    train_ds = GTAFaceDataset(
        arcface=arcface[train_perm],
        geom=geom[train_perm],
        mother_idx=mother_idx[train_perm],
        father_idx=father_idx[train_perm],
        shape_mix=shape_mix[train_perm],
        skin_mix=skin_mix[train_perm],
        face_features=face_features[train_perm],
        sample_ids=[kept_ids[i] for i in train_perm],
        stats=stats,
        skin=skin[train_perm] if skin is not None else None,
    )
    val_ds = GTAFaceDataset(
        arcface=arcface[val_perm],
        geom=geom[val_perm],
        mother_idx=mother_idx[val_perm],
        father_idx=father_idx[val_perm],
        shape_mix=shape_mix[val_perm],
        skin_mix=skin_mix[val_perm],
        face_features=face_features[val_perm],
        sample_ids=[kept_ids[i] for i in val_perm],
        stats=stats,
        skin=skin[val_perm] if skin is not None else None,
    )
    return train_ds, val_ds, stats
