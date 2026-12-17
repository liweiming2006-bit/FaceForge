"""Unified game-agnostic facial feature extractor & batch feature caching CLI.

Usage:
    uv run python -m core.extractor --input datasets/gta/raw/male --output models/cache/male_features.npz
    uv run python -m core.extractor --input path/to/photo.webp
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

from core.insightface_extractor import InsightFaceExtractor
from core.mediapipe_extractor import MediaPipeLandmarkExtractor
from core.schema import FaceFeatures
from core.skin_color import extract_skin_lab_descriptor

IMAGE_EXTS = {".webp", ".png", ".jpg", ".jpeg", ".bmp"}


def load_image_rgb(path: Path | str) -> np.ndarray:
    """Load an image file (including WebP & Unicode Windows paths) as RGB uint8."""
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


class FaceFeatureExtractor:
    """Combines frozen InsightFace (ArcFace) and MediaPipe (3D landmarks) extractors."""

    def __init__(
        self,
        enable_insightface: bool = True,
        enable_mediapipe: bool = True,
        use_gpu: bool = True,
        insightface_model: str = "buffalo_l",
        insightface_root: Optional[Path | str] = None,
        mediapipe_model_path: Optional[Path | str] = None,
    ) -> None:
        self.insightface = (
            InsightFaceExtractor(
                model_name=insightface_model,
                model_root=insightface_root,
                use_gpu=use_gpu,
            )
            if enable_insightface
            else None
        )
        self.mediapipe = (
            MediaPipeLandmarkExtractor(model_path=mediapipe_model_path)
            if enable_mediapipe
            else None
        )

    def extract_from_rgb(self, rgb_image: np.ndarray) -> FaceFeatures:
        feats = FaceFeatures()

        if self.insightface is not None:
            res = self.insightface.extract(rgb_image)
            if res is not None:
                feats.arcface_embedding = res.embedding
                feats.bbox = res.bbox
                feats.det_score = res.det_score
                feats.pose = res.pose

        if self.mediapipe is not None:
            mp_res = self.mediapipe.extract(rgb_image)
            if mp_res is not None:
                feats.landmarks_3d = mp_res.landmarks_3d
                feats.geom_descriptor = mp_res.geom_descriptor
                feats.blendshapes = mp_res.blendshapes
                feats.skin_descriptor = extract_skin_lab_descriptor(rgb_image, mp_res.landmarks_3d)

        return feats

    def extract_from_path(self, path: Path | str) -> FaceFeatures:
        rgb = load_image_rgb(path)
        return self.extract_from_rgb(rgb)

    def close(self) -> None:
        if self.mediapipe is not None:
            self.mediapipe.close()


def extract_directory_to_npz(
    input_dir: Path | str,
    output_npz: Path | str,
    extractor: Optional[FaceFeatureExtractor] = None,
    require_both: bool = True,
    limit: Optional[int] = None,
    incremental: bool = False,
) -> dict:
    """Extract features for all images in `input_dir` and cache them to a compressed `.npz`.

    When `incremental=True` and `output_npz` already exists, already-cached `sample_ids`
    are preserved and only newly added images are processed.
    """
    in_dir = Path(input_dir)
    out_path = Path(output_npz)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(
        p for p in in_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    if limit is not None:
        image_paths = image_paths[:limit]

    existing_ids: set[str] = set()
    sample_ids: list[str] = []
    arcface_list: list[np.ndarray] = []
    geom_list: list[np.ndarray] = []
    skin_list: list[np.ndarray] = []
    det_scores: list[float] = []

    geom_isotropic = True
    if incremental and out_path.exists():
        with np.load(out_path, allow_pickle=True) as old:
            old_ids = [str(s) for s in old["sample_ids"]]
            existing_ids = set(old_ids)
            pending_paths = [p for p in image_paths if p.stem not in existing_ids]
            old_has_geom = "geom_descriptors" in old.files
            old_isotropic = bool("geom_isotropic" in old.files and bool(old["geom_isotropic"]))
            if old_has_geom and not old_isotropic:
                if pending_paths:
                    raise RuntimeError(
                        f"Refusing --incremental merge into legacy non-isotropic feature cache '{out_path}': "
                        "current MediaPipeLandmarkExtractor outputs isotropic (H/W-corrected) geometry. "
                        "Please re-extract the full directory without --incremental to avoid mixing coordinate spaces."
                    )
                geom_isotropic = False
            sample_ids.extend(old_ids)
            det_scores.extend(old["det_scores"].astype(np.float32).tolist())
            if "arcface_embeddings" in old.files:
                arcface_list.extend(list(old["arcface_embeddings"].astype(np.float32)))
            if old_has_geom:
                geom_list.extend(list(old["geom_descriptors"].astype(np.float32)))
            if "skin_descriptors" in old.files:
                skin_list.extend(list(old["skin_descriptors"].astype(np.float32)))
        image_paths = pending_paths

    owned_extractor = extractor is None
    if extractor is None and image_paths:
        extractor = FaceFeatureExtractor()

    try:
        from tqdm import tqdm

        iterator = tqdm(image_paths, desc=f"Extracting {in_dir.name}", unit="img")
    except ImportError:
        iterator = image_paths

    failed: list[str] = []

    try:
        for img_path in iterator:
            feats = extractor.extract_from_path(img_path)
            has_arc = feats.arcface_embedding is not None
            has_geo = feats.geom_descriptor is not None

            if require_both and not (has_arc and has_geo):
                failed.append(img_path.name)
                continue
            if not require_both and not (has_arc or has_geo):
                failed.append(img_path.name)
                continue

            sample_ids.append(img_path.stem)
            if has_arc:
                arcface_list.append(feats.arcface_embedding)
            if has_geo:
                geom_list.append(feats.geom_descriptor)
            if feats.skin_descriptor is not None:
                skin_list.append(feats.skin_descriptor)
            det_scores.append(feats.det_score)
    finally:
        if owned_extractor and extractor is not None:
            extractor.close()

    # Keep output deterministically sorted by sample_id
    order = np.argsort(np.array(sample_ids, dtype=object))
    sample_ids_sorted = [sample_ids[i] for i in order]
    arrays: dict[str, np.ndarray] = {
        "sample_ids": np.array(sample_ids_sorted, dtype=object),
        "det_scores": np.array([det_scores[i] for i in order], dtype=np.float32),
    }
    if arcface_list:
        arrays["arcface_embeddings"] = np.stack([arcface_list[i] for i in order], axis=0).astype(np.float32)
    if geom_list:
        arrays["geom_descriptors"] = np.stack([geom_list[i] for i in order], axis=0).astype(np.float32)
        if geom_isotropic:
            arrays["geom_isotropic"] = np.array(True)
    if skin_list:
        arrays["skin_descriptors"] = np.stack([skin_list[i] for i in order], axis=0).astype(np.float32)

    np.savez_compressed(out_path, **arrays)

    summary = {
        "input_dir": str(in_dir),
        "output_npz": str(out_path),
        "reused_cached": len(existing_ids),
        "newly_processed": len(image_paths),
        "extracted_total": len(sample_ids_sorted),
        "failed": len(failed),
        "failed_files": failed[:20],
        "arcface_dim": int(arrays["arcface_embeddings"].shape[1]) if "arcface_embeddings" in arrays else 0,
        "geom_dim": int(arrays["geom_descriptors"].shape[1]) if "geom_descriptors" in arrays else 0,
        "geom_isotropic": bool(geom_isotropic) if "geom_descriptors" in arrays else False,
        "skin_dim": int(arrays["skin_descriptors"].shape[1]) if "skin_descriptors" in arrays else 0,
    }
    summary_path = out_path.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract game-agnostic facial features (ArcFace + MediaPipe).")
    parser.add_argument("--input", type=Path, required=True, help="Single image file or directory of images")
    parser.add_argument("--output", type=Path, default=None, help="Output .npz path (required for directory mode)")
    parser.add_argument("--no-insightface", action="store_true", help="Disable InsightFace extractor")
    parser.add_argument("--no-mediapipe", action="store_true", help="Disable MediaPipe extractor")
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution")
    parser.add_argument("--limit", type=int, default=None, help="Max images to process in directory mode")
    parser.add_argument(
        "--incremental",
        action="store_true",
        help="Reuse already-cached sample_ids in --output .npz and only extract new images",
    )
    parser.add_argument(
        "--backfill-skin",
        action="store_true",
        help="Fast-path: run MediaPipe only to backfill skin_descriptors into an existing --output .npz",
    )
    args = parser.parse_args()

    if args.backfill_skin:
        if args.output is None or not args.output.exists():
            parser.error("--backfill-skin requires an existing --output .npz file")
        with np.load(args.output, allow_pickle=True) as old_npz:
            npz = {k: old_npz[k] for k in old_npz.files}
        sample_ids = [str(s) for s in npz["sample_ids"]]
        mp_ext = MediaPipeLandmarkExtractor()
        try:
            try:
                from tqdm import tqdm

                it = tqdm(sample_ids, desc="Backfilling Lab skin", unit="img")
            except ImportError:
                it = sample_ids
            skins = []
            for sid in it:
                img_path = args.input / f"{sid}.webp"
                if not img_path.exists():
                    matches = [p for p in args.input.glob(f"{sid}.*") if p.suffix.lower() in IMAGE_EXTS]
                    img_path = matches[0]
                rgb = load_image_rgb(img_path)
                mp_res = mp_ext.extract(rgb)
                if mp_res is None:
                    skins.append(np.zeros(24, dtype=np.float32))
                else:
                    skins.append(extract_skin_lab_descriptor(rgb, mp_res.landmarks_3d))
        finally:
            mp_ext.close()
        npz["skin_descriptors"] = np.stack(skins, axis=0).astype(np.float32)
        np.savez_compressed(args.output, **npz)
        print(
            json.dumps(
                {
                    "updated_npz": str(args.output),
                    "samples": len(sample_ids),
                    "skin_dim": int(npz["skin_descriptors"].shape[1]),
                },
                indent=2,
            )
        )
        return 0

    extractor = FaceFeatureExtractor(
        enable_insightface=not args.no_insightface,
        enable_mediapipe=not args.no_mediapipe,
        use_gpu=not args.cpu,
    )
    try:
        if args.input.is_file():
            feats = extractor.extract_from_path(args.input)
            print(
                json.dumps(
                    {
                        "file": str(args.input),
                        "det_score": round(feats.det_score, 4),
                        "arcface_shape": list(feats.arcface_embedding.shape) if feats.arcface_embedding is not None else None,
                        "landmarks_shape": list(feats.landmarks_3d.shape) if feats.landmarks_3d is not None else None,
                        "geom_shape": list(feats.geom_descriptor.shape) if feats.geom_descriptor is not None else None,
                        "skin_shape": list(feats.skin_descriptor.shape) if feats.skin_descriptor is not None else None,
                    },
                    indent=2,
                )
            )
            return 0

        if args.output is None:
            parser.error("--output is required when --input is a directory")
        require_both = (not args.no_insightface) and (not args.no_mediapipe)
        summary = extract_directory_to_npz(
            args.input,
            args.output,
            extractor=extractor,
            require_both=require_both,
            limit=args.limit,
            incremental=args.incremental,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0
    finally:
        extractor.close()


if __name__ == "__main__":
    sys.exit(main())
