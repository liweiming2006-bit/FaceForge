"""Extract tight-face-crop OpenCLIP embeddings for GTA raw datasets & pure parents.

Saves `<out>.npz` with keys: sample_ids (N,), clip_embeddings (N, 512) float32.
Supports incremental resume and GPU batching.

Usage:
    uv run python scripts/extract_clip_cache.py --raw-dir datasets/gta/raw/parents_male --out models/cache/gta_parents_male_clip.npz
    uv run python scripts/extract_clip_cache.py --raw-dir datasets/gta/raw/male --out models/cache/gta_male_clip.npz
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.clip_extractor import FaceCLIPExtractor, crop_aligned_face_tight
from core.extractor import load_image_rgb
from core.mediapipe_extractor import MediaPipeLandmarkExtractor


def extract_directory_clip(
    raw_dir: Path,
    out_path: Path,
    batch_size: int = 64,
    use_gpu: bool = True,
) -> None:
    image_paths = sorted(raw_dir.glob("*.webp")) + sorted(raw_dir.glob("*.jpg")) + sorted(raw_dir.glob("*.png"))
    if not image_paths:
        raise FileNotFoundError(f"No images found in {raw_dir}")

    existing_map: dict[str, np.ndarray] = {}
    if out_path.exists():
        old = np.load(out_path, allow_pickle=True)
        for sid, emb in zip(old["sample_ids"], old["clip_embeddings"]):
            existing_map[str(sid)] = emb.astype(np.float32)

    todo_paths = [p for p in image_paths if p.stem not in existing_map]
    print(f"[CLIP Cache] {raw_dir}: total={len(image_paths)}, cached={len(existing_map)}, todo={len(todo_paths)}")

    if todo_paths:
        t0 = time.time()
        mp_ext = MediaPipeLandmarkExtractor(output_blendshapes=False)
        clip_ext = FaceCLIPExtractor(use_gpu=use_gpu)
        try:
            crops: list[np.ndarray] = []
            crop_ids: list[str] = []
            failed = 0

            for idx, p in enumerate(todo_paths, 1):
                rgb = load_image_rgb(p)
                mp_res = mp_ext.extract(rgb)
                if mp_res is None:
                    # Fallback center crop if MediaPipe fails
                    h, w = rgb.shape[:2]
                    side = min(h, w)
                    y0, x0 = (h - side) // 2, (w - side) // 2
                    crop = rgb[y0 : y0 + side, x0 : x0 + side]
                    failed += 1
                else:
                    crop = crop_aligned_face_tight(rgb, mp_res.landmarks_3d)
                crops.append(crop)
                crop_ids.append(p.stem)

                if len(crops) >= batch_size:
                    embs = clip_ext.extract_crops(crops, batch_size=batch_size)
                    for sid, emb in zip(crop_ids, embs):
                        existing_map[sid] = emb
                    crops.clear()
                    crop_ids.clear()
                    if idx % 500 < batch_size or idx == len(todo_paths):
                        elapsed = time.time() - t0
                        print(f"  [{idx}/{len(todo_paths)}] elapsed={elapsed:.1f}s ({idx / max(elapsed, 1e-3):.1f} img/s)")

            if crops:
                embs = clip_ext.extract_crops(crops, batch_size=batch_size)
                for sid, emb in zip(crop_ids, embs):
                    existing_map[sid] = emb

            print(f"[CLIP Cache] Encoded {len(todo_paths)} images in {time.time() - t0:.1f}s (mp_fallback={failed})")
        finally:
            mp_ext.close()

    ordered_ids = [p.stem for p in image_paths if p.stem in existing_map]
    ordered_embs = np.stack([existing_map[sid] for sid in ordered_ids], axis=0).astype(np.float32)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        sample_ids=np.array(ordered_ids, dtype=object),
        clip_embeddings=ordered_embs,
    )
    print(f"[CLIP Cache] Saved {out_path} -> shape={ordered_embs.shape}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract tight-face-crop OpenCLIP cache.")
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--no-gpu", action="store_true")
    args = parser.parse_args()

    extract_directory_clip(args.raw_dir, args.out, batch_size=args.batch_size, use_gpu=not args.no_gpu)
    return 0


if __name__ == "__main__":
    sys.exit(main())
