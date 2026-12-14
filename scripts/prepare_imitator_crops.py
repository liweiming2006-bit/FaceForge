"""Prepare aligned 256x256 tight-face crops for Image-Level Imitator training.

Uses the exact canonical `crop_aligned_face_tight(..., out_size=256)` alignment
so GTA Imitator outputs are pixel-aligned with BiSeNet Face Parsing and OpenCLIP
crops of real target photos.

Supports incremental execution (skips already-cropped IDs).

Usage:
    uv run python scripts/prepare_imitator_crops.py --gender male
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.clip_extractor import crop_aligned_face_tight
from core.extractor import load_image_rgb
from core.mediapipe_extractor import MediaPipeLandmarkExtractor


def prepare_crops(
    raw_dir: Path,
    out_dir: Path,
    out_size: int = 256,
    jpeg_quality: int = 95,
) -> tuple[int, int, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    img_paths = sorted(raw_dir.glob("*.webp")) + sorted(raw_dir.glob("*.jpg")) + sorted(raw_dir.glob("*.png"))
    if not img_paths:
        raise FileNotFoundError(f"No images found in {raw_dir}")

    todo = [p for p in img_paths if not (out_dir / f"{p.stem}.jpg").exists()]
    print(f"[Crops {out_size}] {raw_dir}: total={len(img_paths)}, cached={len(img_paths) - len(todo)}, todo={len(todo)}")
    if not todo:
        return len(img_paths), 0, 0

    t0 = time.time()
    mp = MediaPipeLandmarkExtractor(output_blendshapes=False)
    done = 0
    fallback = 0
    try:
        for i, p in enumerate(todo, 1):
            rgb = load_image_rgb(p)
            res = mp.extract(rgb)
            if res is None:
                h, w = rgb.shape[:2]
                side = min(h, w)
                y0, x0 = (h - side) // 2, (w - side) // 2
                crop = cv2.resize(rgb[y0 : y0 + side, x0 : x0 + side], (out_size, out_size), interpolation=cv2.INTER_AREA)
                fallback += 1
            else:
                crop = crop_aligned_face_tight(rgb, res.landmarks_3d, out_size=out_size)

            bgr = cv2.cvtColor(crop, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(out_dir / f"{p.stem}.jpg"), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
            done += 1
            if i % 500 == 0 or i == len(todo):
                dt = time.time() - t0
                print(f"  [{i}/{len(todo)}] {dt:.1f}s ({i / max(dt, 1e-3):.1f} img/s, fallback={fallback})")
    finally:
        mp.close()

    return len(img_paths), done, fallback


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare aligned 256x256 crops for Imitator training.")
    parser.add_argument("--gender", choices=["male", "female"], default="male")
    parser.add_argument("--raw-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--size", type=int, default=256)
    args = parser.parse_args()

    raw_dir = args.raw_dir or (PROJECT_ROOT / "datasets" / "gta" / "raw" / args.gender)
    out_dir = args.out_dir or (PROJECT_ROOT / "datasets" / "gta" / f"crops_{args.size}" / args.gender)
    prepare_crops(raw_dir, out_dir, out_size=args.size)
    return 0


if __name__ == "__main__":
    sys.exit(main())
