"""Build the GTA visual appearance atlas index (.npz) from captured FiveM atlas images.

Reads `datasets/gta/atlas/{gender}/manifest.json`, filters out excluded/glitched IDs,
extracts game-agnostic regional signatures via `core.appearance_regions`, and writes
`models/cache/gta_{gender}_appearance_atlas.npz`.

Usage:
    .venv\\Scripts\\python.exe scripts\\build_appearance_atlas_index.py --gender male
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from adapters.gta.appearance_matcher import MALE_EYEBROW_EXCLUDE, MALE_HAIR_EXCLUDE
from core.appearance_regions import AppearanceRegionExtractor
from core.extractor import FaceFeatureExtractor, load_image_rgb


def _parse_int_set(csv: str) -> set[int]:
    out: set[int] = set()
    for tok in csv.split(","):
        tok = tok.strip()
        if tok:
            out.add(int(tok))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Build GTA appearance atlas feature index (.npz).")
    parser.add_argument("--gender", choices=["male", "female"], default="male")
    parser.add_argument("--atlas-dir", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument(
        "--extra-hair-exclude",
        type=str,
        default="",
        help="Comma-separated extra hair drawable IDs to exclude (e.g. '23,74')",
    )
    parser.add_argument(
        "--extra-brow-exclude",
        type=str,
        default="",
        help="Comma-separated extra eyebrow style IDs to exclude",
    )
    parser.add_argument(
        "--extra-beard-exclude",
        type=str,
        default="",
        help="Comma-separated extra beard style IDs to exclude",
    )
    args = parser.parse_args()

    atlas_dir = args.atlas_dir or (PROJECT_ROOT / "datasets" / "gta" / "atlas" / args.gender)
    out_path = args.out or (PROJECT_ROOT / "models" / "cache" / f"gta_{args.gender}_appearance_atlas.npz")
    manifest_path = atlas_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Atlas manifest not found: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cats = manifest.get("categories", {})

    hair_excl = (set(MALE_HAIR_EXCLUDE) if args.gender == "male" else set()) | _parse_int_set(args.extra_hair_exclude)
    brow_excl = (set(MALE_EYEBROW_EXCLUDE) if args.gender == "male" else set()) | _parse_int_set(args.extra_brow_exclude)
    beard_excl = _parse_int_set(args.extra_beard_exclude)

    ext = FaceFeatureExtractor(use_gpu=True)
    reg = AppearanceRegionExtractor(use_gpu=True)

    try:
        # Use a single reference landmarks detection from the clean baseline (hair_000 or beard_255)
        # so every atlas item on the fixed standard face is aligned identically!
        ref_candidates = [
            atlas_dir / "beard" / "beard_255.webp",
            atlas_dir / "hair" / "hair_000.webp",
            atlas_dir / "eyebrow" / "eyebrow_000.webp",
        ]
        ref_lmk = None
        for rc in ref_candidates:
            if rc.exists():
                f_ref = ext.extract_from_rgb(load_image_rgb(rc))
                if f_ref.landmarks_3d is not None:
                    ref_lmk = f_ref.landmarks_3d
                    print(f"[Index] Reference landmarks extracted from {rc.name}")
                    break
        if ref_lmk is None:
            raise RuntimeError("Failed to detect landmarks on any atlas baseline image.")

        def _extract_group(entries: list[dict], excl: set[int], label: str) -> list[tuple[int, object]]:
            results = []
            for ent in entries:
                item_id = int(ent["id"])
                if item_id in excl:
                    continue
                img_p = atlas_dir / ent["file"]
                if not img_p.exists():
                    print(f"  WARN: missing {img_p}")
                    continue
                rgb = load_image_rgb(img_p)
                # Prefer per-image landmarks if detected cleanly, fallback to fixed-face ref_lmk
                f = ext.extract_from_rgb(rgb)
                lmk = f.landmarks_3d if f.landmarks_3d is not None else ref_lmk
                sig = reg.extract(rgb, lmk)
                results.append((item_id, sig))
            print(f"[Index] Extracted {len(results)} {label} items (excluded {len(excl)} IDs)")
            return results

        hair_res = _extract_group(cats.get("hair", []), hair_excl, "hair")
        beard_res = _extract_group(cats.get("beard", []), beard_excl, "beard")
        brow_res = _extract_group(cats.get("eyebrow", []), brow_excl, "eyebrow")

        payload = {
            "hair_ids": np.array([x[0] for x in hair_res], dtype=np.int32),
            "hair_masks": np.stack([x[1].hair_mask for x in hair_res], axis=0) if hair_res else np.zeros((0, 32, 32), dtype=np.float32),
            "hair_skin_masks": np.stack([x[1].hair_skin_mask for x in hair_res], axis=0) if hair_res else np.zeros((0, 32, 32), dtype=np.float32),
            "hair_clips": np.stack([x[1].hair_clip for x in hair_res], axis=0) if hair_res else np.zeros((0, 512), dtype=np.float32),
            "hair_area_ratios": np.array([x[1].hair_area_ratio for x in hair_res], dtype=np.float32),
            "beard_ids": np.array([x[0] for x in beard_res], dtype=np.int32),
            "beard_maps": np.stack([x[1].beard_map for x in beard_res], axis=0) if beard_res else np.zeros((0, 24, 24), dtype=np.float32),
            "beard_clips": np.stack([x[1].beard_clip for x in beard_res], axis=0) if beard_res else np.zeros((0, 512), dtype=np.float32),
            "beard_densities": np.array([x[1].beard_density for x in beard_res], dtype=np.float32),
            "beard_p90s": np.array([x[1].beard_p90 for x in beard_res], dtype=np.float32),
            "brow_ids": np.array([x[0] for x in brow_res], dtype=np.int32),
            "brow_masks": np.stack([x[1].brow_mask for x in brow_res], axis=0) if brow_res else np.zeros((0, 16, 48), dtype=np.float32),
            "brow_clips": np.stack([x[1].brow_clip for x in brow_res], axis=0) if brow_res else np.zeros((0, 512), dtype=np.float32),
        }

        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_path, **payload)
        print(f"[Index] Saved atlas index -> {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")
        return 0
    finally:
        ext.close()


if __name__ == "__main__":
    sys.exit(main())
