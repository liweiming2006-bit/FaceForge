"""Capture official GTA V / FiveM appearance atlas (hair / beard / eyebrow) on a fixed standard face.

Uses the existing FiveM `ff_bridge` pipelined capture loop (1-frame lag aligned).
Outputs:
  - datasets/gta/atlas/{gender}/hair/hair_{drawable:03d}.webp
  - datasets/gta/atlas/{gender}/beard/beard_{style:03d}.webp  (255 = Clean Shaven, 0..28 = 29 beards)
  - datasets/gta/atlas/{gender}/eyebrow/eyebrow_{style:03d}.webp  (0..33 = 34 eyebrows)
  - datasets/gta/atlas/{gender}/manifest.json
  - datasets/gta/atlas/{gender}/sheet_{hair,beard,eyebrow}.png  (visual QA contact sheets)

Usage:
    1. In FiveM F8 console:
         restart faceforge_collector
         ff_bridge male
       (Close F8!)
    2. In terminal:
         .venv\\Scripts\\python.exe scripts\\collect_appearance_atlas.py --gender male
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.probe_gta_ceiling import FiveMBridge, _make_render_item

# Fixed neutral medium-fair standard face (high contrast against dark brown hair/brow/beard)
STANDARD_FACE = {
    "male": {
        "mother": 21,   # Hannah
        "father": 0,    # Benjamin
        "shape_mix": 0.65,
        "skin_mix": 0.65,
        "face_features": [0.0] * 20,
    },
    "female": {
        "mother": 21,
        "father": 0,
        "shape_mix": 0.25,
        "skin_mix": 0.25,
        "face_features": [0.0] * 20,
    },
}

# Dark Brown (color=1): preserves hair strand texture/parting better than pitch black (0)
# while maintaining strong contrast against skin and studio wall.
ATLAS_HAIR_COLOR = 1


def _build_contact_sheet(
    entries: list[tuple[str, Path]],
    out_path: Path,
    cols: int = 8,
    cell_size: int = 192,
    crop_mode: str = "head",
) -> None:
    if not entries:
        return
    rows = math.ceil(len(entries) / cols)
    header_h = 24
    cell_h = cell_size + header_h
    canvas = np.full((rows * cell_h, cols * cell_size, 3), 24, dtype=np.uint8)

    for idx, (label, img_path) in enumerate(entries):
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        h, w = bgr.shape[:2]
        # Center square crop first (768x480 -> 480x480)
        if w > h:
            x0 = (w - h) // 2
            bgr = bgr[:, x0 : x0 + h]
            h, w = bgr.shape[:2]

        if crop_mode == "eyebrow":
            # Zoom into upper face / brow band
            y1, y2 = int(h * 0.22), int(h * 0.62)
            x1, x2 = int(w * 0.20), int(w * 0.80)
            bgr = bgr[y1:y2, x1:x2]
        elif crop_mode == "beard":
            # Zoom into lower face / jaw / mouth
            y1, y2 = int(h * 0.40), int(h * 0.88)
            x1, x2 = int(w * 0.18), int(w * 0.82)
            bgr = bgr[y1:y2, x1:x2]

        tile = cv2.resize(bgr, (cell_size, cell_size), interpolation=cv2.INTER_AREA)
        r, c = divmod(idx, cols)
        y_off = r * cell_h
        x_off = c * cell_size
        canvas[y_off + header_h : y_off + cell_h, x_off : x_off + cell_size] = tile
        cv2.putText(
            canvas,
            label,
            (x_off + 6, y_off + 17),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (235, 235, 235),
            1,
            cv2.LINE_AA,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)


def _capture_category(
    bridge: FiveMBridge,
    gender: str,
    category: str,
    items: list[dict[str, Any]],
    out_dir: Path,
    batch_prefix: str,
    chunk_size: int = 45,
) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: dict[str, Path] = {}
    t0 = time.time()
    for start in range(0, len(items), chunk_size):
        chunk = items[start : start + chunk_size]
        batch_id = f"{batch_prefix}_{category}_{start:03d}"
        print(f"[Atlas] Rendering {category} [{start + 1}..{start + len(chunk)} / {len(items)}] via FiveM bridge...")
        paths = bridge.render_batch(chunk, gender, batch_id)
        for item in chunk:
            iid = str(item["id"])
            src = paths.get(iid)
            if src is not None and src.exists():
                dst = out_dir / f"{iid}.webp"
                shutil.copy2(src, dst)
                saved[iid] = dst
            else:
                print(f"  WARN: missing render for {iid}")
    elapsed = time.time() - t0
    print(f"[Atlas] Finished {category}: {len(saved)}/{len(items)} saved in {elapsed:.1f}s -> {out_dir}")
    return saved


def main() -> int:
    parser = argparse.ArgumentParser(description="Capture GTA V male/female appearance atlas via FiveM ff_bridge.")
    parser.add_argument("--gender", choices=["male", "female"], default="male")
    parser.add_argument(
        "--categories",
        nargs="+",
        choices=["hair", "beard", "eyebrow"],
        default=["hair", "beard", "eyebrow"],
    )
    parser.add_argument("--num-hair", type=int, default=0, help="Override hair drawable count (0 = auto from bridge)")
    parser.add_argument("--num-beards", type=int, default=0, help="Override beard overlay count (0 = auto from bridge)")
    parser.add_argument("--num-eyebrows", type=int, default=0, help="Override eyebrow overlay count (0 = auto from bridge)")
    parser.add_argument("--out-root", type=Path, default=PROJECT_ROOT / "datasets" / "gta" / "atlas")
    args = parser.parse_args()

    bridge = FiveMBridge(timeout_sec=300.0)
    info = bridge.wait_until_ready(60.0)
    print(f"[Atlas] Connected to FiveM bridge: {info}")

    num_hair = args.num_hair or int(info.get("num_hair") or 82)
    num_beards = args.num_beards or int(info.get("num_beards") or 29)
    num_eyebrows = args.num_eyebrows or int(info.get("num_eyebrows") or 34)
    print(f"[Atlas] Counts -> hair={num_hair}, beards={num_beards}, eyebrows={num_eyebrows}")

    base = STANDARD_FACE[args.gender]
    atlas_dir = args.out_root / args.gender
    atlas_dir.mkdir(parents=True, exist_ok=True)
    batch_prefix = f"atlas_{args.gender}_{int(time.time())}"

    manifest_path = atlas_dir / "manifest.json"
    if manifest_path.exists():
        manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = {
            "gender": args.gender,
            "standard_face": base,
            "atlas_hair_color": ATLAS_HAIR_COLOR,
            "categories": {},
        }

    # 1. Hair drawables (0 .. num_hair - 1)
    if "hair" in args.categories:
        hair_items = []
        for d in range(num_hair):
            app = {
                "eye_color": 5,
                "eyebrows": {"style": 0, "opacity": 1.0, "color": ATLAS_HAIR_COLOR},
                "facial_hair": {"style": 255, "opacity": 0.0, "color": ATLAS_HAIR_COLOR},
                "ageing": {"style": 255, "opacity": 0.0},
                "hair": {"drawable": d, "color": ATLAS_HAIR_COLOR, "highlight": ATLAS_HAIR_COLOR},
            }
            hair_items.append(
                _make_render_item(
                    f"hair_{d:03d}",
                    args.gender,
                    base["mother"],
                    base["father"],
                    base["shape_mix"],
                    base["skin_mix"],
                    base["face_features"],
                    app,
                )
            )
        saved = _capture_category(bridge, args.gender, "hair", hair_items, atlas_dir / "hair", batch_prefix)
        entries = [(f"hair {d}", saved[f"hair_{d:03d}"]) for d in range(num_hair) if f"hair_{d:03d}" in saved]
        _build_contact_sheet(entries, atlas_dir / "sheet_hair.png", cols=10, cell_size=160, crop_mode="head")
        manifest["categories"]["hair"] = [
            {"id": d, "file": f"hair/hair_{d:03d}.webp"} for d in range(num_hair) if f"hair_{d:03d}" in saved
        ]

    # 2. Beard overlays (255 Clean Shaven + 0 .. num_beards - 1)
    if "beard" in args.categories and args.gender == "male":
        beard_ids = [255] + list(range(num_beards))
        beard_items = []
        for s in beard_ids:
            app = {
                "eye_color": 5,
                "eyebrows": {"style": 0, "opacity": 1.0, "color": ATLAS_HAIR_COLOR},
                "facial_hair": {
                    "style": s,
                    "opacity": 0.0 if s == 255 else 1.0,
                    "color": ATLAS_HAIR_COLOR,
                },
                "ageing": {"style": 255, "opacity": 0.0},
                "hair": {"drawable": 0, "color": ATLAS_HAIR_COLOR, "highlight": ATLAS_HAIR_COLOR},
            }
            beard_items.append(
                _make_render_item(
                    f"beard_{s:03d}",
                    args.gender,
                    base["mother"],
                    base["father"],
                    base["shape_mix"],
                    base["skin_mix"],
                    base["face_features"],
                    app,
                )
            )
        saved = _capture_category(bridge, args.gender, "beard", beard_items, atlas_dir / "beard", batch_prefix)
        entries = [
            ("none (255)" if s == 255 else f"beard {s}", saved[f"beard_{s:03d}"])
            for s in beard_ids
            if f"beard_{s:03d}" in saved
        ]
        _build_contact_sheet(entries, atlas_dir / "sheet_beard.png", cols=6, cell_size=192, crop_mode="beard")
        manifest["categories"]["beard"] = [
            {"id": s, "file": f"beard/beard_{s:03d}.webp"} for s in beard_ids if f"beard_{s:03d}" in saved
        ]

    # 3. Eyebrow overlays (0 .. num_eyebrows - 1)
    if "eyebrow" in args.categories:
        brow_items = []
        for s in range(num_eyebrows):
            app = {
                "eye_color": 5,
                "eyebrows": {"style": s, "opacity": 1.0, "color": ATLAS_HAIR_COLOR},
                "facial_hair": {"style": 255, "opacity": 0.0, "color": ATLAS_HAIR_COLOR},
                "ageing": {"style": 255, "opacity": 0.0},
                "hair": {"drawable": 0, "color": ATLAS_HAIR_COLOR, "highlight": ATLAS_HAIR_COLOR},
            }
            brow_items.append(
                _make_render_item(
                    f"eyebrow_{s:03d}",
                    args.gender,
                    base["mother"],
                    base["father"],
                    base["shape_mix"],
                    base["skin_mix"],
                    base["face_features"],
                    app,
                )
            )
        saved = _capture_category(bridge, args.gender, "eyebrow", brow_items, atlas_dir / "eyebrow", batch_prefix)
        entries = [
            (f"brow {s}", saved[f"eyebrow_{s:03d}"])
            for s in range(num_eyebrows)
            if f"eyebrow_{s:03d}" in saved
        ]
        _build_contact_sheet(entries, atlas_dir / "sheet_eyebrow.png", cols=6, cell_size=192, crop_mode="eyebrow")
        manifest["categories"]["eyebrow"] = [
            {"id": s, "file": f"eyebrow/eyebrow_{s:03d}.webp"}
            for s in range(num_eyebrows)
            if f"eyebrow_{s:03d}" in saved
        ]

    manifest["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[Atlas] Manifest saved -> {manifest_path}")
    print(f"[Atlas] Contact sheets saved under {atlas_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
