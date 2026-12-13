"""Sync collected FiveM samples to datasets/gta/raw/ and run automated QA checks.

Usage:
    uv run python scripts/sync_and_qa.py
    uv run python scripts/sync_and_qa.py --gender male --dry-run
    uv run python scripts/sync_and_qa.py --qa-only --gender male
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import numpy as np
    from PIL import Image

    HAS_PIL_NUMPY = True
except ImportError:
    HAS_PIL_NUMPY = False

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SRC = (
    PROJECT_ROOT
    / "fivem-server-data"
    / "resources"
    / "[local]"
    / "faceforge_collector"
    / "output"
)
DEFAULT_DST = PROJECT_ROOT / "datasets" / "gta" / "raw"

VALID_FATHERS = set(range(0, 21)) | {42, 43, 44}
VALID_MOTHERS = set(range(21, 42)) | {45}
EXPECTED_MODELS = {
    "male": "mp_m_freemode_01",
    "female": "mp_f_freemode_01",
}
REQUIRED_JSON_KEYS = {
    "schema_version",
    "id",
    "image_file",
    "gender",
    "model",
    "father",
    "mother",
    "shape_mix",
    "skin_mix",
    "face_features",
    "camera",
    "timestamp",
}


@dataclass
class SyncStats:
    copied: int = 0
    renumbered: int = 0
    skipped_existing: int = 0
    incomplete_skipped: int = 0


@dataclass
class QAReport:
    gender: str
    total_pairs: int = 0
    valid_pairs: int = 0
    orphan_images: list[str] = field(default_factory=list)
    orphan_jsons: list[str] = field(default_factory=list)
    invalid_samples: dict[str, list[str]] = field(default_factory=dict)
    duplicate_consecutive_frames: list[tuple[str, str]] = field(default_factory=list)
    father_coverage: int = 0
    mother_coverage: int = 0
    shape_mix_stats: dict[str, float] = field(default_factory=dict)
    skin_mix_stats: dict[str, float] = field(default_factory=dict)
    feature_min: float = 0.0
    feature_max: float = 0.0
    image_size_counts: dict[str, int] = field(default_factory=dict)
    pixel_checks_enabled: bool = HAS_PIL_NUMPY


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def is_valid_webp_header(path: Path) -> bool:
    try:
        with path.open("rb") as f:
            header = f.read(12)
        return len(header) == 12 and header[:4] == b"RIFF" and header[8:12] == b"WEBP"
    except OSError:
        return False


def next_free_id(dst_dir: Path) -> int:
    max_num = 0
    if dst_dir.exists():
        for p in dst_dir.iterdir():
            if p.suffix in {".json", ".webp"} and p.stem.isdigit():
                max_num = max(max_num, int(p.stem))
    return max_num + 1


def sync_gender(
    src_dir: Path,
    dst_dir: Path,
    move: bool = False,
    dry_run: bool = False,
) -> SyncStats:
    stats = SyncStats()
    if not src_dir.exists():
        return stats

    if not dry_run:
        dst_dir.mkdir(parents=True, exist_ok=True)

    json_files = sorted(p for p in src_dir.glob("*.json") if p.stem.isdigit())
    next_id = next_free_id(dst_dir)

    for src_json in json_files:
        stem = src_json.stem
        src_img = src_dir / f"{stem}.webp"
        if not src_img.exists():
            stats.incomplete_skipped += 1
            continue

        dst_json = dst_dir / src_json.name
        dst_img = dst_dir / src_img.name

        if dst_json.exists() and dst_img.exists():
            # Skip if already synced identically; otherwise append under a new ID to prevent overwriting.
            if (
                dst_img.stat().st_size == src_img.stat().st_size
                and sha256_file(dst_img) == sha256_file(src_img)
            ):
                stats.skipped_existing += 1
                if move and not dry_run:
                    src_img.unlink(missing_ok=True)
                    src_json.unlink(missing_ok=True)
                continue

            new_id = f"{next_id:06d}"
            next_id += 1
            new_img_name = f"{new_id}.webp"
            target_img = dst_dir / new_img_name
            target_json = dst_dir / f"{new_id}.json"

            if not dry_run:
                if move:
                    shutil.move(str(src_img), str(target_img))
                else:
                    shutil.copy2(src_img, target_img)
                record = json.loads(src_json.read_text(encoding="utf-8"))
                record["id"] = new_id
                record["image_file"] = new_img_name
                target_json.write_text(
                    json.dumps(record, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
                if move:
                    src_json.unlink(missing_ok=True)
            stats.renumbered += 1
        else:
            if not dry_run:
                if move:
                    shutil.move(str(src_img), str(dst_img))
                    shutil.move(str(src_json), str(dst_json))
                else:
                    shutil.copy2(src_img, dst_img)
                    shutil.copy2(src_json, dst_json)
            stats.copied += 1

    return stats


def _basic_stats(values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    n = len(values)
    mean = sum(values) / n
    var = sum((v - mean) ** 2 for v in values) / n
    return {
        "min": round(min(values), 4),
        "max": round(max(values), 4),
        "mean": round(mean, 4),
        "std": round(math.sqrt(var), 4),
    }


def run_qa(gender_dir: Path, gender: str) -> QAReport:
    report = QAReport(gender=gender)
    if not gender_dir.exists():
        return report

    img_stems = {p.stem for p in gender_dir.glob("*.webp") if p.stem.isdigit()}
    json_stems = {p.stem for p in gender_dir.glob("*.json") if p.stem.isdigit()}

    report.orphan_images = sorted(img_stems - json_stems)
    report.orphan_jsons = sorted(json_stems - img_stems)
    paired_stems = sorted(img_stems & json_stems)
    report.total_pairs = len(paired_stems)

    fathers: set[int] = set()
    mothers: set[int] = set()
    shape_mixes: list[float] = []
    skin_mixes: list[float] = []
    feat_min = float("inf")
    feat_max = float("-inf")
    size_counter: Counter[str] = Counter()

    prev_hash: str | None = None
    prev_stem: str | None = None
    prev_thumb: Any = None

    for stem in paired_stems:
        issues: list[str] = []
        img_path = gender_dir / f"{stem}.webp"
        json_path = gender_dir / f"{stem}.json"

        # 1. JSON validation
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception as exc:
            report.invalid_samples[stem] = [f"json_parse_error: {exc}"]
            continue

        missing = REQUIRED_JSON_KEYS - set(data.keys())
        if missing:
            issues.append(f"missing_keys: {sorted(missing)}")

        if data.get("gender") != gender:
            issues.append(f"gender_mismatch: {data.get('gender')} != {gender}")
        if data.get("model") != EXPECTED_MODELS.get(gender):
            issues.append(f"model_mismatch: {data.get('model')}")

        father = data.get("father")
        mother = data.get("mother")
        if father not in VALID_FATHERS:
            issues.append(f"invalid_father: {father}")
        else:
            fathers.add(father)
        if mother not in VALID_MOTHERS:
            issues.append(f"invalid_mother: {mother}")
        else:
            mothers.add(mother)

        shape_mix = data.get("shape_mix")
        skin_mix = data.get("skin_mix")
        if not isinstance(shape_mix, (int, float)) or not (0.0 <= shape_mix <= 1.0):
            issues.append(f"invalid_shape_mix: {shape_mix}")
        else:
            shape_mixes.append(float(shape_mix))
        if not isinstance(skin_mix, (int, float)) or not (0.0 <= skin_mix <= 1.0):
            issues.append(f"invalid_skin_mix: {skin_mix}")
        else:
            skin_mixes.append(float(skin_mix))

        feats = data.get("face_features")
        if not isinstance(feats, list) or len(feats) != 20:
            issues.append(
                f"invalid_face_features_len: {len(feats) if isinstance(feats, list) else type(feats).__name__}"
            )
        else:
            for idx, v in enumerate(feats):
                if not isinstance(v, (int, float)) or not (-1.0 <= v <= 1.0):
                    issues.append(f"feature_{idx}_out_of_range: {v}")
                    break
                feat_min = min(feat_min, float(v))
                feat_max = max(feat_max, float(v))

        # 2. Image file & pixel validation
        file_size = img_path.stat().st_size
        if file_size < 10_240:
            issues.append(f"image_too_small: {file_size}B")
        if not is_valid_webp_header(img_path):
            issues.append("invalid_webp_header")

        cur_hash = sha256_file(img_path)
        if prev_hash is not None and cur_hash == prev_hash:
            report.duplicate_consecutive_frames.append((prev_stem or "", stem))
            issues.append(f"exact_duplicate_of_{prev_stem}")
        prev_hash = cur_hash

        if HAS_PIL_NUMPY and "invalid_webp_header" not in issues:
            try:
                with Image.open(img_path) as im:
                    rgb = im.convert("RGB")
                    w, h = rgb.size
                    size_counter[f"{w}x{h}"] += 1
                    arr = np.asarray(rgb, dtype=np.float32)
                    mean_luma = float(arr.mean())
                    std_luma = float(arr.std())
                    if mean_luma < 12.0 or mean_luma > 245.0:
                        issues.append(f"abnormal_brightness: mean={mean_luma:.1f}")
                    if std_luma < 8.0:
                        issues.append(f"flat_image: std={std_luma:.1f}")

                    # Downsampled thumbnail MAE to catch near-identical stuck frames
                    thumb = np.asarray(rgb.resize((64, 64)), dtype=np.float32)
                    if prev_thumb is not None:
                        mae = float(np.abs(thumb - prev_thumb).mean())
                        if mae < 0.8 and f"exact_duplicate_of_{prev_stem}" not in issues:
                            report.duplicate_consecutive_frames.append((prev_stem or "", stem))
                            issues.append(f"near_duplicate_of_{prev_stem}_mae={mae:.2f}")
                    prev_thumb = thumb
            except Exception as exc:
                issues.append(f"image_decode_error: {exc}")

        prev_stem = stem
        if issues:
            report.invalid_samples[stem] = issues
        else:
            report.valid_pairs += 1

    report.father_coverage = len(fathers)
    report.mother_coverage = len(mothers)
    report.shape_mix_stats = _basic_stats(shape_mixes)
    report.skin_mix_stats = _basic_stats(skin_mixes)
    report.feature_min = 0.0 if feat_min == float("inf") else round(feat_min, 4)
    report.feature_max = 0.0 if feat_max == float("-inf") else round(feat_max, 4)
    report.image_size_counts = dict(size_counter)
    return report


def print_report(report: QAReport) -> None:
    print(f"\n=== QA Report [{report.gender}] ===")
    print(f"Paired samples : {report.total_pairs} (valid: {report.valid_pairs}, invalid: {len(report.invalid_samples)})")
    print(f"Orphans        : {len(report.orphan_images)} images, {len(report.orphan_jsons)} jsons")
    print(f"Parent coverage: fathers {report.father_coverage}/{len(VALID_FATHERS)}, mothers {report.mother_coverage}/{len(VALID_MOTHERS)}")
    if report.shape_mix_stats:
        print(f"shape_mix      : {report.shape_mix_stats}")
    if report.skin_mix_stats:
        print(f"skin_mix       : {report.skin_mix_stats}")
    if report.total_pairs > 0:
        print(f"face_features  : range [{report.feature_min}, {report.feature_max}]")
    if report.image_size_counts:
        print(f"Image sizes    : {report.image_size_counts}")
    elif not report.pixel_checks_enabled:
        print("Pixel checks   : skipped (install Pillow & numpy via `uv sync` to enable)")
    if report.duplicate_consecutive_frames:
        print(f"Duplicate consecutive frames ({len(report.duplicate_consecutive_frames)}): {report.duplicate_consecutive_frames[:10]}")
    if report.invalid_samples:
        print("First 10 invalid samples:")
        for stem, errs in list(report.invalid_samples.items())[:10]:
            print(f"  - {stem}: {', '.join(errs)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sync FiveM collector output to datasets/gta/raw/ and run QA checks."
    )
    parser.add_argument("--src", type=Path, default=DEFAULT_SRC, help="Collector output directory")
    parser.add_argument("--dst", type=Path, default=DEFAULT_DST, help="Target dataset raw directory")
    parser.add_argument(
        "--gender",
        choices=["male", "female", "all"],
        default="all",
        help="Which gender subfolder(s) to process",
    )
    parser.add_argument(
        "--move",
        action="store_true",
        help="Move files instead of copying (default: copy)",
    )
    parser.add_argument(
        "--qa-only",
        action="store_true",
        help="Skip syncing and only run QA on --dst",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show sync plan without writing files",
    )
    parser.add_argument(
        "--save-report",
        action="store_true",
        help="Write qa_report.json inside each target gender directory",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    genders = ["male", "female"] if args.gender == "all" else [args.gender]
    any_error = False

    for g in genders:
        src_dir = args.src / g
        dst_dir = args.dst / g

        if not args.qa_only:
            stats = sync_gender(src_dir, dst_dir, move=args.move, dry_run=args.dry_run)
            mode = "DRY-RUN" if args.dry_run else ("MOVE" if args.move else "COPY")
            print(
                f"[SYNC:{mode}] {g}: copied={stats.copied}, renumbered={stats.renumbered}, "
                f"skipped_existing={stats.skipped_existing}, incomplete={stats.incomplete_skipped}"
            )

        if not args.dry_run:
            report = run_qa(dst_dir, g)
            print_report(report)
            if args.save_report and dst_dir.exists():
                report_path = dst_dir / "qa_report.json"
                report_path.write_text(
                    json.dumps(report.__dict__, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
            if report.invalid_samples or report.orphan_images or report.orphan_jsons:
                any_error = True

    return 1 if any_error else 0


if __name__ == "__main__":
    sys.exit(main())
