"""One-click end-to-end F2P data sync, incremental caching, and training pipeline.

Run this after collecting new samples in FiveM (e.g. `ff_collect male 3500` x2 to reach ~10,000):
    .venv\\Scripts\\python.exe scripts\\train_f2p_pipeline.py --gender male --imitator-epochs 80

Steps:
  1. Sync FiveM collector output -> datasets/gta/raw/{gender}/ and run full pixel QA
  2. Incremental 758-d feature extraction (ArcFace + MediaPipe + Lab skin)
  3. Incremental tight-crop OpenCLIP ViT-B-16 feature extraction
  4. Incremental 256x256 aligned face crop preparation for Imitator
  5. Train v4 cross-domain MLP surrogate (Stage-1 528-pair screener)
  6. Train v5 lightweight Image-Level Imitator (params -> 256x256 + BiSeNet parsing loss)
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _run(cmd: list[str], label: str) -> None:
    print(f"\n==================== {label} ====================")
    print("CMD:", " ".join(cmd))
    t0 = time.time()
    env = os.environ.copy()
    env.setdefault("HF_HUB_OFFLINE", "1")
    res = subprocess.run(cmd, cwd=str(PROJECT_ROOT), env=env)
    if res.returncode != 0:
        raise RuntimeError(f"Step '{label}' failed with exit code {res.returncode}")
    print(f"[OK] {label} finished in {time.time() - t0:.1f}s")


def main() -> int:
    parser = argparse.ArgumentParser(description="End-to-end F2P sync + cache + training pipeline.")
    parser.add_argument("--gender", choices=["male", "female"], default="male")
    parser.add_argument("--move", action="store_true", help="Move files from FiveM output/ during sync")
    parser.add_argument("--skip-sync", action="store_true", help="Skip FiveM output sync & QA")
    parser.add_argument("--surrogate-epochs", type=int, default=140)
    parser.add_argument("--imitator-epochs", type=int, default=80)
    parser.add_argument("--imitator-batch-size", type=int, default=16)
    args = parser.parse_args()

    py = sys.executable
    g = args.gender

    if not args.skip_sync:
        sync_cmd = [py, "scripts/sync_and_qa.py", "--gender", g]
        if args.move:
            sync_cmd.append("--move")
        _run(sync_cmd, f"1/6 Sync & QA ({g})")

    _run(
        [
            py, "-m", "core.extractor",
            "--input", f"datasets/gta/raw/{g}",
            "--output", f"models/cache/gta_{g}_features.npz",
            "--incremental",
        ],
        f"2/6 Incremental 758-d Features ({g})",
    )

    _run(
        [
            py, "scripts/extract_clip_cache.py",
            "--raw-dir", f"datasets/gta/raw/{g}",
            "--out", f"models/cache/gta_{g}_clip.npz",
        ],
        f"3/6 Incremental OpenCLIP Cache ({g})",
    )

    _run(
        [py, "scripts/prepare_imitator_crops.py", "--gender", g],
        f"4/6 Incremental 256x256 Aligned Crops ({g})",
    )

    _run(
        [
            py, "-m", "adapters.gta.train_clip_surrogate",
            "--gender", g,
            "--epochs", str(args.surrogate_epochs),
        ],
        f"5/6 Train Stage-1 Cross-Domain Surrogate ({g})",
    )

    _run(
        [
            py, "-m", "adapters.gta.train_imitator",
            "--gender", g,
            "--epochs", str(args.imitator_epochs),
            "--batch-size", str(args.imitator_batch_size),
        ],
        f"6/6 Train Stage-2 Image Imitator ({g})",
    )

    print("\n[ALL DONE] Ready for real FiveM A/B evaluation:")
    print(f"  {py} scripts/eval_f2p_vs_v4.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
