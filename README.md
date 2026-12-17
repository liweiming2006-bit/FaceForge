<div align="center">

# FaceForge

**Turn a single portrait photo into official GTA Online & FiveM character creation parameters.**

[English](README.md) · [简体中文](README.zh-CN.md)

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![GTA V Enhanced / FiveM](https://img.shields.io/badge/Target-GTA%20Online%20%2F%20FiveM-F5A623)](https://www.rockstargames.com/gta-online)
[![VRAM](https://img.shields.io/badge/GPU-8GB%20VRAM%20Friendly-76B900?logo=nvidia&logoColor=white)](#hardware--performance)
[![License: MIT](https://img.shields.io/badge/License-MIT-2ea44f)](LICENSE)

<br/>

<img src="docs/assets/showcase_male_v51.jpg" alt="FaceForge v5.1 Real In-Game Renders" width="100%"/>

*All renders above are unedited real in-game captures from the official GTA Online mugshot room via FiveM for GTAV Enhanced.*

</div>

---

## Why FaceForge?

Recreating a real face inside GTA Online's character creator is notoriously difficult: you must blend two parent heads, tune 19 coupled slider axes (several with non-intuitive polarities), and manually browse dozens of hairstyles, beards, eyebrows, and skin overlays.

**FaceForge** solves this end-to-end with a **differentiable Face-to-Parameter (F2P) neural rendering pipeline**:

- **100% Ban-Safe for Official GTA Online**: Never modifies game files or injects memory. Outputs a calibrated, step-by-step **GTA Online Manual Reference Card** (all 11 UI feature panels + Heritage sliders verified in-game against GTA V Enhanced), plus raw FiveM JSON for RP servers.
- **Cross-Domain Likeness (`v5.1 F2P`)**: Standard face recognition embeddings (ArcFace) degrade sharply across the *Real Photo → Stylized 3D Game* domain gap, especially on East Asian faces. FaceForge fuses a **10k-sample differentiable Neural Imitator (`30.05 dB` PSNR)** with **Centered OpenCLIP**, **occlusion-aware BiSeNet local organ ROI parsing**, and **16-d aspect-ratio-invariant MediaPipe geometric ratios**.
- **Visual Atlas Appearance Matching**: Captures and indexes GTA's real hairstyles, beards, and eyebrows directly in-engine (`147` studio references) and matches them via BiSeNet semantic masks + Centered OpenCLIP regional nearest-neighbor search—plus conservative low-opacity (`15%–35%`) skin texture overlays (`Complexion`, `Sun Damage`, `Moles & Freckles`).
- **Strictly Decoupled Two-Layer Architecture**: `core/` is 100% game-agnostic; `adapters/<game>/` encapsulates game-specific models and UI axis mappings—ready for future **GTA 6 PC** and **Red Dead Online** adapters without rewriting the core.

---

## System Architecture

```mermaid
flowchart LR
    IMG["Input Portrait Photo"] --> CORE

    subgraph CORE["core/ (100% Game-Agnostic)"]
        F1["InsightFace + MediaPipe\n(ArcFace + Isotropic 18-d Ratios)"]
        F2["OpenCLIP ViT-B-16\n(Tight-Crop Semantic Embedding)"]
        F3["BiSeNet 19-Class Parsing\n(Occlusion-Aware 6-Organ ROIs)"]
        F4["Appearance & Skin Texture\n(Illumination-Robust Attributes)"]
    end

    CORE --> GTA

    subgraph GTA["adapters/gta/ (GTA V / Online Specific)"]
        S1["Stage 1: 528-Pair Screening\n(Skin-Feasible Diverse Top-8)"]
        S2["Stage 2: Differentiable F2P v5.1\n(10k Neural Imitator + BF16 Opt)"]
        AT["Visual Atlas Matcher\n(Hair / Beard / Brow / Skin 6,7,9)"]
        UI["Calibrated UI Axis Mapping\n(11 Official Panels + Bilingual Card)"]
        S1 --> S2 --> UI
        AT --> UI
    end

    UI --> OUT1["Official GTA Online\nManual Reference Card"]
    UI --> OUT2["FiveM Raw JSON\n(/ff_apply In-Game Preview)"]
```

---

## Real-Engine Evaluation Progress

Every iteration is validated on a fixed **14-photo multi-ethnic benchmark** (East Asian, White, Black, Latino, South Asian, young to elderly, glasses, bangs, beards, bald, long hair, and 3D cross-domain reference) rendered inside the **real FiveM / GTAV Enhanced engine**—never trusting surrogate scores alone.

| Milestone | Pipeline | Centered CLIP ↑ | BiSeNet Parse ↓ | Frontal Ratio Err ↓ | Key Breakthrough |
|---|---|---:|---:|---:|---|
| `v3` | ArcFace Forward Surrogate (3k) | `+0.0223` | — | — | Eliminated OOD collapse from inverse MLP |
| `v4.1` | Centered OpenCLIP + Ratios (3k) | `+0.0946` | `1.0583` | — | Solved East Asian cross-domain blindness (3.4×–4.2×) |
| `v5.0` | 10k Neural Imitator (`30.05 dB`) + BiSeNet | `+0.1627`* | `1.0598`* | `1.338`* | Pixel-aligned differentiable rendering + Visual Atlas |
| **`v5.1` (Current)** | **+ 16-d Isotropic Ratios + Organ ROI + BF16** | **`+0.1777`** | **`1.0326`** | **`1.036`** | **14/14 ratio error reduced (-22.6%), all 5 metrics improved** |
| **+ Direction 4** | **+ Low-Opacity Skin Overlays (6 / 7 / 9)** | **`+0.1900`**† | **`1.0331`**† | — | **Subtle organic skin texture (`16%–28%`), zero plastic artifacts** |

<sup>* Measured on the identical 14-photo benchmark with Direction-1 Visual Atlas appearance enabled in the same `bf16` real-engine A/B batch. † Average across the 8 active skin-overlay photos (smooth/young faces stay untouched at `off`).</sup>

---

## Example Output (Official GTA Online Card)

```text
=== FaceForge -> GTA Online Character Creator Card ===
Mother      : Zoe (ID 35)
Father      : Noah (ID 3)
Resemblance :  60% (0% Mother <-> 100% Father)
Skin Tone   :  78% (0% Mother <-> 100% Father)

Features — 0% = Left/Top, 50% = Center, 100% = Right/Bottom:
  - Brow         : X(In<->Out)= 52%, Y(Up<->Down)= 38%
  - Eyes         : Squint <-> Wide = 47%
  - Nose         : X(Narrow<->Wide)= 66%, Y(Up<->Down)= 44%
  ...

Appearance (Recommended):
  - Eye Color      : Dark Brown (ID 5)
  - Hair           : Military Buzz / 军用短寸 (drawable 73, Black)
  - Eyebrows       : Balanced (ID 0, opacity 95%, Black)
  - Facial Hair    : Clean Shaven (ID 255, opacity 0%)
  - Moles/Freckles : Beauty Marks (ID 8, opacity 20%)
```

---

## Hardware & Performance

- **Tested GPU**: NVIDIA RTX 4060 Laptop (8 GB VRAM, Windows 11)
- **Peak Inference VRAM**: `~3.04 GB` (`bfloat16` autocast, `batch=8` candidate parents in parallel)
- **Inference Speed**: `~8–10 seconds / photo` (after warm model load)
- **Training Imitator (10k samples)**: `~3.39 GB` peak VRAM

---

## Quick Start

### 1. Environment Setup (with [`uv`](https://docs.astral.sh/uv/))

```powershell
git clone https://github.com/liweiming2006-bit/FaceForge.git
cd FaceForge
uv sync
```

> **Note**: Pretrained weights (`models/pretrained/`) and trained GTA checkpoints (`models/gta_f2p_male_imitator.pt`, `models/gta_v4_male_clip_surrogate.pt`, `models/cache/gta_male_appearance_atlas.npz`) are excluded from Git via `.gitignore`. See [docs/PROGRESS.md](docs/PROGRESS.md) for the full FiveM data collection and training workflow.

### 2. Single-Photo Inference (CLI)

```powershell
# Default v5.1 F2P mode + Visual Atlas + Low-Opacity Skin Overlays
.venv\Scripts\python.exe -m adapters.gta.predict `
  --image path\to\portrait.jpg `
  --checkpoint models\gta_v2_male_cycle\best.pt `
  --mode f2p
```

Add `--send-to-fivem --fivem-name apply.json` to push the result directly to your local FiveM studio resource and preview in-game via `/ff_apply apply.json`.

### 3. Project Structure

```text
FaceForge/
├─ core/                  # Game-agnostic extractors (ArcFace, MediaPipe, OpenCLIP, BiSeNet ROI, Appearance)
├─ adapters/
│  └─ gta/                # GTA V / Online Imitator, F2P Optimizer, Visual Atlas Matcher, Calibrated UI Mapping
├─ fivem-server-data/     # Local FiveM studio capture & real-engine bridge resource (faceforge_collector)
├─ scripts/               # QA, atlas collection, full F2P training pipeline, and real-engine A/B evals
└─ docs/
   ├─ assets/             # Visual showcases
   └─ PROGRESS.md         # Detailed engineering log & experiment records
```

---

## Roadmap

- [x] **Male 10k F2P Core (`v5.1`)**: Differentiable Imitator (`30.05 dB`) + Centered OpenCLIP + Occlusion-Aware BiSeNet ROI + 16-d Isotropic Ratios + `bf16` stability
- [x] **Official GTA Online UI Calibration**: All 11 feature panels & 19 sliders verified against GTA V Enhanced in-game UI
- [x] **Visual Atlas Appearance Matching**: In-engine captured hair, beard, and eyebrow visual retrieval
- [x] **Low-Opacity Skin Texture Overlays**: `Complexion`, `Sun Damage`, and `Moles & Freckles` (`15%–35%` cap)
- [ ] **Global Web App Deployment**: Serverless GPU backend (FastAPI + Modal L4) + multi-language frontend (interactive 1:1 2D GTAO grid reference card & HD PNG export)
- [ ] **Female 10k Branch**: Complete female dataset collection, Imitator training, and female visual appearance atlas
- [ ] **V1.5 Side-Profile Depth & Future Games**: Optional dual-view (front + 45°) depth calibration; future `adapters/gta6/` & `adapters/rdr/`

---

## Disclaimer

FaceForge is an independent, non-commercial open-source research project and is **not affiliated with, endorsed by, or connected to Rockstar Games or Take-Two Interactive**. For official GTA Online, FaceForge **never modifies game directories or memory**—it only generates human-readable slider reference cards for manual entry inside the official character creator.

## License

Released under the [MIT License](LICENSE).
