<div align="center">

# FaceForge

**输入一张正脸照片，自动生成官方 GTA Online（增强版）与 FiveM 捏脸参数对照卡。**

[English](README.md) · [简体中文](README.zh-CN.md)

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![GTA V Enhanced / FiveM](https://img.shields.io/badge/适用游戏-GTA%20Online%20%2F%20FiveM-F5A623)](https://www.rockstargames.com/gta-online)
[![VRAM](https://img.shields.io/badge/显存友好-RTX%204060%208GB-76B900?logo=nvidia&logoColor=white)](#硬件与性能)
[![License: MIT](https://img.shields.io/badge/License-MIT-2ea44f)](LICENSE)

<br/>

<img src="docs/assets/showcase_male_v51.jpg" alt="FaceForge v5.1 真游戏引擎实拍对比" width="100%"/>

*以上效果图均为本地 FiveM（GTAV Enhanced）官方捏脸室无后期真机实拍。*

</div>

---

## 项目亮点

在 GTA Online 官方捏脸室里手动还原一张真人脸非常耗时：需要同时组合 22 位母亲 × 24 位父亲（528 种血统）、调整 19 个相互耦合且部分轴向反直觉的滑条，还要在几十款发型、胡须、眉形和肤质叠加层里逐一挑选。

**FaceForge** 通过 **可微图像级 Face-to-Parameter（F2P）神经渲染优化管线** 实现端到端自动反推：

- **官方 GTA Online 100% 安全防封**：不改游戏本体目录、不注入内存、不装模组。直接输出按 GTA V 增强版实机校准的 **11 项官方界面中英对照卡**（已实机核验修复 5 个反向横轴），同时附带 FiveM 原始 JSON。
- **跨画风高还原（`v5.1 F2P`）**：传统人脸识别向量（ArcFace）在 *真人照 → 风格化 3D 游戏* 跨画风下严重退化（尤其东亚脸）。本项目融合 **10,000 样本可微神经渲染模仿器（`30.05 dB` PSNR）**、**去均值 Centered OpenCLIP**、**眼镜/刘海遮挡感知 BiSeNet 五官局部 ROI 解析损失** 与 **16 维各向同性正面几何比例约束**。
- **外观图鉴视觉近邻匹配 + 低透明肤质细节**：在游戏内标准棚拍采集全部官方发型/胡须/眉形图鉴（147 项），通过 BiSeNet 语义掩码 + Centered OpenCLIP 区域近邻精准匹配；并结合中颊安全区肤质分析自动映射低透明度（`15%–35%`）`面色 / 晒伤肌理 / 痣与雀斑` 叠加层，去除默认素模塑料感。
- **严格解耦的两层架构**：`core/` 100% 游戏无关；`adapters/<game>/` 封装游戏专属权重与 UI 映射，后续可平滑扩展 **女性分支**、**GTA 6 PC 版** 与 **荒野大镖客 Online**。

---

## 系统架构

```mermaid
flowchart LR
    IMG["输入正脸照片"] --> CORE

    subgraph CORE["core/（100% 游戏无关通用特征层）"]
        F1["InsightFace + MediaPipe\n(ArcFace + 各向同性 18 维比例)"]
        F2["OpenCLIP ViT-B-16\n(内脸紧裁切跨画风语义)"]
        F3["BiSeNet 19 类语义解析\n(遮挡门控 6 区域五官 ROI)"]
        F4["通用外观与肤质分析\n(光照鲁棒肤色 / 肌理 / 斑点)"]
    end

    CORE --> GTA

    subgraph GTA["adapters/gta/（GTA V / Online 专属适配层）"]
        S1["Stage 1：528 对父母初筛\n(肤色可达 Top-8 多样候选)"]
        S2["Stage 2：可微图像级 F2P v5.1\n(10k 模仿器 + BF16 联合优化)"]
        AT["外观图鉴视觉匹配\n(发型 / 胡须 / 眉形 / 肤质 6,7,9)"]
        UI["官方实机校准 UI 映射\n(11 项容貌面板 + 中英对照卡)"]
        S1 --> S2 --> UI
        AT --> UI
    end

    UI --> OUT1["官方 GTA Online\n手动对照卡（零封号风险）"]
    UI --> OUT2["FiveM 原始 JSON\n（支持 /ff_apply 实时预览）"]
```

---

## 真引擎闭环演进指标

每次算法升级均在固定 **14 张全人种基准评测集**（覆盖东亚、欧美、黑人、拉丁、南亚、老中青、戴眼镜、刘海、络腮胡、光头、长发及 3D 跨引擎参照）上，经由 **本地 FiveM 真实游戏引擎** 回放实拍并目视验收，杜绝代理虚高。

| 里程碑 | 核心方案 | Centered CLIP ↑ | BiSeNet Parse ↓ | 正面几何比例误差 ↓ | 核心突破 |
|---|---|---:|---:|---:|---|
| `v3` | ArcFace 正向代理优化（3k） | `+0.0223` | — | — | 解决逆向 MLP 真人照 OOD 崩塌 |
| `v4.1` | Centered OpenCLIP + 比例（3k） | `+0.0946` | `1.0583` | — | 攻克东亚脸跨画风失明（提升 3.4×–4.2×） |
| `v5.0` | 10k 图像模仿器（`30.05 dB`）+ BiSeNet | `+0.1627`* | `1.0598`* | `1.338`* | 像素级可微渲染 + 外观图鉴视觉匹配 |
| **`v5.1`（当前）** | **+ 16 维各向同性比例 + 局部 ROI + BF16** | **`+0.1777`** | **`1.0326`** | **`1.036`** | **14/14 几何误差全面下降（-22.6%），5 项指标全胜** |
| **+ 方向 4** | **+ 低透明肤质叠加层（6 / 7 / 9）** | **`+0.1900`**† | **`1.0331`**† | — | **温和去除素模塑料感（实测 16%–28%），零脏脸伪影** |

<sup>* 同批次 `bf16` 真 FiveM 实拍 A/B（均启用方向 1 新外观图鉴）；† 为 8 张实际激活肤质层样本均值（6 张年轻光滑脸自动保持 `off` 零误触发）。</sup>

---

## 硬件与性能

- **测试平台**：Windows 11 + NVIDIA RTX 4060 Laptop（8 GB 显存）
- **推理峰值显存**：约 **`3.04 GB`**（`bfloat16` 混合精度，8 候选父母单 batch 并行优化）
- **单张推理耗时**：热加载后约 **`8–10 秒/张`**
- **10k 模仿器训练显存**：峰值约 **`3.39 GB`**

---

## 快速开始

### 1. 安装依赖（推荐使用 [`uv`](https://docs.astral.sh/uv/)）

```powershell
git clone https://github.com/liweiming2006-bit/FaceForge.git
cd FaceForge
uv sync
```

> **说明**：预训练权重（`models/pretrained/`）与本地训练权重/图鉴缓存（`models/`、`datasets/`）默认由 `.gitignore` 排除。完整 FiveM 棚拍采集与训练流程详见开发文档 [docs/PROGRESS.md](docs/PROGRESS.md)。

### 2. 单张照片推理（命令行）

```powershell
# 默认启用 v5.1 F2P + 外观图鉴匹配 + 低透明肤质叠加层
.venv\Scripts\python.exe -m adapters.gta.predict `
  --image path\to\portrait.jpg `
  --checkpoint models\gta_v2_male_cycle\best.pt `
  --mode f2p
```

附加 `--send-to-fivem --fivem-name apply.json` 即可将结果推送到本地 FiveM 采集棚，进服 F8 执行 `ff_apply apply.json` 实时 360° 预览。

### 3. 目录结构

```text
FaceForge/
├─ core/                  # 游戏无关通用层（ArcFace、MediaPipe、OpenCLIP、BiSeNet ROI、外观与肤质）
├─ adapters/
│  └─ gta/                # GTA V / Online 模仿器、F2P 优化器、外观图鉴匹配、实机校准 UI 映射
├─ fivem-server-data/     # 本地 FiveM 棚拍采集与真引擎桥接资源（faceforge_collector）
├─ scripts/               # 质检、图鉴采集、全自动训练与真引擎 A/B 评测脚本
└─ docs/
   ├─ assets/             # README 展示素材
   └─ PROGRESS.md         # 完整开发日志与对照实验记录
```

---

## 开发路线图

- [x] **男性 10k F2P 核心管线（`v5.1`）**：可微神经模仿器（`30.05 dB`）+ Centered OpenCLIP + 局部 ROI 解析 + 16 维各向同性几何比例 + `bf16` 稳定性加固
- [x] **官方 GTA Online 11 项面板轴向实机校准**：全部 19 项滑条极性与中英文标签核对完成
- [x] **外观图鉴视觉近邻匹配**：官方发型、胡须、眉形游戏内标准图鉴检索
- [x] **低透明度肤质叠加层**：`面色 (6)`、`晒伤肌理 (7)`、`痣与雀斑 (9)` 保守映射（`15%–35%`）
- [ ] **全球化 Web 在线版（方案 A）**：Modal Serverless GPU（FastAPI 常驻单例）+ 多语言静态前端（1:1 官方 2D 红点网格对照卡 + 一键导出高清长图）
- [ ] **女性 10k 完整分支**：女性数据采集、模仿器训练与女性外观图鉴
- [ ] **V1.5 扩展**：可选双视角（正脸+45° 侧脸）Z 轴深度校准；未来接入 `adapters/gta6/` 与 `adapters/rdr/`

---

## 免责声明

FaceForge 是独立的非商业开源技术研究项目，与 **Rockstar Games / Take-Two Interactive 无任何官方关联**。面向官方 GTA Online 使用时，本工具**绝不修改游戏文件或内存**，仅生成供玩家在官方捏脸室手动参考的参数对照卡。

## 开源协议

本项目基于 [MIT License](LICENSE) 开源。
