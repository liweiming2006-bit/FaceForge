---
name: faceforge-eval-loop
description: >-
  Guides real-photo closed-loop evaluation, real-engine FiveM A/B comparison,
  and OOD regression checks for FaceForge. Use this skill whenever tuning
  similarity, changing feature extractors/surrogates/optimizers, running
  predict.py or eval_v4_vs_v3.py, probing GTA likeness ceilings with ff_bridge,
  or verifying real-photo-to-GTA inference quality.
---

# FaceForge 真人照闭环评测与 A/B 对照规程

用于任何涉及“提升真人照相似度 / 改动特征层、代理模型、优化器或外观映射”的迭代，确保所有新旧方案在**同一评测集、同一真引擎渲染管线、同一验收指标**下可比，杜绝代理模型虚高自嗨（Surrogate Hacking）和历史 OOD 回归。

## 1. 固定评测集目录

- 评测集统一放在 `datasets/eval/{gender}/`（已由 `.gitignore` 排除，不入库）。
- 当前男性基准（`datasets/eval/male/`，共 **14 张**，覆盖全人种、多年龄段与难例）：
  - 东亚正脸与日常自拍：`01_selfie.jpg`（戴眼镜/刘海）、`06_edison.jpg`（东亚青年正脸）、`12_tony_leung.jpg`（熟龄东亚）
  - 欧美强光/闪光灯与不同年龄：`02_leonardo.jpg`（高曝偏白）、`14_bryan_cranston.jpg`（老年白人）
  - 欧美胡须/光头/长发/熟龄：`03_rdj.jpg`（山羊胡）、`04_al_pacino.jpg`（熟龄神态）、`11_jason_statham.jpg`（光头胡茬）、`13_keanu_reeves.jpg`（长发络腮胡）
  - 黑人/南亚/拉丁：`07_idris_elba.jpg`（黑人短寸）、`08_morgan_freeman.jpg`（老年黑人）、`09_shah_rukh_khan.jpg`（南亚强光侧脸观察项）、`10_pedro_pascal.jpg`（拉丁戴镜）
  - 3D 跨引擎参照：`05_geralt.jpg`（银白发、浓胡须、3D 建模域）
- 新增评测样本时仅追加编号文件，不覆盖旧图，以保证跨版本 A/B 连续可比。

## 2. 标准评测工作流

### 2.1 批量真引擎 A/B 闭环（推荐主流程）
1. 在本地 FiveM 客户端按 **F8**，执行：
   ```text
   restart faceforge_collector
   ff_bridge male
   ```
   看到 `[FaceForge] Bridge ACTIVE` 后**关闭 F8 控制台**（防止遮挡截图）。
2. 在项目根目录运行批量对照脚本（实拍全部样本并生成并排拼图）：
   ```powershell
   # v5.1 F2P (10k Imitator + BiSeNet ROI + 16d Ratios + bf16) vs v5.0 F2P A/B 对照（固定同款新外观图鉴）
   .venv\Scripts\python.exe -u scripts\eval_f2p_v51_ab.py --out datasets/eval/f2p_v51_ab_14_comparison.png

   # v5 F2P vs v4.1 对照（跨架构主力标尺）
   .venv\Scripts\python.exe scripts\eval_f2p_vs_v4.py --parse-weight 0.5 --out datasets/eval/f2p_14_comparison.png

   # 外观层图鉴视觉匹配 vs 旧硬编码规则 A/B 对照（固定相同 10k F2P 五官）
   .venv\Scripts\python.exe scripts\eval_appearance_ab.py --out datasets/eval/appearance_ab_14_comparison.png

   # v4.1 vs v3 历史回归对照
   .venv\Scripts\python.exe scripts\eval_v4_vs_v3.py
   ```
   - 离线快速初筛（不连 FiveM，仅查父母/肤色/参数分布/ROI 遮挡门控）：加 `--offline`（`eval_f2p_v51_ab.py` 另支持 `--offline --sweep` 权重扫描）。
3. 必须使用 `read_file` 打开生成的拼图（如 `datasets/eval/f2p_v51_ab_14_comparison.png`、`f2p_14_comparison.png` 或 `v4_vs_v3_comparison.png`；14 行大图建议拆分为上下两半高清查看）进行**目视验收**（重点排查 F8 控制台未关闭遮挡或角色偶发眨眼帧），不可仅凭终端数字下结论。

### 2.2 单张推理与游戏内 360° 预览
```powershell
# 推荐主力：10k F2P 图像级优化（--mode f2p，约 10 秒/张）
.venv\Scripts\python.exe -m adapters.gta.predict --image datasets/eval/male/01_selfie.jpg --checkpoint models/gta_v2_male_cycle/best.pt --mode f2p --send-to-fivem --fivem-name apply.json
```
在 FiveM F8 中运行 `ff_apply apply.json` 即可在捏脸室实机检查侧面与光照表现。

### 2.3 真引擎黑盒探顶（排查“模型问题 vs 引擎上限”）
当怀疑某类人脸受限于代理误差或游戏引擎自由度时，运行：
```powershell
.venv\Scripts\python.exe scripts\probe_gta_ceiling.py --image datasets/eval/male/06_edison.jpg
```
产出 `datasets/eval/ceiling/<stem>/comparison.png` 与 `report.json`，用于对比 `v3/v4` 与真引擎搜索上限的差距。

## 3. 统一 A/B 验收指标（严禁单看代理分数）

每次算法改动必须同时汇报以下 **4 项真引擎实拍指标**（全部基于 FiveM 实际渲染图计算）：

1. **真实 Centered CLIP 相似度（主指标，跨画风人种/骨相核心）**
   - 计算方式：对渲染图紧裁切内脸提 `ViT-B-16` CLIP 向量，减去 GTA 棚拍共享均值 $\mu_{\text{game}}$ 后 L2 归一化，与目标图紧裁切 CLIP 算余弦。
   - 同时对比 `surrogate_clip_cos` 与 `real_render_clip_cos`，监控**代理虚高（Surrogate Hacking）**落差。
2. **正面几何比例误差（`ratio_err`）与 BiSeNet 解析误差（`ParseLoss` / `ROI-Parse`）**
   - `ratio_err` 基于各向同性（`H/W` 校正）MediaPipe 18 维显式比例的 16 维正面有效子集（剔除 Z 轴鼻突 `idx=2` 与易受发际线影响的整脸高 `idx=17`），加载旧 10k 代理时需经 `_load_isotropic_ratio_stats` 自动换算；检查五官比例是否跑偏或打满畸变。
   - `ParseLoss`（`roi_weight=0.0` 原口径）与 `ROI-Parse`（眼/眉/鼻/口局部遮挡门控包围盒损失）联合检验五官轮廓贴合度。
3. **真实 ArcFace 相似度（辅助指标，仅作欧美/3D 参考）**
   - **已知规律**：纯 ArcFace 跨 Real→GTA 画风在东亚脸上几乎失明甚至负相关（`06_edison` 最像东亚方案 `M=35,F=7` 原照 ArcFace 为 `-0.036`，欧美大叔反为 `+0.035`）；**严禁单独以 ArcFace 淘汰东亚脸方案**。
4. **拼图目视验收（一票否决）**
   - 核查人种/性别/年龄感是否合理、五官轮廓是否自然、有无出戏外观伪影。

## 4. 必查 OOD 与工程回归清单

每次迭代验收前逐项过一遍，确认无以下已知回归：

- [ ] **代理虚高失控**：代理预测分数很高，但真 FiveM 实拍分数暴跌（如旧版 `v3` 在 `06_edison` 上代理 `0.205` vs 实拍 `0.022`）。
- [ ] **闪光灯过曝误配黑人/异族父母**：如 `02_leonardo` 过曝白照不得触发线性外推错配黑人父母。
- [ ] **白发/亮背景拉偏白参考**：如 `05_geralt` 银白发不得拉高整图白参考导致脸部误判为 `tan`。
- [ ] **白参考过暗导致 `rel_L` 饱和 `1.000`**：不得把正常暖肤色（如 `06_edison`）全挤进 `very_fair` 从而过滤掉东亚/暖肤父母。
- [ ] **性别/血统塌缩**：男性样本 `shape_mix` 不得塌向母亲（`< 0.40`）带出女式眼影；女性反之。
- [ ] **五官极端畸变与歪鼻抖动**：`chin_low(15)` 不得集体打满 `-0.85 ~ -0.90`；正面 Flip-TTA 下 `nose_twist(5)` 必须收束在极小范围（`|v| <= 0.12`）。
- [ ] **刘海/镜框污染与自然眨眼帧**：皮肤采样必须坚持双颊去极值中位数；局部 ROI 解析损失需对眼镜/刘海自动降权（`vis_weight` + `overall_vis`）；真引擎评测/优化需警惕 FiveM 偶发眨眼帧骗分（各向同性睁眼度 `< 0.065` 告警）。
- [ ] **纵横比与数值稳定性防线**：`compute_canonical_geometry` 必须带 `image_shape=(H, W)` 各向同性校正，禁止 `--incremental` 往旧非各向同性 `.npz` 混写新特征；F2P CUDA 优化坚持 `bfloat16`（不支持则 FP32）与终选 `torch.isfinite` 校验，杜绝 NaN 静默胜出。
- [ ] **外观层出戏项**：浓眉禁止使用带右眉刀疤的 `style=12`（使用 `0/10/1`）；年轻白皙脸不得误检银白胡茬或过度 `ageing` 皱纹。

## 5. 架构与记录红线

- 通用特征提取（ArcFace / MediaPipe / OpenCLIP / Face Parsing / 通用外观）必须留在 `core/`，禁止混入任何 GTA ID 或滑条映射。
- 完成一轮有效 A/B 对比并确认优于基线后，将量化对照表与关键结论同步至 `docs/PROGRESS.md`。
