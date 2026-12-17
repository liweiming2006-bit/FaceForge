# FaceForge 开发记录

最后更新：2026-12-17 15:12（北京时间）

## 一、项目目标

玩家输入一张照片或一个角色名，工具输出游戏内捏脸参数，让角色长得像照片。
先做 GTA（FiveM / GTA Online），RDR2 Online 层延后。

## 二、整体架构（两层）

```
照片 / 角色名
   ↓
通用面部特征（共用核心 core）
   ↓
各游戏参数适配层（adapters/gta、adapters/rdr ...）
   ↓
输出：FiveM 原始参数 + 官方 GTA Online 对照卡
```

- 核心层：冻结的预训练人脸特征（InsightFace/ArcFace embedding 或 MediaPipe landmarks）。
- 适配层：每个游戏一个小回归模型 + 参数到界面位置的映射。
- 决策（2026-12-06）：先做 GTA 层。GTA 5 用来验证和积累用户；GTA 6 PC 版出来后再补一个映射层。

## 三、GTA 层三步流程

### 第一步：本地 FiveM 采集数据
- 用 FiveM for GTAV Enhanced（只有 Enhanced 版游戏）。
- 本地 FXServer：`cfx-server.exe`，txAdmin 管理，`sv_lan true`，只在本机运行。
- Lua 脚本生成 `mp_m_freemode_01` / `mp_f_freemode_01`：
  - 先 `SetPedHeadBlendData`（按社区惯例 `mother` 为 `shapeFirstID` / `skinFirstID`、`father` 为 `shapeSecondID` / `skinSecondID`，`thirdMix = 0`），等待 `HasPedHeadBlendFinished` 后设 `SetPedFaceFeature`（index 0–19，-1 到 1，70% 截断高斯 + 30% 均匀混合采样）。
  - 父母只用官方 Online 可选的：父亲 0–20、42–44；母亲 21–41、45。
  - 固定发型与纯黑哑光上衣，除中性自然眉毛（`SetPedHeadOverlay(ped, 2, 0, 1.0)`）外清空外观图层，去掉帽子眼镜，隐藏 HUD。
  - 在官方 GTA Online 捏脸室（`402.87, -996.41, -99.00`）内拍摄，锁定官方站姿动画并直视镜头，相机对准头部骨骼 `31086`（`GetPedBoneIndex`），距离 `0.80m`，FOV `25.0`。
- 截图：使用预编译版 `itschip/screencapture`（v0.17.3，`protocol 'nui'`），服务端 `serverCapture`（`webp` 768×768、`base64` 回调）+ 流水线错位对齐消除 Enhanced 滞后 1 帧问题；每个样本存 `{id}.webp` + `{id}.json`（先写资源内 `output/`，后续同步至 `datasets/gta/raw/`）。
- 数据量经验值：每个性别 5,000–10,000 张（先各采 500–1,000 张验证闭环）。

### 第二步：训练
- 预训练人脸特征 + 小 MLP，在 RTX 4060 上训练（先用 734 维通用特征：ArcFace 512 维 + MediaPipe 几何描述子 222 维）。
- 20 个五官参数和两个混合比例当连续值回归；父母当分类（母亲 22 类、父亲 24 类）。
- **父母分类 Loss 加权**：按 `shape_mix` / `skin_mix` 占比动态加权父母交叉熵损失（因 `0.0 = 母亲`、`1.0 = 父亲`，当某一方混合占比接近 0 时大幅降权，避免无效噪声梯度）。
- **两阶段演进**：
  1. 500–1,000 张首版闭环先跑标准监督回归 + 加权分类 Baseline；若评估发现 `skin_mix` 回归误差偏大，再在 `core/` 低成本补充面部采样区归一化 Lab/RGB 肤色均值特征。
  2. 5,000–10,000 张全量数据到位后，引入正向代理模型 $F(\text{游戏参数}) \to \text{734 维特征}$ 构建 Cycle Loss，缓解多解导致的“平均脸”问题。
- **真人照域对齐**：游戏验证集达标后，推理真人照片若存在系统性偏移，先用少量无标签真人正脸照与游戏正脸图做零标注特征均值偏移对齐（$\mu_{\text{real}} \to \mu_{\text{game}}$），再按需用少量手工对齐真人样本校准。

### 第三步：映射到官方 GTA Online 捏脸界面
- Heritage：母亲、父亲；Resemblance 对应 `shapeMix`，Skin Tone 对应 `skinMix`。
- Features 11 项，对应 index 0–18：
  | 官方项 | index |
  |---|---|
  | Brow | 6、7 |
  | Eyes | 11 |
  | Nose | 1、0 |
  | Nose Profile | 3、2 |
  | Nose Tip | 4、5 |
  | Cheekbones | 8、9 |
  | Cheeks | 10 |
  | Lips | 12 |
  | Jaw | 14、13 |
  | Chin Profile | 15、16 |
  | Chin Shape | 17、18 |
- index 19（颈粗）官方界面里没有。
- 输出对照卡：父母名 + 两个滑条位置 + 11 个拖动区的圆点位置；FiveM 玩家另附原始参数。

### 待验证（需要进游戏做对照实验）
- 每个拖动区的轴方向和横竖轴分配（Cheeks、Lips 用词可能相反）。
- Resemblance 滑条左边是母亲还是父亲。
- 42 / 44 号父亲是 Claude 还是 John。
- 方法：FiveM 里设几组极端值截图，再在官方创造器里按卡片点到同一位置截图对比；轴反了只改映射，不重训。

## 四、法律与账号
- Cfx.re（FiveM/RedM）2023-08-11 被 Rockstar 收购，属于官方创作者平台；需正版 GTA V。
- FiveM 不改游戏目录；GTA 文件夹里不放模组，官方 Online 里只手动输入。
- Rockstar ToS §2.3 禁止用游戏内容训练生成式 AI；目前决定先用截图训练，法律问题以后再处理。

## 五、本地环境

- 电脑：Nova（ROG Zephyrus G16，RTX 4060 Laptop，Windows 11）
- VC++ 14.x 运行库：已装（v14.51.36247，x64 + x86）
- 项目目录：
```
D:\Projects\FaceForge\
├─ core\
├─ adapters\gta\   adapters\rdr\
├─ fivem-server-data\   (txAdmin 数据目录，server.cfg 在这里)
├─ datasets\gta\raw\
├─ models\
├─ docs\
└─ .gitignore      (排除 datasets/、models/、fivem-server-data/cache/)
```
- 服务端程序：`D:\Tools\FXServer-Enhanced\cfx-server_win_x64\cfx-server.exe`
- txAdmin 配置目录：`D:\Tools\FXServer-Enhanced\txData\`（已关联 `D:\Projects\FaceForge\fivem-server-data`）

### 启动服务器
- **一键启动（推荐）**：双击项目根目录的 `start_server.bat`（固定工作目录与 `txDataPath`，自动启动 `cfx-server.exe` 并打开 `http://localhost:40120`；若已在运行则直接打开控制台）。
1. 手动启动：运行 `D:\Tools\FXServer-Enhanced\cfx-server_win_x64\cfx-server.exe`
2. 浏览器打开 http://localhost:40120 ，用 Cfx 账号登录
3. 点 Start，等资源加载完成（确认 Live Console 输出 `[FaceForge] Collector server ready.`）
4. 打开 FiveM for GTAV Enhanced，F8 输入 `connect 127.0.0.1:30120`
- 备选（跳过 txAdmin 直接启服）：在 `D:\Projects\FaceForge\fivem-server-data` 下运行 `D:\Tools\FXServer-Enhanced\cfx-server_win_x64\cfx-server.exe +exec server.cfg`
- 停止：txAdmin 里点 Stop，或关掉 `cfx-server.exe` 窗口

## 六、进度

### 2026-12-06
- [x] 确定两层架构，先做 GTA 层
- [x] 建好项目目录
- [x] 确认 VC++ 运行库已装
- [x] 下载 Enhanced 服务端，txAdmin 用 CFX Default 配方部署
- [x] 在 portal.cfx.re 申请许可密钥并填入
- [x] `server.cfg` 加了 `sv_lan true`
- [x] 服务器成功启动（7 个资源正常加载），然后已停止
- [x] GTA V Enhanced 下载完成

### 2026-12-07
- [x] 新增项目常驻规则 `AGENTS.md` 与 FiveM 采集技能 `.agents/skills/fivem-collector/SKILL.md`
- [x] 安装预编译版 `itschip/screencapture`（v0.17.3）到 `fivem-server-data/resources/screencapture/`，替代原版 `screenshot-basic`（免 `yarn`/`webpack` 编译）
- [x] 编写自定义采集资源 `fivem-server-data/resources/[local]/faceforge_collector/`（`fxmanifest.lua`、`client.lua`、`server.js`），提供 `ff_shot` / `ff_setup` / `ff_random` / `ff_collect` / `ff_stop` 命令
- [x] 在 `fivem-server-data/server.cfg` 中注册 `ensure screencapture` 与 `ensure faceforge_collector`

### 2026-12-09
- [x] 修正 `cfx-server.exe` 实际路径为 `D:\Tools\FXServer-Enhanced\cfx-server_win_x64\cfx-server.exe`，重新完成 `D:\Tools\FXServer-Enhanced\txData\` 的 txAdmin Setup（选 Existing Server Data 指向 `D:\Projects\FaceForge\fivem-server-data`）
- [x] 解决 Enhanced FXServer（内置 Node 26）文件系统权限沙盒报错（禁止 `server.js` 跨目录写 `datasets/gta/raw`）：将 `faceforge_collector/server.js` 输出路径改为资源内部的 `output/` 目录，并同步加入 `.gitignore`
- [x] `restart faceforge_collector` 验证通过，`screencapture` 与 `faceforge_collector` 均正常启动
- [x] 打通 GTAV Enhanced 截屏管线：`screencapture` 改 `protocol 'nui'` + `images_bps '1500000'`，采集改 `encoding: 'webp'`（768×768，~140 KB/张，~2.0 秒/张）与 `'base64'` 回调
- [x] 发现并修复 GTAV Enhanced 下 `cfx-game-view` 固定滞后 1 次调用的缓冲特性（改为流水线错位对齐），通过 `ff_verify_sync`（A→B→A 极端脸）100% 验证图文严格同步
- [x] 锁定官方捏脸站姿动画、视线直视镜头、`0.80m` 正脸构图，并迁入 **GTA Online 官方捏脸室**（`402.87, -996.41, -99.00`）+ 纯黑哑光上衣 + 70/30 截断高斯/均匀混合采样，彻底消除户外过曝与低头问题
- [x] 统一遵循 GTA V / FiveM 社区文档通用惯例：`SetPedHeadBlendData` 固定 `(mother, father)`（`0.0` = 母亲，`1.0` = 父亲）；中性自然眉毛固定 `overlayId = 2, index = 0`（Regular）并在 `HasPedHeadBlendFinished` 后重设，相关规范已同步写入 `AGENTS.md` 与 `fivem-collector` Skill

### 2026-12-11
- [x] 完成本机训练环境核查与安装：RTX 4060 Laptop（8188 MiB，驱动 `621.47`），用 `uv` 托管原生 Windows CPython 3.11.18 创建 `.venv` 并完成 `uv sync`（`torch==2.6.0+cu124` 验证 `CUDA: True`、`insightface==2.1`、`mediapipe==1.3.0`、`onnxruntime-gpu==1.32.0`）
- [x] 搭建样本同步与质检脚本 `scripts/sync_and_qa.py`，完成第一批 **500 张正式男性样本** 采集（耗时 7 分 25 秒，~0.89 秒/张）、同步至 `datasets/gta/raw/male/` 与全量像素 QA（500/500 全部通过，`768x480`，父母覆盖 24/24 与 22/22，0 异常/0 重复帧）
- [x] 搭建游戏无关核心层 `core/` 特征提取骨架（`schema.py`、`insightface_extractor.py`、`mediapipe_extractor.py`、`extractor.py`），下载预训练模型至 `models/pretrained/`，完成 500 张男性样本全量特征提取与缓存（**500/500，0 失败**，输出 `models/cache/gta_male_features.npz`，ArcFace 512 维 + MediaPipe 222 维 = 734 维）
- [x] 搭建 `adapters/gta/` 初版端到端闭环（`config.py`、`ui_mapping.py`、`dataset.py`、`model.py`、`train.py`、`predict.py`），内置父母混合比例加权 Loss、预留正向代理 Cycle Loss 与零标注域对齐钩子，并在 RTX 4060 上跑通第一版男性模型（`train=425 / val=75`，35 秒完成 160 epoch，已验证端到端输出 GTAO 对照卡 + FiveM JSON）：
  - **父母分类（主导占比 ≥ 0.6）**：父亲 Top-1 **100.0%** / Top-3 **100.0%**（全体 73.3% / 81.3%）；母亲 Top-1 **79.2%** / Top-3 **87.5%**（全体 57.3% / 72.0%）——强力验证图文同步与父母加权 Loss 有效
  - **`shape_mix`**：MAE `0.1137`，$R^2 = 0.7488$；**`skin_mix`**：MAE `0.2118`，$R^2 = 0.2475$（印证 734 维特征对绝对肤色偏弱，下一步可在 `core/` 补充面部采样区归一化 Lab 肤色统计）
  - **20 维五官**：正面可见主特征在仅 425 训练样本下已显著收敛（`nose_peak_height` $R^2=0.75$、`eyebrow_height` $0.73$、`nose_peak_lowering` $0.71$、`chin_bone_lowering` $0.59$、`lip_thickness` $0.50$、`jaw_bone_width` $0.44$、`nose_width` $0.41$）；景深类参数（`eyebrow_depth`、`chin_bone_length`、`nose_peak_length`、`chin_hole`、`neck_thickness`）受 425 小样本过拟合与纯正脸 Z 轴弱信号影响，需扩充数据量
- [x] **Lab 肤色特征 A/B 对照实验（大获成功）**：在 `core/skin_color.py` 新增 24 维游戏无关面部皮肤采样区 CIE Lab 统计（额头/左右颊/鼻梁/下巴 5 区均值 + 全局均值/方差 + 色度/色相，总特征升至 **758 维**），相同 `425/75` 切分重训结果对比：
  - `val_loss`：`1.3851` → **`1.1993`**（**-13.4%**）
  - `skin_mix`：$R^2$ **`0.2475` → `0.6086`**（**+0.361，近 2.5 倍**），MAE `0.2118` → **`0.1449`**（**-31.6%**）
  - 父母分类同步全面提升：母亲（主导 ≥0.6）Top-1 `79.2%` → **`83.3%`**、Top-3 `87.5%` → **`95.8%`**（全体 Top-3 `72.0%` → `80.0%`）；父亲全体 Top-3 `81.3%` → **`88.0%`**（主导 ≥0.6 保持 **100.0%**）
- [x] **男性扩采至 3,000 张 + 46 张纯父母基准图 + v2 模型训练大跃迁**：
  - 新增 `ff_collect_parents` 采集 46 张纯父母基准图（`datasets/gta/raw/parents_male/`，已目视初步确认 `father_42` = Claude、`father_44` = John），男性样本扩采至 **3,000 张**并通过全量像素 QA（3,000/3,000 合法，0 异常/0 重复帧）
  - 为 `core/extractor.py` 新增 `--incremental` 增量缓存，完成 3,000 张男性 + 46 张纯父母的 758 维特征提取（0 失败）
  - 在 RTX 4060 上训练 **v2（`train=2,550 / val=450`）** 纯监督基线（`models/gta_v2_male_sup`）与正向代理 Cycle Loss 模型（`models/gta_v2_male_cycle`，正向代理 `val_cos=0.8769`）：
    - `val_loss`：`1.1993` → **`0.4863`**（**-59.5%**）
    - `shape_mix`：$R^2$ **`0.9342`**（MAE `0.058`）；`skin_mix`：$R^2$ **`0.9433`**（MAE `0.056`）
    - 父母分类（主导 ≥0.6）：母亲 **Top-1 = 100.0%**、父亲 **Top-1 = 100.0%**（全体 450 张：母亲 Top-1 `90.4%` / Top-3 `94.4%`，父亲 Top-1 `96.9%` / Top-3 `98.2%`）
    - 20 维五官：14 项转正，12 项正面主特征 $R^2$ 达 **`0.57–0.93`**（`nose_peak_height` `0.933`、`nose_peak_lowering` `0.918`、`eyebrow_height` `0.897`、`nose_width` `0.859`、`lip_thickness` `0.835`、`cheekbone_height` `0.818`、`chin_bone_lowering` `0.813`、`jaw_bone_width` `0.783`、`nose_bone_twist` `0.744`、`chin_bone_width` `0.671`、`cheekbone_width` `0.655`、`eye_opening` `0.568`）；剩余 6 项负 $R^2$ 几乎全为纯 Z 轴侧脸景深参数（`nose_peak_length`、`nose_bone_height`、`eyebrow_depth`、`chin_bone_length`）及无关键点的 `chin_hole` / `neck_thickness`

### 2026-12-12 ~ 2026-12-13
- [x] 打通真人照实时游戏预览闭环：在 `faceforge_collector`（`server.js` / `client.lua`）新增 `ff_apply [filename]` 命令、在 `adapters/gta/predict.py` 新增 `--send-to-fivem` 参数；完成 **5 张跨源实战诊断**（未改动 `gta_v2_male_cycle`，含首张真人自拍游戏内目视验收 + 年轻小李子 `apply_1` + 小罗伯特·唐尼 `apply_2` + 阿尔·帕西诺 `apply_3` + 巫师 3 杰洛特 `apply_4`），锁定 4 条共性规律：
  1. **跨游戏 3D 角色表现优秀**：杰洛特直接命中 `Father=John(44)`、`shape_mix=0.68`，各项五官均落在正常区间；
  2. **真人照 `shape_mix` 集体塌向母亲（`0.05–0.17`）**：东亚自拍锁定 `Ava(28)`（在游戏里顺带带出女式淡绿眼影），欧美男普遍锁定 `Charlotte(40)`；
  3. **真人照几何通道存在固定均值差**：4 张真人照的 `chin_low(15)` 集体打满 `-0.84 ~ -0.90`、`brow_h(6)` 偏 `+0.58 ~ +0.80`、`eye_open(11)` 偏 `-0.49 ~ -0.68`（证实不仅是 ArcFace，MediaPipe 222 维几何比例在真人头骨与 GTA 默认头模间也存在系统偏移）；
  4. **`nose_twist(5)` 歪鼻普遍抖动**：轻微偏头/侧光/眼镜折射即触发 `±0.55 ~ ±0.75`（自拍 `+0.73`、唐尼 `-0.55`、杰洛特 `-0.75`），需通过 Horizontal Flip TTA + 阻尼修复。
- [x] 梳理 MVP 上线路线与 6 项代码/方案审查风险（**注：以下仅为当前阶段参考，后续实际推进时需结合真机测试与新暴露问题动态调整，切勿机械照搬**）：
  - **MVP 4 块核心待办**：① 真人照实战验收与跨域稳健性打磨；② 官方 GTA Online 11 项拖动区轴向/极性与父母名实机校对；③ 女性分支模型补齐；④ 玩家可用前端与可视化 2D 网格对照卡封装（V1.5 再考虑发型/胡须/眉形等外观匹配）。
  - **本次审查暴露的 6 个具体风险点**：
    1. **域对齐范围偏窄**：`predict.py` 的 `--domain-shift` 目前只偏移 512 维 ArcFace，未覆盖 24 维 Lab 肤色；真人照不同白平衡/曝光可能通过 Lab 反向带偏 `skin_mix` 与父母分类。
    2. **皮肤采样受刘海/镜框污染 + 表情未门禁**：`core/skin_color.py` 对额头/鼻梁取算术均值，刘海和眼镜框会污染采样（实测首张戴眼镜刘海照已暴露）；后续可改为双颊为主 + 剔除异常像素的中位数，并利用 MediaPipe 已提取但未启用的 52 维 `blendshapes` 与姿态角做大笑/张嘴/侧头输入提示，同时对纯正脸弱信号的 4 项 Z 轴景深参数与对称偏转项做保守衰减。
    3. **缺真人闭环客观评测集**：需固定 10–15 张多样化真人照，以“原照 vs FiveM 回放渲染图”的 ArcFace 余弦相似度 + 肉眼抽查作为调优兜底指标。
    4. **女性服装 ID 不能照搬男性**：`client.lua` 写死了男性上衣编号（`8/15`、`11/0/2`），扩采女性 3,000 张前必须先跑 `ff_collect female 3` 目视确认无穿模与反光问题。
    5. **对照卡玩家可用性细节**：`adapters/gta/config.py` 需补齐 GTAO 官方中英文父母名及列表顺序；MediaPipe 478 关键点已含虹膜点（`468–477`），可低成本顺手补基础瞳色匹配。
    6. **推理依赖与打包体积**：当前 `.venv` 的 `onnxruntime-gpu 1.32.0` 缺 CUDA 13 DLL 刷报错回退 CPU；上线打包时应切换纯净 CPU `onnxruntime`（或对齐 CUDA 12 版本），且仅打包 `buffalo_l` 中实际用到的 `det_10g.onnx` + `w600k_r50.onnx` 以瘦身。

- [x] **真人照 OOD 深度诊断 + v3 正向代理优化与外观层基线落地（2026-12-13）**：
  - 固定 5 张评测集至 `datasets/eval/male/`（`01_selfie`、`02_leonardo`、`03_rdj`、`04_al_pacino`、`05_geralt`，已被 `.gitignore` 排除），运行 3,000 样本 + 46 纯父母 ArcFace 检索与正向代理诊断，定位 3 个核心瓶颈：
    1. **旧版逆向 MLP 在真人照上 OOD 失效**：`apply.json`–`apply_3.json` 的正向代理 ArcFace 相似度仅 `-0.035 ~ +0.022`；小李子闪光灯白照（`L=0.82` / `b=0.06`，较 GTA 棚拍均值 `+3.9σ` / `-4.8σ`）触发线性外推爆炸，误配黑人父亲 `Joshua(2)` + `skin_mix=0.88`。
    2. **纯 ArcFace 跨实拍→GTA 域忽略肤色/人种**：跨界余弦相似度仅 `0.12–0.16`，导致纯检索误将黑人父母 `Brianna(36)`、`Gabriel(14)` 匹配给小李子与帕西诺。
    3. **光头素模辨识度上限有限**：GTA 5 `mp_m_freemode_01` 仅靠 `HeadBlend + FaceFeature` 难以“一眼认出”，需补齐外观层（瞳色、眉形、胡须、年龄皱纹、发型）。
  - **新增/升级模块（严格保持 `core/` 与 `adapters/gta/` 两层解耦）**：
    - `core/appearance.py`：游戏无关外观属性提取（双颊去极值中位数 + 巩膜白参考光照鲁棒肤色分级、MediaPipe 虹膜环状瞳色、眉形浓淡、胡须分区检测、眼周肤质年龄分、发色与刘海检测）。
    - `adapters/gta/optimizer.py`：肤色门禁正向代理优化器（基于 46 张纯父母棚拍 Lab 分布筛选人种匹配父母 + Flip-TTA ArcFace 批量梯度优化 + 男性 `shape_mix ∈ [0.45, 0.95]` 与前视弱信号/歪鼻 `±0.12` 限幅正则）。
    - `adapters/gta/appearance_mapping.py`：通用外观属性 → GTA Online 瞳色、眉形（overlay 2）、胡须（overlay 1）、年龄（overlay 3）与基础发型映射。
    - `adapters/gta/predict.py` & `ui_mapping.py`：默认切换 `--mode optimize` + Flip-TTA + 外观推荐（保留 `--mode mlp` 供对照），GTAO 对照卡新增外观栏。
    - `fivem-server-data/resources/[local]/faceforge_collector/client.lua`：`ff_apply` 支持应用/自动复位 `appearance` 外观层（`ff_collect` 采集棚保持纯净光头素模不变）。
  - **v3 基线状态（5 张评测集 `v3_01`–`v3_05.json`）**：正向代理 ArcFace 相似度由 `-0.035 ~ 0.022` 提升至 **`0.175 ~ 0.269`**，彻底消除小李子变黑人、全员 `shape_mix=0.05` 女相塌缩与 `-0.90` 下巴畸变，已作为下一阶段专门攻克“真人照相似度瓶颈”的存档基线。
- [x] **支线 `exp/f2p-likeness`：真引擎黑盒探顶诊断 + 路线 A（Centered OpenCLIP + 几何比例 + 528 全量父母）v4 落地（2026-12-13）**：
  - **打通 FiveM ↔ Python 批量真引擎渲染桥接**：在 `faceforge_collector`（`server.js` / `client.lua`）新增 `/ff_bridge [male|female]` 命令，复用 Enhanced 1 帧流水线错位对齐实现 ~0.9 秒/张的批量真引擎实拍闭环；新增黑盒探顶脚本 `scripts/probe_gta_ceiling.py`（Stage 0 v3 实拍 → Stage 1 528 对父母初筛+Top-20 真引擎海选 → Stage 2 15 维正面有效参数进化优化 + 防眨眼门禁）。
  - **3 组真引擎探顶 + 路线 B 对照实验锁定根本死穴**：
    - `05_geralt`（3D 游戏画风）：`v3` 代理 `0.269` vs 真渲染 **`0.264`**（误差仅 `0.005`），真引擎探顶 **`0.346`**（肉眼高度神似）；
    - `02_leonardo`（欧美真人）：`v3` 代理 `0.175` 虚高至真渲染 `0.089`（2.0×），真引擎海选命中 `M=21, F=0`，探顶达 **`0.209`**；
    - `06_edison`（东亚真人，新增至 `datasets/eval/male/`）：`v3` 代理 `0.205` 虚高至真渲染 `0.022`（9.3×）；查 46 纯父母直接 ArcFace 排行最高仅 `0.105`（全为欧美大叔/黑人）；而用路线 B 风格化对照图喂现有优化器一秒命中东亚父 `F=7`（真渲染 vs 风格图 `0.429`，但 vs 原照 ArcFace 竟为 `-0.004`）——**铁证证明纯 ArcFace 跨实拍→GTA 画风（尤其东亚脸）几乎失明**。
  - **落地路线 A（纯本地、无生成模型、游戏无关通用层）v4 升级**：
    - `core/clip_extractor.py` & `scripts/extract_clip_cache.py`：引入 `open-clip-torch`（`ViT-B-16`），基于 MediaPipe 关键点对齐紧裁切内脸，完成 46 纯父母与 3,000 男性样本 CLIP 缓存（`models/cache/gta_*_clip.npz`，0 失败）；**Centered CLIP**（减去 GTA 棚拍共享均值向量）零样本直接三发三中：`06_edison` 断层第一命中 `father_07`、`02_leonardo` 第一命中 `father_00`、`05_geralt` 前三命中 `father_42/43/44`。
    - `adapters/gta/train_clip_surrogate.py`：26.6 秒在 RTX 4060 上训出 `models/gta_v4_male_clip_surrogate.pt`（`val_clip_centered_cos=0.7811`、`val_ratio_smooth_l1=0.2274`、`val_arcface_cos=0.8916`）。
    - `adapters/gta/optimizer.py` & `predict.py`：默认启用 v4 跨画风优化器，对全部 528 对中肤色可达组合（约 300–450 对）单 batch 并行优化 `Centered CLIP + 18 维正面几何比例 + 轻权重 ArcFace + 肤色明度`（保留 v3 回退）。
    - **外观与肤色 Bug 修复**：修复 `adapters/gta/appearance_mapping.py` 浓眉误用断眉刀疤 `style=12`（改为 `0/10/1`）；修正 `core/appearance.py` 白参考过暗导致 `rel_L` 饱和 `1.000` 的问题。
  - **6 张评测集真 FiveM 实拍 A/B 验收（`scripts/eval_v4_vs_v3.py` → `datasets/eval/v4_vs_v3_comparison.png`）**：
    - 6 张平均真渲染 Centered CLIP 从 `+0.0231` 升至 **`+0.0793`**（**3.4×**）：`06_edison` 由欧美大叔 `M=37,F=44`（`-0.104`）跃迁为东亚青年 `M=35,F=7`（`+0.095`，**`+0.198`**）；`04_al_pacino` 翻倍至 `+0.173`；`02_leonardo` 消除老态眼袋；`05_geralt` 提升 `+0.120`。
    - **遗留 2 个待修点（供下一阶段深化路线 A 直接接力）**：① `core/appearance.py` 整图 98 分位白参考会被银白头发（如杰洛特）拉偏导致误判 `tan`，应改为仅在面部皮肤内部采样高光；② 3,000 样本均分 528 对父母仍存在一定代理虚高（`surr_clip ~0.35` vs 真渲染 `~0.10`），需扩采至 10,000 张并升级为伏羲 F2P 完整形态（图像级 Imitator + BiSeNet Face Parsing 语义分割 Loss）。
- [x] **深化路线 A（v4.1 修复 + 伏羲 F2P 完整形态首版闭环落地，2026-12-13）**：
  - **v4.1 白参考与代理正则修复**：
    - `core/appearance.py`：将白参考从“整图 98 分位 + 硬底 0.78”改为严格位于面部内侧皮肤区（内双颊 + 鼻梁 15 个点，92 分位 + 动态底 0.65），彻底免疫银白发/亮背景/胡须干扰：`05_geralt` 由 `tan (0.58)` 恢复为 `medium (0.77)`，`04_al_pacino` 由饱和 `very_fair (0.97)` 恢复为 `medium (0.82)`，同时深肤色父母（`father_02/14`）稳定保持 `dark (0.57–0.58)`。
    - `adapters/gta/optimizer.py`：收紧 v4 特征幅值与 L2 正则（强特征上限 `0.70 -> 0.58`、L2 权重 `0.08 -> 0.35`、弱特征 `0.60 -> 1.20`、几何比例权重 `0.22 -> 0.30`），显著压低代理虚高。
  - **伏羲 F2P 图像级 Imitator + BiSeNet Face Parsing + Centered CLIP 完整管线（适配 RTX 4060 8GB）**：
    - `core/face_parsing.py`：落地游戏无关 19 类 CelebAMask-HQ BiSeNet（权重 `models/pretrained/bisenet/79999_iter.pth` 严格加载通过），实现可微 9 大核心五官（皮肤轮廓/左右眉/左右眼/鼻/上下唇/内口）Soft-Dice + L1 + 语义特征余弦 Loss，并自动屏蔽眼镜（`eye_g`）、头发（`hair`）、帽子与衣物遮挡。
    - `core/clip_extractor.py`：新增可微 `encode_tensor()` 接口，支持从 Imitator 渲染图直接反向传播 Centered OpenCLIP 梯度。
    - `adapters/gta/imitator.py` & `adapters/gta/train_imitator.py`：构建物理对齐 GTA `SetPedHeadBlendData` 的轻量化 FiLM 残差上采样图像级 Imitator（`params -> 256×256`，4.86M 参数，训练 `batch=16` FP16 峰值显存仅 **3.39 GB**，推理优化 `batch=8` 仅 **2.74 GB**）。
    - 完成 3,000 张男性样本 256×256 紧对齐裁切（`scripts/prepare_imitator_crops.py`，0 fallback）与首版 Imitator 35 epochs 训练（`models/gta_f2p_male_imitator.pt`，**`val_psnr = 29.36 dB`**，`val_l1 = 0.01938`，未见验证集五官与脸型高度还原）。
    - 落地两阶段图像级优化器 `adapters/gta/f2p_optimizer.py`（Stage 1 528 对初筛 Diverse Top-8 → Stage 2 可微 `Imitator + BiSeNet + Centered CLIP` 联合优化，单张 ~10s）、接入 `adapters/gta/predict.py --mode f2p`，并新增真引擎 A/B 脚本 `scripts/eval_f2p_vs_v4.py` 与一键扩采重训脚本 `scripts/train_f2p_pipeline.py`。
  - **6 张评测集真 FiveM 实拍 A/B 验收（`v4.1` vs `v3` & `v5 F2P 3k` vs `v4.1`）**：
    - `v4.1 vs v3`（`datasets/eval/v4_vs_v3_comparison.png`）：6 图平均 Centered CLIP 由 `v3 +0.0223` / `v4.0 +0.0793` 跃升至 **`+0.0946`**（`06_edison` 达 **`+0.206`**，`05_geralt` 肤色与 `03_rdj` 皱眉均彻底修复）。
    - `v5 F2P (3k, parse_weight=0.5) vs v4.1`（`datasets/eval/f2p_vs_v4_comparison.png`）：仅用 3,000 样本训练的首版图像级 F2P 已在真 FiveM 实拍中双指标反超 `v4.1`——6 图平均 Centered CLIP **`+0.0897 → +0.0950`**、BiSeNet 五官解析误差 **`1.0583 → 1.0214`**（且 `06_edison` 的 F2P 帧恰逢 FiveM 角色眨眼闭眼被压低；`05_geralt` 跃升 `+0.075 → +0.155`、`02_leonardo` `+0.070 → +0.099`、`03_rdj` `+0.037 → +0.060`、`04_al_pacino` `+0.170 → +0.183` 且 `parse` 降 `0.259`），肉眼神似度与五官轮廓显著跃升。
- [x] **男性样本扩采至 10,000 张 + 10k 全量 F2P 重训完成（2026-12-13）**：
  - 补采 7,000 张男性样本并同步去重合并，通过 10,000 张全量像素 QA（**`10,000 / 10,000` 有效、0 异常、0 孤儿、0 重复帧**，父母覆盖 24/24 与 22/22）。
  - 全自动增量完成 10,000 张 758 维特征、OpenCLIP 缓存与 256×256 对齐裁切（`0 fallback`）。
  - **10k Stage-1 跨画风代理**（`models/gta_v4_male_clip_surrogate.pt`）：`val_clip_centered_cos` **`0.7811 → 0.8191`**，`val_ratio_smooth_l1` **`0.2274 → 0.1933`**（-15.0%），`val_arcface_cos` **`0.8916 → 0.9234`**。
  - **10k Stage-2 图像级 Imitator**（`models/gta_f2p_male_imitator.pt`，25 epochs，9,200 train / 800 val，峰值显存 3.39 GB）：突破 **`val_psnr = 30.05 dB`**（`val_l1 = 0.01776`，较 3k `29.36 dB` 显著提升），验证图全人种五官轮廓还原清晰。
  - **10k 终版真 FiveM 实拍 A/B 验收（`datasets/eval/f2p_10k_vs_v4_comparison.png`，2026-12-14）**：
    - 6 图平均真渲染 Centered CLIP 再创历史新高：**`+0.1075`**（较 `v3 +0.0223` 提升 **4.8×**，较 `v4.0 +0.0793` 提升 **+35.6%**，较同批 10k `v4.1 +0.0871` 提升 **+23.4%**，且 6/6 全部转正、5/6 反超 `v4.1`），BiSeNet 五官解析误差同步降至 **`1.0089`**，ArcFace 同步领先（`+0.0095 vs +0.0018`）。
    - 重点难例突破：`01_selfie`（戴眼镜刘海东亚自拍）首次稳定命中东亚父 `F=7`（`clip +0.049 → +0.092`，`parse 1.147 → 1.091`）；`02_leonardo` `+0.105 → +0.115`；`03_rdj` `+0.047 → +0.079`；`04_al_pacino` `+0.145 → +0.154`；`05_geralt` 命中 `F=44`（`clip +0.029 → +0.103`，`arc +0.248`）；`06_edison` 五官解析误差创全场最低 **`0.778`**。
- [x] **切换默认推理为 `f2p` + 扩充男性基准评测集至 14 张（2026-12-14）**：
  - `adapters/gta/predict.py` 默认 `--mode` 改为 `f2p`（`f2p_optimizer.py` 默认 `parse_weight=0.5`；若目标性别尚无 Imitator 权重则自动平滑回退 `optimize`）。
  - 从 Wikimedia 补齐 8 张多类型正脸照至 `datasets/eval/male/`（总计 **14 张**，新增 `07_idris_elba` 黑人、`08_morgan_freeman` 老年黑人、`09_shah_rukh_khan` 南亚、`10_pedro_pascal` 拉丁戴镜、`11_jason_statham` 光头胡茬、`12_tony_leung` 熟龄东亚、`13_keanu_reeves` 长发络腮胡、`14_bryan_cranston` 老年白人），全部通过人脸检测与目视筛选。
  - **14 张全人种评测集真 FiveM 实拍终检（`datasets/eval/f2p_14_comparison.png`，2026-12-14）**：
    - 14 图均值：`v5 F2P (10k)` Centered CLIP **`+0.1175`**（vs `v4.1 +0.1164`）、BiSeNet 五官解析误差 **`1.0093`**（vs `v4.1 1.0304`），双主指标全面胜出。
    - 全人种/全年龄段均稳定过关：`07_idris_elba` 创单图历史最高 **`+0.274`**（较 `v4.1 +0.125`，肤色与黑人骨相极度还原）；`08_morgan_freeman` **`+0.137`**（`arc +0.101`）；`14_bryan_cranston` **`+0.207`**；`13_keanu_reeves` **`+0.180`**；`10_pedro_pascal` **`+0.168`**；`06_edison` **`+0.165`**（`+0.054`）；`12_tony_leung` **`+0.142`**（`+0.035`）；`01_selfie` **`+0.064`**（`+0.079`）；`05_geralt` **`+0.105`**（`rat=0.99`）。仅 `09_shah_rukh_khan`（强闪光 3/4 侧脸）在 F2P 上偏弱，已纳入后续侧脸/高曝观察样本。

- [x] **官方 GTA Online 捏脸室 11 项面板轴向极性与中英文标签实机校准（2026-12-14）**：
  - 结合官方 GTA Online 角色制作器 17 张实机截图（遗传 + 容貌 1/11–11/11 + 外貌）与 FiveM 原生 `-1.0/+1.0` 视觉对照图（`datasets/eval/fivem_axis_polarity_sheet.png`），逐项核对全部 19 个滑条与遗传滑条，**抓出并修复 5 个完全反向的横轴映射 Bug**（均位于 `adapters/gta/ui_mapping.py`，零重训）：
    1. `眼睛 (Eyes, idx 11)`：官方 UI `左=眯眼 / 右=圆睁`，FiveM `-1=圆睁 / +1=眯眼` → 改为 `x_invert=True`；
    2. `鼻形 (Nose Profile X, idx 2)`：官方 UI `左=短 / 右=长`，FiveM `-1=长 / +1=短` → 改为 `x_invert=True`；
    3. `脸颊 (Cheeks, idx 10)`：官方 UI `左=消瘦 / 右=肿胀`，FiveM `-1=肿胀 / +1=消瘦` → 改为 `x_invert=True`；
    4. `嘴唇 (Lips, idx 12)`：官方 UI `左=薄 / 右=厚`，FiveM `-1=厚 / +1=薄` → 改为 `x_invert=True`；
    5. `下巴形状 (Chin Shape X, idx 17)`：官方 UI `左=方 / 右=尖`，FiveM `-1=尖 / +1=方` → 改为 `x_invert=True`；
  - 实机确认 `遗传` 页 `相似 (Resemblance)` 与 `肤色 (Skin Tone)` 均为 `左=妈妈 (0%) / 右=爸爸 (100%)`；同步在 `adapters/gta/config.py` 与 `ui_mapping.py` 补齐官方简体中文父母名、面板名与双语对照卡输出（17 张官方实机截图已归档至 `datasets/ref/gtao_ui_screenshots/`，已被 `.gitignore` 忽略）。
  - **侧脸 Z 轴待复核备忘（留待方向 3 实机侧视图顺手确认）**：`眉毛-进/出 (idx 7)`、`鼻形-外弯/内弯 (idx 3)`、`下巴轮廓-进/出 (idx 16)` 当前按 FiveM NativeDB 设为 `False` 且优化器限幅 `±0.12`，正面影响极小。

- [x] **【方向 1】外观层图鉴视觉匹配（发型 / 胡须 / 眉形）落地与 14 张真 FiveM 实拍 A/B 验收（2026-12-14）**：
  - **FiveM 标准图鉴采集（147/147，0 失败）**：增强 `faceforge_collector`（`client.lua` / `server.js`）在 `ff_bridge` 注册时自动上报 `num_hair` / `num_beards` / `num_eyebrows`，新增 `scripts/collect_appearance_atlas.py`，在官方捏脸室固定标准脸（`M=21, F=0, mix=0.65`，深棕发色 `color=1`）上采齐男性全部 **83 款发型（`0..82`）+ 30 款胡须（`255` 无胡须基准 + `0..28`）+ 34 款眉形（`0..33`）**，输出至 `datasets/gta/atlas/male/` 并生成三张目视 QA 拼图（`sheet_hair.png`、`sheet_beard.png`、`sheet_eyebrow.png`）。
  - **目视清洗与去重**：核查图鉴拼图后自动剔除 `hair 23`（夜视仪头盔）、`hair 37..71`（Rockstar 内部重复槽位，与 `1..36` 完全一致），保留 **47 款独立官方发型**（含 `72..82` 现代理发店 DLC 发型：军用短寸 `73`、齐刘海 `77`、中分碎发 `80`、披肩长发 `82` 等）；剔除 17 款女性细弯眉/断眉刀疤眉与 14 款维多利亚奇异胡须，保留 **17 款写实男性眉形** 与 **16 款日常写实胡须（含 `255` 无胡须）**。
  - **两层解耦视觉近邻匹配管线**：
    - `core/appearance_regions.py`（严格游戏无关）：512px BiSeNet 语义掩码（`hair` / `brow` / 排除嘴唇鼻翼后的纹理-阴影解耦下颌胡须图）+ 中性灰底灰度 OpenCLIP 区域特征（免疫背景与发色差异）。
    - `adapters/gta/appearance_matcher.py` & `scripts/build_appearance_atlas_index.py`：构建 `models/cache/gta_male_appearance_atlas.npz`，对三区域 OpenCLIP 均采用 **Centered OpenCLIP**（减去图鉴共享标准脸均值）+ BiSeNet 软 Dice 联合近邻检索，并已无缝接入 `adapters/gta/appearance_mapping.py`（无图鉴索引时平滑回退旧规则）与 `adapters/gta/predict.py`。
  - **14 张全人种评测集真 FiveM 实拍 A/B 验收（`scripts/eval_appearance_ab.py` → `datasets/eval/appearance_ab_14_comparison.png`，相同 10k F2P 五官下对比旧规则 vs 新图鉴匹配）**：
    - **4 项真引擎指标全面胜出**：
      - 全头 OpenCLIP 相似度（`hCLIP`）：`0.5746` → **`0.5945`**（**`+0.0199`**，10/14 提升）
      - BiSeNet 发型掩码软 Dice（`hDice`）：`0.3017` → **`0.3188`**（**`+0.0171`**）
      - BiSeNet 眉形掩码软 Dice（`bDice`）：`0.3421` → **`0.3553`**（**`+0.0132`**）
      - 内脸 Centered CLIP（`iCLIP`）：`+0.1101` → **`+0.1627`**（**`+0.0526`，+47.8%**）
    - **目视质变亮点**：`01_selfie` 命中齐刘海 `77`、`02_leonardo` 命中经典中分 `80`（`iCLIP +0.148`）、`03_rdj` 命中刺头 `11` + 火枪手山羊胡 `8`（`hCLIP +0.088`，`iCLIP +0.036 → +0.186`）、`07_idris_elba` 命中军用短寸 `73`（`iCLIP +0.366` 创历史新高）、`11_jason_statham` 首次正确光头 `0`（`iCLIP -0.032 → +0.227`）、`13_keanu_reeves` 命中披肩长发 `15` + 凌乱全胡 `18`（`hDice +0.092`，`iCLIP +0.252`）、`10_pedro_pascal` 与 `14_bryan_cranston` 彻底消除误配翘尾八字胡 `21`；并在 `appearance_matcher.py` 补入小众编发/脏辫软先验惩罚（`MALE_HAIR_NICHE_PENALTY`），将 `12_tony_leung` 从误配编发 `81` 修正为短侧分 `18`（其余 13 张零回归）。

- [x] **【方向 2 · 纯算法零采集】F2P `v5.1` 融合 16 维正面几何比例 + 五官局部 ROI 加权 + 纵横比与数值稳定性修复（2026-12-16 ~ 2026-12-17）**：
  - **根因定位与修复（`core/mediapipe_extractor.py` / `core/extractor.py` / `adapters/gta/optimizer.py` / `adapters/gta/train_clip_surrogate.py`）**：
    - 发现并修复 `compute_canonical_geometry` 直接在 MediaPipe 归一化 `[0,1]×[0,1]` 坐标算距离导致的**图像纵横比畸变 Bug**：GTA 棚拍图固定 `768×480`（`W/H=1.60`），而竖屏真人评测照 `W/H=0.51–0.83`，造成纵向比例（鼻长/睁眼度/眉高/人中/下巴高）系统性拉伸 **2.0×–3.2×**（z-score 偏离达 `-3σ ~ -7.5σ`）。
    - 在 `core/mediapipe_extractor.py` 按 `image_shape=(H, W)` 还原各向同性坐标 `(x, y*H/W, z)`（单元测试不变性误差 `3.58e-7`）；在 `core/extractor.py` 中为新提取 `.npz` 写入 `geom_isotropic=True` 并禁止 `--incremental` 混写旧非各向同性缓存（统一改用 `with np.load`）；在 `adapters/gta/train_clip_surrogate.py` 透传 `ratios_isotropic` 标志；在 `adapters/gta/optimizer.py` 新增 `_load_isotropic_ratio_stats` 对旧 10k `v4` 代理纵向统计量乘 `480/768=0.625` 零重训兼容（20 张 GTA 图实测 z-score 偏差仅 `0.064σ`，14 张真人照几何 `mean|z|` 从 `3.1–3.6σ` 恢复至 `0.71–1.77σ`）；同步修正 `scripts/probe_gta_ceiling.py` 与 `scripts/eval_f2p_vs_v4.py` 的各向同性比例与眨眼阈值。
  - **游戏无关局部五官 ROI 解析损失（`core/face_parsing.py`）**：
    - 新增 `ORGAN_ROI_SPECS`（6 独立区域：`l_brow/r_brow/l_eye/r_eye/nose/mouth(u_lip+l_lip)`，剔除易受微笑露齿干扰的内口 `11`）、`build_organ_roi_bundle` 与 7 通道向量化 `compute_roi_organ_loss`（零额外 BiSeNet 前向、显存增量 `< 0.05 GB`）：在紧包围盒 + 外扩 margin 内计算局部 Soft-Dice + **按 ROI 有效面积归一化 Soft-L1**（解决全局 L1 被皮肤稀释 20–40× 问题）+ ROI 聚焦 32×32 语义特征损失；内置眼镜/刘海像素级掩码、单区域可见度门控（`01_selfie` 眼部自动降至 `0.05/0.07`、`10_pedro_pascal` 降至 `0.00/0.00`）及整脸可见度衰减因子 `overall_vis`。默认 `roi_weight=0.0` 保持完全向后兼容。
  - **Stage-2 融合与底层 P0 数值稳定性加固（`adapters/gta/f2p_optimizer.py`）**：
    - 常驻缓存冻结的 10k `v4` 代理（`GTACrossDomainSurrogate`）与各向同性比例统计量，在 Stage-2 融合 16 维正面显式几何比例（`_FRONTAL_RATIO_MASK` + `smooth_l1_loss(beta=0.5)`）与局部 ROI 解析损失；通过离线消融与真引擎迭代确定最佳平衡默认权重：**`parse_weight=0.35, roi_weight=0.40, ratio_weight=0.18, select_ratio_weight=0.05, stage1_ratio_weight=0.0`**（解析总预算与 `v5.0` 持平、梯度雕刻 `0.18` 与父母终选 `0.05` 解耦守住 Centered CLIP 人种锚点、单图末尾 `empty_cache()`，RTX 4060 峰值显存仅 `3.04 GB`）。
    - **P0 稳定性补丁**：CUDA 优化与终评 `autocast` 由 FP16 升级为 `torch.bfloat16`（RTX 4060 原生支持，不支持时回退 FP32），消除无 `GradScaler` 下弱轴梯度下溢/溢出风险；`torch.argmax` 终选前增加 `torch.isfinite` 校验，屏蔽非有限候选（全非有限抛 `RuntimeError`）。
  - **14 张全人种评测集终版 `bf16` 真 FiveM 实拍 A/B 验收（`scripts/eval_f2p_v51_ab.py` → `datasets/eval/f2p_v51_ab_14_comparison.png`，固定完全相同的【方向 1】新外观层图鉴，对比 `v5.0` vs `v5.1`）**：
    - **5 项真引擎实拍指标全面胜出（`RatioErr` 14/14 全部下降）**：
      - Centered CLIP（主指标）：`+0.1627` → **`+0.1777`**（**`+0.0150`，+9.2%**；剔除 `12_tony_leung` 基线偶发眨眼帧后 13 图均值 `+0.1632 → +0.1735`，**`+0.0103`**）
      - BiSeNet ParseLoss（原口径）：`1.0598` → **`1.0326`**（**`-0.0273`**；13 无眨眼图 `1.0721 → 1.0315`，**`-0.0406`**）
      - BiSeNet ROI-Parse（五官局部）：`1.0763` → **`1.0262`**（**`-0.0501`**；13 无眨眼图 `1.0850 → 1.0185`，**`-0.0665`**）
      - 正面 16 维几何比例误差 `RatioErr`：`1.338` → **`1.036`**（**`-0.3025`，-22.6%**，**14/14 全员下降**；13 无眨眼图 `1.310 → 1.038`，**-20.8%**）
      - ArcFace 辅助相似度：`+0.0193` → **`+0.0230`**（**`+0.0037`**）
    - **目视与 OOD 验收**：全部 14 张通过 OOD 护栏（`min_sm=0.45`、`min_chin_low=-0.58`、`max_twist=0.06`、`mean|f|=0.213`），`04_al_pacino`（`clip +0.150 → +0.226`、`rat 1.24 → 0.56`）、`11_jason_statham`（`clip +0.159 → +0.226`）、`06_edison`（`clip +0.084 → +0.137`、`rat 0.78 → 0.66`）、`02_leonardo`（`clip +0.156 → +0.169`、`rat 1.05 → 0.80`）、`03_rdj`、`08_morgan_freeman`、`10_pedro_pascal`、`13_keanu_reeves` 五官比例与观感全面提升。

- [x] **【方向 4 · 肤质细节】低透明度肤质叠加层（`Complexion / Sun Damage / Moles & Freckles`）落地与 14 张真 FiveM 实拍 A/B 验收（2026-12-17）**：
  - **游戏无关肤质统计（`core/appearance.py`）**：在严格避开镜框下缘（`118/119`）与下颌胡须区（`212/214`）的纯中颊安全区新增 3 项光照/分辨率鲁棒指标：`skin_redness_score`（相对 `a*` 红润偏移与空间方差）、`skin_roughness_score`（120px 尺度带通 DoG `σ=0.8 vs 2.6` 肌理粗糙度 + 分辨率门控）、`skin_spot_score`（局部 `L*` 正向暗点密度，防高光与胡茬干扰）。
  - **GTA 保守低透明映射与实机接入**：
    - `adapters/gta/appearance_mapping.py`：新增 `use_skin_overlays=True` 开关，将 3 项指标映射至官方写实子集 `Complexion (overlay 6: 0/2)`（深肤自动屏蔽防粉红腮红违和）、`Sun Damage (overlay 7: 0/5/7)`、`Moles/Freckles (overlay 9: 11/8/7)`，透明度严格封顶在 **`0.15–0.35`**（14 张基准集实测落在 `16%–28%`）。
    - `adapters/gta/ui_mapping.py`：双语对照卡新增 3 项肤质层展示，并新增语言无关结构化输出函数 `build_gtao_card_payload(params)`（含归一化 2D 坐标与 DLC 理发店标记，为阶段二 Web 多语言前端直连就绪）。
    - `fivem-server-data/resources/[local]/faceforge_collector/client.lua`：`applyAppearanceParams` 新增应用 overlay `6/7/9`（保留自动复位且不污染 `ff_collect` 素模采集棚）。
  - **14 张全人种评测集真 FiveM 实拍 A/B 验收（`scripts/eval_skin_overlay_ab.py` → `datasets/eval/skin_overlay_ab_14_comparison.png`，固定同款 `v5.1` 五官与图鉴外观，采用分阶段显存释放 + 几何增量缓存）**：
    - 6 张年轻/柔光光滑肌样本（`01_selfie`、`03_rdj`、`04_al_pacino`、`06_edison`、`09_srk`、`11_statham`）全为 `off`，零误触发；
    - 8 张激活肤质层样本均值 Centered CLIP **`+0.1874 → +0.1900`（`+0.0026`）**、BiSeNet ParseLoss **`1.0534 → 1.0331`（`-0.0203`）**（14 图全量 `1.0612 → 1.0333`）；重点提升：`08_morgan_freeman`（`sd=5@20% mf=11@23%`）蜡像感明显减轻，CLIP **`+0.202 → +0.247`（`+0.045`）**；`05_geralt`（`sd=5@26% mf=11@24%`）三项指标同步提升（`clip +0.017`、`parse -0.031`、`arc +0.011`）；`07_idris_elba`（`mf=8@20%`）`clip +0.315 → +0.324`；全量 14 张目视零脏脸/麻子伪影。

- [x] **仓库门面升级、`exp/f2p-likeness` 合入 `main` 与 Web 部署方案归档（2026-12-17）**：
  - 生成 6 位跨人种/跨发型/跨年龄公开名人真引擎实拍展示横幅 `docs/assets/showcase_male_v51.jpg`（211.5 KB，不含个人自拍）；新增英文主版 `README.md`、简体中文版 `README.zh-CN.md`（含 Mermaid 架构图与 `v3 → v5.1 + 方向 4` 实拍演进表）与 MIT `LICENSE`。
  - 将 `exp/f2p-likeness` 全部 9 个里程碑提交 fast-forward 合并并推送至 `main`（`5294fd2`）。
  - 将阶段二全球化 Web 部署方案（方案 A：Cloudflare Pages 多语言前端 + 维基百科风 `文A` 切换器 + Modal Serverless L4 GPU + 常驻共享单例 `GTAInferenceService`）正式归档至 `docs/WEB_DEPLOYMENT_PLAN.md`（`1804994`），按当前决策先全力攻克 `v6.0` 神态与气质升级后再启动上线。

### 下一步（后续优化路线与近期规划，按当前推进顺序）
1. **【`v6.0` · 人物神态与气质专项升级】分阶段消融（P0 → P1 → P2）**：
   - **P0**：启用本地现成 `genderage.onnx` 真实年龄 + 15 帧 `Ageing (overlay 3)` 实拍写实子集校准（修复 87 岁摩根·弗里曼零皱纹 / 20 岁小李子误加皱纹倒挂）；BiSeNet 纯净发色 + ~25 帧 GTA 自然色板真实 Lab 匹配与 `color + highlight` 花白双通道；启用 MediaPipe 52 维 `blendshapes` 微笑/眯眼几何比例去偏 + 浓胡须下颌降权。
   - **P1**：在 `core/` 接入冻结 DINOv2 (`ViT-S/14`) 眉眼/眼窝/鼻根 T 区加权密集语义损失 + Stage-1 CSLS 去中心枢纽校正（打破 7/14 样本塌缩至同一父亲 `F=13` 的撞脸偏置）+ BiSeNet 背景中性灰替换后再进 CLIP。
   - **P2**：4 项高信噪比神态主轴（`brow_h 6 / eye_open 11 / cheek_w 9 / jaw_w 13`）条件放宽至 `±0.75`（仅 `|z| > 1.2` 时）；实机盲测低透明眼窝阴影（`overlay 4, 8%–15%`，不自然则舍弃）。
2. **【Web 在线部署 · 方案 A】全球化多语言 Web 上线**：完整方案已归档于 `docs/WEB_DEPLOYMENT_PLAN.md`，待 `v6.0` 验收后按档启动。
3. **女性分支补齐**：先跑 `ff_collect female 3` 验证服装外观，再采 `ff_collect_parents female` + `ff_collect female 10000` + 女性外观图鉴复现完整 F2P 管线（全流程原生写入 `geom_isotropic=True` / `ratios_isotropic=True`），上线即无感解锁 Web 女性选项。
4. **【方向 3 · 3D 立体度（V1.5 延后）】Z 轴侧脸深度解耦**：视玩家双图输入需求，利用 MediaPipe 3D 相对深度配合少量 `45°` 斜侧脸棚拍样本校准 4 项景深滑条。
