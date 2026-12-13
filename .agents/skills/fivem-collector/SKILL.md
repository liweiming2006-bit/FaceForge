---
name: fivem-collector
description: >-
  Guides writing, configuring, and debugging FiveM Lua data collection scripts
  for GTAV Enhanced in FaceForge. Use this skill when creating or editing
  FiveM collector resources, testing screenshot capture on GTAV Enhanced,
  configuring ped head-blend/face-feature generation, or verifying collected
  {id}.webp and {id}.json samples.
---

# FiveM 数据采集工作流（GTAV Enhanced）

用于本地 FXServer（`fivem-server-data/`）上的自动化捏脸与截图采集，产出供 `adapters/gta/` 训练使用的 `{id}.webp` 与 `{id}.json` 配对数据。

## 1. 资源结构与加载

- 采集资源放在 `fivem-server-data/resources/[local]/faceforge_collector/`：
  - `fxmanifest.lua`：使用 `fx_version 'cerulean'`、`game 'gta5'`，声明 `client_scripts`、`server_scripts` 与共享配置 `shared_scripts`。
  - 在 `fivem-server-data/server.cfg` 中添加 `ensure faceforge_collector`（不要改动或泄露 `sv_licenseKey`）。
- 仅本地运行（保持 `sv_lan true`），调试时可在 txAdmin 控制台或客户端 F8 使用 `restart faceforge_collector` 热重载。

## 2. 合法参数空间（与官方 GTA Online 对齐）

采样器必须严格限制在官方 GTA Online 可选范围内：

- **性别与模型**：`male` -> `mp_m_freemode_01`，`female` -> `mp_f_freemode_01`。
- **父母 ID 白名单**：
  - 父亲（24 类）：`0..20` 以及 `42, 43, 44`
  - 母亲（22 类）：`21..41` 以及 `45`
- **血统混合比例（严格遵循 GTA V / FiveM 社区惯例）**：
  - `shapeFirstID` / `skinFirstID` 固定传 **Mother**（`0.0` = 100% 母亲）
  - `shapeSecondID` / `skinSecondID` 固定传 **Father**（`1.0` = 100% 父亲）
  - `shapeMix`、`skinMix` ∈ `[0.0, 1.0]`，`thirdMix` 固定为 `0.0`
- **五官参数（20 维）**：
  - `SetPedFaceFeature(ped, index, value)`，`index` 为 `0..19`，`value` ∈ `[-1.0, 1.0]`。
  - 采样分布：采用 **70% 截断高斯 `N(0, 0.45)` + 30% 均匀 `[-1, 1]`** 混合采样，兼顾自然人脸流形密度与边界外推。
  - 注：`index 19`（颈粗）在官方 GTA Online 界面中无对应项，采集时照常采样并保存，供 FiveM 原始参数输出使用。

## 3. 单样本捏脸与拍摄状态机

编写客户端采集循环时，必须按以下顺序执行，防止截到旧脸、遮挡或光照不一致的废片：

1. **官方捏脸室与环境锁定**（采集开始时执行一次，循环中维持）：
   - 加载并传送至 **GTA Online 官方捏脸室**（`402.8664, -996.4108, -99.00027`，朝向 `180.0°`），等待 `IsInteriorReady` 就绪，获得中性影棚光与身高墙背景（避免户外直射过曝）。
   - 隐藏 HUD 与小地图（`DisplayHud(false)`、`DisplayRadar(false)`），关闭多余界面元素。
   - 冻结角色位置与朝向（`FreezeEntityPosition(ped, true)`），播放官方捏脸站姿循环动画（`mp_character_creation@customise@male_a` / `female_a` `loop`），禁用环境待机动画防止低头。
2. **外观清理**（切换模型或初始化时）：
   - `ClearAllPedProps(ped)` 去掉帽子、眼镜、耳饰。
   - 固定纯黑哑光上衣（`drawable 0, texture 2`，消除反光）与单一不遮挡额头/颧骨/下颌的发型。
   - 清空除眉毛外的全部面部叠加层（`overlayId = 0..12`，除 `2` 外均设为 `255, 0.0`）；眉毛固定为社区最中性的 `index = 0`（Regular）。
3. **应用血统并等待完成（关键）**：
   - 调用（遵循社区标准：`shapeFirstID = motherId` 对应 `0.0`，`shapeSecondID = fatherId` 对应 `1.0`）：
     ```lua
     SetPedHeadBlendData(
       ped,
       motherId, fatherId, 0,
       motherId, fatherId, 0,
       shapeMix, skinMix, 0.0,
       false
     )
     ```
   - **必须轮询等待 `HasPedHeadBlendFinished(ped)` 返回 `true`**（每帧 `Wait(0)`，设置合理超时如 3000ms；超时则记录告警并重试/跳过），禁止未完成就截图。
4. **应用 20 维五官与中性眉毛**：
   - 循环 `i = 0..19` 调用 `SetPedFaceFeature(ped, i, features[i + 1])`。
   - **在 `HasPedHeadBlendFinished` 之后重设中性眉毛**：`SetPedHeadOverlay(ped, 2, 0, 1.0)` + `SetPedHeadOverlayColor(ped, 2, 1, 1, 1)`（若只在血统前设置会被覆盖导致无眉）。
   - 额外等待 4 帧 + `80ms`，确保渲染管线提交更新。
5. **正脸相机对准**：
   - 获取头部骨骼 `31086`：`local boneIdx = GetPedBoneIndex(ped, 31086)`，再用 `GetWorldPositionOfEntityBone(ped, boneIdx)` 取精确坐标。
   - 沿角色正前方固定距离放置脚本相机（`CreateCam('DEFAULT_SCRIPTED_CAMERA', true)`），FOV 设为 `20.0`–`30.0`，`PointCamAtCoord` 对准骨骼 `31086` 位置，开启 `RenderScriptCams(true, false, 0, true, false)`。
   - 确认整张脸居中且完整包含发际线到下巴，无明显广角畸变。
6. **截图与原子落盘**：
   - 只有确认截图文件成功写入后，才写入同名的 `{id}.json`（或先写临时文件再重命名），避免出现“有 JSON 无图”或“有图无 JSON”。

## 4. GTAV Enhanced 截图管线与已验证配置

已在 GTAV Enhanced 上验证通过的方案：
- 使用预编译版 **`itschip/screencapture` v0.17.3**（无需 `yarn`/`webpack`）：
  - `fxmanifest.lua` 必须设为 `protocol 'nui'`（本地 `sv_lan true` 下 `http` 会报 `Failed to fetch`），`images_bps '1500000'`。
  - 服务端 export 用 `exports.screencapture.serverCapture(src, { encoding: 'webp', quality: 0.92, maxWidth: 768, maxHeight: 768 }, cb, 'base64')`（注意浏览器 Canvas 不认 `'jpg'`，会静默回退 PNG；跨资源 export 用 `'base64'` 避免 Buffer 序列化丢失）。
  - 落盘路径写在资源目录内 `output/`（满足 FXServer Enhanced Node `fs.write` 沙箱限制），采集完再同步到 `datasets/gta/raw/`。
- **关键坑：固定滞后 1 次调用（1-capture lag）**：
  - GTAV Enhanced 的 `cfx-game-view` 每次截屏返回的是**上一次调用时锁存的画面**。
  - 采集循环必须采用**流水线错位对齐**：第 1 次切脸后调用 `warmupShot` 丢弃旧帧，第 $i$ 次切脸后截屏并将返回图像与第 $i-1$ 组参数配对，最后补 1 次收尾截屏冲出第 $N$ 张；每次大改脚本后用 `ff_verify_sync`（A→B→A 极端脸）验证 `000001` 与 `000003` 一致。
- **姿态与构图**：锁定 `mp_character_creation@customise@male_a` / `female_a` 站姿循环动画 + 禁用环境待机动画 + `TaskLookAtCoord` 直视相机，距离 `0.80m`、FOV `25.0`，在官方捏脸室内完成拍摄。

## 5. 样本存储与 JSON 格式规范

- 采集落盘目录：`fivem-server-data/resources/[local]/faceforge_collector/output/{gender}/{id}.webp` 与 `{id}.json`（例如 `output/male/000001.webp`），采集完再同步到 `datasets/gta/raw/{gender}/`。
- `{id}.json` 必备字段：
  ```json
  {
    "schema_version": 1,
    "id": "000001",
    "image_file": "000001.webp",
    "gender": "male",
    "model": "mp_m_freemode_01",
    "father": 4,
    "mother": 27,
    "shape_mix": 0.42,
    "skin_mix": 0.65,
    "face_features": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    "camera": {
      "fov": 25.0,
      "distance": 0.8,
      "bone": 31086
    },
    "timestamp": "2026-12-09T00:00:00Z"
  }
  ```
- 注意 Lua 数组为 1-indexed，序列化为 JSON 的 `face_features` 时必须是长度为 20 的数组，顺序严格对应 FiveM `index 0..19`。

## 6. 小批量冒烟验证清单

正式采集（每性别 5,000–10,000 张）前，先跑小批量（3–10 张）并逐项确认：
- [ ] WebP 与 JSON 数量一致、命名一一对应且 JSON 可正常解析。
- [ ] 人工目视抽查图片：无黑屏、无 HUD/聊天框残留、无帽子眼镜、光照一致、正脸居中。
- [ ] 连续两张不同参数的图人脸确实发生了变化（排除 `HasPedHeadBlendFinished` 未等待导致的画面滞后 1 帧问题）。
- [ ] 单张平均耗时可接受，且长时间运行无内存泄漏或客户端卡死。
