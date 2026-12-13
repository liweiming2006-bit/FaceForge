# FaceForge 项目规则

## 项目目标与架构
- **目标**：输入一张照片或角色名，输出游戏内捏脸参数，让角色尽量像目标人脸。
- **两层架构（严格解耦）**：
  - `core/`：游戏无关的通用面部特征提取层（冻结的预训练模型，如 InsightFace/ArcFace、MediaPipe）。禁止在 `core/` 中引入任何游戏专属参数或映射逻辑。
  - `adapters/<game>/`：各游戏专属适配层（轻量回归/分类模型 + 游戏 UI 映射）。当前优先实现 `adapters/gta/`，`adapters/rdr/` 延后；未来 GTA 6 PC 版作为新适配层接入。
- **UI 映射解耦**：GTA Online 界面的轴方向、滑条左右、父母 ID 名称等映射规则必须独立于模型权重存为配置，确保发现轴向相反时只需改映射、无需重训模型。
- **遵循 GTA V / FiveM 社区通用惯例**：所有原生函数与参数命名均按官方与社区主流文档约定执行，避免自定义反向语义：
  - `SetPedHeadBlendData` 固定以 `mother` 为 `shapeFirstID` / `skinFirstID`（`mix = 0.0`），`father` 为 `shapeSecondID` / `skinSecondID`（`mix = 1.0`）。
  - 采集棚固定使用中性自然眉毛（`SetPedHeadOverlay(ped, 2, 0, 1.0)`，即 `index = 0` Regular），且必须在 `HasPedHeadBlendFinished` 之后重设以确保生效。

## 本地环境与路径
- **机器**：Windows 11，RTX 4060 Laptop（8GB 显存）。训练与推理脚本需考虑 8GB 显存上限与 Windows 路径兼容。
- **游戏与服务端**：仅使用 GTAV Enhanced（FiveM for GTAV Enhanced）；本地 FXServer 位于 `D:\Tools\FXServer-Enhanced\cfx-server_win_x64\cfx-server.exe`，txAdmin 控制台 `http://localhost:40120`，仅本机运行（`sv_lan true`）。
- **关键目录**：
  - `fivem-server-data/`：本地 FiveM 服务端数据与自定义采集资源（`server.cfg` 在此）。
  - `datasets/gta/raw/`：采集的原始截图与参数 JSON。
  - `models/`：训练产出的权重与特征缓存。
  - `docs/PROGRESS.md`：项目主开发记录。

## 安全与仓库规范
- **绝不修改 GTA V 游戏本体目录**；所有实验仅在本地 FiveM 服务端进行，官方 GTA Online 仅通过输出对照卡手动输入。
- **敏感信息保护**：`fivem-server-data/server.cfg` 包含 `sv_licenseKey`，切勿将其明文复制到代码、文档、日志或提交到公开仓库。
- **Git 忽略项**：保持 `datasets/`、`models/`、`fivem-server-data/cache/` 不纳入版本控制。
- **进度同步**：完成重要里程碑、架构变更或对照实验结论后，及时更新 `docs/PROGRESS.md`。
