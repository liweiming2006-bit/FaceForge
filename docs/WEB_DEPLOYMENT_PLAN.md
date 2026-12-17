# FaceForge 全球化 Web 在线部署方案（方案 A · 已归档待启动）

> 状态：方案已确认并归档（2026-12-17），待 `v6.0`（神态与气质升级）完成后启动实施。
> 前置已就绪接口：`adapters/gta/ui_mapping.py` 已内置语言无关结构化输出函数 `build_gtao_card_payload(params)`（含官方 11 项 2D 网格归一化坐标、外观 ID、肤质叠加层 6/7/9 与 DLC 理发店标记）。

---

## 一、定位与部署形态（方案 A）

- **目标受众**：全球 GTA Online（GTA 5 增强版直连，零模组、零封号风险）与 FiveM 玩家。
- **架构形态**：**Cloudflare Pages（免费静态前端 CDN） + Modal Serverless GPU（L4 / A10G，空闲缩容至 0，按秒计费约 ¥0.01–0.02/张）**。
- **隐私原则**：用户上传照片**仅在服务端内存解码并实时推理，绝不落盘存储、绝不用于训练**；前端页面显著标注隐私声明。

```mermaid
flowchart LR
    U["Global Players (GTA Online / FiveM)"] --> FE["Cloudflare Pages Frontend (Vite + React + TS + Tailwind)\nTop-right 文A Language Switcher + 1:1 2D Grid Card + PNG Export"]
    FE -->|"POST /api/v1/jobs\nGET /api/v1/jobs/{id}"| API["FastAPI Gateway on Modal Serverless GPU (L4 / A10G)\nRAM-only decode, IP rate-limit, single-GPU serial queue"]
    API --> SVC["GTAInferenceService (Warm Singleton, ~3.3 GB VRAM)\nShared 1x OpenCLIP + 1x BiSeNet + Imitator + v4 Surrogate + Atlas"]
    SVC --> VOL["Modal Volume (~600 MB Weights & Atlas Cache)"]
```

---

## 二、核心工程模块清单

### 1. 依赖瘦身与常驻单例推理引擎（`pyproject.toml` + `adapters/gta/service.py`）
- **依赖整理**：
  - 将 `onnxruntime-gpu`（CUDA 13 DLL 报错且 InsightFace 跑 CPU 仅 ~0.2s）切换为纯净 `onnxruntime`，消除红字并大幅缩减容器镜像体积；
  - 在 `pyproject.toml` 新增可选依赖组 `[project.optional-dependencies] web = ["fastapi>=0.115", "uvicorn[standard]>=0.32", "python-multipart>=0.0.12"]`。
- **常驻单例 `GTAInferenceService`（`adapters/gta/service.py`）**：
  - 全链路**共享 1 份 `FaceCLIPExtractor` + 1 份 `FaceParsingModel`**（支持向 `F2POptimizer` 与 `AppearanceRegionExtractor` 注入共享实例），比 CLI 双份加载**省 ~1.2 GB 显存**，常驻峰值稳控在 **~3.3 GB**（消除单次 15s 冷加载，热态推理 ~6–10s/张）。
  - 提供纯内存接口 `predict_rgb(rgb, gender="male", mode="f2p")`（支持后续无感接入 `gender="female"`）。
  - **输入照片质量门禁（`quality_warnings`）**：复用 MediaPipe `blendshapes` 与关键点姿态角，返回非阻塞结构化提示码：`yaw_large`（侧脸）、`expression_smile`（大笑/张嘴）、`glasses_detected`（已自动启用眼部遮挡屏蔽）、`low_resolution`（人脸偏小）。
  - **语言无关输出 Schema（`schema_version: "2.0"`）**：后端只吐标准 ID、归一化 2D 坐标与百分比（复用 `build_gtao_card_payload`），不硬编码界面语言，附 `quality_warnings` 与 `fivem_raw`。

### 2. FastAPI 编排层与 Modal Serverless GPU（`server/app.py` + `deploy/modal_app.py`）
- **`server/app.py`**：
  - `GET /api/v1/health`：返回模型就绪状态、GPU 型号、模型版本、当前支持性别列表（如 `["male"]`，女性分支就绪后前端自动解锁）。
  - `POST /api/v1/jobs`：接收 `multipart/form-data`（限制 ≤ 8 MB，校验 JPEG/PNG/WebP 文件魔数 + IP 滑动窗口限流），写入内存 `asyncio.Queue`（单卡并发 `1` 串行消费防 OOM），立即返回 `{ job_id, status: "queued", position }`。
  - `GET /api/v1/jobs/{job_id}`：返回 `{ status, stage, result?, error? }`，结果 15 分钟后内存自动过期清理。
- **`deploy/modal_app.py` & `deploy/upload_models_modal.py`**：
  - 选用 **L4 GPU**（原生 `bf16`、24 GB 显存、高性价比），~600 MB 模型权重与图鉴索引存入 **Modal Volume** 持久化秒挂载；配置 `scaledown_window` 空闲自动缩容至 0；通过 `@modal.asgi_app()` 暴露 HTTPS 端点并配置 CORS 白名单。

### 3. 全球化多语言 Web 前端（`web/` · Vite + React + TypeScript + Tailwind）
- **顶部维基百科风 `文A` 多语言切换器**：
  - 位于页面右上角：**`文A  3 languages ▾`** 胶囊下拉菜单，自动识别 `navigator.language` 并记忆于 `localStorage`。
  - 首发内置 3 套完整校准词典：`web/src/i18n/en.json`（English）、`zh-CN.json`（简体中文）、`zh-TW.json`（繁體中文）；词典结构天然支持扩展至 GTA Online 官方全套 13 国语言（增配一个 JSON 即自动出现）。
  - **0 毫秒实时切换整页与 2D 网格标签**，无需重新推理，导出高清对照长图亦跟随当前所选语言。
- **核心页面流**：
  1. **上传与隐私区**：拖拽/点选/手机拍照上传（前端 Canvas 预缩放至长边 ≤ 1280px）+ 醒目隐私承诺。
  2. **分阶段进度条**：轮询 `GET /api/v1/jobs/{id}` 展示阶段进度（提取五官 → 筛选血统 → 精修轮廓 → 匹配外貌）。
  3. **主视图 — 1:1 官方 GTA Online 可视化对照卡**：
     - 顶部温和显示 `quality_warnings` 提示条；
     - **遗传 (Heritage)**：母亲/父亲当前语言官方名 + `Resemblance` / `Skin Tone` 进度条；
     - **容貌 (Features · 11 项)**：暗色 GTAO 风格自绘 **SVG 2D 网格（8 个 2D 网格 + 3 个 1D 滑条）**，带十字准星、高亮落点红点、四向官方标签与精确百分比；
     - **外貌与肤质 (Appearance)**：发型（`requires_barbershop: true` 时自动带 **理发店 / Barbershop** 提示徽标）、发色、眉形、胡须、瞳色、衰老度与低透明肤质叠加层（6/7/9）。
  4. **单屏玩家刚需功能**：前端一键导出竖版高清对照长图（PNG），方便手机照着游戏屏幕点选。
  5. **底部折叠区**：`FiveM / Developer JSON` 一键复制。
- **静态部署**：托管至 **Cloudflare Pages**，全球免费 CDN 加速。

---

## 三、端到端验收清单

1. **常驻引擎基准**：本地实测 `GTAInferenceService` 峰值显存 ≤ 3.5 GB、连续推理 3 张无显存泄漏、预测结果与 CLI 输出一致。
2. **本地联调**：`uvicorn` + `vite dev` 全链路跑通上传 → 排队轮询 → 11 项 SVG 2D 网格渲染 → 右上角 `文A` 瞬切中/繁/英 → 高清 PNG 导出 → FiveM JSON 复制。
3. **公网验收**：部署 Modal + Cloudflare Pages 后，分别用电脑与手机浏览器验证冷/热启动耗时、超限/非法文件拦截、CORS 放行及无落盘隐私保障。
