# GDSAgent 开发进度记录

> 滚动追踪每次迭代的目标、产出、验证结果与遗留问题。新条目放最上面。

---

## 2026-05-21 · Phase 1 DatasetVersion 快照与 YOLO 导出器收敛

**目标**：从已审核通过的 `AutoLabelSample` 创建 `DatasetVersion`，并导出为 Ultralytics YOLO 可训练目录。

### 改动

| 文件 | 改动 |
|---|---|
| `backend/app/services/datasets/dataset_service.py` | Snapshot 规则收敛：只允许 review approved/amended 或 `quality_check=passed` 的样本进入；holdout 必须来自人工/复核样本；父版本 holdout locked 时继承并禁止修改；`manifest_hash` 改为 sorted sample_ids 的完整 SHA1 |
| `backend/app/services/exporters/yolo_exporter.py` | YOLO 导出规则收敛：缺图跳过并写 warning；bbox 裁剪到图片边界；空标签导出为空 txt；类别不在 `DatasetVersion.classes` 中直接报错 |
| `backend/app/api/routes/datasets.py` | 新增 `POST /api/datasets/{dataset_id}/export-yolo`，保留旧 `/export` 兼容接口 |
| `frontend/src/api/dataPipeline.ts` | 前端导出接口切换到 `/export-yolo` |
| `frontend/src/types/dataPipeline.ts` | `ExportResult` 增加 `warnings` |
| `backend/tests/test_dataset_pipeline.py` | 增加 missing image、bbox clip、unknown class、empty labels、approved snapshot、manual holdout、locked parent holdout、export-yolo route 测试 |
| `scripts/smoke_dataset_yolo_export.py` | 新增最小可运行示例：临时 sample store -> snapshot -> YOLO export |

### API

```text
POST /api/datasets/snapshot
GET  /api/datasets
GET  /api/datasets/{dataset_id}
POST /api/datasets/{dataset_id}/export-yolo
```

### 验证

```text
python scripts/smoke_dataset_yolo_export.py  ✅ passed
pytest backend/tests/test_dataset_pipeline.py ✅ 12 passed
pytest backend/tests                         ✅ 91 passed
```

### 设计说明

- Snapshot 阶段负责“哪些样本可以进入数据集”的治理。
- Exporter 阶段只负责格式转换和文件落盘，不再偷偷追加未知类别。
- 缺失图片不会制造 0 字节假图片，避免后续 Ultralytics 报 corrupt image。
- 空标签样本保留为空 txt，可以作为 negative sample 参与训练。

---

## 2026-05-21 · Agentic MLOps 主架构文档

**目标**：将 GDSAgent 的目标重新收敛为“面向目标检测的数据闭环 Agentic MLOps 平台”，并按指定技术栈给出可直接指导编码的工程规格。

### 产出

| 文件 | 内容 |
|---|---|
| `docs/agentic_mlops_architecture.md` | 新版主架构文档，覆盖 FastAPI / PostgreSQL / SQLAlchemy / Redis / Celery / Ultralytics YOLO / MinIO or local object storage / React / pytest 的落地方案 |
| `docs/architecture.md` | 更新文档索引，将 `agentic_mlops_architecture.md` 设为后续重构主规格 |

### 覆盖范围

- 大厂级后端目录结构
- PostgreSQL 表设计
- 核心 API 设计
- Celery 异步任务设计
- PipelineRun / NodeAudit 状态机
- 各模块输入、输出、状态和失败处理
- 按阶段开发顺序
- 每个阶段验收标准

### 后续实施原则

现有 JSON file store 和进程内线程属于 MVP 实现。后续工程化重构应按新文档逐步迁移到：

```text
SQLAlchemy repositories
PostgreSQL persistent state
Redis/Celery async tasks
ObjectStorage artifact abstraction
PipelineRun + NodeAudit trace
```

---

## 2026-05-18 · 修复 TrainingJob 卡在 running

**目标**：解决真实 YOLO 训练任务在后端重启后长期停留 `running` 的问题，并改善长时间 CPU 训练时前端“看起来没动”的体验。

### 根因

- 当前 Trainer 使用 FastAPI 进程内后台线程执行训练。
- 如果后端进程重启，线程会消失，但 `TrainingJob` 的 JSON 快照仍停留在 `running`。
- 真实 CPU 训练首个 epoch 可能要数分钟，原日志只写启动行，前端也没有持续轮询，因此用户会误以为卡死。

### 改动

| 文件 | 改动 |
|---|---|
| `backend/app/services/trainer/trainer_runner.py` | 增加当前进程 active thread registry；增加 `is_job_active()`；训练期间监控 `results.csv`，写 epoch 进度和 60 秒 heartbeat 日志 |
| `backend/app/services/trainer/trainer_service.py` | 新增 `reconcile_job()` / `reconcile_running_jobs()`：查询时自动修复陈旧 running job；完整产物可恢复为 succeeded，未完成产物标记 failed 并保留最后指标 |
| `backend/app/api/routes/trainer.py` | `GET /api/trainer/jobs`、`GET /api/trainer/jobs/{id}`、`promote`、`log` 接入 reconcile |
| `frontend/src/pages/DataPipelinePage.tsx` | running job 自动 5 秒轮询状态和日志，不再只在切换 job 时读取一次 |
| `backend/tests/test_trainer_agent.py` | 新增 stale running 修复为 failed、完整 artifacts 修复为 succeeded 的测试 |

### 当前数据修复结果

历史 `running` job 已自动修复：

- `job_water_leak_20260517_072726`：训练中断，最后记录到 `epoch=6/50`，标记为 `failed`
- `job_water_leak_20260516_082105`：无 `results.csv` 进度，标记为 `failed`
- `job_person_detect_20260514_051755`：无 `results.csv` 进度，标记为 `failed`

### 验证

```text
pytest backend/tests/test_trainer_agent.py backend/tests/test_trainer_device.py  ✅ 24 passed
pytest backend/tests                                                        ✅ 85 passed
npm run build                                                              ✅ passed
GET /api/trainer/jobs?limit=20                                              ✅ 无历史 running 卡死
```

### 后续建议

进程内线程适合 MVP，但真实长训练建议升级为独立 worker / subprocess / 任务队列。下一阶段可以把 `trainer_runner` 从 thread 改为独立 Python subprocess，并记录 PID，这样即使 API 服务重启，训练也不会被杀掉。

---

## 2026-05-18 · Agent Trace 前端工作台落地

**目标**：把 Phase A 后端 trace 底座展示出来，让一次 Agent / Pipeline 运行可以在 UI 中看到运行状态、节点工具调用、产物和输入输出摘要。

### 改动

| 文件 | 改动 |
|---|---|
| `frontend/src/types/trace.ts` | 新增 `AgentRun`、`ToolInvocation`、`AgentArtifact`、`AgentRunTrace` 前端类型 |
| `frontend/src/api/trace.ts` | 新增 `traceApi`，封装 `/api/trace` 查询接口 |
| `frontend/src/pages/AgentTracePage.tsx` | 新增 Agent Trace 页面：运行列表、工具调用时间线、Artifacts、Input/Output JSON 摘要 |
| `frontend/src/navigation.ts` | 新增 `trace` 页面配置 |
| `frontend/src/components/Sidebar.tsx` | 新增 `Agent Trace` 导航入口 |
| `frontend/src/App.tsx` | 挂载 `AgentTracePage` |
| `frontend/src/styles/components.css` | 新增 trace 工作台、时间线、artifact、JSON 面板样式 |
| `frontend/src/types/dataPipeline.ts` | `PipelineRun` 补充 `trace_id` 字段 |

### 验证

```text
npm run build  ✅ tsc + vite build 通过
```

### 设计价值

- 现在可以直接演示“一次 Agent 运行经过哪些节点、每个节点耗时多少、生成了哪些产物”。
- 前端不需要理解 Pipeline 内部实现，只消费统一的 `AgentRunTrace` 契约。
- 后续 AutoLabel / Trainer / ModelEval / Active Learning Agent 接入同一套 trace 后，页面可以复用。

---

## 2026-05-18 · Phase A 统一 Agent Trace 底座落地

**目标**：按 `docs/enterprise_agent_refactor_plan.md` 的 Phase A，先补可观测性底座，让现有 Pipeline 不只是“能跑”，而是每一步都有可查询的 Agent 运行记录、工具调用记录和产物记录。

### 改动

| 文件 | 改动 |
|---|---|
| `backend/app/models/trace.py` | 新增 `AgentRun`、`ToolInvocation`、`Artifact`、`AgentRunTrace` 统一契约 |
| `backend/app/stores/trace_store.py` | 新增 `AgentRunStore`、`ToolInvocationStore`、`ArtifactStore`，仍使用 file-backed JSON store |
| `backend/app/services/pipeline/orchestrator.py` | Pipeline 创建时同步创建 `AgentRun`；每个核心 step 写 `ToolInvocation`；DatasetVersion、YOLO export、训练日志、权重、ModelVersion、EvalReport 写 `Artifact` |
| `backend/app/api/routes/trace.py` | 新增 `/api/trace/runs`、`/api/trace/runs/{run_id}`、`/tools`、`/artifacts` 查询接口 |
| `backend/app/main.py` | 挂载 trace router |
| `backend/tests/test_pipeline_orchestrator.py` | 补充 trace 记录和 trace API 测试 |
| `docs/architecture.md` | 更新为架构文档索引，明确重构蓝图、当前架构和进度文档的关系 |

### 新增 API

```text
GET /api/trace/runs
GET /api/trace/runs/{run_id}
GET /api/trace/runs/{run_id}/tools
GET /api/trace/runs/{run_id}/artifacts
```

### 验证

```text
pytest backend/tests/test_pipeline_orchestrator.py  ✅ 7 passed
pytest backend/tests                               ✅ 83 passed
```

### 设计价值

- 面试时可以明确说明：每次 Agent 运行都有 `AgentRun`，每个节点工具调用都有 `ToolInvocation`，每个数据集、权重、报告都有 `Artifact`。
- 后续前端可以直接做 `Agent Trace` 页面，不需要重新改 Pipeline 数据结构。
- 后续 AutoLabel / Trainer / ModelEval / Active Learning Agent 都可以复用同一套 trace 契约。

---

## 2026-05-14 · device=auto / GPU 智能选择 + 解决 "Invalid CUDA 'device=gpu'" 报错

**目标**：默认让 trainer 自动用 GPU；当用户在 UI 选 "gpu" 但环境实际没有 CUDA 时不要再让 ultralytics 抛 `ValueError: Invalid CUDA 'device=gpu'`，要优雅 fallback 到 CPU。

### 1. 根因分析

- ultralytics 的 `device=` 参数**只接受**：`cpu` / `0` / `0,1,2,3` / `cuda:0` / `mps`。
- 字符串 `"gpu"` / `"auto"` 不在合法值里，ultralytics 会直接 `ValueError`。
- 当前机器 `torch.cuda.is_available() == False`（torch 是 `2.12.0+cpu` build，且本机 `nvidia-smi` 不存在 → 没有 NVIDIA GPU）。
- 之前 trainer_runner 把 `hp.device` 直接透传给 ultralytics，没做语义校正。

### 2. 改动

| 文件 | 改动 |
|---|---|
| `backend/app/services/trainer/trainer_runner.py` | **新增** `_torch_cuda_state()` + `_resolve_device()`：把 `auto`/`gpu`/`""`/`None` → 有 CUDA 用 `"0"`，否则 `"cpu"`；支持 `cuda` / `cuda:N` / `0,1` / `cpu` / `mps` / 非法兜底；写 fallback 原因到 job 日志。**新增** `runtime_snapshot()` 返回 ultralytics + cuda 状态。`_run_ultralytics` 在调用 `model.train` 前先 resolve 一次。 |
| `backend/app/models/training.py` | `TrainingHyperParams.device` 默认 `"cpu"` → `"auto"` |
| `backend/app/api/routes/trainer.py` | `GET /api/trainer/runtime` 现在返回 `{ultralytics_installed, cuda_available, cuda_device_count, default_dry_run, recommended_device}` |
| `frontend/src/types/dataPipeline.ts` | `TrainerRuntime` 增加 `cuda_available` / `cuda_device_count` / `recommended_device` |
| `frontend/src/pages/DataPipelinePage.tsx` | 训练表单 device 改成 `<select>`：`auto / gpu / cuda:0 / 0,1 / cpu`；hint 实时显示 "CUDA 可用 · N 张卡 · 推荐 device=0" 或 "未检测到 CUDA"；KPI 第 4 块 "Ultralytics" → "训练运行时" 直接显示 `GPU × N` 或 `CPU` |
| `scripts/smoke_real_training.py` | 默认 device 改 `"auto"`，这台机器无 CUDA 时会自动落到 cpu 并在日志写一行 fallback note |
| `backend/tests/test_trainer_device.py` | **新增 9 个单元测试**，monkeypatch `_torch_cuda_state` 模拟有/无 CUDA 两种环境，覆盖 auto/gpu/cuda/cuda:N/数字/cpu/mps/非法/越界等所有分支 |

### 3. 验证

```
pytest backend/tests        ✅ 70 passed (新增 9 个 device 测试)
npm run build               ✅ tsc + vite 通过 (262 KB / gzip 79 KB)
```

`runtime_snapshot()` 在本机返回：

```json
{
  "ultralytics_installed": true,
  "cuda_available": false,
  "cuda_device_count": 0,
  "default_dry_run": false,
  "recommended_device": "cpu"
}
```

前端访问数据闭环页面会立刻看到 "训练运行时 = CPU" + 训练表单 device 默认显示 "auto" + hint "未检测到 CUDA … auto 会自动回退 cpu"。

### 4. 想真正用上 GPU 的步骤

当前机器是 CPU-only（`nvidia-smi` 不存在）。换到带 NVIDIA GPU 的机器后：

```powershell
# 1) 检查驱动版本（CUDA Runtime 版本由这里决定）
nvidia-smi

# 2) 卸掉 CPU 版本 torch 三件套
.venv\Scripts\python -m pip uninstall -y torch torchvision

# 3) 装 CUDA 版（cu121 适配 driver >= 530；cu124 适配 driver >= 550）
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
# 或:
# .venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 4) 验证
.venv\Scripts\python -c "import torch; print(torch.cuda.is_available(), torch.cuda.device_count())"
# 期望: True 1
```

完成后**不需要改任何代码** —— `device="auto"` 会自动选 `"0"`，前端 KPI 也会切换成 `GPU × 1`。如果想强制锁单卡，UI 选 `cuda:0` 即可。

### 5. 设计原则备忘

- **绝不让 UI 字符串直接喂给第三方框架**：所有 device/superparam 在 `_run_ultralytics` 入口做一次"治理层"翻译，框架升级或换 backend（onnxruntime / torchscript / …）只改这一处。
- **错误前置 + 友好降级**：cuda 不可用时不抛错，而是写到 job 日志 `"device=gpu requested but no cuda available; fell back to 'cpu'"`，前端直接看得到，不用 ssh 上去查 traceback。
- **runtime 信息一处出**：`runtime_snapshot()` 是单一事实来源，前端 KPI / 表单 hint / 默认 dry-run 决策都基于它。

---

## 2026-05-14 · 真实环境 YOLO 训练贯通（Phase 1 验收）

**目标**：Phase 1 已经把 Trainer Agent 框架搭好，但当时只跑了 dry-run。本次安装真实 `ultralytics` 依赖，跑一次端到端真实训练，证明"上传 → 标注 → snapshot → 导出 → 训练 → promote → ModelVersion 注册"整条数据闭环骨架可用。

### 1. 环境

| 维度 | 信息 |
|---|---|
| OS | Windows 10.0.26200 (PowerShell) |
| Python | 3.11.9 (项目 venv `.venv/`) |
| CPU | 13th Gen Intel Core i7-13700HX |
| GPU | 无（torch CPU build） |
| ultralytics | 8.4.50 |
| torch | 2.12.0+cpu |
| 新增依赖体量 | torch 123 MB · opencv-python 40 MB · polars-runtime 51 MB · scipy 36 MB · matplotlib 8 MB ≈ **~270 MB** |

安装命令：

```powershell
.venv\Scripts\python -m pip install ultralytics
```

### 2. Smoke 脚本

新增 `scripts/smoke_real_training.py`，**可重复执行**的端到端验证脚本：

1. 用 PIL 合成 12 张 320×320 "person" 图（灰底 + 白色长矩形 + 圆头），写入 `data/uploads/_smoke/`
2. 写 12 个 `AutoLabelSample`，box 坐标对齐合成图（前缀 `smoke_`，每次跑前自动清理旧 smoke）
3. 调用 `snapshot_dataset(SnapshotRequest(val_ratio=0.25, holdout_ratio=0))` → DatasetVersion (9 train / 3 val)
4. 调用 `export_dataset(...)` → `data/agent_shared/dataset_exports/<dataset_id>/{data.yaml, images/, labels/}`
5. 调用 `submit_job(...)`（`epochs=2, imgsz=160, batch=2, device=cpu, workers=0, plots=False, amp=False`）
6. 后台线程跑 ultralytics，主线程每 3 s 轮询直到 terminal
7. 调用 `promote_job(job_id, stage="staging")` → ModelVersion 注册

### 3. 验证结果

```
[1/6] generate 12 synthetic images → data\uploads\_smoke
[2/6] snapshot DatasetVersion ...
      dataset_id=ds_person_detect_20260514_043505 sample_count=12 train=9 val=3
[3/6] export YOLO ...
      export_root=...\dataset_exports\ds_person_detect_20260514_043505 train=9 val=3 missing=0
[4/6] submit real training job (epochs=2, imgsz=160, batch=2, cpu) ...
      job_id=job_person_detect_20260514_043506 status=pending
[5/6] poll until terminal ...
      status: pending → running
      ... [Ultralytics 训练日志 -- 模型 130 layers, 3,011,043 params, 8.2 GFLOPs] ...
      Epoch 1/2  box_loss=2.039  cls_loss=3.395  dfl_loss=1.317
      Epoch 2/2  box_loss=2.072  cls_loss=3.381  dfl_loss=1.475
      mAP50=0.0515  Recall=1.0  fitness=0.0346
      status: running → succeeded
      final status=succeeded elapsed_wallclock=6.1s job.elapsed_ms=4953
      weights=data\agent_shared\training_jobs\weights\<job_id>.pt
[6/6] promote → ModelVersion ...
      version_id=v_person_detect_20260514_043512 stage=staging
======================================================================
[smoke] DONE — full pipeline went green
======================================================================
```

| 指标 | 数值 |
|---|---|
| 端到端 wall clock（含 snapshot/export/poll 间隔） | **6.1 s** |
| Trainer job 自报 `elapsed_ms`（纯训练 + 验证） | **4.95 s** |
| best.pt 体积 | 6.2 MB |
| 模型 | YOLOv8n（nc 自动改为 1：person） |
| Optimizer | AdamW (lr=0.002, momentum=0.9，被 ultralytics 自动覆盖了我们的 lr0=0.01) |

回归：`pytest backend/tests` **53 / 53 通过**，无回归。

### 4. 修复的问题

#### 4.1 Ultralytics 给 `project=` 自动加 `runs/detect/` 前缀

第一次跑时输出落到了 `D:\Projects\GDSAgent\runs\detect\data\agent_shared\training_jobs\runs\<job_id>\`，整个 cwd 被污染出一个嵌套的 `runs/detect/` 目录。

**根因**：ultralytics 8.x 默认 cfg 里 `project="runs/detect"`，传相对路径会被当成 name 后缀。
**修复**：`backend/app/services/trainer/trainer_runner.py::_run_ultralytics` 把 `project_dir` / `data_yaml` 全部 `.resolve()` 成 absolute path。

```python
project_dir = Path("data/agent_shared/training_jobs/runs").resolve()
results = model.train(
    data=str(data_yaml.resolve()),
    project=str(project_dir),
    name=job.job_id,
    ...
)
```

修后 `save_dir=D:\Projects\GDSAgent\data\agent_shared\training_jobs\runs\<job_id>\`，干净。

#### 4.2 `.gitignore` 漏了训练产物

新增：

```
data/agent_shared/dataset_exports/
data/agent_shared/training_jobs/
yolov8*.pt
yolo11*.pt
runs/                  # 旧版 absolute-path 修复前可能残留
```

### 5. 验证完毕的能力清单

- [x] `ultralytics` 在项目 venv 内可正常 import + train（CPU 路径）
- [x] `_ultralytics_available()` 检测准确，不再走 dry-run 兜底
- [x] `data.yaml` 由 YOLO 导出器写出后，能被 ultralytics 直接消费（路径 / nc / names 字段都对）
- [x] 后台线程跑训练不阻塞 caller，状态机 pending → running → succeeded 全程被 store 持久化
- [x] `results_dict` 正确解包出 mAP50 / precision / recall / fitness 等指标
- [x] `best.pt` 自动从 `<save_dir>/weights/best.pt` 复制到 `data/agent_shared/training_jobs/weights/<job_id>.pt`
- [x] `promote_job` 把 weights_path 写进 `ModelVersion.training_config.notes`，并回写 `TrainingJob.promoted_version_id`（幂等）
- [x] 前端 DataPipelinePage 的 `runtime` API 现在返回 `ultralytics_installed: true`，"dry-run" 默认 checkbox 可以取消

### 6. 已知小问题（非阻塞）

- **`yolov8n.pt` 自动下载到 cwd**：ultralytics 首次 `YOLO("yolov8n.pt")` 会到 GitHub Releases 拉 6.2 MB 权重并落到当前工作目录。已加进 `.gitignore`，但更优做法是显式落到 `data/agent_shared/pretrained/`。后续 Phase 2 再改。
- **`auto-optimizer` 覆盖手填超参**：ultralytics 默认 `optimizer=auto` 会忽略我们填的 `lr0=0.01 / momentum=0.937`，自动选 AdamW + lr=0.002。日志里有明显告警，目前不修；真实业务跑长训练时再决定要不要锁 `optimizer="SGD"`。
- **小数据集 metric 没意义**：12 张合成图上 mAP50≈0.05 是预期内的，仅用于流程联通；不要解读为模型质量。
- **没真实图时 export 写空 jpg**：`yolo_exporter._copy_images=True` 时如果原图缺失会写一个 0 字节占位 + 加进 `missing_images` 列表。ultralytics 训练空图会报 `corrupt images` 然后跳过。这是预期行为，但前端应该在 export 返回的 missing_images 非空时给个红色警告——后续做。

### 7. 下一步建议

1. **Phase 2 - Pipeline Orchestrator**：把 `snapshot → export → submit → poll → promote → trigger model_eval` 串成 `POST /api/pipeline/runs` SSE 一键流程。
2. **Auto Label Agent 增 model_assisted 模式**：调用最新 production `ModelVersion` 的 weights 做 box 推理，VLM 退到分类 + 复核角色。这是闭环越转越快的关键。
3. **训练超参表单**：前端目前 hyper_params 只暴露 epochs/imgsz/batch/device，缺 optimizer / patience / augmentation 开关——补一个"高级"折叠区。
4. **真实数据 smoke**：用真实 `data/uploads/` 里的告警图跑一次 fine-tune（epochs=10），观察 mAP 是否会随 epoch 上升，作为 Phase 1 真正的验收基线。

---

## 2026-05-14 · Phase 0 + Phase 1 数据闭环骨架落地

**目标**：把 GDSAgent 从单 LangGraph 演进为"上传 → 自动化标注 → 训练 YOLO → 错误分析 → 反哺补数据"的闭环。

### 产出（详细见 `docs/agent_architecture.md`）

- 重写 `docs/agent_architecture.md` 为 Data Flywheel 架构
- **Phase 0**：`DatasetVersion` model + store + YOLO 导出器 + `/api/datasets`
- **Phase 1**：`TrainingJob` model + store + `trainer_runner`（dry-run 兼容） + `/api/trainer`
- 前端新增 **数据闭环** 页面（数据集 / 新建快照 / 训练 Job 三个 tab + 实时日志 tail + 一键 promote）
- 11 个新增测试，全 53 / 53 通过

### 关键设计

- **DatasetVersion**：每次训练前 snapshot，含 train/val/holdout 切分 + manifest_hash + classes + parent 谱系，让 v2 vs v1 的好坏可归因
- **稳定 hash 切分**：`zlib.adler32(sample_id) % 100` 桶号决定 split，跨平台 / 跨进程 / 跨次执行结果一致
- **Holdout 锁**：`is_holdout_locked=True` 后该 split 不再变；强制 `require_human_for_holdout`，避免自动标注 noise 进评估集
- **异步 Trainer**：`threading.Thread` 后台跑，FastAPI 主进程不参与计算
- **dry-run 兜底**：未装 ultralytics 时 `_ultralytics_available()=False` 自动进入假训练模式（写假 weights + 假 metrics），保证流程可在无 GPU 环境验证
