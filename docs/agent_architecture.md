# GDSAgent 架构 · 数据闭环 (Data Flywheel)

> 自 v0.3 起，GDSAgent 把"上传图片 → 自动化标注 → 训练 YOLO → 错误分析 → 反哺补数据"
> 串成一条**可循环的工程管线**。本文是这条管线的设计依据与落地分阶段。

---

## 1. 设计目标

把"模型质量"当成可持续优化的产品指标，而不是一次性交付：

1. **上传即标注**：图片入库后由 Auto Label Agent 立刻产出候选标注，人只复核高不确定样本。
2. **标注即训练**：累计到阈值或人为触发，一键产出新版 YOLO（异步 job）。
3. **训练即评估**：训练完成自动跑 hold-out 评估 + 错误聚类。
4. **错误即反哺**：错误聚类驱动 Active Sampler 选下一批"最值得标"的图，闭环到第 1 步。

由此衍生的工程要求（"大厂级"）仍然是这 4 件：

- **可治理**：模型 / 数据集 / 训练超参 / 阈值全部 YAML 化，不写死。
- **可恢复**：模型抖动是常态——LLM JSON 重试、VLM 兜底、Trainer subprocess 失败留痕。
- **可观测**：每个 agent 节点落 `NodeAudit`；每次 PipelineRun 留完整谱系。
- **可放量**：单条 / 批 / 异步 job 三种交互形态共存。

---

## 2. 闭环全景

```
┌──────────────────────────────────────────────────────────────────────┐
│                         GDSAgent Data Flywheel                       │
└──────────────────────────────────────────────────────────────────────┘

   (1) Ingestor              (2) Auto Label Agent             (3) Review Queue
   ┌──────────┐  manifest    ┌────────────────────────┐ samples ┌────────────┐
   │ 上传/抽帧 │ ───────────► │ YOLO_v_n pre-annotate  │────────►│ 仅 uncertain│
   │  /批量    │              │ + VLM 分类 / 复核       │         │ 优先级分桶 │
   └──────────┘              └────────────────────────┘         └─────┬──────┘
                                                                      │ approve/amend
                                                                      ▼
                                                          (4) DatasetVersion v_n+1
                                                          ┌──────────────────────┐
                                                          │ snapshot manifest +  │
                                                          │ hash + train/val/    │
                                                          │ holdout split        │
                                                          └─────────┬────────────┘
                                                                    │ /api/datasets/{id}/export?format=yolo
                                                                    ▼
   (8) Active Sampler        (7) Model Eval Agent          (5) Trainer Agent
   ┌─────────────────┐ feed  ┌──────────────────────┐ auto  ┌──────────────────┐
   │ 与错误聚类相似   │◄─────│ cluster_errors +      │◄─────│ Ultralytics async│
   │ 的样本 → 高优先 │       │ next_data_suggestion  │      │ subprocess + log │
   │ 入 review queue │       │ + deployment 决策     │      └─────────┬────────┘
   └────────┬────────┘       └──────────┬───────────┘                │
            │                           ▲                            ▼
            │                           │ trigger                (6) ModelVersion v_n+1
            └───────────────────────────┴─────────────────────── 注册 + weights 落盘
```

每一步都有独立 API + 独立 store，可以单独触发，也可由 **Pipeline Orchestrator** 串起来。

---

## 3. 模块分层（v0.3）

```
configs/agent.yaml                        # 模型 / 训练超参 / 阈值 / 路径
backend/app/
  core/model_registry.py                  # YAML 加载 + env 插值 + active key
  models/
    alarm.py                              # 告警分析契约
    autolabel.py                          # AutoLabelSample / ManifestRow / BatchRun / ReviewRecord
    model_eval.py                         # ModelVersion / EvalMetric / ErrorCase / ModelEvalReport
    dataset.py            (NEW Phase 0)   # DatasetVersion / DatasetSplit
    training.py           (NEW Phase 1)   # TrainingJob / TrainingHyperParams
  stores/
    autolabel_store.py / batch_run_store.py / review_store.py
    model_version_store.py / eval_metric_store.py / error_case_store.py
    dataset_version_store.py  (NEW Phase 0)
    training_job_store.py     (NEW Phase 1)
  services/
    adapters/llm_adapter.py / vlm_adapter.py
    contract.py / audit_store.py / rag_service.py
    agent_graph.py / agent_service.py     # 告警 agent
    agents/
      autolabel_agent.py                  # 自动化标注 agent (model-assisted, Phase 2)
      model_eval_agent.py                 # 模型评估 agent
    exporters/yolo_exporter.py (NEW P0)   # AutoLabelSample[] → YOLO 目录
    trainer/                  (NEW P1)
      trainer_runner.py                   # subprocess 包 ultralytics
      trainer_service.py                  # submit / poll / promote
    pipeline/                 (Phase 2)
      orchestrator.py                     # 跨 agent 状态机
    sampler/                  (Phase 3)
      active_sampler.py                   # 与错误聚类相似的样本入队
  api/routes/
    alarms.py / agent.py
    autolabel.py / model_eval.py
    datasets.py     (NEW Phase 0)
    trainer.py      (NEW Phase 1)
    pipeline.py     (Phase 2)
```

---

## 4. 关键决策

### 4.1 数据集版本化（Phase 0 必须先做）

`ModelVersion.parent_version_id` 已存在，但**没有 `DatasetVersion`** —— 训练好坏无法归因到代码 / 数据 / 超参的哪个变量。

新增：

```python
class DatasetSplit(BaseModel):
    train_sample_ids: list[str]
    val_sample_ids: list[str]
    holdout_sample_ids: list[str]   # 永远人工，不参与训练

class DatasetVersion(BaseModel):
    dataset_id: str                 # e.g. ds_person_detect_20260514_001
    task: str                       # e.g. person_detect
    parent_dataset_id: str | None
    sample_count: int
    manifest_hash: str              # sorted sample_ids 的 sha1
    classes: list[str]
    split: DatasetSplit
    is_holdout_locked: bool         # holdout 一旦冻结不再变
    notes: str
    created_at: str
```

落 `data/agent_shared/dataset_versions/<dataset_id>.json`，每次训练前 snapshot。

### 4.2 YOLO 导出器

`AutoLabelSample`（xyxy 像素坐标）→ Ultralytics YOLO 格式：

```
exports/<dataset_id>/
  data.yaml
  images/train/<sample_id>.jpg
  images/val/<sample_id>.jpg
  labels/train/<sample_id>.txt   # cls cx cy w h（归一化）
  labels/val/<sample_id>.txt
```

只导出 `quality_check.qc_status == passed` 或人审 approved 的样本，避免坏数据进训练集。

### 4.3 Trainer Agent

**关键决策：训练必须异步**。LangGraph 同步节点不能跑十分钟级任务。

```
POST /api/trainer/jobs        # 提交 job
GET  /api/trainer/jobs/{id}   # 查状态 + 日志 tail
POST /api/trainer/jobs/{id}/promote   # 成功后注册 ModelVersion + 自动触发 model-eval
```

`TrainingJob` 状态机：`pending → running → succeeded | failed`。

实现：用 `subprocess.Popen` 起 Ultralytics CLI 或一个独立 Python 进程，stdout/stderr 实时 tee 到 `data/agent_shared/training_jobs/logs/<job_id>.log`。**FastAPI 主进程不参与计算**。

兼容：未安装 `ultralytics` 时进入 **dry-run** 模式（生成假 weights + 假 metrics），整条闭环可在无 GPU / 无 Ultralytics 环境下跑通流程验证。

### 4.4 冷启动检测器选型

- moondream / llava-phi3 等通用 VLM **bbox 不准**——只用于"分类 + 场景描述 + 是否合理"。
- bbox 来源优先级：**最新 YOLO（v_n） > 上一版 YOLO > 人工种子**。第一轮没有任何模型时，先人工标 50-200 张种子集，跑出 v1 后形成自循环。
- 若需开放词汇冷启动检测器，建议接 Grounding DINO / OWLv2（HuggingFace transformers 本地服务），不在 Phase 0 范围内。

### 4.5 Active Learning 采样

不是"标全部图"，而是按以下三个维度优先排队：

1. **不确定性高**：模型预测 confidence ∈ [0.3, 0.6]
2. **错误聚类相似**：与 `error_clusters` 的代表样本图像相似（CLIP / DINOv2 cosine）
3. **多样性补充**：聚类外的离群点

优先级写入 `ReviewRecord.priority` + `reason="active_learning_cluster_xxx"`。

### 4.6 防 Confirmation Bias

- **Hold-out 永远人工标**：`DatasetSplit.holdout_sample_ids` 的 sample 一旦进入，`is_holdout_locked=true`，后续训练只能扩 train/val，不能动 holdout。
- 每个 `LabelObject.geometry_source ∈ {detector, vlm_detector, manual}`，训练时可按比例采样，避免噪声累积。
- 所有 metric 的 base / candidate 对比都基于同一个 holdout 数据集 ID。

### 4.7 触发策略

- **手动**：前端"训练新版本"按钮（推荐起步）
- **条件触发**：累计新增已审通过样本 ≥ N 张 → 通知"建议训练"
- **不上定时全自动**：模型 silently degrade 没人发现是大事故

---

## 5. 分阶段路径

| Phase | 范围 | 验收 |
|---|---|---|
| **Phase 0** | DatasetVersion model + store + YOLO 导出器 + `/api/datasets` | 一键把当前 AutoLabelSample 冻成版本，并导出成 Ultralytics 可直接训练的目录 |
| **Phase 1** | TrainingJob + trainer_runner（dry-run 兼容）+ `/api/trainer` + 前端 Trainer Tab | 提交 job → 监控状态 → 成功后自动出 ModelVersion 卡片，**不安装 ultralytics 时走 dry-run 也能跑通** |
| **Phase 2** | Auto Label Agent 增 `model_assisted` 模式 + Pipeline Orchestrator + `/api/pipeline/runs` SSE | "上传 50 张图 → v2 模型 + eval 报告"全程一键 |
| **Phase 3** | Active Sampler 节点 + review queue 按 reason 过滤 | 闭环跑完后 review queue 出现"系统自选高优先样本" |

当前 PR 落 Phase 0 + Phase 1 的可运行骨架。

---

## 6. 风险与缓解

| 风险 | 缓解 |
|---|---|
| Label drift（自动标注 noise → 模型 silently degrade） | hold-out 永远人工；按 `geometry_source` 采样；每轮 metric vs base 必须显示 |
| VLM 出框不准 | VLM 仅做分类 / 复核；bbox 来源优先用 YOLO |
| 冷启动数据不足 | Phase 0 先人工标 50-200 张种子，再上 trainer |
| 训练阻塞 web 进程 | subprocess + 独立日志文件，FastAPI 主进程只查状态 |
| 无 GPU / 无 Ultralytics 环境 | trainer_runner 内置 dry-run 模式，假 weights + 假 metrics 验证流程 |
| 数据规模膨胀 | `DatasetVersion.is_active`（后续）+ holdout 锁定 + 归档老批次 |
| 可复现性 | dataset_id + manifest_hash + training_config + parent_version_id 形成完整谱系 |
| 成本失控 | PipelineRun 记录 elapsed_ms / GPU 占用，超阈值告警 |

---

## 7. API 一览（v0.3 结束态）

```
告警 agent:        /api/agent/analyze[/stream|/batch]
自动化标注:        /api/autolabel/run | /batches | /samples | /reviews
模型评估:          /api/model-eval/versions | /metrics | /errors | /reports
数据集 (Phase 0):  /api/datasets/snapshot | /datasets | /datasets/{id}/export
训练   (Phase 1):  /api/trainer/jobs | /trainer/jobs/{id} | /trainer/jobs/{id}/promote
管线   (Phase 2):  /api/pipeline/runs | /pipeline/runs/{id}/stream
```

每个 API 的 owning agent / store 见 `backend/app/api/routes/*.py`。

---

## 8. 共享底座（保留 v0.2 内容）

```
                共享底座
                  ├─ configs/agent.yaml + model_registry
                  ├─ adapters (LLM / VLM, JSON 重试)
                  ├─ contract (normalize + validate)
                  ├─ stores/ (autolabel / batch / review / version /
                  │           metric / error_case /
                  │           dataset_version / training_job)
                  ├─ rag_service
                  ├─ exporters/yolo_exporter
                  └─ trainer/trainer_runner
```

复用关系：

| 共享底座 | 告警 | 标注 | 模型评估 | Trainer | Orchestrator |
|---|---|---|---|---|---|
| model_registry | yes | yes | yes | yes (训练超参) | yes |
| LLMAdapter (JSON 重试) | yes | - | yes | - | - |
| VLMAdapter | yes | yes (run_detection) | - | - | - |
| autolabel_sample_store | - | yes | yes (训练样本来源) | yes (导出) | yes |
| review_store | - | yes | yes (人审反哺) | - | yes (active sampler 写入) |
| dataset_version_store (P0) | - | - | yes | yes | yes |
| training_job_store (P1) | - | - | yes (auto eval 触发) | yes | yes |
| model_version_store | - | - | yes | yes (promote 写入) | yes |
| error_case_store | - | - | yes | - | yes (active sampler 读取) |
