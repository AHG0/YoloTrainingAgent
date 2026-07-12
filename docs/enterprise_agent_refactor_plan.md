# GDSAgent 大厂级 Agent 重构方案

> 目标：把 GDSAgent 从“功能型 Demo”升级为一个可以写进简历、可以在面试中讲清楚工程取舍的 **视觉数据闭环 Agent 平台**。核心不是把所有模块都命名为 Agent，而是让系统具备可编排、可追踪、可恢复、可评估、可持续优化的工程闭环。

---

## 1. 项目定位

### 1.1 一句话定位

GDSAgent 是面向机房视觉检测场景的多 Agent 数据闭环平台，支持从图片文件夹自动化标注、YOLO 训练、模型评估、版本管理、错误分析到下一轮数据优化建议的端到端闭环。

### 1.2 简历中的项目标题

推荐写法：

> 机房视觉检测模型数据闭环 Agent 平台：基于 LangGraph + YOLO + RAG 的自动化标注、训练评估与模型版本治理系统

不要写成：

> AI Agent 项目 / 自动化标注系统 / YOLO 训练平台

原因：后者只能体现工具调用，前者能体现业务闭环、Agent 编排、模型治理和工程化能力。

### 1.3 核心业务闭环

```text
选择图片文件夹
  -> 自动化标注 Agent 生成候选框和质量报告
  -> 人工复核高风险样本
  -> DatasetVersion 固化数据集版本
  -> Trainer Agent 启动 YOLO 训练
  -> Evaluator Agent 生成测试指标和错误样本
  -> Model Governance Agent 比较模型版本
  -> Active Learning Agent 给出下一轮补数据建议
```

---

## 2. 当前项目差距

当前 GDSAgent 已经具备不少基础能力：FastAPI、React 页面、LangGraph 节点、RAG、真实 YOLO 训练、DatasetVersion、TrainingJob、ModelVersion、PipelineRun、错误分析报告等。

但距离“大厂级 Agent 项目”还差以下几类能力：

| 维度 | 当前问题 | 大厂级要求 |
|---|---|---|
| Agent 边界 | `autolabel_agent`、`model_eval_agent` 已存在，但职责仍偏脚本化 | 每个 Agent 有清晰输入、工具、状态机、失败策略和可观测输出 |
| 编排能力 | Pipeline 已能串 snapshot/export/train/promote/eval，但还像固定流程 | 应支持可恢复 DAG、步骤重试、跳过、人工确认和 run trace |
| 数据治理 | 有 DatasetVersion，但标注策略、提示词、外部工具版本还未纳入谱系 | 数据版本、标注策略版本、模型版本、训练配置、评估集必须形成完整 lineage |
| 评估闭环 | 有指标和错误聚类雏形 | 需要统一 holdout、模型对比门禁、错误类型标准化、回归风险说明 |
| 可观测性 | 部分 job 有日志，LLM 调用有 audit | 应有统一 `AgentRun` / `ToolInvocation` / `Artifact` 记录 |
| 前端表达 | 页面能操作，但不像“Agent 工作台” | 应围绕任务流、运行轨迹、版本对比和错误洞察重新组织 |
| 面试可讲性 | 功能多，但主线容易散 | 需要一个强主线：视觉模型质量如何通过 Agent 闭环持续提升 |

---

## 3. 目标架构

### 3.1 分层结构

```text
frontend/
  Agent 工作台
  数据集版本管理
  自动化标注任务
  训练与评估任务
  模型版本对比
  Agent Run Trace

backend/app/
  api/
    routes/                 # HTTP 边界，只做参数转换和响应返回
  agents/
    alarm_reasoning/         # 告警分析 Agent：规则 + RAG + LLM
    autolabel/               # 自动化标注 Agent
    trainer/                 # 训练 Agent
    evaluator/               # 模型评估和错误分析 Agent
    governance/              # 模型上线决策 Agent
    active_learning/         # 下一轮数据选择 Agent
  domain/
    labeling/                # 标注领域模型和服务
    datasets/                # DatasetVersion / split / export
    training/                # TrainingJob / runtime / artifact
    evaluation/              # Metric / ErrorCase / EvalReport
    model_registry/          # ModelVersion / stage / lineage
  platform/
    graph/                   # LangGraph 编排、状态定义、恢复策略
    tools/                   # YOLO / auto-label-project / LLM / VLM / RAG 适配器
    stores/                  # JSON store 或后续数据库 repository
    artifacts/               # 权重、导出数据集、报告、日志
    observability/           # AgentRun、ToolInvocation、结构化日志
    policies/                # YAML 配置、阈值、上线门禁
```

### 3.2 重构原则

1. API 层不写业务逻辑，只调用 application service。
2. Agent 节点只做“决策和编排”，重计算交给 tool 或 domain service。
3. 长任务必须异步执行，FastAPI 只负责提交、查询和流式展示。
4. 每个 Agent 节点必须输出结构化状态，不能只靠自然语言。
5. 所有模型效果结论必须有数据依据：metric、error case、evidence、run trace。
6. 所有版本必须可追溯：数据、代码、配置、提示词、权重、评估集、运行环境。

---

## 4. 多 Agent 设计

### 4.1 AutoLabel Agent

职责：把图片文件夹转换成可复核、可训练的数据资产。

输入：

- `image_folder`
- `task`
- `classes`
- `label_policy_version`
- `detector_model_version`

核心节点：

```text
scan_folder
  -> build_manifest
  -> run_detector
  -> run_vlm_or_rule_review
  -> quality_check
  -> enqueue_human_review
  -> export_labelstudio
  -> write_batch_report
```

工具：

- `auto-label-project` 外部工具
- YOLO 推理适配器
- VLM 复核适配器
- Label Studio 导出器

关键产物：

- `AutoLabelBatch`
- `AutoLabelSample`
- `ReviewRecord`
- `quality_report.json`
- `labelstudio.json`

大厂级增强点：

- 每个样本有阶段状态：`scanned / detected / reviewed / qc_failed / exported / failed`
- 支持断点恢复：同一批次重跑只处理失败样本
- 输出质量分布：空框率、小目标率、低置信度率、类别分布、重复框率
- 每个框记录来源：`manual / yolo / vlm / external_tool`

### 4.2 Dataset Curator Agent

职责：把标注样本固化成可复现的数据集版本。

核心节点：

```text
load_approved_samples
  -> validate_label_schema
  -> deduplicate
  -> split_train_val_holdout
  -> freeze_dataset_version
  -> export_yolo_dataset
```

关键规则：

- holdout 必须人工标注，且一旦锁定不参与训练。
- split 使用稳定 hash，保证重复执行结果一致。
- `manifest_hash` 必须由样本 ID、标签、图片 hash、标注策略版本共同生成。

关键产物：

- `DatasetVersion`
- `data.yaml`
- YOLO `images/labels` 目录
- `dataset_card.md`

### 4.3 Trainer Agent

职责：根据数据集版本和训练配置启动 YOLO 训练，并产出可注册的模型版本。

核心节点：

```text
prepare_training_config
  -> resolve_runtime_device
  -> start_training_job
  -> stream_logs
  -> collect_weights
  -> collect_train_metrics
  -> register_candidate_model
```

关键要求：

- 训练异步执行，状态机为 `pending -> running -> succeeded | failed | canceled`。
- CPU / GPU / CUDA 不可用时必须有明确降级和日志。
- 每次训练记录完整 `TrainingConfig`，包括 epoch、imgsz、batch、lr、optimizer、seed、augmentation、base_weights。
- 训练产物必须统一落到 artifact store，避免散落在项目根目录。

关键产物：

- `TrainingJob`
- `best.pt`
- `results.csv`
- `train_log.txt`
- `ModelVersion(stage=candidate)`

### 4.4 Evaluator Agent

职责：在固定测试集上评估候选模型，并解释模型表现。

核心节点：

```text
load_base_and_candidate
  -> run_holdout_inference
  -> compute_metrics
  -> collect_error_cases
  -> cluster_errors
  -> generate_eval_report
```

指标：

- `mAP50`
- `mAP50-95`
- `precision`
- `recall`
- `F1`
- `image_level_fp_rate`
- `image_level_fn_rate`
- `latency_p50 / latency_p95`

错误类型：

- 漏检：`false_negative`
- 误检：`false_positive`
- 定位偏差：`bad_localization`
- 类别错误：`wrong_class`
- 小目标失败：`small_object_failure`
- 反光/阴影/积水误报：`visual_ambiguous_fp`

关键产物：

- `EvalMetric`
- `ErrorCase`
- `ErrorCluster`
- `ModelEvalReport`

### 4.5 Model Governance Agent

职责：比较模型版本，给出上线、保持、回滚或补数据建议。

核心节点：

```text
load_model_lineage
  -> compare_metrics
  -> check_release_gate
  -> analyze_regression_risk
  -> write_decision_report
```

上线门禁示例：

```yaml
release_gate:
  min_map50_delta: 0.01
  max_fp_rate_delta: 0.005
  max_latency_p95_ms: 120
  required_holdout_id: "holdout_water_leak_v1"
  block_if_error_cluster_grows:
    - "visual_ambiguous_fp"
    - "small_object_failure"
```

输出：

- `promote`：允许进入 staging / production
- `hold`：保留当前线上版本
- `rollback`：候选版本或线上版本存在明显回归
- `collect_more_data`：数据不足，优先补充某类样本

### 4.6 Active Learning Agent

职责：把错误分析结果转化为下一轮最值得标注的数据列表。

核心节点：

```text
load_error_clusters
  -> search_similar_unlabeled_images
  -> score_uncertainty
  -> score_diversity
  -> enqueue_review_tasks
```

评分公式示例：

```text
priority_score =
  0.45 * uncertainty_score
  + 0.35 * error_cluster_similarity
  + 0.20 * diversity_score
```

输出：

- 高优先级 review queue
- `next_data_suggestions`
- 每条建议对应的错误聚类和证据样本

### 4.7 Alarm Reasoning Agent

职责：对真实视觉检测结果进行业务分析，而不是训练模型。

输入：

- 检测结果：类别、置信度、bbox、区域、时间
- 用户问题
- 告警规则
- RAG 知识库片段

核心节点：

```text
load_alarm
  -> run_rules
  -> retrieve_knowledge
  -> optional_visual_inspect
  -> structured_reasoning
  -> write_case
```

输出：

- 结构化分析结论
- 证据片段
- 规则命中
- 人工确认点
- 可沉淀为错误案例的数据

---

## 5. 统一数据契约

### 5.1 AgentRun

所有 Agent 都应落一条运行记录。

```python
class AgentRun(BaseModel):
    run_id: str
    agent_name: str
    status: Literal["pending", "running", "succeeded", "failed", "canceled"]
    input_ref: dict
    output_ref: dict
    current_step: str | None
    started_at: str
    finished_at: str | None
    error_message: str | None
    trace_id: str
```

### 5.2 ToolInvocation

每次调用外部模型、YOLO、RAG、auto-label-project 都要记录。

```python
class ToolInvocation(BaseModel):
    invocation_id: str
    run_id: str
    tool_name: str
    input_summary: dict
    output_summary: dict
    artifact_refs: list[str]
    latency_ms: int
    retry_count: int
    status: Literal["succeeded", "failed"]
    error_type: str | None
```

### 5.3 Artifact

所有文件产物统一登记。

```python
class Artifact(BaseModel):
    artifact_id: str
    artifact_type: Literal[
        "image_folder",
        "labelstudio_export",
        "yolo_dataset",
        "model_weight",
        "train_log",
        "eval_report",
        "error_case_pack",
    ]
    uri: str
    sha256: str | None
    producer_run_id: str
    created_at: str
```

### 5.4 Lineage

模型版本必须能回答这些问题：

- 用了哪个 `DatasetVersion`？
- 数据集由哪个 `AutoLabelBatch` 和哪版标注策略生成？
- 训练用了哪个 `TrainingConfig`？
- 基于哪个预训练权重或父版本？
- 在哪个 `HoldoutDataset` 上评估？
- 是否通过上线门禁？
- 哪些错误聚类影响了上线决策？

---

## 6. LangGraph 编排规范

### 6.1 Graph 不是替代业务代码

LangGraph 只负责状态流转、条件分支和失败恢复。业务逻辑仍然放在 domain service 或 tool adapter。

推荐结构：

```text
Graph Node
  -> validate state
  -> call domain service / tool
  -> write structured output
  -> append audit event
```

不推荐：

```text
Graph Node
  -> 直接读写一堆文件
  -> 直接拼命令行
  -> 直接解析第三方框架日志
  -> 直接返回自然语言
```

### 6.2 全局 Pipeline Graph

```text
start
  -> autolabel_batch?
  -> human_review_gate?
  -> dataset_snapshot
  -> yolo_export
  -> train_model
  -> evaluate_model
  -> compare_versions
  -> active_learning_suggestion
  -> end
```

条件分支：

- 如果用户只想训练已有数据集，跳过 `autolabel_batch`。
- 如果 pending review 超过阈值，进入 `human_review_gate`。
- 如果训练失败，直接进入 `failed`，保留日志和错误类型。
- 如果没有 base model，跳过版本对比，只生成首版报告。

### 6.3 失败恢复

每个 step 需要满足：

| Step | 可重试 | 幂等依据 |
|---|---|---|
| scan_folder | yes | folder path + file hash |
| run_detector | yes | sample_id + detector_version |
| quality_check | yes | sample_id + label_policy_version |
| dataset_snapshot | yes | sample list + label hash |
| yolo_export | yes | dataset_id |
| train_model | limited | job_id 不重复；失败后新建 retry job |
| evaluate_model | yes | model_version + holdout_id |
| compare_versions | yes | base + candidate + metric hash |

---

## 7. 前端重构规划

目标：前端不只是表单集合，而是一个“Agent 工作台”。

### 7.1 页面信息架构

```text
Dashboard
  今日任务、运行中 Agent、最新模型、待复核样本、质量风险

AutoLabel Workspace
  选择图片文件夹
  启动标注批次
  查看样本质量分布
  进入人工复核队列

Dataset Versions
  数据集版本列表
  样本数量、类别分布、hash、来源批次
  导出 YOLO 数据集

Training Lab
  选择 DatasetVersion
  配置 YOLO 超参
  启动训练
  查看训练日志和产物

Evaluation Center
  查看指标
  查看错误案例
  查看错误聚类
  生成优化建议

Model Registry
  模型版本谱系
  base vs candidate 对比
  promote / hold / rollback 决策

Agent Trace
  查看一次完整 PipelineRun
  每个节点输入输出、耗时、失败原因、工具调用记录
```

### 7.2 关键交互

- “选择图片文件夹”后先做预扫描，显示图片数量、格式、重复文件、异常文件。
- 启动标注后显示 Agent 步骤进度，而不是只显示 loading。
- 标注完成后必须显示质量报告：多少样本可训练，多少样本需人工复核。
- 训练页面必须把 `DatasetVersion`、`TrainingConfig`、`ModelVersion` 串起来显示。
- 模型对比页必须突出“是否值得上线”，而不是只列指标。
- 错误分析页必须展示代表样本和下一轮补数据建议。

---

## 8. 代码重构路线

### Phase A：先补平台契约

目标：不大动业务代码，先建立统一契约。

改动：

- 新增 `AgentRun`、`ToolInvocation`、`Artifact` 模型。
- 新增对应 store。
- Pipeline 每个 step 写入 trace。
- 外部工具调用统一登记 artifact。

验收：

- 任意一次 pipeline run 可以在前端或 API 中看到完整 trace。
- 失败时能定位到哪个 step、哪个 tool、哪个 artifact。

### Phase B：收敛目录结构

目标：让代码结构和业务边界一致。

改动：

- 把 `services/agents` 迁到 `agents/` 或建立 facade。
- 把 dataset/training/evaluation 业务逻辑收敛到 `domain/`。
- 把 YOLO、Ollama、auto-label-project、RAG 放入 `platform/tools/`。

验收：

- API route 不直接 import store。
- Agent node 不直接拼第三方命令。
- 测试按 domain / agent / api 分层。

### Phase C：强化 AutoLabel Agent

目标：接入真实图片文件夹和外部自动化标注工具，并具备恢复能力。

改动：

- `auto-label-project` 输出 `run_summary.json`。
- GDSAgent 读取 summary 而不是解析 stdout。
- 每个 sample 记录 stage 和失败原因。
- review queue 支持按风险类型过滤。

验收：

- 选择 `D:\Projects\datasets\leak_packages` 可以生成一批可复核样本。
- 标注失败不会导致整个批次不可用。

### Phase D：强化训练和评估

目标：让训练版本管理和模型比较成为项目亮点。

改动：

- 增加固定 holdout 数据集。
- 训练完成后自动跑测试。
- 评估报告包含指标、错误样本、错误聚类、上线建议。
- 模型对比基于同一 holdout 和同一指标口径。

验收：

- 可以比较两个模型版本的 mAP、误报率、漏检率、延迟。
- 可以解释“为什么不建议上线”。

### Phase E：Active Learning 闭环

目标：从错误分析自动反推下一轮数据采样。

改动：

- 从错误聚类中生成补数据策略。
- 从未标注图片池中选择相似样本。
- 自动进入 review queue。

验收：

- 错误分析报告能产生下一轮标注任务。
- 新数据训练后能再次对比旧版本。

---

## 9. 测试与验收标准

### 9.1 单元测试

- 数据集 split 稳定性
- YOLO label 坐标转换
- 训练 device 选择
- release gate 规则
- 错误聚类规则
- Agent 节点失败降级

### 9.2 集成测试

- dry-run pipeline：不依赖 GPU 和外部模型，完整跑通。
- real training smoke：小数据集真实 YOLO 训练。
- external autolabel smoke：调用 `auto-label-project` dry-run 或小样本真实流程。

### 9.3 端到端验收

必须能演示：

```text
选择图片文件夹
  -> 自动标注批次完成
  -> 生成 DatasetVersion
  -> 启动 YOLO 训练
  -> 注册 ModelVersion
  -> 生成测试指标
  -> 比较两个模型版本
  -> 输出是否上线和下一轮补数据建议
```

---

## 10. 面试讲法

### 10.1 项目主线

可以这样讲：

> 我做的不是一个简单的 YOLO 训练页面，而是一个视觉模型质量闭环 Agent 平台。它把自动化标注、数据集版本化、异步训练、模型评估、错误聚类和主动学习串成一条 LangGraph 编排的流程。每一次训练都能追溯到数据版本、标注策略、训练配置、模型权重和评估报告，解决的是视觉模型在真实业务里难以持续迭代和难以归因的问题。

### 10.2 技术亮点

- 用 LangGraph 把自动化标注、数据集固化、YOLO 训练、评估分析、模型治理拆成可恢复的多 Agent 流程。
- 设计 DatasetVersion / ModelVersion / TrainingJob / EvalReport 谱系，支持模型效果变化的归因分析。
- 训练任务采用异步 job + 日志 tail + artifact 管理，避免阻塞 Web 服务，并支持 CPU/GPU 自动选择和 dry-run 降级。
- 通过固定 holdout、错误聚类和 release gate 比较模型版本，输出可解释的上线建议。
- 将错误样本反哺到 Active Learning 队列，让系统从“被动训练”升级为“基于错误主动补数据”。

### 10.3 容易被问的问题

| 问题 | 回答重点 |
|---|---|
| 为什么这是 Agent，不是普通工作流？ | Agent 不只顺序执行任务，而是基于状态、工具结果、质量门禁和评估反馈做分支决策，例如是否需要人工复核、是否允许上线、下一轮补什么数据。 |
| 为什么用 LangGraph？ | 视觉模型闭环是有状态的长流程，LangGraph 适合表达节点、状态、条件分支、失败恢复和可观测 trace。 |
| 如何防止自动标注把错误越滚越大？ | 固定人工 holdout、记录 label source、低置信度进入 review queue、release gate 阻止回归版本上线。 |
| 如何保证训练可复现？ | DatasetVersion hash、TrainingConfig、base weights、代码/配置版本、artifact 路径和 EvalReport 全部落盘。 |
| LLM 在里面做什么？ | LLM 不直接决定指标，只负责把规则、RAG 证据、错误聚类和指标差异解释成结构化报告；关键判断由规则和评估数据兜底。 |

---

## 11. 简历写法

### 11.1 项目描述

> 设计并实现机房视觉检测模型数据闭环 Agent 平台，基于 LangGraph 编排自动化标注、数据集版本化、YOLO 异步训练、模型评估、错误聚类和主动学习补数据流程，支持从图片文件夹到模型版本评估报告的端到端闭环。

### 11.2 技术栈

```text
Python, FastAPI, LangGraph, React, TypeScript, YOLO/Ultralytics,
RAG, Ollama, Pydantic, FAISS, JSON artifact store
```

### 11.3 可量化亮点模板

后续真实跑通后，把数字补进去：

- 构建 DatasetVersion / ModelVersion / TrainingJob 谱系管理，支持 `N` 个数据集版本和 `M` 个模型版本可追溯对比。
- 实现 YOLO 异步训练与模型注册流程，训练日志实时追踪，端到端 smoke pipeline 在 `X` 分钟内完成。
- 设计错误聚类和 release gate 机制，自动输出上线、保持或补数据建议，降低人工评估成本。
- 接入自动化标注工具，将图片文件夹批处理为可复核样本和 YOLO 训练集，形成标注-训练-评估闭环。

---

## 12. 下一步落地顺序

优先级按“最能提升项目含金量”和“最容易面试讲清楚”排序：

1. 增加统一 `AgentRun / ToolInvocation / Artifact` trace。
2. 前端增加 `Agent Trace` 页面，展示每次 pipeline 的节点状态和产物。
3. 强化 AutoLabel Agent 的真实文件夹输入、批次 summary 和失败恢复。
4. 固定 holdout 测试集，补全真实模型评估和版本对比。
5. 实现 Active Learning Agent，把错误聚类转成下一轮 review queue。

完成前 3 步，项目就可以从“能跑的 Demo”升级为“可解释、可追踪、可扩展的 Agent 工程项目”。完成 4-5 步后，简历中可以突出“模型质量闭环”和“数据飞轮”。
