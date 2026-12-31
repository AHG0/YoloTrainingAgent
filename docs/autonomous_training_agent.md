# 自主 YOLO 训练 Agent

Training Agent 使用 Ollama 原生 Tool Calling。LLM 负责在候选数据与受控参数空间内提出训练策略，后端负责合法性、成本、状态和证据约束。

## 1. 计划与执行

Agent 在完成计划前必须调用四个发现工具：

1. `list_dataset_versions`：只返回任务匹配且可训练的数据版本；
2. `inspect_training_runtime`：返回 Ultralytics、CUDA 和训练队列容量；
3. `list_training_history`：只把同任务、同数据血缘、同评估协议和同开发集的实验作为可比较决策证据。
4. `inspect_dataset_quality`：抽样检查 YOLO 标注，给出缺失/空标签、非法行、类别失衡和小目标占比；存在阻断问题时不能进入训练。

之后根据运行模式调用：

- `mode=plan`：调用 `finalize_training_plan`，只保存计划；
- `mode=execute`：调用 `submit_yolo_training`，预占预算；默认不会立即提交训练，而是先经过 plan → execute 的人工审批闸门。

### 1.1 分阶段审批（plan → execute）

每次 Run 明确分为两个阶段：

- `phase=plan`：只读发现和方案生成，不创建实验、不导出数据、不提交训练；
- `phase=execute`：创建实验、导出数据集、提交训练任务并进入评估。

`mode=plan` 只完成 plan 阶段并停在 `planned`。`mode=execute` 默认 `approval_policy=manual`，plan 阶段结束后进入 `awaiting_approval`，同时冻结 `plan` 与 `approval(stage=execute, status=pending)`，并通过 SSE `approval_required` 事件和 Run 字段对外暴露。人工通过 `POST /api/training-agent/runs/{run_id}/approval` 决策：

- `decision=approve`：审批记录变为 `approved`，Run 进入 `executing` 并投递 `agent.control` 队列的 `gdsagent.resume_training_agent_task` 执行 execute 阶段；该阶段只使用已冻结的 plan，不会重新调用 LLM 规划；
- `decision=reject`：Run 进入 `rejected`，不创建实验、不导出数据、不提交训练，也不占用 GPU 预算。

处于 `planned` 的 Run 事后也可以通过同一接口批准进入 execute 阶段，因此可以先 plan、人工审核、再 execute。`approval_policy=auto` 仅用于受限自动编排（Benchmark 与同步验收脚本），仍会记录 `decided_by=policy:auto` 的审批记录供审计。execute 阶段对重复投递幂等（已有 `job_id` 直接返回），不会重复提交训练。

### 1.2 会话记忆（thread conversation memory）

聊天页不再每次从零开始：每条 Run 通过 `thread_id` 归属到一个会话线程（缺省时沿用 `campaign_id`，历史 Run 无需迁移即可被懒加载归并）。线程与消息分别保存在 `training_agent_threads` / `training_agent_messages`，可通过以下接口读取：

- `GET /api/training-agent/threads`：按最近更新时间返回线程列表（标题、任务、轮数、消息数、最近状态）；
- `GET /api/training-agent/threads/{thread_id}`：返回线程元数据、按时间排序的 `messages` 和归属该线程的 `runs`。

每个线程保存两类消息：

- 用户消息：`objective` 以及任务、模式、数据集等结构化线索；
- 助手消息：由 Run 状态确定性生成的摘要，包含冻结方案的完整关键参数（数据集、权重、epochs、imgsz、batch、lr0、patience）、当前阶段（仅规划 / 等待审批 / 已拒绝 / 已提交 / 已完成 / 失败）以及开发验证集复盘指标。

规划时，后端只向 LLM 注入有界视图：最近 12 条消息 + 较早消息的滚动摘要（`rolling_summary`，单行截断、条数与总长度封顶），并排除当前 Run 自身的 user 消息；该视图同时出现在原生工具循环的初始上下文、JSON 契约与证据恢复提示以及 `list_training_history` 的工具结果中。它是只读上下文：不替代工具证据、不绕过决策空间校验，也不读取盲测发布 Holdout。超过保留窗口的历史会在下一次同步时折叠进 `summary`，用于控制长对话的 prompt 体积。

LLM 可以一次返回数据集、权重、Epoch、Batch、图像尺寸、学习率、Patience、优化器、权重衰减、预热轮数、冻结层数和增强策略等完整配置，不要求每轮只改一个参数组。所有字段都来自版本化决策空间；未知字段、越界值和不满足关联规则的组合会在提交训练前被拒绝。

原生工具循环由模型驱动：每轮由模型决定调用哪些只读工具及其参数，发现工具可以分多轮补齐，最多允许 10 轮决策。若某次工具调用因未知工具名、参数未通过决策空间校验、发现未完成就提前调用最终动作、数据集不可训练或 Campaign Epoch 预算超限而被拒绝，后端会把结构化错误与修正提示作为 `ToolMessage` 回传，模型可在同一 Run 内修正后重试；整次 Run 最多容忍 3 次可恢复失败，每次失败尝试都会留下 `outcome=failed` 的工具记录和一条 `training_agent_tool_recovery` 审计记录。安全边界（未批准权重 allowlist）与环境/IO 故障仍然立即终止，不会交由模型重试。

历史记忆会把相同配置（忽略训练 Seed 和设备放置）聚合为多种子均值、标准差、置信惩罚、平均 GPU 小时和单位 GPU 小时指标。LLM 先生成完整参数，后端证据重排器再执行以下策略：

- 同预算首轮或 Benchmark：优先选择置信调整后主指标最高的可行历史配置；
- 目标明确要求成本/效率：改按单位 GPU 小时指标排序；
- 新评估协议冷启动且没有可比证据：阻止无证据的学习率上边界冒险；
- 已指定 baseline 的后续轮次：保留 LLM 的假设探索，不强制复用历史最优配置。

`rank_training_candidate` 会同时保存 LLM 原始参数、最终参数、变化字段和支撑实验 ID，保证“自主生成 + 策略重排”的责任边界可审计。

## 2. 执行前约束

执行模式必须满足：

- 训练 DatasetVersion 存在、任务匹配、非空且不是 Holdout；
- 数据质量检查没有发现非法标注或零有效框等阻断问题；
- 开发验证与发布测试遵守 `separated_v2` 隔离协议，发布集必须锁定且盲化；
- 权重在批准列表内；
- 参数满足类型、上下界、倍数和字段关联规则；
- 本轮 Epoch 不超过用户上限和 Campaign 剩余总 Epoch；
- Redis、`agent.control` 控制队列以及消费 `trainer.gpu`、`evaluation.gpu` 的 GPU Worker 可用；
- 需要真实训练时 CUDA 可用。

任何约束失败都会在训练产生副作用前拒绝请求。

## 3. 实验记录

每次执行创建一个 `ExperimentRecord`，包含：

- run、experiment、campaign 和 job ID；
- 数据集、数据血缘和锁定 Holdout ID；
- 实验假设、完整训练参数与相对基线的变化字段；
- 最大轮数、总 Epoch、主指标和最小有效提升；
- 训练指标、Holdout 指标、指标差异和 keep/reject/stop 决策；
- Tool Calling 参数、完整返回结果、错误与停止原因。

旧协议只允许 `evidence.metric_source=locked_holdout` 的成功实验成为旧协议基线；`separated_v2` 只允许指定开发验证集上的 `development_validation` 指标成为调优基线。发布 Holdout 指标和其他协议的旧指标都不能混入当前参数决策。

## 4. 锁定 Holdout 评估

```text
training succeeded
  -> evaluating locked holdout
  -> compare with compatible baseline
  -> keep / reject / stop
```

- 内部冻结 Holdout 只导出到 `data/agent_shared/holdout_exports/`，不会进入训练导出；
- 外部 Holdout YAML 中声明的 train/val/test 图像路径会合并为一个只评估 split，不修改源 YAML；
- Windows Celery 内的 Ultralytics 验证固定 `workers=0`；
- 每轮分别保存 `training_metrics` 与 `holdout_metrics`，同时保存图像数、标注数和分类别证据；
- `TrainingJob=succeeded` 后仍处于评估阶段，Holdout 完成后 Agent Run 才能成功结束。

## 5. 自动多轮 Campaign

每轮 Holdout 评估后，控制器根据主指标和剩余预算决定：

- 达到最小有效提升：保留当前实验，并作为下一轮基线；
- 未达到最小提升：拒绝当前实验，下一轮继续使用此前最佳基线；
- 仍有预算：将剩余总 Epoch 转换为下一轮约束并自动创建新的 Agent Run；
- 达到最大轮数、耗尽总 Epoch、连续两轮无有效提升或任一步报错：停止 Campaign。

Campaign 推进具有幂等保护。重复 Celery 消息会复用已有下一轮 ID，不会重复提交训练。

## 6. LLM 失败策略

- 规划模型未调用工具时，协议层会在同一 Run 内做有限次数的结构化纠正；仍无法形成合法工具调用时立即失败并停止，不会提交未经验证的训练；
- 训练结果审查器未调用工具时，先发送协议纠正并重试；连续失败后改用确定性指标分析；
- 审查失败不会把已经成功的真实训练任务改成失败；
- 训练、Holdout 评估或下一轮提交失败会立即停止 Campaign。

默认训练规划模型由 `.env` 的 `TRAINING_AGENT_LLM_MODEL` 指定，当前模板为 `qwen3:8b`，通过 `tool_call_mode: native_tools` 由模型自主驱动最多 10 轮只读发现与最终动作工具调用，并支持有界的工具错误自愈。算力受限时可在 `configs/agent.yaml` 切回 `json_contract`（配合 `qwen3:4b`）使用受控单次 JSON 决策。无论使用哪个模型，都不能绕过服务端规则。

## 7. 状态与历史接口

```text
POST /api/training-agent/runs
POST /api/training-agent/runs/stream
GET  /api/training-agent/runs
GET  /api/training-agent/runs/{run_id}
POST /api/training-agent/runs/{run_id}/approval
GET  /api/training-agent/runs/{run_id}/events?cursor={cursor}
GET  /api/training-agent/threads
GET  /api/training-agent/threads/{thread_id}
GET  /api/training-agent/experiments
GET  /api/training-agent/experiments/{experiment_id}
GET  /api/training-agent/experiments/best
```

Run 先写入事实库再进入 `agent.control` 队列。流式界面只订阅 Redis 事件日志，每条事件都有递增游标；网络中断后从最后游标补读，API 或浏览器重启不会让后台训练丢失所有权。

## 8. 量化证据

公平 Benchmark 对自主方案、固定方案和自动调优方案使用相同数据、相同随机种子、相同单次 Epoch 上限和总 GPU 小时预算。系统记录：

- 每个策略的有效次数、失败率、平均指标、95% 置信区间和 GPU 小时；
- 配对随机种子的平均差值、胜/平/负、校正后效果大小和单位 GPU 小时效果；
- 精确符号检验以及多重比较校正后的稳健性结论；
- Tool Call 成功/失败/跳过次数与逐工具可靠性；
- 发布候选在独立盲测集上的泛化差距和 Recall 门槛。

默认至少需要 5 个有效配对种子。低于门槛、对照未完成或校正后不显著时，系统只标记“证据不足”，发布按钮保持禁用。统计代码只能总结真实 Trial；它不会生成或补齐训练结果。

## 9. 请求示例

计划模式不启动训练：

```json
{
  "task": "water_leak",
  "objective": "在锁定 Holdout 上提升 mAP50-95，同时控制训练成本",
  "mode": "plan",
  "use_llm_planner": true,
  "constraints": {
    "max_epochs": 60,
    "max_batch": 16,
    "device": "auto",
    "seed": 0
  },
  "experiment_budget": {
    "max_rounds": 3,
    "max_total_epochs": 150,
    "min_improvement": 0.005,
    "primary_metric": "map50_95"
  }
}
```

执行真实训练时，将 `mode` 改为 `execute`（默认 `approval_policy=manual`），并传入可训练的 `dataset_id` 与冻结的 `holdout_dataset_id`。Run 会先停在 `awaiting_approval`，调用 `POST /api/training-agent/runs/{run_id}/approval` 传入 `{"decision":"approve"}` 后才进入 execute 阶段；拒绝则传入 `{"decision":"reject"}`。完整启动要求见 [`../README.md`](../README.md)。
