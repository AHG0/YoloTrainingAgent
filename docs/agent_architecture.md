# Agent 当前系统架构

本文只描述当前代码中仍然运行的系统。历史阶段设计、自动化 Pipeline 页面和 Data Assets 导航已经移除，不再作为实现依据。

## 1. 产品边界

前端按业务职责拆分为六个可独立寻址页面：


| 导航分组 | 页面 | 单一责任 |
| --- | --- | --- |
| 运营中心 | 系统总览 | 汇总服务健康、训练运营指标与待处理风险，不承载具体任务操作 |
| 自主实验 | 运行中心 | 配置并启动一次 Training Agent，实时查看决策、工具调用、Epoch 与日志 |
| 自主实验 | 实验记录 | 回放历史 Run、指标、权重、结果分析与完整审计证据 |
| 自主实验 | 对照验证 | 设计配对 Benchmark、查看统计证据并触发隔离发布盲测 |
| 训练与交付 | 训练任务 | 管理底层 Celery 任务、断点恢复、日志与训练产物注册 |
| 训练与交付 | 评估与发布 | 管理模型版本、锁定 Holdout 对比、错误样本与发布门禁 |

导航元数据、页面标题和路由键统一定义在 `frontend/src/navigation.ts`，侧栏与路由不再各自维护一份菜单。旧 `#/training-agent` 地址会被规范化为 `#/agent-run`。


后端仍提供数据集、自动标注、模型评估、主动采样、告警分析和审计 API，但这些能力不再通过一个自动化 Pipeline Orchestrator 串联。

## 2. 运行拓扑

```text
React / Vite :5173
        |
        | HTTP + SSE
        v
FastAPI :7000
        |
        +--> Ollama :11434            LLM Tool Calling
        |
        +--> MySQL                    核心事实、审计事件与 Tool Call
        |
        +--> Redis :6379              Celery Broker / Result Backend
                    |
                    v
              Celery trainer worker
                    |
                    +--> Ultralytics YOLO + CUDA
                    +--> Locked Holdout evaluator
                    +--> Checkpoint / weights / metrics / logs
```

真实 YOLO 训练只能由持久化 Celery worker 执行。FastAPI 可以重启，worker 仍然持有训练任务；前端只负责提交、订阅和展示状态。

## 3. 自主实验主流程

```text
创建 Agent Run
  -> 查询可训练 DatasetVersion
  -> 查询 CUDA / Ultralytics / 队列容量
  -> 查询可比较的历史实验
  -> LLM 生成完整训练配置
  -> 后端按版本化决策空间校验
  -> 预占实验预算并提交 Celery 任务
  -> GPU 训练并逐 Epoch 持久化指标
  -> 在同一冻结 Holdout 上独立评估
  -> 与同数据血缘、同 Holdout、同指标口径的基线比较
  -> keep / reject / stop
  -> 满足条件时自动启动下一轮
```

训练集验证指标只用于诊断，不能决定实验是否优于基线。实验保留或拒绝必须使用 `metric_source=locked_holdout` 的独立评估结果。

## 4. 后端分层


| 层              | 主要位置                                                     | 责任                                    |
| -------------- | -------------------------------------------------------- | ------------------------------------- |
| API            | `backend/app/api/routes/`                                | 请求校验、SSE、查询与恢复入口                      |
| Training Agent | `backend/app/services/agents/training_agent.py`          | Tool Calling、计划、结果审查、多轮 Campaign 推进   |
| Agent Harness  | `backend/app/services/harness/`                           | LangGraph 回放状态图、版本快照、Cassette、调用来源归因与硬门禁 |
| 决策策略           | `backend/app/services/agents/training_decision_space.py` | 读取决策空间、生成有效边界并校验完整参数                  |
| 实验服务           | `backend/app/services/experiments/`                      | 预算、基线、指标差异、keep/reject/stop           |
| Trainer        | `backend/app/services/trainer/`                          | 数据导出解析、CUDA 训练、Epoch 进度、checkpoint 恢复 |
| Evaluator      | `backend/app/services/model_eval/`                       | 锁定 Holdout 导出、YOLO 验证、分类别证据           |
| Celery task    | `backend/app/tasks/`                                     | 持久训练任务和训练后 Campaign 推进任务              |
| Stores         | `backend/app/stores/`、`backend/app/db/`                   | MySQL/SQLAlchemy 核心事实、归一化 Tool Call 与不可变审计事件；JSON 仅作辅助与迁移兼容 |


当前任务按职责拆分到控制与 GPU 队列：

- `gdsagent.train_yolo_task`
- `gdsagent.run_training_agent_task`
- `gdsagent.advance_training_campaign_task`
- `gdsagent.evaluate_benchmark_release_task`

规划与 Campaign 推进使用 `agent.control`；训练使用 `trainer.gpu`；发布评估使用 `evaluation.gpu`。Harness 第一阶段回放在 API 中执行纯内存规则检查，不调用 LLM、不占用 GPU，也不产生训练副作用。

运行中心不会在 FastAPI 守护线程中执行 Agent。API 先持久化 `planning` Run 并提交 Celery；worker 执行 LLM/Tool Calling，Redis 以按 Run 分区的追加事件列表承载 SSE，MySQL 保存最终事实。客户端断开只会停止订阅，不会取消规划。

数据库结构由 `backend/db/migrations/` 中的 Alembic 版本管理。生产环境应设置 `DATABASE_AUTO_CREATE_SCHEMA=false`，在 API/worker 启动前执行 `python -m alembic upgrade head`；开发环境才允许自动初始化空库。

## 5. 状态机

### Training Agent Run

```text
planned -> submitted -> completed
                    \-> failed
```

### Training Job

```text
pending -> running -> succeeded
                  \-> failed -> resume from last.pt
                  \-> cancelled
```

### Experiment

```text
planned -> running -> evaluating -> succeeded (keep)
                                  \-> rejected
                                  \-> failed
```

页面节点必须遵守真实依赖顺序：只有前一节点完成，后一节点才进入运行态。`TrainingJob=succeeded` 只表示训练结束；锁定 Holdout 评估完成后，Agent Run 才能进入最终完成状态。

## 6. 受约束自主决策

LLM 不是任意生成 shell 命令，而是在服务端声明的空间内产生完整配置：

- 数据集从已注册、任务匹配且可训练的 DatasetVersion 中选择；
- 基础权重从已批准的 YOLOv8/YOLO11 n/s/m 中选择；
- Epoch、Batch、图像尺寸、学习率和 Patience 受类型、范围及关联规则约束；
- Device 和 Seed 由用户约束继承；
- 最大轮数、总 Epoch 和最小有效提升限制实验成本；
- 任一规划、提交、训练或评估错误都会停止当前 Campaign。

规范来源是 `configs/training_decision_space.yaml`，详细边界见 `[TRAINING_AGENT_DECISION_SPACE.md](TRAINING_AGENT_DECISION_SPACE.md)`。

## 7. 可恢复与幂等

- Celery worker 独立于 API 进程，API 热重载不会接管或误判 worker 中的任务；
- Windows 训练默认 `workers=0`，避免 DataLoader 子进程重复加载 CUDA；
- `last.pt` 存在时，失败任务可以恢复并从 checkpoint Epoch 继续；
- Campaign 推进使用文件锁，并复用已经创建的下一轮，防止 Celery 重复投递造成重复训练；
- 结果审查模型连续不调用工具时，协议重试后使用确定性指标分析，真实训练状态不会被覆盖为失败；
- 运行中心每次新提交都会清空旧实时状态，并冻结本次配置直至运行结束。

## 8. 数据与产物


| 内容               | 路径                                                                        |
| ---------------- | ------------------------------------------------------------------------- |
| Agent 运行记录       | `data/agent_shared/training_agent_runs/`                                  |
| 实验记录             | `data/agent_shared/experiments/`                                          |
| 训练任务             | `data/agent_shared/training_jobs/*.json`                                  |
| 训练日志             | `data/agent_shared/training_jobs/logs/`                                   |
| Ultralytics 运行目录 | `data/agent_shared/training_jobs/runs/<job_id>/`                          |
| 最终权重             | `data/agent_shared/training_jobs/weights/`                                |
| 训练产物             | `data/agent_shared/training_jobs/artifacts/`                              |
| 数据集导出            | `data/agent_shared/dataset_exports/`                                      |
| Holdout 导出       | `data/agent_shared/holdout_exports/`                                      |
| 模型版本与评估          | `data/agent_shared/model_versions/`、`eval_metrics/`、`model_eval_reports/` |
| Harness 案例与执行证据 | MySQL `agent_harness_cases`、`agent_harness_executions`；JSON 开发回退位于 `data/agent_shared/agent_harness/` |


当前 JSON 文件存储适合单机开发、审计和作品展示，不等同于多副本生产数据库。若部署多个 API/worker 实例，应迁移到事务数据库和对象存储。

## 9. 当前文档入口

- `[../README.md](../README.md)`：完整安装、启动、验证、停止和故障排查；
- `[autonomous_training_agent.md](autonomous_training_agent.md)`：Training Agent 执行、评估和自动多轮规则；

