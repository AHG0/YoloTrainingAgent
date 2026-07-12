# GDSAgent 架构文档索引

当前项目的架构文档分为四层：

1. [`agentic_mlops_architecture.md`](agentic_mlops_architecture.md)

   新版主架构文档。用于指导后续按 FastAPI + PostgreSQL + SQLAlchemy + Redis/Celery + Ultralytics YOLO + 对象存储 + React + pytest 实现“面向目标检测的数据闭环 Agentic MLOps 平台”。覆盖后端目录结构、数据库表设计、核心 API、异步任务、PipelineRun / NodeAudit 状态机、阶段开发顺序和验收标准。

2. [`enterprise_agent_refactor_plan.md`](enterprise_agent_refactor_plan.md)

   大厂级 Agent 重构目标文档。用于回答“这个项目为什么是 Agent、为什么能写进简历、后续如何重构”的问题，覆盖多 Agent 边界、统一数据契约、LangGraph 编排规范、前端工作台、测试验收和简历写法。

3. [`agent_architecture.md`](agent_architecture.md)

   当前已落地的数据闭环架构文档。用于说明现有 AutoLabel、DatasetVersion、Trainer、ModelEval、Pipeline Orchestrator 的设计和分阶段落地范围。

4. [`dev_progress.md`](dev_progress.md)

   开发进度记录。用于追踪每次迭代的目标、改动、验证结果和遗留问题。

推荐阅读顺序：

```text
agentic_mlops_architecture.md
  -> enterprise_agent_refactor_plan.md
  -> agent_architecture.md
  -> dev_progress.md
```

后续代码重构以 `agentic_mlops_architecture.md` 为主工程规格，以 `agent_architecture.md` 为当前 MVP 实现基线。
